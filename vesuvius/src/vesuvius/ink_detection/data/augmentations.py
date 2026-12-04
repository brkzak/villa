"""Ink training augmentation presets and native-crop translation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from vesuvius.ink_detection.data.augmentation_settings import (
    NATIVE_CROP_TRANSLATION_MAX_VOXELS,
    NATIVE_CROP_TRANSLATION_MIN_VOXELS,
    NATIVE_CROP_TRANSLATION_PROBABILITY,
    resolve_preset_settings,
)
from vesuvius.models.augmentation.transforms.intensity.brightness import (
    BrightnessAdditiveTransform,
    MultiplicativeBrightnessTransform,
)
from vesuvius.models.augmentation.transforms.intensity.contrast import (
    BGContrast,
    ContrastTransform,
)
from vesuvius.models.augmentation.transforms.intensity.gamma import GammaTransform
from vesuvius.models.augmentation.transforms.intensity.gaussian_noise import (
    GaussianNoiseTransform,
)
from vesuvius.models.augmentation.transforms.intensity.illumination import (
    InhomogeneousSliceIlluminationTransform,
)
from vesuvius.models.augmentation.transforms.intensity.inversion import (
    InvertImageTransform,
)
from vesuvius.models.augmentation.transforms.local import (
    BrightnessGradientAdditiveTransform,
)
from vesuvius.models.augmentation.transforms.noise import SharpeningTransform
from vesuvius.models.augmentation.transforms.noise.extranoisetransforms import (
    BlankRectangleTransform,
    SmearTransform,
)
from vesuvius.models.augmentation.transforms.noise.gaussian_blur import (
    GaussianBlurTransform,
)
from vesuvius.models.augmentation.transforms.spatial.low_resolution import (
    SimulateLowResolutionTransform,
)
from vesuvius.models.augmentation.transforms.spatial.mirroring import MirrorTransform
from vesuvius.models.augmentation.transforms.spatial.rot90 import Rot90Transform
from vesuvius.models.augmentation.transforms.spatial.spatial import (
    SpatialTransform,
    create_affine_matrix_2d,
    create_affine_matrix_3d,
)
from vesuvius.models.augmentation.transforms.spatial.transpose import (
    TransposeAxesTransform,
)
from vesuvius.models.augmentation.transforms.utils.compose import ComposeTransforms
from vesuvius.models.augmentation.transforms.utils.oneoftransform import OneOfTransform
from vesuvius.models.augmentation.transforms.utils.random import RandomTransform


NATIVE_CROP_TRANSLATION_KEEP_FRACTION = 1.0 / 3.0
NATIVE_CROP_TRANSLATION_MAX_AXES = 2
NATIVE_CROP_TRANSLATION_MAX_ATTEMPTS = 24

_GEOMETRIC_TRANSFORM_KEYWORDS = (
    "Rot90",
    "Mirror",
    "Spatial",
    "Affine",
    "Elastic",
    "CropPad",
    "Resize",
    "Transpose",
)


def _is_geometric_transform(transform) -> bool:
    """Return whether a possibly wrapped transform changes only geometry."""

    if any(
        keyword in type(transform).__name__
        for keyword in _GEOMETRIC_TRANSFORM_KEYWORDS
    ):
        return True
    inner = getattr(transform, "transform", None)
    if inner is not None:
        return _is_geometric_transform(inner)
    alternatives = getattr(transform, "list_of_transforms", None)
    if alternatives:
        return all(_is_geometric_transform(item) for item in alternatives)
    return False


def split_augmentations_by_geometry(
    compose: ComposeTransforms,
) -> tuple[ComposeTransforms, ComposeTransforms]:
    """Split one preset around the clean pseudo-label image boundary."""

    geometric = []
    photometric = []
    for transform in compose.transforms:
        (geometric if _is_geometric_transform(transform) else photometric).append(
            transform
        )
    return ComposeTransforms(geometric), ComposeTransforms(photometric)


def _mirror_axes(dimension: int) -> tuple[int, ...]:
    if dimension == 2:
        return 0, 1
    if dimension == 3:
        return 1, 2
    raise ValueError(f"Invalid patch size dimension: {dimension}. Expected 2 or 3")


def _rotation_axes(
    patch_size: tuple[int, ...], requested: tuple[int, ...] | None
) -> set[int] | None:
    if len(patch_size) == 2:
        return {0, 1} if patch_size[0] == patch_size[1] else None
    planes = {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}
    allowed: set[int] = set()
    for rotation_axis in ({0} if requested is None else set(requested)):
        plane = planes.get(rotation_axis)
        if plane is None:
            continue
        axis_a, axis_b = sorted(plane)
        if patch_size[axis_a] == patch_size[axis_b]:
            allowed.update(plane)
    return allowed or None


def create_spatial_only_transforms(
    patch_size: tuple[int, ...], rotation_axes: tuple[int, ...] | None = None
) -> ComposeTransforms:
    """Create label-safe flips and rotations without intensity edits."""
    dimension = len(patch_size)
    transforms = [MirrorTransform(allowed_axes=_mirror_axes(dimension))]
    allowed = _rotation_axes(patch_size, rotation_axes)
    if allowed is not None:
        transforms.append(
            RandomTransform(
                Rot90Transform(
                    num_axis_combinations=1,
                    num_rot_per_combination=(1, 2, 3),
                    allowed_axes=allowed,
                ),
                apply_probability=0.3,
            )
        )
    return ComposeTransforms(transforms)


def create_spatial_intensity_no_clip_transforms(
    patch_size: tuple[int, ...], rotation_axes: tuple[int, ...] | None = None
) -> ComposeTransforms:
    """Create the bounded no-clipping augmentation preset."""
    transforms = list(
        create_spatial_only_transforms(patch_size, rotation_axes).transforms
    )
    transforms.extend(
        [
            RandomTransform(
                InvertImageTransform(
                    p_invert_image=1.0,
                    p_synchronize_channels=1.0,
                    p_per_channel=1.0,
                ),
                apply_probability=0.2,
            ),
            RandomTransform(
                BrightnessAdditiveTransform(
                    mu=(-0.15, 0.15),
                    sigma=0.0,
                    synchronize_channels=True,
                    p_per_channel=1.0,
                ),
                apply_probability=0.3,
            ),
            RandomTransform(
                GaussianNoiseTransform(
                    noise_variance=(0.005, 0.03),
                    p_per_channel=1.0,
                    synchronize_channels=True,
                ),
                apply_probability=0.25,
            ),
        ]
    )
    return ComposeTransforms(transforms)


def create_default_training_transforms(
    patch_size: tuple[int, ...],
    settings: Mapping[str, Any] | None = None,
) -> ComposeTransforms:
    """Compose the default ink training transform graph.

    ``settings`` is ``augmentation_settings`` (:func:`resolve_preset_settings`); None or empty builds the graph as
    it always was.

    Raises:
        ValueError: a bad ``settings``, or one naming a transform this patch's graph has none of (``smear``,
            ``illumination``, ``brightness_gradient`` and ``transpose`` exist for 3D patches only, ``rot90`` needs
            two equal axes).
    """
    dimension = len(patch_size)
    if dimension not in (2, 3):
        raise ValueError(f"Invalid patch size dimension: {dimension}. Expected 2 or 3")
    s = resolve_preset_settings(settings)
    built: set[str] = {"crop_shift"}  # applied by the dataset, not here

    def chance(name: str) -> float:
        built.add(name)
        return s[name]["probability"]

    transforms = []
    transpose_axes: set[int] = set()
    if dimension == 3:
        for axis_a, axis_b in ((0, 1), (0, 2), (1, 2)):
            if patch_size[axis_a] == patch_size[axis_b]:
                transpose_axes.update((axis_a, axis_b))
    if dimension == 2:
        transforms.append(MirrorTransform(allowed_axes=(0, 1)))
    else:
        allowed = set()
        if patch_size[1] == patch_size[2]:
            allowed.update((1, 2))
        if patch_size[0] == patch_size[2]:
            allowed.update((0, 2))
        if patch_size[0] == patch_size[1]:
            allowed.update((0, 1))
        if allowed:
            transforms.append(
                RandomTransform(
                    Rot90Transform(
                        num_axis_combinations=1,
                        num_rot_per_combination=(1, 2, 3),
                        allowed_axes=allowed,
                    ),
                    apply_probability=chance("rot90"),
                )
            )

    blank_rectangle = RandomTransform(
        BlankRectangleTransform(
            rectangle_size=tuple(
                (max(1, size // 6), size // 3) for size in patch_size
            ),
            rectangle_value=np.mean,
            num_rectangles=s["blank_rectangle"]["num_rectangles"],
            force_square=False,
            p_per_sample=s["blank_rectangle"]["p_per_sample"],
            p_per_channel=s["blank_rectangle"]["p_per_channel"],
        ),
        apply_probability=chance("blank_rectangle"),
    )

    common = [
        OneOfTransform(
            [
                RandomTransform(
                    GaussianBlurTransform(
                        blur_sigma=s["blur"]["blur_sigma"],
                        synchronize_channels=False,
                        synchronize_axes=False,
                        p_per_channel=s["blur"]["p_per_channel"],
                        benchmark=False,
                    ),
                    apply_probability=chance("blur"),
                )
            ]
        ),
        RandomTransform(
            GaussianNoiseTransform(
                noise_variance=s["noise"]["noise_variance"],
                p_per_channel=s["noise"]["p_per_channel"],
                synchronize_channels=True,
            ),
            apply_probability=chance("noise"),
        ),
        RandomTransform(
            SharpeningTransform(
                strength=s["sharpening"]["strength"],
                p_same_for_each_channel=0.5,
                p_per_channel=s["sharpening"]["p_per_channel"],
                p_clamp_intensities=0.5,
            ),
            apply_probability=chance("sharpening"),
        ),
    ]
    common.extend(
        [
            OneOfTransform(
                [
                    RandomTransform(
                        ContrastTransform(
                            contrast_range=BGContrast(s["contrast"]["contrast_range"]),
                            preserve_range=True,
                            synchronize_channels=False,
                            p_per_channel=s["contrast"]["p_per_channel"],
                        ),
                        apply_probability=chance("contrast"),
                    ),
                    RandomTransform(
                        MultiplicativeBrightnessTransform(
                            multiplier_range=BGContrast(s["brightness_multiplicative"]["multiplier_range"]),
                            synchronize_channels=False,
                            p_per_channel=s["brightness_multiplicative"]["p_per_channel"],
                        ),
                        apply_probability=chance("brightness_multiplicative"),
                    ),
                ]
            ),
            RandomTransform(
                BrightnessAdditiveTransform(
                    mu=0,
                    sigma=s["brightness_additive"]["sigma"],
                    synchronize_channels=False,
                    p_per_channel=s["brightness_additive"]["p_per_channel"],
                ),
                apply_probability=chance("brightness_additive"),
            ),
        ]
    )
    common.append(
        RandomTransform(
            SimulateLowResolutionTransform(
                scale=s["low_resolution"]["scale"],
                synchronize_channels=False,
                synchronize_axes=True,
                ignore_axes=None,
                allowed_channels=None,
                p_per_channel=s["low_resolution"]["p_per_channel"],
            ),
            apply_probability=chance("low_resolution"),
        )
    )
    common.extend(
        [
            RandomTransform(
                GammaTransform(
                    gamma=BGContrast(s["gamma_inverted"]["gamma"]),
                    p_invert_image=1,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
                apply_probability=chance("gamma_inverted"),
            ),
            RandomTransform(
                GammaTransform(
                    gamma=BGContrast(s["gamma"]["gamma"]),
                    p_invert_image=0,
                    synchronize_channels=False,
                    p_per_channel=1,
                    p_retain_stats=1,
                ),
                apply_probability=chance("gamma"),
            ),
            RandomTransform(
                InvertImageTransform(
                    p_invert_image=1,
                    p_synchronize_channels=s["invert"]["p_synchronize_channels"],
                    p_per_channel=s["invert"]["p_per_channel"],
                ),
                apply_probability=chance("invert"),
            ),
        ]
    )
    if dimension == 2:
        transforms.append(blank_rectangle)
        transforms.extend(common)
        _check_all_built(settings, built)
        return ComposeTransforms(transforms)
    if len(transpose_axes) >= 2:
        transforms.append(
            RandomTransform(
                TransposeAxesTransform(allowed_axes=transpose_axes),
                apply_probability=chance("transpose"),
            )
        )
    transforms.append(blank_rectangle)
    transforms.append(
        RandomTransform(
            SmearTransform(
                shift=(s["smear"]["shift"], 0), alpha=s["smear"]["alpha"], num_prev_slices=3, smear_axis=3
            ),
            apply_probability=chance("smear"),
        )
    )
    transforms.extend(
        [
            RandomTransform(
                InhomogeneousSliceIlluminationTransform(
                    num_defects=(2, 5),
                    defect_width=(25, 50),
                    mult_brightness_reduction_at_defect=s["illumination"]["mult_brightness_reduction_at_defect"],
                    base_p=(0.2, 0.4),
                    base_red=(0.5, 0.9),
                    p_per_sample=s["illumination"]["p_per_sample"],
                    per_channel=True,
                    p_per_channel=s["illumination"]["p_per_channel"],
                ),
                apply_probability=chance("illumination"),
            ),
            RandomTransform(
                BrightnessGradientAdditiveTransform(
                    scale=(min(patch_size) / 6, min(patch_size) / 2),
                    loc=(-0.5, 1.5),
                    max_strength=s["brightness_gradient"]["max_strength"],
                    same_for_all_channels=False,
                    mean_centered=True,
                    clip_intensities=False,
                    p_per_channel=s["brightness_gradient"]["p_per_channel"],
                ),
                apply_probability=chance("brightness_gradient"),
            ),
        ]
    )
    transforms.extend(common)
    _check_all_built(settings, built)
    return ComposeTransforms(transforms)


def _check_all_built(settings: Mapping[str, Any] | None, built: set[str]) -> None:
    """Raise ValueError when ``settings`` names a transform the graph for this patch does not have: the setting
    would do nothing, silently."""
    if missing := sorted(set(settings or {}) - built):
        raise ValueError(f"augmentation_settings names {missing}, which the default preset has no transform for "
                         "with this patch size")


class InPlaneScaleSpatialTransform(SpatialTransform):
    """Zoom the last two axes (Y, X) of a sample by one random factor; never the depth axis.

    Scans of the same papyrus come at 7.9 to 9.4 um voxels, so a stroke's width in voxels differs between scans.
    The factor ``s`` is drawn uniformly from ``[1 - scale_range, 1 + scale_range]`` and is the step of the sampling
    grid: ``s > 1`` shows more papyrus (strokes look thinner), ``s < 1`` less (strokes look wider). The image is
    resampled bilinearly; every label key (ink labels, supervision and other masks) by nearest neighbour, so label
    values such as a PU "unlabeled" code stay exact. Where a zoom-out reaches past the sample, image and labels
    are 0: the normalised median and unsupervised. The depth axis is sampled at its own positions, so its layers
    stay exact. The patch keeps its shape and centre. SpatialTransform does the resampling; only the parameters
    are drawn here.
    """

    def __init__(self, patch_size: tuple[int, ...], scale_range: float) -> None:
        super().__init__(
            patch_size,
            patch_center_dist_from_border=0,
            random_crop=False,
            mode_seg="nearest",
        )
        if len(patch_size) not in (2, 3):
            raise ValueError(f"in-plane scaling needs a 2D or 3D patch, got {tuple(patch_size)}")
        scale_range = float(scale_range)
        if not (np.isfinite(scale_range) and 0.0 < scale_range < 1.0):
            raise ValueError(f"scale_range must be in (0, 1), got {scale_range}")
        self.scale_range = scale_range

    def get_parameters(self, **data_dict) -> dict:
        shape = data_dict["image"].shape[1:]
        if tuple(shape) != tuple(self.patch_size):
            raise ValueError(f"sample shape {tuple(shape)} does not match the patch size {tuple(self.patch_size)}")
        factor = float(np.random.uniform(1.0 - self.scale_range, 1.0 + self.scale_range))
        if len(shape) == 3:
            affine = create_affine_matrix_3d([0.0, 0.0, 0.0], [1.0, factor, factor])
        else:
            affine = create_affine_matrix_2d(0.0, [factor, factor])
        return {
            "affine": affine,
            "elastic_offsets": None,
            "center_location_in_pixels": [size / 2 for size in shape],
        }


def build_augmentations(
    preset: str,
    patch_size: tuple[int, ...],
    *,
    rotation_axes: tuple[int, ...] | None,
    inplane_scale: tuple[float, float] | None = None,
    settings: Mapping[str, Any] | None = None,
) -> ComposeTransforms | None:
    """Build one configured preset, returning no transform for `none`.

    ``inplane_scale`` is ``(probability, range)`` of :class:`InPlaneScaleSpatialTransform`, put first so every other
    transform sees the zoomed sample; None or a probability of 0 adds nothing, so the preset is as it was.
    ``settings`` is ``augmentation_settings`` (:func:`resolve_preset_settings`): the default preset's transforms
    changed by name. Only the default preset has them; ``crop_shift`` alone is allowed with any preset, as the
    dataset applies it.

    Raises:
        ValueError: an unknown preset, or ``settings`` naming a transform of the default preset with another one.
    """
    if preset != "default" and (named := sorted(set(settings or {}) - {"crop_shift"})):
        raise ValueError(f"augmentation_settings {named} change the default preset's transforms, but the preset is "
                         f"{preset!r}")

    if preset == "none":
        transforms = None
    elif preset == "spatial_only":
        transforms = create_spatial_only_transforms(patch_size, rotation_axes)
    elif preset == "spatial_intensity_no_clip":
        transforms = create_spatial_intensity_no_clip_transforms(patch_size, rotation_axes)
    elif preset == "default":
        transforms = create_default_training_transforms(patch_size, settings)
    else:
        raise ValueError(f"unknown augmentation preset {preset!r}")
    if inplane_scale is None or float(inplane_scale[0]) == 0.0:
        return transforms
    probability, scale_range = (float(value) for value in inplane_scale)
    scale = RandomTransform(
        InPlaneScaleSpatialTransform(tuple(patch_size), scale_range),
        apply_probability=probability,
    )
    return ComposeTransforms([scale, *(transforms.transforms if transforms is not None else [])])


def maybe_translate_crop_bbox(
    crop_bbox_zyx,
    positions_zyx,
    valid_mask,
    supervision_flat,
    *,
    rng=None,
    probability: float = NATIVE_CROP_TRANSLATION_PROBABILITY,
    min_voxels: int = NATIVE_CROP_TRANSLATION_MIN_VOXELS,
    max_voxels: int = NATIVE_CROP_TRANSLATION_MAX_VOXELS,
):
    """Translate a native crop while retaining the required supervised points.

    ``probability``, ``min_voxels`` and ``max_voxels`` are ``augmentation_settings.crop_shift``'s (its ``share`` is
    the probability; :func:`resolve_preset_settings`), the module's constants when not set.
    """
    rng = np.random if rng is None else rng
    if rng.random() >= probability:
        return crop_bbox_zyx
    constrained = np.zeros(np.asarray(valid_mask).shape, dtype=bool)
    supervision_flat = np.asarray(supervision_flat)
    overlap = tuple(
        slice(0, min(a, b)) for a, b in zip(constrained.shape, supervision_flat.shape)
    )
    constrained[overlap] = supervision_flat[overlap] != 0
    constrained &= np.asarray(valid_mask, dtype=bool)
    constrained &= np.isfinite(positions_zyx).all(axis=-1)
    points = np.asarray(positions_zyx)[constrained].astype(np.int64, copy=False)
    if points.shape[0] == 0:
        return crop_bbox_zyx
    required = max(
        1,
        int(np.ceil(points.shape[0] * NATIVE_CROP_TRANSLATION_KEEP_FRACTION)),
    )
    axes = np.array([1, 2], dtype=np.int64)
    for _ in range(NATIVE_CROP_TRANSLATION_MAX_ATTEMPTS):
        selected = axes.copy()
        rng.shuffle(selected)
        count = (
            2
            if NATIVE_CROP_TRANSLATION_MAX_AXES >= 2 and rng.random() < 0.5
            else 1
        )
        translation = np.zeros(3, dtype=np.int64)
        for axis in selected[:count]:
            magnitude = int(
                rng.randint(
                    min_voxels,
                    max_voxels + 1,
                )
            )
            translation[int(axis)] = -magnitude if rng.random() < 0.5 else magnitude
        starts = np.asarray(crop_bbox_zyx[:3]) + translation
        stops = np.asarray(crop_bbox_zyx[3:]) + translation
        within = np.all((points >= starts) & (points < stops), axis=1)
        if int(within.sum()) >= required:
            return tuple(int(value) for value in np.concatenate([starts, stops]))
    return crop_bbox_zyx
