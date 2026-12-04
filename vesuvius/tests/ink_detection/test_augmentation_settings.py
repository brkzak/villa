"""The default preset's transforms set by name (``augmentation_settings``): config, resolution and wiring.

Every earlier config has no ``augmentation_settings``; it must build the preset it always built, or every model
trained before would no longer reproduce. A setting must reach the transform it names, and a typo must fail before
training rather than train with an augmentation nobody asked for.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vesuvius.ink_detection.config import AugmentationConfig
from vesuvius.ink_detection.data.augmentation_settings import (
    DEFAULT_PRESET_SETTINGS,
    NATIVE_CROP_TRANSLATION_PROBABILITY,
    resolve_preset_settings,
)
from vesuvius.ink_detection.data.augmentations import (
    build_augmentations,
    create_default_training_transforms,
    maybe_translate_crop_bbox,
)

PATCH = (17, 64, 64)  # reader-v3's 17-layer window, small tiles


def _leaves(compose):
    """``{type name: RandomTransform}`` of the graph's wrapped transforms, OneOf members included."""
    out = {}
    for t in compose.transforms:
        for member in getattr(t, "list_of_transforms", [t]):
            inner = getattr(member, "transform", None)
            if inner is not None:
                out.setdefault(type(inner).__name__, []).append(member)
    return out


def _run(transforms, n=20, seed=3):
    outs = []
    for i in range(n):
        np.random.seed(seed + i)
        torch.manual_seed(seed + i)
        g = torch.Generator().manual_seed(100 + i)
        image = torch.rand((1, *PATCH), generator=g)
        labels = (torch.rand((1, *PATCH), generator=g) > 0.7).float()
        out = transforms(image=image, inklabels=labels, supervision_mask=torch.ones((1, *PATCH)))
        outs.append(out["image"].clone())
    return outs


def test_absent_or_empty_settings_build_the_preset_as_before():
    """No settings, an empty mapping and every default value written out must train the same samples bit for bit."""
    assert AugmentationConfig.from_mapping({}).settings is None
    plain = _run(create_default_training_transforms(PATCH))
    empty = _run(create_default_training_transforms(PATCH, {}))
    spelled = {name: {k: v for k, v in values.items() if k != "probability" and not k.startswith("p_")}
               for name, values in DEFAULT_PRESET_SETTINGS.items()}
    written = _run(create_default_training_transforms(PATCH, spelled))
    assert all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(plain, empty, written))


def test_share_sets_the_chance_and_opens_the_inner_chances():
    """``share`` is the fraction of one-channel tiles changed: the RandomTransform's chance times the OneOf size,
    with the per-channel chance at 1 (low resolution: 0.4 x 0.5 = 0.2 by default)."""
    s = resolve_preset_settings({"low_resolution": {"share": 0.1}, "contrast": {"share": 0.25}})
    assert s["low_resolution"]["probability"] == 0.1 and s["low_resolution"]["p_per_channel"] == 1.0
    assert s["contrast"]["probability"] == 0.5 and s["contrast"]["p_per_channel"] == 1.0
    assert s["blur"] == DEFAULT_PRESET_SETTINGS["blur"]  # not named: as it was
    leaves = _leaves(create_default_training_transforms(PATCH, {"low_resolution": {"share": 0.1,
                                                                                    "scale": [0.5, 1.0]}}))
    low = leaves["SimulateLowResolutionTransform"][0]
    assert low.apply_probability == 0.1 and low.transform.p_per_channel == 1.0 and low.transform.scale == (0.5, 1.0)


def test_share_zero_turns_a_transform_off():
    """``share`` 0: the transform never acts, so a tile it would have blurred keeps its detail."""
    built = create_default_training_transforms(PATCH, {name: {"share": 0.0} for name in DEFAULT_PRESET_SETTINGS})
    for members in _leaves(built).values():
        assert all(m.apply_probability == 0.0 for m in members)
    image = _run(built, n=3)
    g = torch.Generator().manual_seed(100)
    assert torch.equal(image[0], torch.rand((1, *PATCH), generator=g))


def test_settings_reach_the_transforms():
    """Each named value is the one the transform is built with."""
    built = create_default_training_transforms(PATCH, {
        "blur": {"blur_sigma": [0.3, 0.6]}, "noise": {"noise_variance": [0, 0.05]},
        "smear": {"alpha": 0.1, "shift": 3}, "blank_rectangle": {"num_rectangles": [1, 2]},
        "brightness_additive": {"sigma": 0.2}})
    leaves = _leaves(built)
    assert leaves["GaussianBlurTransform"][0].transform.blur_sigma == (0.3, 0.6)
    assert leaves["GaussianNoiseTransform"][0].transform.noise_variance == (0.0, 0.05)
    smear = leaves["SmearTransform"][0].transform
    assert (smear.alpha, smear.shift) == (0.1, (3, 0))
    assert leaves["BlankRectangleTransform"][0].transform.num_rectangles == (1, 2)
    assert leaves["BrightnessAdditiveTransform"][0].transform.sigma == 0.2


@pytest.mark.parametrize("settings", [
    {"blurr": {"share": 0.1}},  # unknown transform
    {"blur": {"sigma": [0.3, 1]}},  # unknown key
    {"blur": {"blur_sigma": [1.5, 0.3]}},  # low above high
    {"low_resolution": {"scale": [0.25, 2]}},  # past bounds
    {"contrast": {"share": 0.6}},  # a OneOf of two: at most 0.5
    {"noise": {"share": -0.1}},
    {"smear": {"shift": 2.5}},
    {"crop_shift": {"min_voxels": 30, "max_voxels": 20}},
    {"blur": 0.1},
])
def test_bad_settings_are_refused_when_the_config_is_read(settings):
    with pytest.raises(ValueError, match="augmentation_settings"):
        AugmentationConfig.from_mapping({"augmentation_settings": settings})


def test_settings_need_the_default_preset_except_the_crop_shift():
    """Another preset has none of these transforms: a setting for one would silently do nothing."""
    with pytest.raises(ValueError, match="default preset"):
        AugmentationConfig.from_mapping({"augmentation_preset": "spatial_only",
                                         "augmentation_settings": {"blur": {"share": 0.0}}})
    config = AugmentationConfig.from_mapping({"augmentation_preset": "spatial_only",
                                              "augmentation_settings": {"crop_shift": {"share": 0.0}}})
    assert config.settings == {"crop_shift": {"share": 0.0}}
    with pytest.raises(ValueError, match="no transform"):  # a 2D patch has no smear
        build_augmentations("default", (64, 64), rotation_axes=None, settings={"smear": {"share": 0.0}})


def test_crop_shift_settings():
    """The native crop translation's chance and shift come from ``crop_shift``; share 0 never moves the crop."""
    assert resolve_preset_settings(None)["crop_shift"]["probability"] == NATIVE_CROP_TRANSLATION_PROBABILITY
    positions = np.stack(np.meshgrid(np.arange(5), np.arange(40, 60), np.arange(40, 60), indexing="ij"), -1)
    positions = positions.astype(np.float32)
    valid = np.ones(positions.shape[:3], dtype=bool)
    bbox = (0, 30, 30, 5, 70, 70)
    rng = np.random.RandomState(0)
    assert all(maybe_translate_crop_bbox(bbox, positions, valid, valid, rng=rng, probability=0.0) == bbox
               for _ in range(20))
    moved = [maybe_translate_crop_bbox(bbox, positions, valid, valid, rng=rng, probability=1.0, min_voxels=3,
                                       max_voxels=3) for _ in range(20)]
    shifts = {abs(m[i] - bbox[i]) for m in moved for i in (1, 2)}
    assert shifts <= {0, 3} and 3 in shifts
