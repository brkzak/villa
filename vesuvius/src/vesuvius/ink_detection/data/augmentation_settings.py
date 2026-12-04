"""The default ink augmentation preset's settings by name (``augmentation_settings``), without torch.

``config.AugmentationConfig`` checks a config's settings with :func:`resolve_preset_settings` when it is read, so a
bad setting fails before any data loads; ``augmentations.create_default_training_transforms`` builds the transforms
from the values it returns. This module only names and checks values; it builds nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

# The native crop translation's chance and shift (voxels) when ``crop_shift`` is not set.
NATIVE_CROP_TRANSLATION_PROBABILITY = 0.30
NATIVE_CROP_TRANSLATION_MIN_VOXELS = 10
NATIVE_CROP_TRANSLATION_MAX_VOXELS = 40

# The default preset's transforms by name, with the values they are built with when ``augmentation_settings`` leaves
# them alone. ``probability`` is the transform's RandomTransform chance; the ``p_*`` keys are its own chances inside
# that (per sample, per channel, all channels at once); the other keys are its constructor's own settings. A range is
# ``(low, high)``. Literals as they always were (``noise_variance`` starts at the int 0), so a config without
# settings builds the very transforms it built before.
DEFAULT_PRESET_SETTINGS: dict[str, dict] = {
    "rot90": {"probability": 0.5},
    "transpose": {"probability": 0.2},
    "blank_rectangle": {"probability": 0.1, "p_per_sample": 0.4, "p_per_channel": 0.5, "num_rectangles": (1, 5)},
    "smear": {"probability": 0.3, "shift": 5, "alpha": 0.2},
    "illumination": {"probability": 0.4, "p_per_sample": 1.0, "p_per_channel": 0.5,
                     "mult_brightness_reduction_at_defect": (0.3, 1.5)},
    "brightness_gradient": {"probability": 0.2, "p_per_channel": 0.5, "max_strength": 0.5},
    "blur": {"probability": 0.3, "p_per_channel": 0.5, "blur_sigma": (0.3, 1.5)},
    "noise": {"probability": 0.3, "p_per_channel": 0.5, "noise_variance": (0, 0.2)},
    "sharpening": {"probability": 0.2, "p_per_channel": 0.5, "strength": (0.1, 1.5)},
    "contrast": {"probability": 0.3, "p_per_channel": 0.5, "contrast_range": (0.75, 1.25)},
    "brightness_multiplicative": {"probability": 0.3, "p_per_channel": 0.5, "multiplier_range": (0.75, 1.25)},
    "brightness_additive": {"probability": 0.1, "p_per_channel": 0.5, "sigma": 0.5},
    "low_resolution": {"probability": 0.4, "p_per_channel": 0.5, "scale": (0.25, 1)},
    "gamma_inverted": {"probability": 0.2, "gamma": (0.7, 1.5)},
    "gamma": {"probability": 0.4, "gamma": (0.7, 1.5)},
    "invert": {"probability": 0.2, "p_synchronize_channels": 0.5, "p_per_channel": 0.5},
}
# Transforms that sit in a OneOfTransform with others: it picks one of them per sample, so each acts on that share
# of the samples its own chances give. A share set for one of them is divided by it (``resolve_preset_settings``).
ONE_OF_SIZE = {"contrast": 2, "brightness_multiplicative": 2}
# The native crop translation (``maybe_translate_crop_bbox``): not a transform of the preset but a shift of a flat
# patch's crop before it is read, done for every preset while augmenting. Settable the same way.
CROP_SHIFT_DEFAULTS = {"probability": NATIVE_CROP_TRANSLATION_PROBABILITY,
                       "min_voxels": NATIVE_CROP_TRANSLATION_MIN_VOXELS,
                       "max_voxels": NATIVE_CROP_TRANSLATION_MAX_VOXELS}
# Each settable value besides ``share``: its kind and the bounds a value must lie in. Sanity bounds that keep a typo
# from training (a negative sigma, a scale past 1), not tuned limits.
_RANGE, _NUMBER, _COUNT = "range", "number", "count"
SETTING_BOUNDS: dict[str, dict[str, tuple[str, float, float]]] = {
    "rot90": {}, "transpose": {}, "invert": {},
    "blank_rectangle": {"num_rectangles": (_RANGE, 1, 50)},
    "smear": {"shift": (_COUNT, 0, 64), "alpha": (_NUMBER, 0.0, 1.0)},
    "illumination": {"mult_brightness_reduction_at_defect": (_RANGE, 0.0, 10.0)},
    "brightness_gradient": {"max_strength": (_NUMBER, 0.0, 10.0)},
    "blur": {"blur_sigma": (_RANGE, 0.0, 20.0)},
    "noise": {"noise_variance": (_RANGE, 0.0, 10.0)},
    "sharpening": {"strength": (_RANGE, 0.0, 10.0)},
    "contrast": {"contrast_range": (_RANGE, 0.0, 10.0)},
    "brightness_multiplicative": {"multiplier_range": (_RANGE, 0.0, 10.0)},
    "brightness_additive": {"sigma": (_NUMBER, 0.0, 10.0)},
    "low_resolution": {"scale": (_RANGE, 0.01, 1.0)},
    "gamma_inverted": {"gamma": (_RANGE, 0.01, 10.0)},
    "gamma": {"gamma": (_RANGE, 0.01, 10.0)},
    "crop_shift": {"min_voxels": (_COUNT, 0, 1000), "max_voxels": (_COUNT, 0, 1000)},
}
_CHANCE_KEYS = ("p_per_sample", "p_per_channel", "p_synchronize_channels")


def _bounded(name: str, key: str, value, kind: str, low: float, high: float):
    """``value`` checked against ``SETTING_BOUNDS`` (a range as a ``(low, high)`` tuple). Raises ValueError."""
    where = f"augmentation_settings.{name}.{key}"
    if kind == _RANGE:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{where} must be [low, high], got {value!r}")
        pair = tuple(float(v) for v in value)
        if not all(math.isfinite(v) and low <= v <= high for v in pair) or pair[0] > pair[1]:
            raise ValueError(f"{where} must be [low, high] with {low} <= low <= high <= {high}, got {value!r}")
        if name == "blank_rectangle":
            if any(int(v) != v for v in pair):
                raise ValueError(f"{where} must be whole numbers, got {value!r}")
            return tuple(int(v) for v in pair)
        return pair
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number, got {value!r}")
    if not (math.isfinite(float(value)) and low <= float(value) <= high):
        raise ValueError(f"{where} must be in [{low}, {high}], got {value!r}")
    if kind == _COUNT:
        if int(value) != value:
            raise ValueError(f"{where} must be a whole number, got {value!r}")
        return int(value)
    return float(value)


def resolve_preset_settings(settings: Mapping[str, Any] | None) -> dict[str, dict]:
    """The values each transform of the default preset (and ``crop_shift``) is built with, given
    ``augmentation_settings``.

    ``settings`` maps a name of :data:`DEFAULT_PRESET_SETTINGS` (or ``crop_shift``) to the values that differ from
    the preset: any key of :data:`SETTING_BOUNDS` for it, and ``share``. A transform not named keeps every value, so
    an empty or absent mapping builds the preset as it always was, bit for bit. ``share`` is the fraction of
    single-channel samples the transform changes: its RandomTransform chance becomes ``share`` times its OneOf size
    (:data:`ONE_OF_SIZE`) and every chance inside it (per sample, per channel, all channels at once) becomes 1, so a
    multi-channel sample is changed in every channel. ``share`` 0 turns the transform off: it stays in the graph (a
    OneOf keeps picking it, so its partner's share is unchanged) and never acts.

    Raises:
        ValueError: an unknown name or key, a value outside its bounds, ``crop_shift``'s ``min_voxels`` above its
            ``max_voxels``, or a share outside ``[0, 1 / OneOf size]``.
    """
    out = {name: dict(values) for name, values in DEFAULT_PRESET_SETTINGS.items()}
    out["crop_shift"] = dict(CROP_SHIFT_DEFAULTS)
    if settings is None:
        return out
    if not isinstance(settings, Mapping):
        raise ValueError(f"augmentation_settings must be a mapping of transform names, got {settings!r}")
    for name, given in settings.items():
        if name not in SETTING_BOUNDS:
            raise ValueError(f"augmentation_settings names an unknown transform {name!r}; known: "
                             f"{sorted(SETTING_BOUNDS)}")
        if not isinstance(given, Mapping):
            raise ValueError(f"augmentation_settings.{name} must be a mapping, got {given!r}")
        allowed = {"share", *SETTING_BOUNDS[name]}
        if unknown := sorted(set(given) - allowed):
            raise ValueError(f"augmentation_settings.{name} has unknown keys {unknown}; allowed: {sorted(allowed)}")
        for key, value in given.items():
            if key == "share":
                continue
            out[name][key] = _bounded(name, key, value, *SETTING_BOUNDS[name][key])
        if "share" in given:
            share, size = given["share"], ONE_OF_SIZE.get(name, 1)
            if isinstance(share, bool) or not isinstance(share, (int, float)) or not (
                    math.isfinite(float(share)) and 0.0 <= float(share) <= 1.0 / size):
                raise ValueError(f"augmentation_settings.{name}.share must be in [0, {1.0 / size:g}], got {share!r}")
            out[name]["probability"] = float(share) * size
            for key in _CHANCE_KEYS:
                if key in out[name]:
                    out[name][key] = 1.0
    shift = out["crop_shift"]
    if shift["min_voxels"] > shift["max_voxels"]:
        raise ValueError(f"augmentation_settings.crop_shift.min_voxels {shift['min_voxels']} is above max_voxels "
                         f"{shift['max_voxels']}")
    return out
