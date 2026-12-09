"""Centerline topology terms of the ink loss: soft clDice and cbDice.

Both terms compare the skeleton (centerline) of the prediction with the label mask and the skeleton of the label with
the prediction, so a broken or a fused stroke costs more than a pixel count says. They are added to the BCE and Dice
of ``losses.LabelSmoothedDCAndBCELoss`` with a weight of their own (``topology_loss``, ``topology_weight``); they do not
replace the Dice term.

- ``cldice``: soft clDice, Shit et al., "clDice - a Novel Topology-Preserving Loss Function for Tubular Structure
  Segmentation", CVPR 2021, after github.com/jocpae/clDice (MIT), ``cldice_loss/pytorch``. The skeletons are the
  paper's soft skeletons (iterated min/max pooling), so the gradient flows through the prediction's skeleton too.
- ``cbdice``: cbDice, Shi et al., "Centerline Boundary Dice Loss for Vascular Segmentation", MICCAI 2024, after
  github.com/PengchengShi1220/cbDice (Apache-2.0), ``loss/cbdice_loss.py`` (``SoftcbDiceLoss``, morphological
  skeleton, the linear ``I_norm`` of its current version). Each skeleton pixel and each mask pixel is weighted by its
  distance to the boundary, normalised by the largest skeleton radius of its tile, so a thin stroke counts as much as
  a thick one. The skeletons and distance maps are taken of hard (0.5-threshold) masks without a gradient, as in the
  reference; the gradient flows through the probabilities that weigh them.
- ``cbdice_soft``: our variant of cbDice, not in the paper. cbDice cuts the prediction at 0.5 before it takes the
  skeleton and the distances, so a pixel below 0.5 gets no gradient and the term is close to a step (1 just below the
  cut, 0 just above it, for a stroke the label agrees with). With BCE label smoothing the ink target is 0.75, so many
  pixels sit near the cut and the term flips. ``cbdice_soft`` takes the prediction's side as soft clDice does (the
  soft skeleton of the probabilities, no cut), so every pixel has a gradient, and keeps cbDice's radius weights on the
  label's side, the only side with a fixed shape: topology sensitivity weighs each label skeleton pixel by cbDice's
  ``I_norm``, so a thin stroke counts as much as a thick one. Topology precision is clDice's (the predicted skeleton
  inside the label): a depth weight on it, as cbDice has, would charge a stroke shaved by one pixel at its edge, which
  the reference charges almost nothing (it weighs that by the prediction's own radius, which needs the cut).

What differs from the references, and why:

- One ink channel with logits: the probability is ``sigmoid(logit)``, which is the references' two-class softmax.
- Ignored pixels (the ignore channel; also the PU loss's unlabeled pixels) are not labels: the label counts as no ink
  there before its skeleton is taken, and every sum of the term runs over the supervised pixels only. The
  prediction's skeleton is taken of the whole tile, so the edge of a supervised area does not cut it.
- The value is ``1 - score`` (the clDice reference's form) for both terms. The cbDice reference returns ``-score``;
  the constant changes neither the gradient nor the training, and keeps every loss term at 0 or above.
- cbDice's distance transform is scipy's exact Euclidean one on the CPU (the reference calls MONAI's, on the GPU with
  cuCIM); both are the exact EDT, per tile.

This module does not decide when the terms run or how much they weigh: ``config.LossTermConfig`` and
``losses.create_loss`` do. With ``topology_loss`` absent the ink loss is as before, bit for bit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

# The terms ``topology_loss`` can name (``config.LossTermConfig``).
TOPOLOGY_LOSSES = ("cldice", "cbdice", "cbdice_soft")

# Skeleton iterations of both references (clDice's SoftSkeletonize(num_iter=10); cbDice's iter_=10). A stroke wider
# than about twice this many pixels keeps a band, not a line, as its skeleton.
DEFAULT_SKELETON_ITERATIONS = 10

# Each reference's smoothing of its two ratios: clDice's soft_cldice uses 1.0; cbDice's trainer
# (nnUNetTrainer_CE_DC_CBDC) passes 1e-3.
CLDICE_SMOOTH = 1.0
CBDICE_SMOOTH = 1e-3
# cbdice_soft has no reference; it takes clDice's 1.0, as its prediction side is clDice's (a soft skeleton, whose sum
# is small next to a hard one's, so 1e-3 would make a batch without ink swing between 0 and 1).
SOFT_CBDICE_SMOOTH = 1.0


def _check_spatial(tensor: torch.Tensor, name: str) -> None:
    """Refuse anything but ``(B, 1, H, W)`` or ``(B, 1, D, H, W)``: the terms are written for one ink channel."""
    if tensor.ndim not in (4, 5) or tensor.shape[1] != 1:
        raise ValueError(f"{name} must be (B, 1, H, W) or (B, 1, D, H, W), got {tuple(tensor.shape)}")


def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Soft erosion (clDice reference): the minimum over a cross of 3 pixels along each axis. Same shape as ``img``."""
    if img.ndim == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
    p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
    p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    """Soft dilation (clDice reference): the maximum over a 3-pixel square or cube. Same shape as ``img``."""
    if img.ndim == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))


def soft_skeleton(img: torch.Tensor, iterations: int = DEFAULT_SKELETON_ITERATIONS) -> torch.Tensor:
    """The soft skeleton of a map in [0, 1] (clDice reference, ``SoftSkeletonize.soft_skel``).

    Args:
        img: ``(B, 1, H, W)`` or ``(B, 1, D, H, W)`` values in [0, 1] (probabilities or a 0 / 1 mask).
        iterations: erosions after the first opening; the reference's 10 by default.

    Returns:
        The skeleton, same shape, values in [0, 1]; differentiable in ``img``.
    """
    _check_spatial(img, "img")
    skel = F.relu(img - soft_dilate(soft_erode(img)))
    for _ in range(int(iterations)):
        img = soft_erode(img)
        delta = F.relu(img - soft_dilate(soft_erode(img)))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def _hard_label(target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """The 0 / 1 ink label (references: ``y_true > 0``), no ink where the pixel is not supervised."""
    label = (target > 0).to(torch.float32)
    return label if mask is None else label * mask.to(torch.float32)


def _supervised(mask: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """The supervised pixels as floats (1 everywhere without a mask)."""
    return torch.ones_like(like) if mask is None else mask.to(like.dtype)


def soft_cldice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    iterations: int = DEFAULT_SKELETON_ITERATIONS,
    smooth: float = CLDICE_SMOOTH,
) -> torch.Tensor:
    """Soft clDice loss, ``1 - clDice`` (Shit et al. 2021), over the whole batch.

    ``tprec = sum(S_p * V_l) / sum(S_p)`` (how much of the predicted skeleton lies in the label) and
    ``tsens = sum(S_l * V_p) / sum(S_l)`` (how much of the label's skeleton the prediction covers), each sum over the
    supervised pixels, with ``S`` a soft skeleton, ``V`` the map, ``p`` the prediction and ``l`` the label.

    Args:
        logits: ``(B, 1, H, W)`` or ``(B, 1, D, H, W)`` ink logits.
        target: the same shape, ink labels (above 0 is ink).
        mask: the same shape, True where a pixel is supervised; None: every pixel.
        iterations: soft skeleton iterations.
        smooth: added to each ratio's numerator and denominator.

    Returns:
        A scalar in [0, 1]; 0 when both skeletons lie wholly inside the other map.
    """
    _check_spatial(logits, "logits")
    if target.shape != logits.shape or (mask is not None and mask.shape != logits.shape):
        raise ValueError(f"target and mask must have the logits' shape {tuple(logits.shape)}")
    prob = torch.sigmoid(logits.float())
    label = _hard_label(target, mask)
    weight = _supervised(mask, prob)
    skel_pred = soft_skeleton(prob, iterations)
    skel_true = soft_skeleton(label, iterations)
    tprec = (torch.sum(skel_pred * label * weight) + smooth) / (torch.sum(skel_pred * weight) + smooth)
    tsens = (torch.sum(skel_true * prob * weight) + smooth) / (torch.sum(skel_true * weight) + smooth)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


def _distance_inside(mask_b: torch.Tensor) -> torch.Tensor:
    """Euclidean distance (pixels) of each ink pixel to the nearest no-ink pixel, 0 off the ink; one tile per batch
    entry (the reference's MONAI call treats the first axis as channels, each transformed apart).

    Args:
        mask_b: ``(B, H, W)`` or ``(B, D, H, W)`` 0 / 1.

    Returns:
        float32 distances, same shape and device.
    """
    array = mask_b.detach().to("cpu", torch.bool).numpy()
    out = np.zeros(array.shape, dtype=np.float32)
    for index in range(array.shape[0]):
        if array[index].any():
            out[index] = distance_transform_edt(array[index])
    return torch.from_numpy(out).to(mask_b.device)


def _cbdice_weights(
    mask: torch.Tensor, skel: torch.Tensor, dim: int, prob: torch.Tensor | None = None,
    skel_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """cbDice reference's ``get_weights``: ``(dist_map_norm * V, skel_R_norm * V, I_norm * S)``.

    ``mask`` / ``skel`` are hard 0 / 1 ``(B, ...)`` maps. For the prediction ``prob`` / ``skel_prob`` are its
    probabilities and probability-weighted skeleton, which the reference multiplies in instead of the hard maps.
    """
    distances = _distance_inside(mask)
    skel_radius = distances * skel
    dist_map_norm = torch.zeros_like(distances)
    skel_r_norm = torch.zeros_like(distances)
    i_norm = torch.zeros_like(distances)
    for index in range(distances.shape[0]):
        # The reference's max(..., 1): a tile without skeleton (or with radii below 1) normalises by 1. Its min is
        # over every pixel, non-skeleton pixels included (0), so it is 1 too; kept as written.
        radius_max = torch.clamp(skel_radius[index].max(), min=1.0)
        radius_min = torch.clamp(skel_radius[index].min(), min=1.0)
        dist_map_norm[index] = torch.minimum(distances[index], radius_max) / radius_max
        skel_r_norm[index] = skel_radius[index] / radius_max
        inverse = (radius_max - skel_radius[index] + radius_min) / radius_max
        i_norm[index] = inverse if dim == 2 else inverse**2
    i_norm = i_norm * skel  # 0 off the skeleton
    if prob is None:
        return dist_map_norm * mask, skel_r_norm * mask, i_norm * skel
    return dist_map_norm * prob, skel_r_norm * prob, i_norm * skel_prob


def _combine(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """cbDice reference's ``combine_tensors``: ``b * c``, except ``a * c`` where ``a`` is not 0 and ``b`` is 0."""
    return torch.where((a != 0) & (b == 0), a * c, b * c)


def cbdice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    iterations: int = DEFAULT_SKELETON_ITERATIONS,
    smooth: float = CBDICE_SMOOTH,
) -> torch.Tensor:
    """cbDice loss, ``1 - cbDice`` (Shi et al. 2024), over the whole batch.

    The skeletons are the morphological soft skeletons of the hard prediction (probability above 0.5) and the hard
    label, without a gradient; the prediction's skeleton is then weighted by its probabilities. The weighted
    topology precision and sensitivity are combined as the reference does, with every map multiplied by the
    supervised pixels.

    Args:
        logits: ``(B, 1, H, W)`` or ``(B, 1, D, H, W)`` ink logits.
        target: the same shape, ink labels (above 0 is ink).
        mask: the same shape, True where a pixel is supervised; None: every pixel.
        iterations: soft skeleton iterations.
        smooth: added to each ratio's numerator and denominator.

    Returns:
        A scalar; 0 for a prediction that matches the label exactly with probability 1.
    """
    _check_spatial(logits, "logits")
    if target.shape != logits.shape or (mask is not None and mask.shape != logits.shape):
        raise ValueError(f"target and mask must have the logits' shape {tuple(logits.shape)}")
    dim = logits.ndim - 2
    prob = torch.sigmoid(logits.float())[:, 0]
    weight = _supervised(mask, prob.unsqueeze(1))[:, 0]
    with torch.no_grad():
        label = _hard_label(target, mask)[:, 0]
        pred_hard = (prob > 0.5).to(torch.float32)
        skel_pred_hard = soft_skeleton(pred_hard.unsqueeze(1), iterations)[:, 0]
        skel_true = soft_skeleton(label.unsqueeze(1), iterations)[:, 0]
    skel_pred_prob = skel_pred_hard * prob

    q_vl, q_slvl, q_sl = _cbdice_weights(label, skel_true, dim)
    q_vp, q_spvp, q_sp = _cbdice_weights(
        pred_hard, (skel_pred_prob > 0.5).to(torch.float32), dim, prob=prob, skel_prob=skel_pred_prob
    )
    q_vl, q_slvl, q_sl = q_vl * weight, q_slvl * weight, q_sl * weight
    q_vp, q_spvp, q_sp = q_vp * weight, q_spvp * weight, q_sp * weight

    w_tprec = (torch.sum(q_sp * q_vl) + smooth) / (torch.sum(_combine(q_spvp, q_slvl, q_sp)) + smooth)
    w_tsens = (torch.sum(q_sl * q_vp) + smooth) / (torch.sum(_combine(q_slvl, q_spvp, q_sl)) + smooth)
    return 1.0 - 2.0 * w_tprec * w_tsens / (w_tprec + w_tsens)


def _inverse_radius_on_skeleton(label: torch.Tensor, skel: torch.Tensor, dim: int) -> torch.Tensor:
    """cbDice's ``I_norm`` on the label's skeleton (the reference's ``get_weights``), without a gradient.

    Args:
        label: ``(B, ...)`` 0 / 1 label.
        skel: ``(B, ...)`` 0 / 1 skeleton of ``label``.
        dim: 2 or 3, the spatial dimensions (cbDice squares ``I_norm`` in 3D).

    Returns:
        ``(B, ...)`` float32 on the label's device: ``(R_max - R + R_min) / R_max`` on the skeleton, with ``R`` the
        skeleton pixel's distance to the edge (its stroke's half-width) and ``R_max`` / ``R_min`` the tile's largest /
        smallest, each at least 1 as in the reference; 0 off the skeleton.
    """
    line = skel.detach() > 0.5
    distances = _distance_inside(label)
    radius = distances * line
    out = torch.zeros_like(distances)
    for index in range(distances.shape[0]):
        radius_max = torch.clamp(radius[index].max(), min=1.0)
        # The reference's min is over every pixel, off-skeleton zeros included, so it is 1; kept as written.
        radius_min = torch.clamp(radius[index].min(), min=1.0)
        inverse = (radius_max - radius[index] + radius_min) / radius_max
        out[index] = inverse if dim == 2 else inverse**2
    return out * line


def soft_cbdice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    iterations: int = DEFAULT_SKELETON_ITERATIONS,
    smooth: float = SOFT_CBDICE_SMOOTH,
) -> torch.Tensor:
    """Soft cbDice loss (``cbdice_soft``, module docstring), ``1 - score``, over the whole batch. Not in the paper.

    ``tprec = sum(S_p * V_l) / sum(S_p)`` (clDice's) and ``tsens = sum(I_l * p) / sum(I_l)``, each over the supervised
    pixels, with ``S_p`` the soft skeleton of the probabilities, ``V_l`` the label, ``I_l`` cbDice's ``I_norm`` on the
    label's skeleton (:func:`_inverse_radius_on_skeleton`) and ``p`` the probability. No threshold on the prediction: the value is
    continuous in the logits and every pixel under the prediction's skeleton or on the label's has a gradient.

    Args:
        logits: ``(B, 1, H, W)`` or ``(B, 1, D, H, W)`` ink logits.
        target: the same shape, ink labels (above 0 is ink).
        mask: the same shape, True where a pixel is supervised; None: every pixel.
        iterations: soft skeleton iterations.
        smooth: added to each ratio's numerator and denominator.

    Returns:
        A scalar in [0, 1]; about 0 for a sure prediction that matches the label.
    """
    _check_spatial(logits, "logits")
    if target.shape != logits.shape or (mask is not None and mask.shape != logits.shape):
        raise ValueError(f"target and mask must have the logits' shape {tuple(logits.shape)}")
    prob = torch.sigmoid(logits.float())
    weight = _supervised(mask, prob)
    with torch.no_grad():
        label = _hard_label(target, mask)
        skel_true = soft_skeleton(label, iterations)
        i_skel = _inverse_radius_on_skeleton(label[:, 0], skel_true[:, 0], logits.ndim - 2).unsqueeze(1)
    skel_pred = soft_skeleton(prob, iterations)
    tprec = (torch.sum(skel_pred * label * weight) + smooth) / (torch.sum(skel_pred * weight) + smooth)
    tsens = (torch.sum(i_skel * prob * weight) + smooth) / (torch.sum(i_skel * weight) + smooth)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens)


def topology_loss(
    name: str,
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    iterations: int = DEFAULT_SKELETON_ITERATIONS,
) -> torch.Tensor:
    """The named term (:data:`TOPOLOGY_LOSSES`) with its reference's smoothing.

    Raises:
        ValueError: an unknown name.
    """
    if name == "cldice":
        return soft_cldice_loss(logits, target, mask, iterations=iterations)
    if name == "cbdice":
        return cbdice_loss(logits, target, mask, iterations=iterations)
    if name == "cbdice_soft":
        return soft_cbdice_loss(logits, target, mask, iterations=iterations)
    raise ValueError(f"topology_loss must be one of {TOPOLOGY_LOSSES}, got {name!r}")
