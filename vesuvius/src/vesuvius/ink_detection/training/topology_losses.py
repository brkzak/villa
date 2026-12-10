"""Topology terms of the ink loss: soft clDice, cbDice, our soft cbDice and Topograph.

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

- ``topograph``: Topograph's component graph loss, Lux, Berger et al., "Topograph: An Efficient Graph-Based Framework
  for Strictly Topology Preserving Image Segmentation", ICLR 2025, after github.com/AlexanderHBerger/Topograph (MIT),
  ``losses/topograph.py`` (``TopographLoss``, its pure-Python path). Not a centerline term: the prediction (cut at
  0.5) and the label are overlaid into four classes (true/false ink/papyrus), each class's connected regions are the
  nodes of a graph, and a wrongly predicted region is *critical* unless it touches exactly one correct papyrus region
  and exactly one ink component of the other map (Eq. 1-2): a stray blob, a gap that breaks a stroke, a bridge that
  joins two strokes and a hole are critical; a bump or a notch on a stroke's edge is not. The term is the sum over
  the critical regions of the mean probability of the (wrong) predicted class in the region (Eq. 3, mean
  aggregation), per tile, averaged over the batch. It is not bounded by 1: it grows with the number of critical
  regions, which is why the paper's weights are small. The cut only picks the regions; every pixel of a critical
  region has a gradient, so missed ink below 0.5 is pushed up (unlike ``cbdice``). 2D only, as the paper.

What differs from the references, and why:

- One ink channel with logits: the probability is ``sigmoid(logit)``, which is the references' two-class softmax.
- Ignored pixels (the ignore channel; also the PU loss's unlabeled pixels) are not labels: the label counts as no ink
  there before its skeleton is taken, and every sum of the term runs over the supervised pixels only. The
  prediction's skeleton is taken of the whole tile, so the edge of a supervised area does not cut it.
- The value is ``1 - score`` (the clDice reference's form) for both terms. The cbDice reference returns ``-score``;
  the constant changes neither the gradient nor the training, and keeps every loss term at 0 or above.
- Topograph: one ink channel, so only the ink class's graph is built (the reference's ``include_background=False``
  with two classes); the reference's default also builds the papyrus class's graph and halves the sum, which counts
  the same wrong pixels a second time with the connectivities swapped. Ignored pixels take the prediction as their
  label, so they are never wrong and never part of a critical region, and a stroke that runs out of the supervised
  area is not cut there. A tile whose pixels are all one class (all of it missed ink, say) has no edges; the reference
  then builds an empty graph and gives 0, we follow the paper's Eq. 1 (no neighbours: critical). The reference's
  threshold noise (``thres_distr``, off by default) is not ported; the cut is 0.5 (its default).
- cbDice's distance transform is scipy's exact Euclidean one on the CPU (the reference calls MONAI's, on the GPU with
  cuCIM); both are the exact EDT, per tile.

The Topograph graph is built on the CPU (scipy's connected components), like cbDice's distance transform.

This module does not decide when the terms run or how much they weigh: ``config.LossTermConfig`` and
``losses.create_loss`` do. With ``topology_loss`` absent the ink loss is as before, bit for bit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as connected_regions
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# The terms ``topology_loss`` can name (``config.LossTermConfig``).
TOPOLOGY_LOSSES = ("cldice", "cbdice", "cbdice_soft", "topograph")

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


# Topograph's four classes of a pixel, ``pred + 2 * label`` (the reference's ``paired_img``).
_TN, _FP, _FN, _TP = 0, 1, 2, 3
# The values the reference gives the four classes before its 2x2 diagonal test (``eight_connectivity=True``, its
# default): true papyrus -4, false ink 1, missed ink 2, true ink 16. With ``a + d - b - c`` over a 2x2 block
# ``[[a, b], [c, d]]``, a diagonal pair joins when the sum is above 7 (``th=7``), so ink (true ink above all) joins
# across a corner and papyrus does not: ink is 8-connected, papyrus 4-connected, the paper's thickened foreground.
_DIAGONAL_VALUES = np.array([-4, 1, 2, 16], dtype=np.int64)
_DIAGONAL_THRESHOLD = 7
# Sums of exactly 4 or 7 (a false-ink pair or a missed-ink pair across a corner) are the reference's "special" edges:
# the regions touch only at a corner where the other diagonal is no correct pair. They keep regions apart in the
# contraction and in the critical test, but join the ink components of each map (``identify_clusters``).
_SPECIAL_SUMS = (4, 7)


def _pairs(a: np.ndarray, b: np.ndarray, where: np.ndarray) -> np.ndarray:
    """``(n, 2)`` region-label pairs at ``where``."""
    return np.stack([a[where], b[where]], axis=1)


def _undirected(pairs: np.ndarray, n_nodes: int) -> np.ndarray:
    """Distinct undirected pairs ``u < v``, self pairs dropped; ``(m, 2)`` int64."""
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    pairs = np.sort(pairs, axis=1)
    keys = np.unique(pairs[:, 0].astype(np.int64) * n_nodes + pairs[:, 1])
    return np.stack([keys // n_nodes, keys % n_nodes], axis=1)


def _components(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    """Connected-component id of each node over ``edges`` (``(m, 2)``); a node without edges is its own."""
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_nodes, n_nodes))
    return connected_components(graph, directed=False)[1]


def topograph_critical_regions(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Topograph's critical regions (Eq. 1-2) of one 2D tile.

    Builds the reference's component graph: each class of ``pred + 2 * label`` cut into 4-connected regions
    (``label_regions``); edges between regions that touch along a side or, by the diagonal test, at a corner
    (``rag``); regions of one class joined across a non-special corner contracted into one node (``contract_graph``);
    the ink components of the prediction and of the label over every edge (``identify_clusters``); and each wrong node
    critical unless it has exactly one true-papyrus neighbour and its other neighbours lie in exactly one ink component
    of the other map, special edges not counted (``get_critical_nodes``).

    Args:
        pred: ``(H, W)`` bool, the prediction cut at 0.5.
        label: ``(H, W)`` bool, the label (ignored pixels already set to ``pred``).

    Returns:
        ``(H, W)`` int64: the index (0, 1, ...) of the critical region each pixel lies in, -1 elsewhere.

    Raises:
        ValueError: shapes that differ or are not 2D.
    """
    if pred.ndim != 2 or pred.shape != label.shape:
        raise ValueError(f"pred and label must be the same (H, W), got {pred.shape} and {label.shape}")
    paired = pred.astype(np.int64) + 2 * label.astype(np.int64)
    regions = np.full(paired.shape, -1, dtype=np.int64)
    node_class = []
    for cls in (_TN, _FP, _FN, _TP):  # the reference's order, so its node numbers are ours
        labelled, count = connected_regions(paired == cls)  # 4-connected (scipy's default cross)
        regions[labelled > 0] = labelled[labelled > 0] - 1 + len(node_class)
        node_class.extend([cls] * count)
    node_class = np.asarray(node_class, dtype=np.int64)
    n_nodes = len(node_class)
    out = np.full(paired.shape, -1, dtype=np.int64)
    if n_nodes == 1:  # one class over the whole tile: no edges; wrong means critical (module docstring)
        if node_class[0] in (_FP, _FN):
            out[:] = 0
        return out

    values = _DIAGONAL_VALUES[paired]
    side = np.concatenate([
        _pairs(regions[1:, :], regions[:-1, :], values[1:, :] != values[:-1, :]),
        _pairs(regions[:, 1:], regions[:, :-1], values[:, 1:] != values[:, :-1]),
    ])
    corner = values[:-1, :-1] - values[:-1, 1:] - values[1:, :-1] + values[1:, 1:]
    right, left = (regions[:-1, :-1], regions[1:, 1:]), (regions[:-1, 1:], regions[1:, :-1])
    normal = np.concatenate([
        side,
        _pairs(*right, corner > _DIAGONAL_THRESHOLD),
        _pairs(*left, corner < -_DIAGONAL_THRESHOLD),
    ])
    special = np.concatenate([
        _pairs(*right, np.isin(corner, _SPECIAL_SUMS)),
        _pairs(*left, np.isin(-corner, _SPECIAL_SUMS)),
    ])
    special = _undirected(special, n_nodes)
    normal = _undirected(normal, n_nodes)
    # networkx keeps one edge per pair and the reference adds the special ones last, so a pair that is both is special.
    special_keys = special[:, 0] * n_nodes + special[:, 1]
    normal = normal[~np.isin(normal[:, 0] * n_nodes + normal[:, 1], special_keys)]

    # contract_graph: same class (never true papyrus, which never joins across a corner) over non-special edges.
    same = (node_class[normal[:, 0]] == node_class[normal[:, 1]]) & (node_class[normal[:, 0]] != _TN)
    node = _components(n_nodes, normal[same])
    n_merged = int(node.max()) + 1
    merged_class = np.zeros(n_merged, dtype=np.int64)
    merged_class[node] = node_class
    # Edges between contracted nodes; networkx merges a pair's edge data, so it is special if any of its edges is.
    all_edges = np.concatenate([normal, special])
    is_special = np.concatenate([np.zeros(len(normal), bool), np.ones(len(special), bool)])
    mapped = np.stack([node[all_edges[:, 0]], node[all_edges[:, 1]]], axis=1)
    keep = mapped[:, 0] != mapped[:, 1]
    mapped, is_special = np.sort(mapped[keep], axis=1), is_special[keep]
    keys = mapped[:, 0] * n_merged + mapped[:, 1]
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    edge_special = np.zeros(len(unique_keys), dtype=bool)
    np.logical_or.at(edge_special, inverse, is_special)
    edges = np.stack([unique_keys // n_merged, unique_keys % n_merged], axis=1)

    # identify_clusters: the ink components of the prediction (false and true ink) and of the label (missed and true
    # ink), over every edge, special ones included.
    pred_ink = np.isin(merged_class, (_FP, _TP))
    label_ink = np.isin(merged_class, (_FN, _TP))
    pred_cluster = _components(n_merged, edges[pred_ink[edges[:, 0]] & pred_ink[edges[:, 1]]])
    label_cluster = _components(n_merged, edges[label_ink[edges[:, 0]] & label_ink[edges[:, 1]]])

    # get_critical_nodes, over non-special edges in both directions.
    plain = edges[~edge_special]
    src = np.concatenate([plain[:, 0], plain[:, 1]])
    dst = np.concatenate([plain[:, 1], plain[:, 0]])
    wrong = np.isin(merged_class, (_FP, _FN))
    from_wrong = wrong[src]
    src, dst = src[from_wrong], dst[from_wrong]
    to_papyrus = merged_class[dst] == _TN
    papyrus_count = np.bincount(src[to_papyrus], minlength=n_merged)
    # The other map's ink component of each non-papyrus neighbour: the label's for false ink, the prediction's for
    # missed ink.
    other = np.where(merged_class[src] == _FP, label_cluster[dst], pred_cluster[dst])[~to_papyrus]
    ink_pairs = np.unique(src[~to_papyrus] * n_merged + other)
    ink_count = np.bincount(ink_pairs // n_merged, minlength=n_merged)
    critical = wrong & ((papyrus_count != 1) | (ink_count != 1))
    index = np.full(n_merged, -1, dtype=np.int64)
    index[critical] = np.arange(int(critical.sum()))
    return index[node[regions]]


def topograph_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Topograph's component graph loss (Lux, Berger et al. 2025, Eq. 3, mean aggregation; module docstring).

    Per tile: the sum over its critical regions (:func:`topograph_critical_regions`) of the mean probability of the
    predicted class in the region (``p`` for false ink, ``1 - p`` for missed ink); then the mean over the batch, as the
    reference divides by the batch size.

    Args:
        logits: ``(B, 1, H, W)`` ink logits.
        target: the same shape, ink labels (above 0 is ink).
        mask: the same shape, True where a pixel is supervised; None: every pixel. Elsewhere the label is the
            prediction, so the pixel is never wrong.

    Returns:
        A scalar of 0 or more (0 with no critical region); not bounded by 1.

    Raises:
        ValueError: not ``(B, 1, H, W)`` (the paper's graph is 2D), or target / mask of another shape.
    """
    _check_spatial(logits, "logits")
    if logits.ndim != 4:
        raise ValueError(f"topograph is 2D only: logits must be (B, 1, H, W), got {tuple(logits.shape)}")
    if target.shape != logits.shape or (mask is not None and mask.shape != logits.shape):
        raise ValueError(f"target and mask must have the logits' shape {tuple(logits.shape)}")
    prob = torch.sigmoid(logits.float())[:, 0]
    with torch.no_grad():
        pred = (prob > 0.5).cpu().numpy()  # the reference's argmax of two classes: a tie at 0.5 is papyrus
        label = (target[:, 0] > 0).cpu().numpy()
        if mask is not None:
            supervised = mask[:, 0].bool().cpu().numpy()
            label = np.where(supervised, label, pred)
    predicted_class = torch.where(prob > 0.5, prob, 1.0 - prob)
    total = prob.new_zeros(())
    for index in range(prob.shape[0]):
        critical = torch.from_numpy(topograph_critical_regions(pred[index], label[index])).to(prob.device)
        inside = critical >= 0
        if not bool(inside.any()):
            continue
        ids = critical[inside]
        count = int(ids.max()) + 1
        sums = prob.new_zeros(count).index_add(0, ids, predicted_class[index][inside])
        sizes = torch.bincount(ids, minlength=count).to(prob.dtype)
        total = total + (sums / sizes).sum()
    return total / prob.shape[0]


def topology_loss(
    name: str,
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    iterations: int = DEFAULT_SKELETON_ITERATIONS,
) -> torch.Tensor:
    """The named term (:data:`TOPOLOGY_LOSSES`) with its reference's smoothing (``iterations``: the skeleton terms').

    Raises:
        ValueError: an unknown name.
    """
    if name == "cldice":
        return soft_cldice_loss(logits, target, mask, iterations=iterations)
    if name == "cbdice":
        return cbdice_loss(logits, target, mask, iterations=iterations)
    if name == "cbdice_soft":
        return soft_cbdice_loss(logits, target, mask, iterations=iterations)
    if name == "topograph":  # no skeleton: ``iterations`` does not apply
        return topograph_loss(logits, target, mask)
    raise ValueError(f"topology_loss must be one of {TOPOLOGY_LOSSES}, got {name!r}")
