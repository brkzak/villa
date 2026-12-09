"""Witnesses for the centerline topology terms of the ink loss: soft clDice, cbDice and our soft cbDice
(training.topology_losses).

The references are copied below as written (clDice: github.com/jocpae/clDice, cbDice: github.com/PengchengShi1220/cbDice
with scipy's EDT for MONAI's), so a change that drifts from the papers' code fails here.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.training.losses import (
    LabelSmoothedDCAndBCELoss,
    create_loss,
)
from vesuvius.ink_detection.training.topology_losses import (
    cbdice_loss,
    soft_cbdice_loss,
    soft_cldice_loss,
    soft_skeleton,
)

from .test_model_foundation import _config_mapping

# --- the references, as written (only MONAI's distance transform replaced by scipy's, per tile) ---


def _ref_soft_erode(img):
    if len(img.shape) == 4:
        p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
        return torch.min(p1, p2)
    p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
    p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
    p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def _ref_soft_dilate(img):
    if len(img.shape) == 4:
        return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))
    return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))


def _ref_soft_skel(img, num_iter=10):
    img1 = _ref_soft_dilate(_ref_soft_erode(img))
    skel = F.relu(img - img1)
    for _ in range(num_iter):
        img = _ref_soft_erode(img)
        img1 = _ref_soft_dilate(_ref_soft_erode(img))
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def _ref_cldice(y_true, y_pred, smooth=1.0):
    skel_pred = _ref_soft_skel(y_pred)
    skel_true = _ref_soft_skel(y_true)
    tprec = (torch.sum(torch.multiply(skel_pred, y_true)) + smooth) / (torch.sum(skel_pred) + smooth)
    tsens = (torch.sum(torch.multiply(skel_true, y_pred)) + smooth) / (torch.sum(skel_true) + smooth)
    return 1.0 - 2.0 * (tprec * tsens) / (tprec + tsens)


def _ref_edt(mask):
    array = mask.detach().cpu().numpy().astype(bool)
    return torch.from_numpy(np.stack([distance_transform_edt(m) for m in array]).astype(np.float32))


def _ref_combine_tensors(A, B, C):
    A_C = A * C
    B_C = B * C
    D = B_C.clone()
    mask_AC = (A != 0) & (B == 0)
    D[mask_AC] = A_C[mask_AC]
    return D


def _ref_get_weights(mask_input, skel_input, dim, prob_flag=True):
    if prob_flag:
        mask_prob = mask_input
        skel_prob = skel_input
        mask = (mask_prob > 0.5).int()
        skel = (skel_prob > 0.5).int()
    else:
        mask = mask_input
        skel = skel_input
    distances = _ref_edt(mask).float()
    distances[mask == 0] = 0
    skel_radius = torch.zeros_like(distances, dtype=torch.float32)
    skel_radius[skel == 1] = distances[skel == 1]
    dist_map_norm = torch.zeros_like(distances, dtype=torch.float32)
    skel_R_norm = torch.zeros_like(skel_radius, dtype=torch.float32)
    I_norm = torch.zeros_like(mask, dtype=torch.float32)
    for i in range(skel_radius.shape[0]):
        distances_i = distances[i]
        skel_i = skel_radius[i]
        skel_radius_max = max(skel_i.max(), 1)
        skel_radius_min = max(skel_i.min(), 1)
        distances_i[distances_i > skel_radius_max] = skel_radius_max
        dist_map_norm[i] = distances_i / skel_radius_max
        skel_R_norm[i] = skel_i / skel_radius_max
        if dim == 2:
            I_norm[i] = (skel_radius_max - skel_i + skel_radius_min) / skel_radius_max
        else:
            I_norm[i] = ((skel_radius_max - skel_i + skel_radius_min) / skel_radius_max) ** 2
    I_norm[skel == 0] = 0
    if prob_flag:
        return dist_map_norm * mask_prob, skel_R_norm * mask_prob, I_norm * skel_prob
    return dist_map_norm * mask, skel_R_norm * mask, I_norm * skel


def _ref_cbdice(logits, y_true, smooth=1e-3):
    """SoftcbDiceLoss.forward with one ink channel: the two-class softmax of (0, logit) is sigmoid(logit)."""
    dim = logits.ndim - 2
    y_pred_prob = torch.sigmoid(logits)[:, 0]
    with torch.no_grad():
        y_true = torch.where(y_true > 0, 1, 0).squeeze(1).float()
        y_pred_hard = (y_pred_prob > 0.5).float()
        skel_pred_hard = _ref_soft_skel(y_pred_hard.unsqueeze(1)).squeeze(1)
        skel_true = _ref_soft_skel(y_true.unsqueeze(1)).squeeze(1)
    skel_pred_prob = skel_pred_hard * y_pred_prob
    q_vl, q_slvl, q_sl = _ref_get_weights(y_true, skel_true, dim, prob_flag=False)
    q_vp, q_spvp, q_sp = _ref_get_weights(y_pred_prob, skel_pred_prob, dim, prob_flag=True)
    w_tprec = (torch.sum(torch.multiply(q_sp, q_vl)) + smooth) / (
        torch.sum(_ref_combine_tensors(q_spvp, q_slvl, q_sp)) + smooth
    )
    w_tsens = (torch.sum(torch.multiply(q_sl, q_vp)) + smooth) / (
        torch.sum(_ref_combine_tensors(q_slvl, q_spvp, q_sl)) + smooth
    )
    return -2.0 * (w_tprec * w_tsens) / (w_tprec + w_tsens)


# --- shapes used below ---


def _strokes(shape=(2, 1, 32, 32)) -> torch.Tensor:
    """Two tiles of 0 / 1 strokes of different widths: a thick bar, a thin bar and a diagonal."""
    label = torch.zeros(shape)
    label[0, 0, 6:13, 3:29] = 1.0
    label[0, 0, 20:22, 5:27] = 1.0
    for i in range(4, 28):
        label[1, 0, i, i - 2 : i + 2] = 1.0
    return label


def _random_logits(shape, seed=0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator) * 3.0


# --- tests ---


def test_soft_skeleton_matches_the_clDice_reference_in_2d_and_3d():
    """The skeleton is the core of both terms; it must be the reference's soft skeleton, for maps and probabilities."""
    for shape in ((2, 1, 24, 24), (1, 1, 8, 16, 16)):
        img = torch.sigmoid(_random_logits(shape))
        torch.testing.assert_close(soft_skeleton(img, 10), _ref_soft_skel(img, 10))


def test_soft_skeleton_of_a_bar_is_its_middle_line():
    """A 5-pixel bar's skeleton must be its middle row: the line that clDice and cbDice compare."""
    bar = torch.zeros(1, 1, 16, 32)
    bar[0, 0, 5:10, 4:28] = 1.0
    skel = soft_skeleton(bar, 10)
    rows = torch.nonzero(skel[0, 0].sum(dim=1)).flatten().tolist()
    assert rows == [7]


def test_cldice_without_a_mask_is_the_reference():
    """soft clDice must be Shit et al.'s soft_cldice on sigmoid probabilities, value and gradient."""
    label = _strokes()
    logits = _random_logits(label.shape).requires_grad_(True)
    ours = soft_cldice_loss(logits, label)
    ours.backward()
    grad = logits.grad.clone()

    logits.grad = None
    ref = _ref_cldice(label, torch.sigmoid(logits))
    ref.backward()
    torch.testing.assert_close(ours, ref)
    torch.testing.assert_close(grad, logits.grad)


def test_cbdice_without_a_mask_is_the_reference():
    """cbDice must be Shi et al.'s SoftcbDiceLoss (morphological skeleton, linear I_norm) up to its constant 1:
    value + 1 and gradient equal, in 2D and 3D."""
    for shape, label in (((2, 1, 32, 32), _strokes()), ((1, 1, 6, 24, 24), None)):
        if label is None:
            label = torch.zeros(shape)
            label[0, 0, 1:5, 6:11, 2:22] = 1.0
        logits = _random_logits(shape, seed=1).requires_grad_(True)
        ours = cbdice_loss(logits, label)
        ours.backward()
        grad = logits.grad.clone()

        logits.grad = None
        ref = _ref_cbdice(logits, label)
        ref.backward()
        torch.testing.assert_close(ours, ref + 1.0)
        torch.testing.assert_close(grad, logits.grad)


@pytest.mark.parametrize("loss_fn", [soft_cldice_loss, cbdice_loss, soft_cbdice_loss])
def test_a_sure_right_prediction_costs_nothing_and_a_broken_stroke_costs_more(loss_fn):
    """The point of both terms: a prediction equal to the label scores ~0, and cutting a gap in a stroke costs more
    than shaving the same number of pixels off its edge (the gap breaks the centerline, the edge does not)."""
    label = torch.zeros(1, 1, 24, 48)
    label[0, 0, 8:15, 4:44] = 1.0
    sure = (label * 2 - 1) * 20.0
    assert float(loss_fn(sure, label)) < 1e-3

    gap = label.clone()
    gap[0, 0, 8:15, 22:26] = 0.0  # 28 pixels, across the stroke
    edge = label.clone()
    edge[0, 0, 8, 4:32] = 0.0  # 28 pixels, along the edge
    assert float(loss_fn((gap * 2 - 1) * 20.0, label)) > float(loss_fn((edge * 2 - 1) * 20.0, label))


@pytest.mark.parametrize("loss_fn", [soft_cldice_loss, cbdice_loss, soft_cbdice_loss])
def test_labels_of_ignored_pixels_change_nothing(loss_fn):
    """An ignored pixel is no label (also the PU loss's unlabeled pixels, target 0.5): whatever its target, the
    term must be the same."""
    label = _strokes()
    mask = torch.ones_like(label, dtype=torch.bool)
    mask[:, :, 18:24, :] = False
    logits = _random_logits(label.shape, seed=2)

    as_zero = label.clone()
    as_zero[~mask] = 0.0
    as_one = label.clone()
    as_one[~mask] = 1.0
    as_unlabeled = label.clone()
    as_unlabeled[~mask] = 0.5
    expected = loss_fn(logits, as_zero, mask)
    assert torch.equal(loss_fn(logits, as_one, mask), expected)
    assert torch.equal(loss_fn(logits, as_unlabeled, mask), expected)


def test_terms_refuse_more_than_one_channel():
    """The terms are written for the one ink channel; a second channel would be skeletonised as if it were depth."""
    with pytest.raises(ValueError, match=r"\(B, 1, H, W\)"):
        soft_cldice_loss(torch.zeros(1, 2, 8, 8), torch.zeros(1, 2, 8, 8))


def _target_with_ignore(label: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor:
    return torch.cat([label, ignore], dim=1)


def test_the_loss_without_a_topology_term_is_bit_for_bit_the_old_loss():
    """topology_loss None must leave the loss as it was: every run before the term trained with it."""
    label = _strokes()
    target = _target_with_ignore(label, torch.zeros_like(label))
    logits = _random_logits(label.shape, seed=3)
    kwargs = {"bce_kwargs": {}, "soft_dice_kwargs": {"label_smoothing": 0.0}, "weight_dice": 0.25, "weight_ce": 1.0,
              "use_ignore_label": True, "bce_label_smoothing": 0.5}
    assert torch.equal(LabelSmoothedDCAndBCELoss(**kwargs)(logits, target),
                       LabelSmoothedDCAndBCELoss(topology_loss=None, **kwargs)(logits, target))


@pytest.mark.parametrize(
    "name, fn", [("cldice", soft_cldice_loss), ("cbdice", cbdice_loss), ("cbdice_soft", soft_cbdice_loss)]
)
def test_the_topology_term_adds_its_weight_times_the_term(name, fn):
    """The term is added next to BCE and Dice, as both papers add it, over the supervised pixels only."""
    label = _strokes()
    ignore = torch.zeros_like(label)
    ignore[:, :, 0:3, :] = 1.0
    target = _target_with_ignore(label, ignore)
    logits = _random_logits(label.shape, seed=4)
    kwargs = {"bce_kwargs": {}, "soft_dice_kwargs": {"label_smoothing": 0.0}, "weight_dice": 0.25, "weight_ce": 1.0,
              "use_ignore_label": True, "bce_label_smoothing": 0.5}
    base = LabelSmoothedDCAndBCELoss(**kwargs)(logits, target)
    with_term = LabelSmoothedDCAndBCELoss(topology_loss=name, topology_weight=0.4, **kwargs)(logits, target)
    torch.testing.assert_close(with_term, base + 0.4 * fn(logits, label, ignore == 0))


def test_configured_topology_term_reaches_the_loss():
    """The config's loss.topology_loss / topology_weight / topology_iterations must reach the module; without them
    there is no term."""
    authored = _config_mapping()
    assert create_loss(InkConfig.from_mapping(authored)).terms[0].module.topology_loss is None

    authored["loss"] = {"dice_weight": 0.25, "topology_loss": "cbdice", "topology_weight": 0.5, "topology_iterations": 6}
    module = create_loss(InkConfig.from_mapping(authored)).terms[0].module
    assert (module.topology_loss, module.topology_weight, module.topology_iterations) == ("cbdice", 0.5, 6)


@pytest.mark.parametrize(
    "loss, message",
    [
        ({"topology_loss": "skeleton"}, "must be 'cldice', 'cbdice' or 'cbdice_soft'"),
        ({"topology_loss": "cldice", "topology_weight": 0.0}, "topology_weight must be"),
        ({"topology_loss": "cldice", "topology_iterations": 0}, "topology_iterations must be"),
        ({"topology_weight": 0.5}, "has no topology_loss"),
    ],
)
def test_bad_topology_settings_are_refused_when_the_config_is_read(loss, message):
    """A typo or a setting that would change nothing must fail before training, not train without the term."""
    authored = _config_mapping()
    authored["loss"] = loss
    with pytest.raises(ValueError, match=message):
        InkConfig.from_mapping(authored)


# --- cbdice_soft: no reference; what it is for ---


def _stroke_logits(label: torch.Tensor, ink_prob: float, paper_prob: float = 0.25) -> torch.Tensor:
    """Logits with one probability on the label's ink and another off it."""
    prob = torch.where(label > 0, torch.tensor(ink_prob), torch.tensor(paper_prob))
    return torch.logit(prob)


def _bar() -> torch.Tensor:
    label = torch.zeros(1, 1, 48, 96)
    label[0, 0, 18:30, 10:86] = 1.0  # a 12-pixel stroke
    return label


def test_cbdice_is_a_step_at_half_and_its_soft_variant_is_not():
    """Why cbdice_soft exists: cbDice cuts the prediction at 0.5, so the same stroke costs ~1 at 0.49 and ~0 at 0.51
    (at BCE smoothing 0.5 the ink target is 0.75 and tiles flip across the cut). cbdice_soft must change little there."""
    label = _bar()
    hard_low, hard_high = (float(cbdice_loss(_stroke_logits(label, p), label)) for p in (0.49, 0.51))
    soft_low, soft_high = (float(soft_cbdice_loss(_stroke_logits(label, p), label)) for p in (0.49, 0.51))
    assert hard_low - hard_high > 0.9
    assert abs(soft_low - soft_high) < 0.02


def test_cbdice_soft_lifts_missed_ink_below_half():
    """cbDice gives no gradient to an ink pixel below 0.5, so it never helps the model find missed ink; cbdice_soft
    must push the probability up on the label's centerline wherever it is."""
    label = _bar()
    for loss_fn, lifts in ((cbdice_loss, False), (soft_cbdice_loss, True)):
        logits = _stroke_logits(label, 0.3).requires_grad_(True)
        loss_fn(logits, label).backward()
        on_ink = logits.grad[label > 0]
        if lifts:
            assert float(on_ink.min()) <= 0.0 and float(on_ink.sum()) < 0.0  # descent raises the ink logits
        else:
            assert float(on_ink.abs().max()) == 0.0


def test_cbdice_soft_weighs_a_thin_stroke_as_cbdice_does():
    """cbDice's point, kept: its I_norm weighs a thin stroke's skeleton above a thick one's, so missing a thin stroke
    costs more than missing a thick stroke of the same length (an unweighted skeleton would cost both alike)."""
    label = torch.zeros(1, 1, 64, 96)
    label[0, 0, 8:24, 10:86] = 1.0  # thick: 16 pixels
    label[0, 0, 44:48, 10:86] = 1.0  # thin: 4 pixels
    no_thin = label.clone()
    no_thin[0, 0, 44:48] = 0.0
    no_thick = label.clone()
    no_thick[0, 0, 8:24] = 0.0
    missed_thin = float(soft_cbdice_loss((no_thin * 2 - 1) * 20.0, label))
    missed_thick = float(soft_cbdice_loss((no_thick * 2 - 1) * 20.0, label))
    assert float(soft_cbdice_loss((label * 2 - 1) * 20.0, label)) < 1e-3
    assert missed_thin > missed_thick


def test_cbdice_soft_penalises_ink_off_the_label():
    """A sure stroke where the label has none must cost much more than none at all next to a right prediction."""
    label = _bar()
    right = (label * 2 - 1) * 20.0
    extra = label.clone()
    extra[0, 0, 2:8, 10:86] = 1.0
    assert float(soft_cbdice_loss((extra * 2 - 1) * 20.0, label)) > float(soft_cbdice_loss(right, label)) + 0.1


def test_cbdice_soft_reaches_the_loss_from_the_config():
    """loss.topology_loss "cbdice_soft" must be read and reach the module."""
    authored = _config_mapping()
    authored["loss"] = {"dice_weight": 0.25, "topology_loss": "cbdice_soft", "topology_weight": 0.5}
    module = create_loss(InkConfig.from_mapping(authored)).terms[0].module
    assert (module.topology_loss, module.topology_weight) == ("cbdice_soft", 0.5)
