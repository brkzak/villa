"""Ink segmentation objectives and scalar weighting."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.training.topology_losses import (
    DEFAULT_SKELETON_ITERATIONS,
    TOPOLOGY_LOSSES,
    topology_loss,
)
from vesuvius.models.training.loss.nnunet_losses import DC_and_BCE_loss

# The target value of an unlabeled pixel for the PU loss (LabelSmoothedDCAndBCELoss, PU loss). train.prepare_loss_inputs
# writes it with the pixel's ignore flag set, so every other user of the targets (Dice, metrics, previews) leaves the
# pixel out as before; 0.5 survives the nearest-neighbour downsampling of deep supervision and is never a hard label.
PU_UNLABELED_TARGET = 0.5

# What the PU loss does with a negative estimate of U's not-ink loss (LabelSmoothedDCAndBCELoss, PU loss): "abs"
# reverses its gradient (nnPU), "clamp" drops it (ScribblePU's no-ascent risk).
PU_NEGATIVE_RISKS = ("abs", "clamp")


class LabelSmoothedDCAndBCELoss(DC_and_BCE_loss):
    """Combine Dice and BCE with optional smoothing of BCE targets.

    ``bce_ink_weight`` and ``bce_background_weight`` scale each supervised pixel's BCE by its label: ink pixels by the
    first, labelled background pixels by the second (a soft label in between is weighted linearly). The mean stays
    over the supervised pixels, so weights above 1 also make the BCE term larger. They weight pixels by their label,
    not the two terms of the BCE as ``torch.nn.BCEWithLogitsLoss(pos_weight=...)`` does: with smoothed targets
    (0.25 / 0.75) every pixel carries both terms, and a ``pos_weight`` of 3 would move the best prediction on a
    background pixel from 0.25 to 0.5. A per-pixel weight keeps each pixel's best prediction at its smoothed target
    and only changes how much the errors of one class count against the other. The Dice term is not weighted. Both
    1.0 (the default) is the unweighted loss, bit for bit.

    PU loss (``pu_prior``, positive-unlabeled learning): a pixel can be labelled ink (P), labelled not ink (N), or
    unlabeled (U): ignored, with the target :data:`PU_UNLABELED_TARGET` (``train.prepare_loss_inputs``). Of U, a share
    ``pu_prior`` is ink, but which pixels is unknown. The BCE then counts every U pixel at the non-negative PU risk
    of Kiryo et al. 2017 (nnPU), taken over the whole batch:

        R_U = prior * mean_P l+  +  |mean_U l-  -  prior * mean_P l-|

    ``l+`` / ``l-`` is a pixel's BCE against the (smoothed) ink / not-ink target, times the ink / background weight.
    ``mean_U l- - prior * mean_P l-`` estimates the loss of U's not-ink pixels from U and P alone; it assumes the
    labelled ink looks like the ink hidden in U. When the model overfits, that estimate falls below 0 (it cannot be in
    truth); the absolute value then reverses its gradient (nnPU's defence with beta 0, gamma 1) instead of driving it
    lower. The BCE is ``(sum over P and N of the pixel BCE + |U| * R_U) / (|P| + |N| + |U|)``, so a U pixel weighs as
    much as a labelled one. A batch without a P pixel or without a U pixel has no estimate; its U pixels then add
    nothing and the BCE is the labelled pixels' mean, as without PU. The Dice term never sees U. None (the default)
    is the loss without PU, bit for bit.

    ``pu_negative_risk`` picks what a negative estimate does. ``"abs"`` (the default) is the absolute value above.
    ``"clamp"`` is the no-ascent risk of ScribblePU (Domenico Russo, github.com/DomRusso2/scribble-pu, MIT):

        R_U = prior * mean_P l+  +  max(0, mean_U l-  -  prior * mean_P l-)

    so a negative estimate adds nothing and has no gradient, while ``prior * mean_P l+`` keeps pulling P toward ink.
    The reason: with stroke centerlines as P, P is the brightest part of the ink, so ``prior * mean_P l-`` is larger
    than the not-ink loss of the dimmer ink hidden in U, and the estimate falls below 0 often (16 to 60 % of tiles
    in ScribblePU's tests). The absolute value then pushes P's predictions down toward papyrus with every such step;
    the clamp does not. The two agree whenever the estimate is 0 or more.

    Label smoothing and the floor: both risks above assume a pixel's loss reaches 0 when the prediction is right.
    With BCE label smoothing ``s`` the papyrus target is ``s / 2`` and a pixel's papyrus BCE is never below that
    target's binary entropy ``H(s / 2)`` (times the background weight): 0.562 nats at reader-v3's 0.5. U's not-ink
    loss is then at least ``(1 - prior) * H(s / 2)``, and the estimate falls below that floor, not below 0, when it
    is wrong. Without the floor the check would wait for the estimate to reach 0, which at ``s`` 0.5, prior 0.3 and
    weight 2 needs a mean P prediction above about 0.92: the clamp (and nnPU's reversal) would never act. Both
    variants therefore act on the excess over the floor:

        R_U = prior * mean_P l+  +  f(mean_U l-  -  prior * mean_P l-  -  F)  +  F,   F = (1 - prior) * H(s / 2) * w_bg

    with ``f`` the absolute value (``"abs"``) or ``max(0, .)`` (``"clamp"``). ``F`` is a constant, so where the
    excess is 0 or more the value and gradient are those above; without smoothing ``F`` is 0 and the loss is as
    before, bit for bit.

    Topology term (``topology_loss``, ``topology_weight``; ``topology_losses``): soft clDice (Shit et al. 2021),
    cbDice (Shi et al. 2024) or our soft cbDice (``cbdice_soft``, no 0.5 cut) of the batch, added as ``topology_weight`` times the term to the BCE and Dice, as both
    papers add it next to Dice and cross-entropy. It reads the hard labels of the supervised pixels only, so the
    PU loss's unlabeled pixels and every ignored pixel count as neither ink nor papyrus in it. None (the default) is
    the loss without it, bit for bit.

    Bootstrapping (``bootstrap_beta``; soft bootstrapping, Reed et al. 2014, "Training Deep Neural Networks on Noisy
    Labels with Bootstrapping", Eq. 6): the BCE target of a supervised pixel becomes

        t = beta * label + (1 - beta) * q

    with ``q`` a teacher's ink probability for that pixel, so where the teacher is sure it partly overrules the label.
    Reed et al. take ``q`` from the network being trained; that can confirm its own mistakes, so the training loop
    takes it from the EMA copy of the weights (``train.py``), which moves slowly and is not trained on this batch's
    gradient. ``q`` rides in the targets as extra channels (:func:`with_teacher`: label channels, teacher channels,
    ignore channel), so every term, deep-supervision scale and group of the batch gets its own slice. Computed as
    ``label + (1 - beta) * (q - label)``, so a target whose teacher is the label itself is the label bit for bit
    (validation, :func:`with_teacher` with no teacher). Label smoothing then acts on ``t`` as on a label. Only the
    BCE of the supervised pixels changes: the Dice term, the topology term, the class weights and the PU loss's
    unlabeled pixels read the label as before. None (the default) is the loss without it, bit for bit, and the
    targets carry no teacher channel.
    """

    def __init__(
        self,
        *args,
        bce_label_smoothing: float = 0.0,
        bce_ink_weight: float = 1.0,
        bce_background_weight: float = 1.0,
        pu_prior: float | None = None,
        pu_negative_risk: str = "abs",
        topology_loss: str | None = None,
        topology_weight: float = 0.0,
        topology_iterations: int = DEFAULT_SKELETON_ITERATIONS,
        bootstrap_beta: float | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if not 0.0 <= bce_label_smoothing <= 1.0:
            raise ValueError(
                f"bce_label_smoothing must be between 0 and 1, got {bce_label_smoothing}"
            )
        for name, value in (
            ("bce_ink_weight", bce_ink_weight),
            ("bce_background_weight", bce_background_weight),
        ):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f"{name} must be a finite number above 0, got {value}")
        if pu_prior is not None and not (math.isfinite(float(pu_prior)) and 0.0 < float(pu_prior) < 1.0):
            raise ValueError(f"pu_prior must be strictly between 0 and 1, got {pu_prior}")
        if pu_prior is not None and not self.use_ignore_label:
            raise ValueError("pu_prior needs the ignore channel (use_ignore_label): it carries the unlabeled pixels")
        self.bce_label_smoothing = float(bce_label_smoothing)
        self.bce_ink_weight = float(bce_ink_weight)
        self.bce_background_weight = float(bce_background_weight)
        if pu_negative_risk not in PU_NEGATIVE_RISKS:
            raise ValueError(f"pu_negative_risk must be one of {PU_NEGATIVE_RISKS}, got {pu_negative_risk!r}")
        self.pu_prior = None if pu_prior is None else float(pu_prior)
        self.pu_negative_risk = pu_negative_risk
        if topology_loss is not None and topology_loss not in TOPOLOGY_LOSSES:
            raise ValueError(f"topology_loss must be one of {TOPOLOGY_LOSSES}, got {topology_loss!r}")
        if topology_loss is not None and not (math.isfinite(float(topology_weight)) and float(topology_weight) > 0.0):
            raise ValueError(f"topology_weight must be a finite number above 0, got {topology_weight}")
        if (
            isinstance(topology_iterations, bool)
            or int(topology_iterations) != topology_iterations
            or topology_iterations < 1
        ):
            raise ValueError(f"topology_iterations must be a whole number of 1 or more, got {topology_iterations}")
        self.topology_loss = topology_loss
        self.topology_weight = float(topology_weight) if topology_loss is not None else 0.0
        self.topology_iterations = int(topology_iterations)
        if bootstrap_beta is not None:
            if isinstance(bootstrap_beta, bool) or not (
                math.isfinite(float(bootstrap_beta)) and 0.0 < float(bootstrap_beta) < 1.0
            ):
                raise ValueError(f"bootstrap_beta must be strictly between 0 and 1, got {bootstrap_beta!r}")
            if not self.use_ignore_label:
                raise ValueError("bootstrap_beta needs the ignore channel (use_ignore_label): the teacher rides before it")
        self.bootstrap_beta = None if bootstrap_beta is None else float(bootstrap_beta)

    def _pu_bce_sum(
        self, net_output: torch.Tensor, target_regions: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The U pixels' part of the BCE (class docstring, PU loss): ``(|U| * R_U, |U|)``, both 0 when the batch has
        no P or no U pixel."""
        unlabeled = (~mask) & (target_regions == PU_UNLABELED_TARGET)
        positive = mask & (target_regions == 1)
        # Counts stay tensors (no host sync per step); a missing P or U zeroes the result through ``present``.
        n_unlabeled = unlabeled.sum().to(net_output.dtype)
        n_positive = positive.sum().to(net_output.dtype)
        present = ((n_unlabeled > 0) & (n_positive > 0)).to(net_output.dtype)
        n_unlabeled_safe = torch.clip(n_unlabeled, min=1.0)
        n_positive_safe = torch.clip(n_positive, min=1.0)
        ink_target = self._smooth_bce_targets(torch.ones_like(target_regions))
        papyrus_target = self._smooth_bce_targets(torch.zeros_like(target_regions))
        loss_as_ink = self.ce(net_output, ink_target) * self.bce_ink_weight
        loss_as_papyrus = self.ce(net_output, papyrus_target) * self.bce_background_weight
        positive_f, unlabeled_f = positive.float(), unlabeled.float()
        risk_p_ink = (loss_as_ink * positive_f).sum() / n_positive_safe
        risk_p_papyrus = (loss_as_papyrus * positive_f).sum() / n_positive_safe
        risk_u_papyrus = (loss_as_papyrus * unlabeled_f).sum() / n_unlabeled_safe
        negative = risk_u_papyrus - self.pu_prior * risk_p_papyrus
        # The estimate's true floor (class docstring, Label smoothing and the floor): U's not-ink pixels cannot have
        # a mean papyrus loss below the smoothed target's own entropy, so the check is made on the excess over it.
        floor = (1.0 - self.pu_prior) * self._papyrus_loss_floor()
        excess = negative - floor
        kept = excess.abs() if self.pu_negative_risk == "abs" else torch.clamp(excess, min=0.0)
        risk_u = self.pu_prior * risk_p_ink + kept + floor
        return risk_u * n_unlabeled * present, n_unlabeled * present

    def _papyrus_loss_floor(self) -> float:
        """The least a pixel's papyrus BCE can be: the binary entropy (nats) of the smoothed not-ink target, times
        the background weight. 0.0 without smoothing, where the loss reaches 0 at a sure prediction."""
        target = 0.5 * self.bce_label_smoothing
        if target == 0.0:
            return 0.0
        entropy = -(target * math.log(target) + (1.0 - target) * math.log(1.0 - target))
        return entropy * self.bce_background_weight

    def _class_weights(self, target_regions: torch.Tensor) -> torch.Tensor | None:
        """Per-pixel BCE weights from the unsmoothed label (None when both weights are 1: no multiply at all)."""
        if self.bce_ink_weight == 1.0 and self.bce_background_weight == 1.0:
            return None
        target = target_regions.float()
        return self.bce_background_weight + (self.bce_ink_weight - self.bce_background_weight) * target

    def _smooth_bce_targets(self, target_regions: torch.Tensor) -> torch.Tensor:
        target_regions = target_regions.float()
        if self.bce_label_smoothing == 0.0:
            return target_regions
        return target_regions * (1.0 - self.bce_label_smoothing) + 0.5 * self.bce_label_smoothing

    def forward(
        self,
        net_output: torch.Tensor,
        target: torch.Tensor,
        loss_mask: torch.Tensor = None,
    ):
        teacher = None
        if self.use_ignore_label:
            if target.dtype == torch.bool:
                mask = ~target[:, -1:]
            else:
                mask = (1 - target[:, -1:]).bool()
            target_regions = target[:, :-1]
            if self.bootstrap_beta is not None:
                target_regions, teacher = split_teacher(target_regions, net_output.shape[1])
        else:
            target_regions = target
            mask = loss_mask

        dc_loss = self.dc(net_output, target_regions, loss_mask=mask)
        bce_targets = target_regions
        if teacher is not None:
            # Class docstring, Bootstrapping: written so a teacher equal to the label leaves the label bit for bit.
            label = target_regions.float()
            bce_targets = label + (1.0 - self.bootstrap_beta) * (teacher.float() - label)
        smoothed_targets = self._smooth_bce_targets(bce_targets)
        weights = self._class_weights(target_regions)
        if mask is not None:
            pixel_ce = self.ce(net_output, smoothed_targets)
            if weights is not None:
                pixel_ce = pixel_ce * weights
            if self.pu_prior is None:
                denom = torch.clip(mask.sum(), min=1e-8)
                ce_loss = (pixel_ce * mask).sum() / denom
            else:
                unlabeled_sum, n_unlabeled = self._pu_bce_sum(net_output, target_regions, mask)
                denom = torch.clip(mask.sum() + n_unlabeled, min=1e-8)
                ce_loss = ((pixel_ce * mask).sum() + unlabeled_sum) / denom
        elif weights is not None:
            raise ValueError("bce_ink_weight / bce_background_weight need per-pixel BCE (use_ignore_label or a mask)")
        else:
            ce_loss = self.ce(net_output, smoothed_targets)
        total = self.weight_ce * ce_loss + self.weight_dice * dc_loss
        if self.topology_loss is None:
            return total
        # Hard labels of the supervised pixels only (class docstring, Topology term).
        topology = topology_loss(
            self.topology_loss, net_output, target_regions, mask, iterations=self.topology_iterations
        )
        return total + self.topology_weight * topology


def split_teacher(target_regions: torch.Tensor, channels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split targets without their ignore channel into ``(label, teacher)``, ``channels`` each (the prediction's).

    Raises:
        ValueError: the targets do not hold exactly two blocks of ``channels`` (no teacher channel, or a wrong one).
    """
    if target_regions.shape[1] != 2 * channels:
        raise ValueError(
            f"bootstrapping needs label and teacher channels ({2 * channels} before the ignore channel), "
            f"got {target_regions.shape[1]}: build the targets with with_teacher"
        )
    return target_regions[:, :channels], target_regions[:, channels:]


def with_teacher(targets: Any, teacher: Any | None) -> Any:
    """Targets with the teacher's ink probabilities put in before the ignore channel (LabelSmoothedDCAndBCELoss,
    Bootstrapping).

    Args:
        targets: ``(B, C + 1, ...)`` label channels then the ignore channel, or a list of them (deep supervision).
        teacher: ``(B, C, ...)`` probabilities in [0, 1] of the same shape as the label channels (a list matching
            ``targets``), or None: the label itself is the teacher, so the bootstrapped target is the label bit for
            bit (validation, where the loss is measured against the labels alone).

    Returns:
        ``(B, 2C + 1, ...)`` label, teacher, ignore; a list when ``targets`` is one.

    Raises:
        ValueError: a teacher whose shape or scale count does not match the targets.
    """
    if isinstance(targets, (list, tuple)):
        if teacher is not None and (not isinstance(teacher, (list, tuple)) or len(teacher) != len(targets)):
            raise ValueError("the teacher must have one prediction per deep-supervision scale of the targets")
        return type(targets)(
            with_teacher(level, None if teacher is None else teacher[index]) for index, level in enumerate(targets)
        )
    label, ignore = targets[:, :-1], targets[:, -1:]
    if teacher is None:
        teacher = label
    elif tuple(teacher.shape) != tuple(label.shape):
        raise ValueError(f"teacher shape {tuple(teacher.shape)} does not match the labels' {tuple(label.shape)}")
    return torch.cat((label, teacher.to(dtype=label.dtype), ignore), dim=1)


class WeightedLossTerm(nn.Module):
    """A named scalar-weighted objective and its metric label."""

    def __init__(
        self,
        name: str,
        weight: float,
        module: nn.Module,
        metric_name: str | None = None,
    ) -> None:
        super().__init__()
        self.name = str(name)
        self.weight = float(weight)
        self.module = module
        self.metric_name = str(metric_name or name)


def _sanitize_metric_name(name: str) -> str:
    cleaned = "".join(character.lower() if character.isalnum() else "_" for character in str(name))
    cleaned = cleaned.strip("_")
    return cleaned or "term"


def _split_loss_output(
    output: Any,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if isinstance(output, tuple):
        if len(output) != 2:
            raise ValueError(
                f"Expected (loss, aux_dict) tuple, got tuple of length {len(output)}"
            )
        loss_value, auxiliary = output
        if not isinstance(auxiliary, dict):
            raise TypeError(
                f"Expected aux metrics dict, got {type(auxiliary).__name__}"
            )
        return loss_value.reshape(()), auxiliary
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"Expected loss tensor, got {type(output).__name__}")
    return output.reshape(()), {}


class CompositeLoss(nn.Module):
    """Sum weighted terms and expose their detached scalar metrics."""

    def __init__(self, terms: list[WeightedLossTerm]) -> None:
        super().__init__()
        if not terms:
            raise ValueError("CompositeLoss requires at least one term")
        self.terms = nn.ModuleList(terms)
        self.latest_metrics: dict[str, float] = {}

    def forward(
        self,
        net_output: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        total = net_output.new_zeros(())
        metrics: dict[str, float] = {}
        used_metric_names: set[str] = set()

        for index, term in enumerate(self.terms):
            raw_output = term.module(net_output, target)
            raw_loss, auxiliary = _split_loss_output(raw_output)
            weighted_loss = raw_loss * term.weight
            total = total + weighted_loss

            metric_name = _sanitize_metric_name(term.metric_name)
            if metric_name in used_metric_names:
                metric_name = f"{metric_name}_{index}"
            used_metric_names.add(metric_name)
            metrics[f"loss_terms/{metric_name}_raw"] = float(
                raw_loss.detach().item()
            )
            metrics[f"loss_terms/{metric_name}_weighted"] = float(
                weighted_loss.detach().item()
            )
            for key, value in auxiliary.items():
                auxiliary_key = _sanitize_metric_name(key)
                metrics[f"loss_aux/{metric_name}/{auxiliary_key}"] = float(
                    value.detach().item()
                )

        metrics["loss/total"] = float(total.detach().item())
        self.latest_metrics = metrics
        return total


def create_loss(config: InkConfig) -> CompositeLoss:
    """Build the ordered segmentation objective selected by InkConfig."""

    terms = []
    for term in config.loss.terms:
        module = LabelSmoothedDCAndBCELoss(
            bce_kwargs=dict(term.bce_kwargs),
            soft_dice_kwargs={
                "label_smoothing": term.dice_label_smoothing,
            },
            weight_dice=term.weight_dice,
            weight_ce=term.weight_ce,
            use_ignore_label=True,
            bce_label_smoothing=term.bce_label_smoothing,
            bce_ink_weight=term.bce_ink_weight,
            bce_background_weight=term.bce_background_weight,
            pu_prior=term.pu_prior,
            pu_negative_risk=term.pu_negative_risk,
            topology_loss=term.topology_loss,
            topology_weight=term.topology_weight,
            topology_iterations=term.topology_iterations,
            bootstrap_beta=config.loss.bootstrap_beta,
        )
        terms.append(
            WeightedLossTerm(
                name=term.name,
                weight=term.weight,
                module=module,
                metric_name=term.metric_name,
            )
        )
    return CompositeLoss(terms)
