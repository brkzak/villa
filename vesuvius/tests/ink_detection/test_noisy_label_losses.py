"""Witnesses for the noisy-label settings of the ink loss (losses.LabelSmoothedDCAndBCELoss: Generalized
cross-entropy, ELR, Confident pixel masking).

What they protect: a run without them trains as before, bit for bit; each one computes the paper's formula on the
supervised pixels; ELR and masking read the EMA teacher and act in training mode only, so the val_loss compares with
any other run; bad settings fail when the config is read; and in a real training step their teacher is the EMA
weights' prediction of the batch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vesuvius.ink_detection.training.train as train_module
from vesuvius.ink_detection.config import InkConfig, TrainingConfig, resolve_training_mapping
from vesuvius.ink_detection.training.losses import (
    ELR_CLAMP,
    LabelSmoothedDCAndBCELoss,
    create_loss,
    elr_term,
    generalized_cross_entropy,
    with_teacher,
)
from vesuvius.ink_detection.training.train import stage_training_request

from .test_model_foundation import _config_mapping
from .test_training_numerics import (
    _RecordingScheduler,
    _SyntheticTrainingDataset,
    _SyntheticTrainingModel,
    _training_mapping,
)

KWARGS = {"bce_kwargs": {}, "soft_dice_kwargs": {"label_smoothing": 0.0}, "weight_dice": 0.25, "weight_ce": 1.0,
          "use_ignore_label": True, "bce_label_smoothing": 0.5}


def _label(shape=(2, 1, 16, 16)) -> torch.Tensor:
    label = torch.zeros(shape)
    label[0, 0, 4:9, 2:14] = 1.0
    label[1, 0, 2:14, 7:9] = 1.0
    return label


def _targets(label: torch.Tensor, ignore: torch.Tensor | None = None) -> torch.Tensor:
    return torch.cat([label, torch.zeros_like(label) if ignore is None else ignore], dim=1)


def _logits(shape, seed=0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 3.0


def _teacher(shape, seed=1) -> torch.Tensor:
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


def _ignore(label: torch.Tensor) -> torch.Tensor:
    ignore = torch.zeros_like(label)
    ignore[:, :, 13:] = 1.0
    return ignore


# ------------------------------------------------------------------ off is the old loss


def test_the_loss_with_every_setting_off_is_bit_for_bit_the_old_loss():
    """gce_q, elr_lambda and confident_mask_threshold None must leave the loss as it was: every run before the
    settings trained with it, and the targets carry no teacher channel."""
    label = _label()
    logits = _logits(label.shape)
    target = _targets(label, _ignore(label))
    module = LabelSmoothedDCAndBCELoss(gce_q=None, elr_lambda=None, confident_mask_threshold=None, **KWARGS)
    assert not module.uses_teacher
    assert torch.equal(LabelSmoothedDCAndBCELoss(**KWARGS)(logits, target), module(logits, target))


# ------------------------------------------------------------------ Generalized cross-entropy


@pytest.mark.parametrize("q", [0.3, 0.7, 1.0])
def test_gce_is_the_papers_lq_loss_on_the_supervised_pixels(q):
    """Zhang & Sabuncu's L_q of the smoothed target, mixed over both classes, replaces the BCE of the supervised
    pixels; the Dice term is unchanged, so the difference to the plain loss is the BCE term's alone."""
    label = _label()
    ignore = _ignore(label)
    supervised = ignore == 0
    logits = _logits(label.shape, seed=3)
    got = LabelSmoothedDCAndBCELoss(gce_q=q, **KWARGS)(logits, _targets(label, ignore))
    plain = LabelSmoothedDCAndBCELoss(**KWARGS)(logits, _targets(label, ignore))
    p = torch.sigmoid(logits)
    t = label * 0.5 + 0.25
    lq = (t * (1 - p ** q) + (1 - t) * (1 - (1 - p) ** q)) / q
    bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
    expected = ((lq - bce) * supervised).sum() / supervised.sum()
    torch.testing.assert_close(got - plain, expected, atol=1e-5, rtol=1e-5)


def test_gce_tends_to_the_bce_as_q_goes_to_zero_and_is_bounded_by_one_over_q():
    """The two ends the paper names: q -> 0 is the cross-entropy, and a wrong label costs at most 1/q per pixel
    (BCE grows without bound), with a finite gradient even at a sure, wrong logit."""
    logits = torch.tensor([-4.0, -0.5, 0.0, 2.0, 6.0])
    targets = torch.tensor([1.0, 0.75, 0.25, 0.0, 1.0])
    torch.testing.assert_close(generalized_cross_entropy(logits, targets, 1e-5),
                               F.binary_cross_entropy_with_logits(logits, targets, reduction="none"),
                               atol=1e-3, rtol=1e-3)
    wrong = torch.tensor([-60.0, 60.0], requires_grad=True)
    loss = generalized_cross_entropy(wrong, torch.tensor([1.0, 0.0]), 0.7)
    assert bool((loss <= 1.0 / 0.7 + 1e-6).all())
    loss.sum().backward()
    assert bool(torch.isfinite(wrong.grad).all())


def test_gce_with_a_pu_prior_is_refused():
    """The PU risk estimate is made of BCE terms; mixing it with L_q would be neither method."""
    with pytest.raises(ValueError, match="gce_q cannot be used with pu_prior"):
        LabelSmoothedDCAndBCELoss(gce_q=0.7, pu_prior=0.3, **KWARGS)


# ------------------------------------------------------------------ ELR


def test_elr_adds_lambda_times_the_papers_regularizer_in_training_mode_only():
    """Liu et al.'s log(1 - <p, q>) over the supervised pixels, times lambda, on top of the plain loss; in eval mode
    (validation) the loss is the plain loss exactly, so a run with ELR has a val_loss that compares."""
    label = _label()
    ignore = _ignore(label)
    supervised = ignore == 0
    logits = _logits(label.shape, seed=4)
    teacher = _teacher(label.shape)
    targets = with_teacher(_targets(label, ignore), teacher)
    module = LabelSmoothedDCAndBCELoss(elr_lambda=3.0, **KWARGS)
    plain = LabelSmoothedDCAndBCELoss(**KWARGS)(logits, _targets(label, ignore))
    p = torch.sigmoid(logits).clamp(ELR_CLAMP, 1 - ELR_CLAMP)
    reg = torch.log(1 - (p * teacher + (1 - p) * (1 - teacher)))
    expected = 3.0 * (reg * supervised).sum() / supervised.sum()
    torch.testing.assert_close(module(logits, targets) - plain, expected, atol=1e-5, rtol=1e-5)
    module.eval()
    assert torch.equal(module(logits, with_teacher(_targets(label, ignore), None)), plain)


def test_elr_pulls_the_prediction_toward_the_teacher_and_gives_the_teacher_no_gradient():
    """What the method is for: alone (no BCE, no Dice), the regularizer moves a pixel's prediction toward a sure
    teacher; the teacher is a target, so no gradient flows into it."""
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    teacher = torch.full((1, 1, 2, 2), 0.9, requires_grad=True)
    term = elr_term(logits, teacher, torch.ones(1, 1, 2, 2, dtype=torch.bool))
    term.backward()
    assert bool((logits.grad < 0).all())  # descent raises the logit: toward the teacher's ink
    assert teacher.grad is None


def test_elr_and_masking_need_the_teacher_channel():
    """Like bootstrapping, both read the teacher before the ignore channel: plain targets must fail, not be read
    with the ignore channel taken for a teacher."""
    label = _label()
    for kwargs in ({"elr_lambda": 3.0}, {"confident_mask_threshold": 0.9}):
        with pytest.raises(ValueError, match="label and teacher channels"):
            LabelSmoothedDCAndBCELoss(**kwargs, **KWARGS)(_logits(label.shape), _targets(label))


# ------------------------------------------------------------------ Confident pixel masking


def test_masking_leaves_out_exactly_the_pixels_the_teacher_rejects():
    """A pixel the teacher is sure of the other way (ink label with r <= 1 - c, papyrus label with r >= c, r the
    teacher on the label's scale) leaves every term: the loss equals the plain loss with those pixels in the ignore
    channel, and masked_share counts them among the supervised pixels. A teacher that is unsure (between the two
    cuts) leaves the pixel in. With smoothing 0.5 a sure teacher reads 0.25 / 0.75, so r = 2 q - 0.5."""
    label = _label()
    ignore = _ignore(label)
    teacher = label.clone() * 0.3 + 0.35  # unsure everywhere (r 0.2 / 0.8): nothing rejected
    teacher[0, 0, 5, 3:6] = 0.27  # labelled ink, teacher sure of papyrus (r 0.04)
    teacher[1, 0, 0, 0:4] = 0.74  # labelled papyrus, teacher sure of ink (r 0.98)
    teacher[1, 0, 14, 0:4] = 0.75  # the same, but ignored already: not counted
    teacher[0, 0, 6, 3] = 0.29  # labelled ink just inside r <= 1 - c (r 0.08): rejected
    logits = _logits(label.shape, seed=6)
    kwargs = {**KWARGS, "topology_loss": "cldice", "topology_weight": 0.5}
    loss, aux = LabelSmoothedDCAndBCELoss(confident_mask_threshold=0.9, **kwargs)(
        logits, with_teacher(_targets(label, ignore), teacher))
    rejected = torch.zeros_like(label)
    rejected[0, 0, 5, 3:6] = 1.0
    rejected[1, 0, 0, 0:4] = 1.0
    rejected[0, 0, 6, 3] = 1.0
    plain = LabelSmoothedDCAndBCELoss(**kwargs)(logits, _targets(label, torch.clamp(ignore + rejected, max=1.0)))
    torch.testing.assert_close(loss, plain)
    assert math.isclose(float(aux["masked_share"]), 8 / float((ignore == 0).sum()), rel_tol=1e-6)


def test_without_smoothing_the_mask_reads_the_teacher_as_it_is():
    """At smoothing 0 the label scale is the probability: a papyrus pixel at q 0.9 is rejected at c 0.9, one at
    0.89 is kept."""
    label = torch.zeros(1, 1, 2, 2)
    teacher = torch.tensor([[[[0.9, 0.89], [0.0, 0.0]]]])
    module = LabelSmoothedDCAndBCELoss(confident_mask_threshold=0.9, **{**KWARGS, "bce_label_smoothing": 0.0})
    _, aux = module(torch.zeros_like(label), with_teacher(_targets(label), teacher))
    assert float(aux["masked_share"]) == 0.25


def test_masking_acts_in_training_mode_only():
    """Validation puts the loss in eval mode: there the label is the loss's sole judge and the val_loss is the plain
    loss, bit for bit, whatever the teacher channel holds."""
    label = _label()
    logits = _logits(label.shape, seed=7)
    module = LabelSmoothedDCAndBCELoss(confident_mask_threshold=0.9, **KWARGS).eval()
    flipped = 1.0 - label
    assert torch.equal(module(logits, with_teacher(_targets(label), flipped)),
                       LabelSmoothedDCAndBCELoss(**KWARGS)(logits, _targets(label)))


# ------------------------------------------------------------------ the config


def test_configured_noisy_label_settings_reach_every_term():
    """loss.gce_q, loss.elr_lambda and loss.confident_mask_threshold must reach the module; without them there are
    none."""
    authored = _config_mapping()
    module = create_loss(InkConfig.from_mapping(authored)).terms[0].module
    assert (module.gce_q, module.elr_lambda, module.confident_mask_threshold) == (None, None, None)
    authored["loss"] = {"dice_weight": 0.25, "gce_q": 0.7, "elr_lambda": 3.0, "confident_mask_threshold": 0.9}
    module = create_loss(InkConfig.from_mapping(authored)).terms[0].module
    assert (module.gce_q, module.elr_lambda, module.confident_mask_threshold) == (0.7, 3.0, 0.9)
    assert module.uses_teacher


@pytest.mark.parametrize("key,value", [
    ("gce_q", 0.0), ("gce_q", 1.5), ("gce_q", True), ("gce_q", float("nan")),
    ("elr_lambda", 0.0), ("elr_lambda", -1.0), ("elr_lambda", float("inf")),
    ("confident_mask_threshold", 0.5), ("confident_mask_threshold", 1.0), ("confident_mask_threshold", 0.2),
])
def test_bad_noisy_label_settings_are_refused_when_the_config_is_read(key, value):
    """0 or a value outside each method's range changes nothing or breaks the loss: it must fail before training."""
    authored = _config_mapping()
    authored["loss"] = {key: value}
    with pytest.raises(ValueError, match=key):
        InkConfig.from_mapping(authored)


def test_gce_with_a_configured_pu_prior_is_refused_when_the_config_is_read():
    authored = _config_mapping()
    authored["loss"] = {"gce_q": 0.7, "pu_prior": 0.3}
    authored["pu_unlabeled_label"] = 128
    with pytest.raises(ValueError, match="gce_q cannot be used with a PU prior"):
        InkConfig.from_mapping(authored)


@pytest.mark.parametrize("key,value", [("elr_lambda", 3.0), ("confident_mask_threshold", 0.9)])
def test_elr_and_masking_without_ema_weights_are_refused(key, value):
    """The EMA weights are the teacher; without them there is none, and the run must not start. GCE needs none."""
    authored = _training_mapping()
    authored["loss"] = {key: value}
    with pytest.raises(ValueError, match="needs ema.enabled"):
        TrainingConfig.from_mapping(resolve_training_mapping(authored))
    authored["ema"] = {"enabled": True, "decay": 0.99}
    assert getattr(TrainingConfig.from_mapping(resolve_training_mapping(authored)).ink.loss, key) == value
    authored = _training_mapping()
    authored["loss"] = {"gce_q": 0.7}
    assert TrainingConfig.from_mapping(resolve_training_mapping(authored)).ink.loss.gce_q == 0.7


# ------------------------------------------------------------------ the training loop


class _RecordingLoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[torch.Tensor, bool]] = []

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.calls.append((target.detach().clone(), self.training))
        return torch.mean((prediction - target[:, :1]) ** 2)


@pytest.mark.parametrize("loss_settings", [{"elr_lambda": 3.0}, {"confident_mask_threshold": 0.9}])
def test_the_training_step_gives_elr_and_masking_the_ema_teacher_in_training_mode(tmp_path: Path, monkeypatch,
                                                                                    loss_settings):
    """In the real loop the targets of ELR or masking carry the EMA model's prediction of the same batch (sigmoid
    of 1.0, then of 0.9, never the trained 0.8; as for bootstrapping), and the loss is in training mode, where both
    act."""
    import accelerate  # noqa: F401  (the training entry needs it)
    import vesuvius.ink_detection.data.dataset as dataset_module
    import vesuvius.ink_detection.models.model as model_module
    import vesuvius.ink_detection.training.losses as losses_module
    import vesuvius.ink_detection.training.optimizers as optimizers_module
    import vesuvius.ink_detection.training.samplers as samplers_module

    authored = _training_mapping()
    authored.update({
        "num_iterations": 2, "out_dir": str(tmp_path / "output"), "grad_acc_steps": 1, "mixed_precision": "no",
        "dataloader_workers": 0, "pin_memory": False, "val_every": 99, "save_every": 2, "log_every": 99,
        "ema": {"enabled": True, "decay": 0.5, "start_step": 0, "update_every_steps": 1, "validate": False,
                "save_in_checkpoint": True},
        "loss": {"dice_weight": 0.25, **loss_settings},
    })
    authored["model_config"]["pretrained_backbone"] = "synthetic"
    config_path = tmp_path / "training.json"
    config_path.write_text(json.dumps(authored), encoding="utf-8")

    recording = _RecordingLoss()
    monkeypatch.setattr(dataset_module, "InkDataset", _SyntheticTrainingDataset)
    monkeypatch.setattr(model_module, "make_model", lambda config: _SyntheticTrainingModel())
    monkeypatch.setattr(losses_module, "create_loss", lambda config: recording)
    monkeypatch.setattr(optimizers_module, "create_training_optimizer",
                        lambda model, config: torch.optim.SGD(model.parameters(), lr=0.1))
    monkeypatch.setattr(samplers_module, "build_sampling_policy",
                        lambda patches, config, batch_size: SimpleNamespace(
                            batch_sampler=None, shuffle=False, sampler=None, generator=None, audit={}))
    monkeypatch.setattr(train_module, "create_training_scheduler", lambda optimizer, config: _RecordingScheduler())

    assert train_module._run_training(stage_training_request(config_path)) == 0

    assert len(recording.calls) == 2
    for (target, training), ema_value in zip(recording.calls, (1.0, 0.9), strict=True):
        assert training
        assert target.shape[1] == 3  # label, teacher, ignore
        torch.testing.assert_close(target[:, 1:2], torch.full_like(target[:, 1:2], torch.sigmoid(
            torch.tensor(ema_value)).item()))
