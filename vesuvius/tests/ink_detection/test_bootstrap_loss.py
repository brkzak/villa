"""Witnesses for soft bootstrapping of the ink loss with the EMA teacher (losses.LabelSmoothedDCAndBCELoss,
Bootstrapping; Reed et al. 2014).

What they protect: a run without ``bootstrap_beta`` trains as before, bit for bit; the BCE target is
``beta * label + (1 - beta) * teacher`` on the supervised pixels only, before label smoothing; the Dice term, the
topology term and the PU loss read the label; the validation loss is measured against the labels alone; and the
teacher in a real training step is the EMA weights' prediction of the same batch, not the trained weights'.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import vesuvius.ink_detection.training.train as train_module
from vesuvius.ink_detection.config import InkConfig, TrainingConfig, resolve_training_mapping
from vesuvius.ink_detection.training.losses import (
    LabelSmoothedDCAndBCELoss,
    create_loss,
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


def test_the_loss_without_bootstrapping_is_bit_for_bit_the_old_loss():
    """bootstrap_beta None must leave the loss as it was: every run before the setting trained with it."""
    label = _label()
    logits = _logits(label.shape)
    target = _targets(label)
    assert torch.equal(LabelSmoothedDCAndBCELoss(**KWARGS)(logits, target),
                       LabelSmoothedDCAndBCELoss(bootstrap_beta=None, **KWARGS)(logits, target))


def test_the_label_as_its_own_teacher_is_the_plain_loss_bit_for_bit():
    """Validation passes no teacher (the label stands in), so a bootstrapped run's val_loss compares with any other
    run's: it must be the plain loss exactly, not up to rounding."""
    label = _label()
    ignore = torch.zeros_like(label)
    ignore[:, :, :3] = 1.0
    logits = _logits(label.shape, seed=2)
    plain = LabelSmoothedDCAndBCELoss(**KWARGS)(logits, _targets(label, ignore))
    boot = LabelSmoothedDCAndBCELoss(bootstrap_beta=0.8, **KWARGS)(logits, with_teacher(_targets(label, ignore), None))
    assert torch.equal(plain, boot)


@pytest.mark.parametrize("beta", [0.95, 0.8, 0.5])
def test_the_bce_target_is_beta_label_plus_one_minus_beta_teacher_then_smoothed(beta):
    """Reed et al.'s soft target on the supervised pixels, with label smoothing on top, and nothing else changed:
    with the Dice term the difference to the plain loss is the BCE's alone."""
    label = _label()
    ignore = torch.zeros_like(label)
    ignore[:, :, 12:] = 1.0
    supervised = ignore == 0
    logits = _logits(label.shape, seed=3)
    teacher = _teacher(label.shape)
    got = LabelSmoothedDCAndBCELoss(bootstrap_beta=beta, **KWARGS)(logits, with_teacher(_targets(label, ignore),
                                                                                         teacher))
    plain = LabelSmoothedDCAndBCELoss(**KWARGS)(logits, _targets(label, ignore))

    def bce(target):
        smoothed = target * 0.5 + 0.25  # smoothing 0.5
        pixel = F.binary_cross_entropy_with_logits(logits, smoothed, reduction="none")
        return (pixel * supervised).sum() / supervised.sum()

    expected_target = beta * label + (1.0 - beta) * teacher
    torch.testing.assert_close(got - plain, bce(expected_target) - bce(label))


def test_a_sure_teacher_pulls_a_mislabelled_pixel_towards_itself():
    """What the method is for: where the teacher is sure a label-0 pixel is ink, the pixel's best prediction moves
    from the label toward the teacher, by 1 - beta."""
    label = torch.zeros(1, 1, 4, 4)
    teacher = torch.ones_like(label)
    module = LabelSmoothedDCAndBCELoss(bootstrap_beta=0.7, bce_kwargs={}, soft_dice_kwargs={}, weight_dice=0.0,
                                       weight_ce=1.0, use_ignore_label=True)
    logits = torch.zeros_like(label, requires_grad=True)
    optimiser = torch.optim.SGD([logits], lr=20.0)
    for _ in range(400):
        optimiser.zero_grad()
        module(logits, with_teacher(_targets(label), teacher)).backward()
        optimiser.step()
    torch.testing.assert_close(torch.sigmoid(logits.detach()), torch.full_like(label, 0.3), atol=1e-3, rtol=0)


def test_dice_topology_and_pu_read_the_label_not_the_bootstrapped_target():
    """Only the supervised pixels' BCE is bootstrapped: a teacher that flips every pixel must not change the Dice,
    the topology term or the PU loss's unlabeled pixels."""
    label = _label()
    ignore = torch.zeros_like(label)
    ignore[:, :, 10:] = 1.0
    label = label.clone()
    label[:, :, 10:12] = 0.5  # PU unlabeled pixels (ignored, target 0.5)
    logits = _logits(label.shape, seed=5)
    kwargs = {**KWARGS, "weight_ce": 0.0, "topology_loss": "cldice", "topology_weight": 0.5}
    plain = LabelSmoothedDCAndBCELoss(**kwargs)(logits, _targets(label, ignore))
    flipped = LabelSmoothedDCAndBCELoss(bootstrap_beta=0.5, **kwargs)(
        logits, with_teacher(_targets(label, ignore), 1.0 - (label > 0.5).float()))
    assert torch.equal(plain, flipped)

    pu = {**KWARGS, "pu_prior": 0.3}
    teacher = torch.where(ignore > 0, _teacher(label.shape), label)  # the label on supervised pixels
    assert torch.equal(LabelSmoothedDCAndBCELoss(**pu)(logits, _targets(label, ignore)),
                       LabelSmoothedDCAndBCELoss(bootstrap_beta=0.5, **pu)(
                           logits, with_teacher(_targets(label, ignore), teacher)))


def test_targets_without_a_teacher_channel_are_refused():
    """A bootstrapped loss given the plain targets would read the ignore channel as the teacher: it must fail."""
    label = _label()
    with pytest.raises(ValueError, match="label and teacher channels"):
        LabelSmoothedDCAndBCELoss(bootstrap_beta=0.8, **KWARGS)(_logits(label.shape), _targets(label))


def test_with_teacher_keeps_deep_supervision_scales_and_checks_shapes():
    """Each scale gets its own teacher before its ignore channel; a mismatch fails instead of broadcasting."""
    big, small = _label(), _label((2, 1, 8, 8))
    teachers = [_teacher(big.shape), _teacher(small.shape, seed=2)]
    out = with_teacher([_targets(big), _targets(small)], teachers)
    assert [tuple(level.shape) for level in out] == [(2, 3, 16, 16), (2, 3, 8, 8)]
    assert torch.equal(out[1][:, 1:2], teachers[1])
    with pytest.raises(ValueError, match="does not match"):
        with_teacher(_targets(big), _teacher(small.shape))
    with pytest.raises(ValueError, match="one prediction per deep-supervision scale"):
        with_teacher([_targets(big), _targets(small)], teachers[:1])


def test_configured_bootstrap_beta_reaches_every_term():
    """The config's loss.bootstrap_beta must reach the module; without it there is none."""
    authored = _config_mapping()
    assert create_loss(InkConfig.from_mapping(authored)).terms[0].module.bootstrap_beta is None
    authored["loss"] = {"dice_weight": 0.25, "bootstrap_beta": 0.8}
    assert create_loss(InkConfig.from_mapping(authored)).terms[0].module.bootstrap_beta == 0.8


@pytest.mark.parametrize("beta", [0.0, 1.0, 1.5, -0.1, True, float("nan")])
def test_bad_bootstrap_beta_is_refused_when_the_config_is_read(beta):
    """0 drops the labels, 1 changes nothing: both, and typos, must fail before training."""
    authored = _config_mapping()
    authored["loss"] = {"bootstrap_beta": beta}
    with pytest.raises(ValueError, match="bootstrap_beta"):
        InkConfig.from_mapping(authored)


def test_bootstrapping_without_ema_weights_is_refused():
    """The EMA weights are the teacher; without them there is none, and the run must not start."""
    authored = _training_mapping()
    authored["loss"] = {"bootstrap_beta": 0.8}
    with pytest.raises(ValueError, match="needs ema.enabled"):
        TrainingConfig.from_mapping(resolve_training_mapping(authored))
    authored["ema"] = {"enabled": True, "decay": 0.99}
    assert TrainingConfig.from_mapping(resolve_training_mapping(authored)).ink.loss.bootstrap_beta == 0.8


class _RecordingLoss(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.targets: list[torch.Tensor] = []

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        self.targets.append(target.detach().clone())
        return torch.mean((prediction - target[:, :1]) ** 2)


def test_the_training_step_takes_the_teacher_from_the_ema_weights(tmp_path: Path, monkeypatch):
    """In the real training loop the teacher channel is the sigmoid of the EMA model's prediction of the same batch.
    The synthetic model predicts ``value`` everywhere; SGD moves it 1.0 -> 0.8 in step 0 and the EMA (decay 0.5)
    1.0 -> 0.9, so the teacher is sigmoid(1.0) in step 0 and sigmoid(0.9) in step 1, never the trained 0.8."""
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
        "loss": {"dice_weight": 0.25, "bootstrap_beta": 0.8},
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

    assert len(recording.targets) == 2
    for target, ema_value in zip(recording.targets, (1.0, 0.9), strict=True):
        assert target.shape[1] == 3  # label, teacher, ignore
        torch.testing.assert_close(target[:, 1:2], torch.full_like(target[:, 1:2], torch.sigmoid(
            torch.tensor(ema_value)).item()))


def test_the_teacher_forward_runs_before_the_trained_models_forward(tmp_path: Path, monkeypatch):
    """The EMA teacher's forward must not run while the trained model's graph is held: on the 12 GB RX 7700 XT the
    teacher's conv3d after the trained forward ran out of memory (ELR fine-tunes, step 751). In every step the
    teacher's forward (no gradient) comes first and the trained model's forward (with gradient) second; the targets
    the loss reads are still the EMA teacher's, as the test above checks."""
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
        "loss": {"dice_weight": 0.25, "elr_lambda": 3.0},
    })
    authored["model_config"]["pretrained_backbone"] = "synthetic"
    config_path = tmp_path / "training.json"
    config_path.write_text(json.dumps(authored), encoding="utf-8")

    forwards_with_gradient: list[bool] = []
    real_forward = train_module.run_model_forward

    def recording_forward(*args, **kwargs):
        forwards_with_gradient.append(torch.is_grad_enabled())
        return real_forward(*args, **kwargs)

    monkeypatch.setattr(train_module, "run_model_forward", recording_forward)
    monkeypatch.setattr(dataset_module, "InkDataset", _SyntheticTrainingDataset)
    monkeypatch.setattr(model_module, "make_model", lambda config: _SyntheticTrainingModel())
    monkeypatch.setattr(losses_module, "create_loss", lambda config: _RecordingLoss())
    monkeypatch.setattr(optimizers_module, "create_training_optimizer",
                        lambda model, config: torch.optim.SGD(model.parameters(), lr=0.1))
    monkeypatch.setattr(samplers_module, "build_sampling_policy",
                        lambda patches, config, batch_size: SimpleNamespace(
                            batch_sampler=None, shuffle=False, sampler=None, generator=None, audit={}))
    monkeypatch.setattr(train_module, "create_training_scheduler", lambda optimizer, config: _RecordingScheduler())

    assert train_module._run_training(stage_training_request(config_path)) == 0

    assert forwards_with_gradient == [False, True, False, True]
