from pathlib import Path

import pytest
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.training.loss import BinaryFocalLoss, LossConfig, build_loss
from src.training.scheduler import SchedulerConfig, build_scheduler

DEFAULT_CONFIG_PATH = Path('configs/stgcn_default.yaml')


def _make_optimizer(lr: float = 1e-3) -> AdamW:
    param = torch.nn.Parameter(torch.zeros(1))
    return AdamW([param], lr=lr)


# --- Losses (#20) ---
def test_focal_loss_gamma_zero_matches_bce():
    logits = torch.tensor([-2.0, -0.3, 0.5, 3.0])
    targets = torch.tensor([0.0, 1.0, 0.0, 1.0])

    bce = build_loss(LossConfig(name='bce'))(logits, targets)
    focal = build_loss(LossConfig(name='focal', alpha=-1.0, gamma=0.0))(logits, targets)
    assert torch.allclose(focal, bce, atol=1e-6)


def test_focal_loss_downweights_easy_examples():
    easy_logits = torch.tensor([4.0, -4.0])
    hard_logits = torch.tensor([-1.0, 1.0])
    targets = torch.tensor([1.0, 0.0])

    bce = build_loss(LossConfig(name='bce'))
    focal = BinaryFocalLoss(alpha=-1.0, gamma=2.0)

    easy_ratio = (focal(easy_logits, targets) / bce(easy_logits, targets)).item()
    hard_ratio = (focal(hard_logits, targets) / bce(hard_logits, targets)).item()
    assert easy_ratio < 0.05
    assert hard_ratio > easy_ratio


def test_loss_backward_and_default_yaml():
    cfg = LossConfig.from_yaml(DEFAULT_CONFIG_PATH)
    criterion = build_loss(cfg)
    logits = torch.tensor([0.2, -0.8], requires_grad=True)
    targets = torch.tensor([1.0, 0.0])
    loss = criterion(logits, targets)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    'kwargs',
    [
        {'name': 'mse'},
        {'alpha': 1.5},
        {'gamma': -0.5},
        {'pos_weight': 0.0},
    ],
)
def test_loss_config_validation(kwargs):
    with pytest.raises(ValueError):
        LossConfig(**kwargs)


# --- Schedulers (#42) ---
def test_cosine_scheduler_with_warmup_trajectory():
    opt = _make_optimizer(lr=1e-3)
    cfg = SchedulerConfig(name='cosine', warmup_epochs=4, warmup_start_factor=0.1, min_lr=1e-5)
    sched = build_scheduler(opt, cfg, total_epochs=20)
    assert sched is not None and not isinstance(sched, ReduceLROnPlateau)

    lrs = []
    for _ in range(20):
        lrs.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()

    assert lrs[0] == pytest.approx(1e-4)
    assert lrs[4] == pytest.approx(1e-3)
    assert lrs[0] < lrs[2] < lrs[4]
    assert lrs[-1] < lrs[4]
    assert opt.param_groups[0]['lr'] == pytest.approx(1e-5)


def test_cosine_scheduler_clamps_warmup_on_short_run():
    opt = _make_optimizer(lr=1e-3)
    cfg = SchedulerConfig(name='cosine', warmup_epochs=5, min_lr=1e-5)
    sched = build_scheduler(opt, cfg, total_epochs=2)
    assert sched is not None and not isinstance(sched, ReduceLROnPlateau)
    for _ in range(2):
        opt.step()
        sched.step()
    assert opt.param_groups[0]['lr'] == pytest.approx(1e-5)


def test_plateau_scheduler_reduces_lr_on_stagnation():
    opt = _make_optimizer(lr=1e-3)
    cfg = SchedulerConfig(name='plateau', mode='min', patience=1, factor=0.5, min_lr=1e-5)
    sched = build_scheduler(opt, cfg, total_epochs=10)
    assert isinstance(sched, ReduceLROnPlateau)

    for _ in range(4):
        sched.step(0.5)
    assert opt.param_groups[0]['lr'] == pytest.approx(5e-4)


def test_none_scheduler_returns_none():
    opt = _make_optimizer()
    assert build_scheduler(opt, SchedulerConfig(name='none'), total_epochs=10) is None


def test_scheduler_config_from_default_yaml():
    cfg = SchedulerConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert cfg.name == 'cosine'
    assert cfg.warmup_epochs == 5


@pytest.mark.parametrize(
    'kwargs',
    [
        {'name': 'step'},
        {'warmup_epochs': -1},
        {'warmup_start_factor': 0.0},
        {'factor': 1.0},
    ],
)
def test_scheduler_config_validation(kwargs):
    with pytest.raises(ValueError):
        SchedulerConfig(**kwargs)
