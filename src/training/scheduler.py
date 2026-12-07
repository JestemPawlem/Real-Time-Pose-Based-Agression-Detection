from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    LRScheduler,
    ReduceLROnPlateau,
    SequentialLR,
)


@dataclass(frozen=True)
class SchedulerConfig:
    name: Literal['cosine', 'plateau', 'none'] = 'cosine'
    warmup_epochs: int = 5
    warmup_start_factor: float = 0.1
    min_lr: float = 1e-5
    mode: Literal['min', 'max'] = 'min'
    patience: int = 5
    factor: float = 0.5

    def __post_init__(self) -> None:
        if self.name not in ('cosine', 'plateau', 'none'):
            raise ValueError(f'Unknown scheduler name: {self.name!r}')
        if self.warmup_epochs < 0:
            raise ValueError(f'warmup_epochs must be >= 0, got {self.warmup_epochs}')
        if not 0.0 < self.warmup_start_factor <= 1.0:
            raise ValueError(
                f'warmup_start_factor must be in (0, 1], got {self.warmup_start_factor}'
            )
        if self.min_lr < 0.0:
            raise ValueError(f'min_lr must be >= 0, got {self.min_lr}')
        if self.mode not in ('min', 'max'):
            raise ValueError(f'mode must be "min" or "max", got {self.mode!r}')
        if self.patience < 0:
            raise ValueError(f'patience must be >= 0, got {self.patience}')
        if not 0.0 < self.factor < 1.0:
            raise ValueError(f'factor must be in (0, 1), got {self.factor}')

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'SchedulerConfig':
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: Path | str) -> 'SchedulerConfig':
        raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a YAML mapping in {path}')
        section = raw.get('scheduler', raw)
        if not isinstance(section, dict):
            raise ValueError(f'Expected "scheduler" section to be a mapping in {path}')
        return cls.from_dict(section)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_scheduler(
    optimizer: Optimizer,
    cfg: SchedulerConfig,
    total_epochs: int,
) -> LRScheduler | ReduceLROnPlateau | None:
    """Create a learning rate scheduler from config."""
    if total_epochs <= 0:
        raise ValueError(f'total_epochs must be positive, got {total_epochs}')

    if cfg.name == 'none':
        return None

    if cfg.name == 'plateau':
        return ReduceLROnPlateau(
            optimizer,
            mode=cfg.mode,
            factor=cfg.factor,
            patience=cfg.patience,
            min_lr=cfg.min_lr,
        )

    # Clamp warmup so quick smoke runs (e.g. --epochs 2) work with the default YAML
    warmup = min(cfg.warmup_epochs, max(total_epochs - 1, 0))
    if warmup == 0:
        return CosineAnnealingLR(optimizer, T_max=total_epochs, eta_min=cfg.min_lr)

    warmup_sched = LinearLR(
        optimizer,
        start_factor=cfg.warmup_start_factor,
        end_factor=1.0,
        total_iters=warmup,
    )
    cosine_sched = CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup,
        eta_min=cfg.min_lr,
    )
    return SequentialLR(optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup])
