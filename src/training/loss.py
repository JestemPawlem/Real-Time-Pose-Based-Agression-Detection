from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from torch import nn
from torchvision.ops import sigmoid_focal_loss


@dataclass(frozen=True)
class LossConfig:
    name: Literal['bce', 'focal'] = 'bce'
    alpha: float = -1.0
    gamma: float = 2.0
    pos_weight: float | None = None

    def __post_init__(self) -> None:
        if self.name not in ('bce', 'focal'):
            raise ValueError(f'Unknown loss name: {self.name!r}')
        if self.alpha >= 0.0 and self.alpha > 1.0:
            raise ValueError(f'alpha must be < 0 (disabled) or in [0, 1], got {self.alpha}')
        if self.gamma < 0.0:
            raise ValueError(f'gamma must be >= 0, got {self.gamma}')
        if self.pos_weight is not None and self.pos_weight <= 0.0:
            raise ValueError(f'pos_weight must be > 0, got {self.pos_weight}')

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'LossConfig':
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: Path | str) -> 'LossConfig':
        raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a YAML mapping in {path}')
        section = raw.get('loss', raw)
        if not isinstance(section, dict):
            raise ValueError(f'Expected "loss" section to be a mapping in {path}')
        return cls.from_dict(section)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BinaryFocalLoss(nn.Module):
    """Binary focal loss operating on raw logits via torchvision.ops.sigmoid_focal_loss."""

    def __init__(
        self,
        alpha: float = -1.0,
        gamma: float = 2.0,
        reduction: Literal['none', 'mean', 'sum'] = 'mean',
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return sigmoid_focal_loss(
            logits,
            targets.to(dtype=logits.dtype),
            alpha=self.alpha,
            gamma=self.gamma,
            reduction=self.reduction,
        )


def build_loss(cfg: LossConfig) -> nn.Module:
    """Instantiate the configured loss function for binary classification on logits."""
    if cfg.name == 'bce':
        pos_weight = (
            torch.tensor([cfg.pos_weight], dtype=torch.float32)
            if cfg.pos_weight is not None
            else None
        )
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return BinaryFocalLoss(alpha=cfg.alpha, gamma=cfg.gamma)
