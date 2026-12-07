import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from src.skeleton import LEFT_RIGHT_PAIRS, NUM_JOINTS


@dataclass(frozen=True)
class AugmentConfig:
    flip_prob: float = 0.5
    rotation_deg: float = 10.0
    scale_range: tuple[float, float] = (0.9, 1.1)
    noise_std: float = 0.005
    joint_dropout_prob: float = 0.1

    def __post_init__(self) -> None:
        if len(self.scale_range) != 2:
            raise ValueError(f'scale_range must have 2 elements, got {self.scale_range}')
        low, high = float(self.scale_range[0]), float(self.scale_range[1])
        if low <= 0.0 or low > high:
            raise ValueError(f'scale_range must satisfy 0 < low <= high, got {(low, high)}')
        if not 0.0 <= self.flip_prob <= 1.0:
            raise ValueError(f'flip_prob must be in [0, 1], got {self.flip_prob}')
        if self.rotation_deg < 0.0:
            raise ValueError(f'rotation_deg must be >= 0, got {self.rotation_deg}')
        if self.noise_std < 0.0:
            raise ValueError(f'noise_std must be >= 0, got {self.noise_std}')
        if not 0.0 <= self.joint_dropout_prob <= 1.0:
            raise ValueError(f'joint_dropout_prob must be in [0, 1], got {self.joint_dropout_prob}')
        object.__setattr__(self, 'scale_range', (low, high))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'AugmentConfig':
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: Path | str) -> 'AugmentConfig':
        raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a YAML mapping in {path}')
        section = raw.get('augment', raw)
        if not isinstance(section, dict):
            raise ValueError(f'Expected "augment" section to be a mapping in {path}')
        return cls.from_dict(section)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data['scale_range'] = list(self.scale_range)
        return data


class SkeletonAugment:
    """Composable skeleton augmentations for tensors of shape (C=3, T, V, M)."""

    def __init__(
        self,
        cfg: AugmentConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self.cfg = cfg or AugmentConfig()
        self.generator = generator

        perm = list(range(NUM_JOINTS))
        for left, right in LEFT_RIGHT_PAIRS:
            perm[int(left)], perm[int(right)] = int(right), int(left)
        self._flip_perm = torch.tensor(perm, dtype=torch.long)

    @classmethod
    def from_yaml(cls, path: Path | str) -> 'SkeletonAugment':
        return cls(AugmentConfig.from_yaml(path))

    def _rand_scalar(self) -> float:
        return float(torch.rand((), generator=self.generator).item())

    def _horizontal_flip(self, x: torch.Tensor) -> torch.Tensor:
        x = x.index_select(2, self._flip_perm.to(x.device)).clone()
        valid = x[2] > 0
        x[0] = torch.where(valid, -x[0], torch.zeros_like(x[0]))
        return x

    def _random_rotate(self, x: torch.Tensor) -> torch.Tensor:
        angle = (2.0 * self._rand_scalar() - 1.0) * math.radians(self.cfg.rotation_deg)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        valid = x[2] > 0
        x0, y0 = x[0], x[1]
        new_x = x0 * cos_a - y0 * sin_a
        new_y = x0 * sin_a + y0 * cos_a
        zeros = torch.zeros_like(x0)
        x[0] = torch.where(valid, new_x, zeros)
        x[1] = torch.where(valid, new_y, zeros)
        return x

    def _random_scale(self, x: torch.Tensor) -> torch.Tensor:
        low, high = self.cfg.scale_range
        scale = low + (high - low) * self._rand_scalar()
        valid = (x[2] > 0).unsqueeze(0)
        x[:2] = torch.where(valid, x[:2] * scale, torch.zeros_like(x[:2]))
        return x

    def _add_noise(self, x: torch.Tensor) -> torch.Tensor:
        noise = (
            torch.randn(x[:2].shape, dtype=x.dtype, device=x.device, generator=self.generator)
            * self.cfg.noise_std
        )
        valid = (x[2] > 0).unsqueeze(0)
        x[:2] = torch.where(valid, x[:2] + noise, torch.zeros_like(x[:2]))
        return x

    def _joint_dropout(self, x: torch.Tensor) -> torch.Tensor:
        _, _, v, m = x.shape
        drop_mask = (
            torch.rand((1, 1, v, m), device=x.device, generator=self.generator)
            < self.cfg.joint_dropout_prob
        )
        return x.masked_fill(drop_mask, 0.0)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[0] != 3:
            raise ValueError(f'Expected tensor of shape (3, T, V, M), got {tuple(x.shape)}')

        out = x.clone()
        if self.cfg.flip_prob > 0.0 and self._rand_scalar() < self.cfg.flip_prob:
            out = self._horizontal_flip(out)
        if self.cfg.rotation_deg > 0.0:
            out = self._random_rotate(out)
        if self.cfg.scale_range != (1.0, 1.0):
            out = self._random_scale(out)
        if self.cfg.noise_std > 0.0:
            out = self._add_noise(out)
        if self.cfg.joint_dropout_prob > 0.0:
            out = self._joint_dropout(out)
        return out
