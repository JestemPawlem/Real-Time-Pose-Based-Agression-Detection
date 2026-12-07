import csv
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

Transform = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class DataConfig:
    cache_dir: str = 'data/processed/skeletons'
    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = True
    preload: bool = True
    train_min_active_ratio: float = 0.01

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f'batch_size must be positive, got {self.batch_size}')
        if self.num_workers < 0:
            raise ValueError(f'num_workers must be >= 0, got {self.num_workers}')
        if not 0.0 <= self.train_min_active_ratio <= 1.0:
            raise ValueError(
                f'train_min_active_ratio must be in [0, 1], got {self.train_min_active_ratio}'
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'DataConfig':
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: Path | str) -> 'DataConfig':
        raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a YAML mapping in {path}')
        section = raw.get('data', raw)
        if not isinstance(section, dict):
            raise ValueError(f'Expected "data" section to be a mapping in {path}')
        return cls.from_dict(section)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WindowSample:
    clip_idx: int
    window_idx: int
    file_path: Path
    label: float
    clip_id: str


def _load_clip(path: Path, mmap: bool = False) -> np.ndarray:
    if path.suffix == '.npy':
        return np.load(path, mmap_mode='r' if mmap else None)
    if path.suffix == '.pt':
        return torch.load(path, map_location='cpu', weights_only=True).numpy()
    raise ValueError(f'Unsupported cache file format: {path.suffix}')


class SkeletonDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """Window-level PyTorch Dataset backed by the precomputed skeleton cache."""

    def __init__(
        self,
        cache_dir: Path | str,
        split: str,
        *,
        transform: Transform | None = None,
        preload: bool = True,
        min_active_ratio: float = 0.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.transform = transform
        self.preload = preload
        self.min_active_ratio = min_active_ratio

        index_path = self.cache_dir / 'index.csv'
        if not index_path.exists():
            raise FileNotFoundError(f'Cache index not found: {index_path}')

        self._clips: list[np.ndarray] | None = [] if preload else None
        self.samples: list[WindowSample] = []

        with index_path.open(encoding='utf-8', newline='') as f:
            rows = [row for row in csv.DictReader(f) if row['split'] == split]

        for clip_idx, row in enumerate(rows):
            file_path = self.cache_dir / row['path']
            label = float(row['label'])
            clip_id = row['relative_path']

            if preload or min_active_ratio > 0.0:
                clip = _load_clip(file_path, mmap=not preload)
                n_windows = int(clip.shape[0])
                if self._clips is not None:
                    self._clips.append(np.asarray(clip, dtype=np.float32))
            else:
                clip = None
                n_windows = int(row['n_windows'])

            for w_idx in range(n_windows):
                if min_active_ratio > 0.0 and clip is not None:
                    active_ratio = float((clip[w_idx, 2] > 0).mean())
                    if active_ratio < min_active_ratio:
                        continue
                self.samples.append(
                    WindowSample(
                        clip_idx=clip_idx,
                        window_idx=w_idx,
                        file_path=file_path,
                        label=label,
                        clip_id=clip_id,
                    )
                )

        if not self.samples:
            raise ValueError(
                f'No samples found for split={split!r} in {self.cache_dir} '
                f'(min_active_ratio={min_active_ratio})'
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[idx]
        if self._clips is not None:
            window = self._clips[sample.clip_idx][sample.window_idx]
        else:
            window = _load_clip(sample.file_path, mmap=True)[sample.window_idx]

        # Copy ensures a writable tensor and protects the preloaded cache from in-place transforms
        x = torch.from_numpy(np.array(window, dtype=np.float32, copy=True))
        if self.transform is not None:
            x = self.transform(x)
        y = torch.tensor(sample.label, dtype=torch.float32)
        return x, y, sample.clip_id


def create_dataloaders(
    cfg: DataConfig,
    *,
    train_transform: Transform | None = None,
    splits: tuple[str, ...] = ('train', 'val', 'test'),
) -> dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor, str]]]:
    """Build DataLoaders for the requested dataset splits."""
    use_pin_memory = cfg.pin_memory and torch.cuda.is_available()
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor, str]]] = {}

    for split in splits:
        is_train = split == 'train'
        dataset = SkeletonDataset(
            cfg.cache_dir,
            split,
            transform=train_transform if is_train else None,
            preload=cfg.preload,
            min_active_ratio=cfg.train_min_active_ratio if is_train else 0.0,
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=is_train,
            num_workers=cfg.num_workers,
            pin_memory=use_pin_memory,
        )

    return loaders
