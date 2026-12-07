import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.dataset import DataConfig, SkeletonDataset, create_dataloaders
from src.pipeline.cache import INDEX_COLUMNS
from src.skeleton import NUM_CHANNELS, NUM_JOINTS

DEFAULT_CONFIG_PATH = Path('configs/stgcn_default.yaml')


def _make_cache(tmp_path: Path, fmt: str = 'npy') -> Path:
    cache_dir = tmp_path / 'cache'
    rows = []

    specs = [
        # (split, label, name, active_windows)
        ('train', 1, 'fight_a', [True, False]),  # 1 active, 1 empty window
        ('train', 0, 'nonfight_a', [True, True]),
        ('val', 1, 'fight_v', [False, True]),  # 1 empty, 1 active window
        ('test', 0, 'nonfight_t', [True]),
    ]

    for split, label, name, active_flags in specs:
        arr = np.zeros((len(active_flags), NUM_CHANNELS, 16, NUM_JOINTS, 2), dtype=np.float32)
        for idx, is_active in enumerate(active_flags):
            if is_active:
                arr[idx, :2, :, :, 0] = 0.25
                arr[idx, 2, :, :, 0] = 0.9

        rel_file = f'{split}/{label}/{name}.{fmt}'
        out_path = cache_dir / rel_file
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == 'npy':
            np.save(out_path, arr)
        else:
            torch.save(torch.from_numpy(arr), out_path)

        rows.append(
            {
                'path': rel_file,
                'split': split,
                'label': label,
                'relative_path': f'{split}/{name}.avi',
                'source_group': name,
                'n_windows': len(active_flags),
            }
        )

    with (cache_dir / 'index.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return cache_dir


@pytest.mark.parametrize('fmt', ['npy', 'pt'])
@pytest.mark.parametrize('preload', [True, False])
def test_dataset_loads_windows_and_metadata(tmp_path, fmt, preload):
    cache_dir = _make_cache(tmp_path, fmt=fmt)
    ds = SkeletonDataset(cache_dir, 'train', preload=preload, min_active_ratio=0.0)

    assert len(ds) == 4
    x, y, clip_id = ds[0]
    assert x.shape == (NUM_CHANNELS, 16, NUM_JOINTS, 2)
    assert x.dtype == torch.float32
    assert y.item() == pytest.approx(1.0)
    assert clip_id == 'train/fight_a.avi'


@pytest.mark.parametrize('preload', [True, False])
def test_dataset_filters_empty_windows(tmp_path, preload):
    cache_dir = _make_cache(tmp_path)
    ds = SkeletonDataset(cache_dir, 'train', preload=preload, min_active_ratio=0.01)
    assert len(ds) == 3  # 1 empty window from fight_a dropped


def test_transform_does_not_mutate_preloaded_cache(tmp_path):
    cache_dir = _make_cache(tmp_path)

    def zero_inplace(t: torch.Tensor) -> torch.Tensor:
        t.zero_()
        return t

    ds = SkeletonDataset(cache_dir, 'train', transform=zero_inplace, preload=True)
    x_first, _, _ = ds[0]
    assert torch.all(x_first == 0)

    ds.transform = None
    x_raw, _, _ = ds[0]
    assert x_raw[2].sum() > 0


def test_create_dataloaders_applies_filter_and_transform_only_to_train(tmp_path):
    cache_dir = _make_cache(tmp_path)
    cfg = DataConfig(cache_dir=str(cache_dir), batch_size=2, train_min_active_ratio=0.01)
    loaders = create_dataloaders(cfg, train_transform=lambda x: x + 10.0)

    assert len(loaders['train'].dataset) == 3  # type: ignore[arg-type]
    assert len(loaders['val'].dataset) == 2  # type: ignore[arg-type]
    assert len(loaders['test'].dataset) == 1  # type: ignore[arg-type]

    x_train, y_train, clip_ids = next(iter(loaders['train']))
    assert x_train.shape == (2, NUM_CHANNELS, 16, NUM_JOINTS, 2)
    assert y_train.shape == (2,)
    assert len(clip_ids) == 2
    assert x_train.mean() > 5.0

    x_val, _, _ = next(iter(loaders['val']))
    assert x_val.mean() < 1.0


def test_data_config_from_default_yaml():
    cfg = DataConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert cfg.batch_size == 32
    assert cfg.preload is True


def test_data_config_rejects_unknown_yaml_key(tmp_path):
    bad = tmp_path / 'bad.yaml'
    bad.write_text('data:\n  batch_sz: 16\n', encoding='utf-8')
    with pytest.raises(TypeError):
        DataConfig.from_yaml(bad)


def test_dataset_raises_on_missing_split(tmp_path):
    cache_dir = _make_cache(tmp_path)
    with pytest.raises(ValueError, match='No samples found'):
        SkeletonDataset(cache_dir, 'nonexistent')
