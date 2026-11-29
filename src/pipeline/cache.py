import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.pipeline.settings import PipelineConfig
from src.pipeline.tensor import clip_to_tensor
from src.pipeline.tracking import track_video
from src.utils import get_logger
from src.utils.video import get_video_metadata

logger = get_logger(__name__)

LABEL_TO_INT = {'NonFight': 0, 'Fight': 1}
INDEX_COLUMNS = ['path', 'split', 'label', 'relative_path', 'source_group', 'n_windows']


@dataclass(frozen=True, slots=True)
class ClipItem:
    video: Path
    relative_path: str
    split: str
    label: int
    source_group: str


def load_manifest(
    manifest_path: Path, raw_dir: Path, splits: list[str] | None = None
) -> list[ClipItem]:
    """Read the split manifest (src/data/split_dataset.py) into clip items."""
    df = pd.read_csv(manifest_path)
    if splits:
        df = df[df['split'].isin(splits)]
    unknown = set(df['label']) - set(LABEL_TO_INT)
    if unknown:
        raise ValueError(f'Unknown labels in manifest: {sorted(unknown)}')
    return [
        ClipItem(
            video=raw_dir / row.relative_path,
            relative_path=row.relative_path,
            split=row.split,
            label=LABEL_TO_INT[row.label],
            source_group=row.source_group,
        )
        for row in df.itertuples(index=False)
    ]


def output_path(cache_dir: Path, item: ClipItem, fmt: str) -> Path:
    return cache_dir / item.split / str(item.label) / f'{Path(item.relative_path).stem}.{fmt}'


def save_tensor(path: Path, tensor: np.ndarray, fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == 'npy':
        np.save(path, tensor)
    elif fmt == 'pt':
        import torch

        torch.save(torch.from_numpy(tensor), path)
    else:
        raise ValueError(f'Unknown cache format: {fmt}')


def check_config(cache_dir: Path, cfg: PipelineConfig, overwrite: bool) -> None:
    """Refuse to mix files built with different settings in one cache directory."""
    cfg_file = cache_dir / 'config.json'
    current = cfg.to_dict()
    current.pop('device')  # the device does not change the result
    current['weights'] = Path(current['weights']).name  # same model on every machine
    if cfg_file.exists() and not overwrite:
        previous = json.loads(cfg_file.read_text(encoding='utf-8'))
        if previous != current:
            raise RuntimeError(
                f'Cache in {cache_dir} was built with different settings. '
                'Use another --out directory or --overwrite.'
            )
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps(current, indent=2), encoding='utf-8')


def build_cache(
    items: list[ClipItem],
    model,
    cfg: PipelineConfig,
    cache_dir: Path,
    overwrite: bool = False,
) -> Path:
    """Compute tensors for all clips. Existing files are skipped, so a run can be resumed."""
    from tqdm import tqdm

    check_config(cache_dir, cfg, overwrite)
    seen: set[Path] = set()
    rows: list[dict] = []
    skipped = 0

    for item in tqdm(items, desc='Skeleton cache', unit='clip'):
        path = output_path(cache_dir, item, cfg.cache_format)
        if path in seen:
            raise ValueError(f'Two clips map to the same cache file: {path}')
        seen.add(path)

        if path.exists() and not overwrite:
            n_windows = (
                int(np.load(path, mmap_mode='r').shape[0]) if cfg.cache_format == 'npy' else None
            )
        else:
            if get_video_metadata(item.video) is None:
                logger.warning('Skipping unreadable video: %s', item.video)
                skipped += 1
                continue
            try:
                tracks, frame_size, n_frames = track_video(model, item.video, cfg)
                tensor = clip_to_tensor(tracks, n_frames, frame_size, cfg)
            except Exception:
                logger.exception('Failed to process %s, skipping', item.video)
                skipped += 1
                continue
            save_tensor(path, tensor, cfg.cache_format)
            n_windows = tensor.shape[0]

        rows.append(
            {
                'path': path.relative_to(cache_dir).as_posix(),
                'split': item.split,
                'label': item.label,
                'relative_path': item.relative_path,
                'source_group': item.source_group,
                'n_windows': n_windows,
            }
        )

    index_file = cache_dir / 'index.csv'
    with index_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    logger.info('Cached %d clips (%d skipped) -> %s', len(rows), skipped, index_file)
    return index_file
