from pathlib import Path

import numpy as np

from src.pipeline.pose import filter_by_confidence, result_to_arrays
from src.pipeline.settings import PipelineConfig
from src.skeleton import NUM_JOINTS
from src.utils import get_logger

logger = get_logger(__name__)

Tracks = dict[int, np.ndarray]


def track_video(
    model, video_path: Path, cfg: PipelineConfig
) -> tuple[Tracks, tuple[int, int], int]:
    per_id: dict[int, dict[int, np.ndarray]] = {}
    frame_size: tuple[int, int] | None = None
    n_frames = 0

    results = model.track(
        source=str(video_path),
        stream=True,
        tracker=cfg.tracker,
        conf=cfg.det_conf,
        imgsz=cfg.imgsz,
        device=cfg.device,
        verbose=False,
    )
    for frame_idx, result in enumerate(results):
        n_frames = frame_idx + 1
        if frame_size is None:
            h, w = result.orig_shape
            frame_size = (w, h)

        kpts, box_conf, ids = result_to_arrays(result)
        if ids is None:
            continue
        kpts, _, ids = filter_by_confidence(kpts, box_conf, cfg, ids)
        if ids is None:
            continue
        for tid, k in zip(ids.tolist(), kpts, strict=True):
            per_id.setdefault(tid, {})[frame_idx] = k

    tracks: Tracks = {}
    for tid, frames in per_id.items():
        if len(frames) < cfg.min_track_frames:
            continue
        arr = np.full((n_frames, NUM_JOINTS, 3), np.nan, np.float32)
        for f, k in frames.items():
            arr[f] = k
        tracks[tid] = arr

    logger.debug('%s: %d frames, %d tracks', Path(video_path).name, n_frames, len(tracks))
    return tracks, frame_size or (0, 0), n_frames
