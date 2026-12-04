import numpy as np

from src.pipeline.interpolation import interpolate_track
from src.pipeline.normalization import normalize_track
from src.pipeline.settings import PipelineConfig
from src.pipeline.tracking import Tracks
from src.pipeline.windows import window_starts
from src.skeleton import NUM_CHANNELS, NUM_JOINTS


def prepare_tracks(tracks: Tracks, frame_size: tuple[int, int], cfg: PipelineConfig) -> Tracks:
    return {
        tid: normalize_track(interpolate_track(tr, cfg.max_gap), frame_size, cfg.normalization)
        for tid, tr in tracks.items()
    }


def select_persons(tracks: Tracks, start: int, end: int, max_persons: int) -> list[int]:
    scored = []
    for tid, tr in tracks.items():
        score = float(tr[start:end, :, 2].sum())
        if score > 0:
            scored.append((score, tid))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [tid for _, tid in scored[:max_persons]]


def build_window(tracks: Tracks, start: int, cfg: PipelineConfig) -> np.ndarray:
    t, m = cfg.window_t, cfg.max_persons
    window = np.zeros((NUM_CHANNELS, t, NUM_JOINTS, m), np.float32)
    for slot, tid in enumerate(select_persons(tracks, start, start + t, m)):
        part = tracks[tid][start : start + t]
        window[:, : len(part), :, slot] = part.transpose(2, 0, 1)
    return window


def clip_to_tensor(
    tracks: Tracks, n_frames: int, frame_size: tuple[int, int], cfg: PipelineConfig
) -> np.ndarray:
    prepared = prepare_tracks(tracks, frame_size, cfg)
    starts = window_starts(n_frames, cfg.window_t, cfg.window_stride) or [0]
    return np.stack([build_window(prepared, s, cfg) for s in starts]).astype(np.float32)
