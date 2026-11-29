from itertools import pairwise

import numpy as np


def interpolate_track(track: np.ndarray, max_gap: int) -> np.ndarray:
    out = track.copy()
    observed = np.flatnonzero(~np.isnan(out[:, 0, 0]))

    for a, b in pairwise(observed):
        gap = b - a - 1
        if not 0 < gap <= max_gap:
            continue
        missing = (out[a, :, 2] == 0) | (out[b, :, 2] == 0)
        for step in range(1, gap + 1):
            w = step / (gap + 1)
            frame = (1 - w) * out[a] + w * out[b]
            frame[missing] = 0.0
            out[a + step] = frame

    return np.nan_to_num(out, nan=0.0)
