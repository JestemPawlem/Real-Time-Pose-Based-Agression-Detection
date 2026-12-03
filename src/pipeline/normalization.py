import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
NORMALIZATION_MODES = ('image', 'isotropic', 'center_hips')


def normalize_track(
    track: np.ndarray, frame_size: tuple[int, int], mode: str = 'image'
) -> np.ndarray:
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f'Unknown normalization mode: {mode}')

    out = track.astype(np.float32, copy=True)
    valid = out[..., 2] > 0

    if mode == 'image':
        w, h = frame_size
        out[..., 0] = np.where(valid, out[..., 0] / w - 0.5, 0.0)
        out[..., 1] = np.where(valid, out[..., 1] / h - 0.5, 0.0)
        return out

    if mode == 'isotropic':
        w, h = frame_size
        scale = max(float(max(w, h)), 1.0)
        out[..., 0] = np.where(valid, (out[..., 0] - w / 2) / scale, 0.0)
        out[..., 1] = np.where(valid, (out[..., 1] - h / 2) / scale, 0.0)
        return out

    hips_ok = valid[:, L_HIP] & valid[:, R_HIP]
    if not hips_ok.any():
        return normalize_track(track, frame_size, 'image')

    hip_mid = (out[:, L_HIP, :2] + out[:, R_HIP, :2]) / 2
    center = np.median(hip_mid[hips_ok], axis=0)

    both = hips_ok & valid[:, L_SHOULDER] & valid[:, R_SHOULDER]
    if both.any():
        sh_mid = (out[:, L_SHOULDER, :2] + out[:, R_SHOULDER, :2]) / 2
        scale = float(np.median(np.linalg.norm(sh_mid[both] - hip_mid[both], axis=1)))
    else:
        scale = float(max(frame_size)) / 4
    scale = max(scale, 1e-3)

    out[..., :2] = np.where(valid[..., None], (out[..., :2] - center) / scale, 0.0)
    return out
