def window_starts(n_frames: int, window_t: int, stride: int) -> list[int]:
    if window_t < 1 or stride < 1:
        raise ValueError(f'window_t and stride must be >= 1, got {window_t}, {stride}')
    if n_frames <= 0:
        return []
    if n_frames <= window_t:
        return [0]
    starts = list(range(0, n_frames - window_t + 1, stride))
    last = n_frames - window_t
    if starts[-1] != last:
        starts.append(last)
    return starts
