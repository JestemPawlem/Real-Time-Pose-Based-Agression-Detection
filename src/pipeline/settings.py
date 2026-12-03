from dataclasses import asdict, dataclass, field

from src.config import POSE_WEIGHTS_PATH

NUM_JOINTS = 17  # V - COCO keypoints
NUM_CHANNELS = 3  # C - x, y, confidence


@dataclass(kw_only=True)
class PipelineConfig:
    weights: str = field(default_factory=lambda: str(POSE_WEIGHTS_PATH))
    device: str | int | None = None
    imgsz: int = 640

    det_conf: float = 0.5
    kpt_conf: float = 0.3
    tracker: str = 'bytetrack.yaml'
    min_track_frames: int = 5
    max_gap: int = 10
    normalization: str = 'isotropic'
    window_t: int = 64
    window_stride: int = 32
    max_persons: int = 2
    cache_format: str = 'npy'

    def to_dict(self) -> dict:
        return asdict(self)
