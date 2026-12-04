import numpy as np

from src.pipeline.settings import PipelineConfig
from src.skeleton import NUM_JOINTS
from src.utils import get_logger

logger = get_logger(__name__)


def load_pose_model(cfg: PipelineConfig):
    from ultralytics import YOLO

    model = YOLO(cfg.weights)
    if model.task != 'pose':
        raise ValueError(f'{cfg.weights} is not a pose model (task={model.task})')
    logger.info('Loaded pose model: %s', cfg.weights)
    return model


def result_to_arrays(result) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return np.zeros((0, NUM_JOINTS, 3), np.float32), np.zeros(0, np.float32), None

    kpts = result.keypoints.data.cpu().numpy().astype(np.float32)
    if kpts.shape[-1] == 2:
        kpts = np.concatenate([kpts, np.ones((*kpts.shape[:-1], 1), np.float32)], axis=-1)
    box_conf = result.boxes.conf.cpu().numpy().astype(np.float32)
    ids = result.boxes.id
    track_ids = ids.int().cpu().numpy() if ids is not None else None
    return kpts, box_conf, track_ids


def filter_by_confidence(
    kpts: np.ndarray,
    box_conf: np.ndarray,
    cfg: PipelineConfig,
    track_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    keep = box_conf >= cfg.det_conf
    kpts = kpts[keep].copy()
    box_conf = box_conf[keep]
    if track_ids is not None:
        track_ids = track_ids[keep]

    kpts[kpts[..., 2] < cfg.kpt_conf] = 0.0
    return kpts, box_conf, track_ids


def detect_frame(model, frame: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, np.ndarray]:
    result = model.predict(
        frame, conf=cfg.det_conf, imgsz=cfg.imgsz, device=cfg.device, verbose=False
    )[0]
    kpts, box_conf, _ = result_to_arrays(result)
    kpts, box_conf, _ = filter_by_confidence(kpts, box_conf, cfg)
    return kpts, box_conf
