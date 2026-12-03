import argparse
from pathlib import Path

from src.config import RAW_DATA_DIR, SKELETON_CACHE_DIR, SPLIT_MANIFEST_PATH
from src.pipeline.cache import build_cache, load_manifest
from src.pipeline.pose import load_pose_model
from src.pipeline.settings import PipelineConfig
from src.utils import get_logger

logger = get_logger(__name__)


def parse_device(value: str | None) -> str | int | None:
    if value is None:
        return None
    return int(value) if value.isdigit() else value


def main() -> None:
    parser = argparse.ArgumentParser(description='Build (N, C, T, V, M) skeleton tensor cache.')
    parser.add_argument('--manifest', type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument('--raw-dir', type=Path, default=RAW_DATA_DIR)
    parser.add_argument('--out', type=Path, default=SKELETON_CACHE_DIR)
    parser.add_argument(
        '--weights', type=str, default=None, help='default: weights/yolov8n-pose.pt'
    )
    parser.add_argument('--device', type=str, default=None, help="e.g. 0 or 'cpu'")
    parser.add_argument('--splits', nargs='+', default=None, help='e.g. train val')
    parser.add_argument('--limit', type=int, default=None, help='process only the first N clips')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    cfg = PipelineConfig(device=parse_device(args.device))
    if args.weights:
        cfg.weights = args.weights

    items = load_manifest(args.manifest, args.raw_dir, args.splits)
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit('No clips selected - check --manifest and --splits.')
    logger.info('Clips to process: %d', len(items))

    model = load_pose_model(cfg)
    build_cache(items, model, cfg, args.out, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
