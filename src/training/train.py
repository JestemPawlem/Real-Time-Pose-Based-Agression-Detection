import argparse
import math
import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import wandb
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.data.augmentations import AugmentConfig, SkeletonAugment
from src.data.dataset import DataConfig, create_dataloaders
from src.models.stgcn import STGCN, STGCNConfig
from src.training.loss import LossConfig, build_loss
from src.training.metrics import (
    aggregate_clip_predictions,
    compute_classification_metrics,
    find_best_threshold,
)
from src.training.scheduler import SchedulerConfig, build_scheduler
from src.utils import get_logger

logger = get_logger(__name__)

MonitorMetric = Literal['clip_auc', 'clip_f1', 'clip_acc']


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip: float | None = 1.0
    amp: bool = True
    early_stopping_patience: int | None = 12
    monitor_metric: MonitorMetric = 'clip_auc'
    seed: int = 42
    output_dir: str = 'runs'

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f'epochs must be positive, got {self.epochs}')
        if self.lr <= 0.0:
            raise ValueError(f'lr must be positive, got {self.lr}')
        if self.weight_decay < 0.0:
            raise ValueError(f'weight_decay must be >= 0, got {self.weight_decay}')
        if self.grad_clip is not None and self.grad_clip <= 0.0:
            raise ValueError(f'grad_clip must be > 0 or None, got {self.grad_clip}')
        if self.early_stopping_patience is not None and self.early_stopping_patience <= 0:
            raise ValueError(
                f'early_stopping_patience must be > 0 or None, got {self.early_stopping_patience}'
            )
        if self.monitor_metric not in ('clip_auc', 'clip_f1', 'clip_acc'):
            raise ValueError(f'Unknown monitor_metric: {self.monitor_metric!r}')


@dataclass(frozen=True)
class WandbConfig:
    enabled: bool = True
    project: str = 'aggression-detection'
    entity: str | None = None
    run_name: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, 'tags', tuple(self.tags))


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    model: STGCNConfig = field(default_factory=STGCNConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> 'ExperimentConfig':
        raw = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a YAML mapping in {path}')

        known = {'data', 'augment', 'model', 'loss', 'scheduler', 'train', 'wandb'}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f'Unknown top-level config sections in {path}: {sorted(unknown)}')

        return cls(
            data=DataConfig.from_dict(raw.get('data', {})),
            augment=AugmentConfig.from_dict(raw.get('augment', {})),
            model=STGCNConfig.from_dict(raw.get('model', {})),
            loss=LossConfig.from_dict(raw.get('loss', {})),
            scheduler=SchedulerConfig.from_dict(raw.get('scheduler', {})),
            train=TrainConfig(**raw.get('train', {})),
            wandb=WandbConfig(**raw.get('wandb', {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'data': self.data.to_dict(),
            'augment': self.augment.to_dict(),
            'model': self.model.to_dict(),
            'loss': self.loss.to_dict(),
            'scheduler': self.scheduler.to_dict(),
            'train': asdict(self.train),
            'wandb': {**asdict(self.wandb), 'tags': list(self.wandb.tags)},
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(device_str: str | None = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    use_amp: bool,
    grad_clip: float | None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x).squeeze(-1)
            loss = criterion(logits, y)

        scaler.scale(loss).backward()
        if grad_clip is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        batch_size = x.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        all_targets.append(y.detach().cpu().numpy())
        all_probs.append(torch.sigmoid(logits.detach().float()).cpu().numpy())

    metrics = compute_classification_metrics(
        np.concatenate(all_targets),
        np.concatenate(all_probs),
    )
    metrics['loss'] = total_loss / max(total_samples, 1)
    return metrics


@torch.no_grad()
def _collect_predictions(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
) -> tuple[float, np.ndarray, np.ndarray, list[str]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_clip_ids: list[str] = []

    for x, y, clip_ids in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x).squeeze(-1)
            loss = criterion(logits, y)

        batch_size = x.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        all_targets.append(y.cpu().numpy())
        all_probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        all_clip_ids.extend(clip_ids)

    avg_loss = total_loss / max(total_samples, 1)
    return avg_loss, np.concatenate(all_targets), np.concatenate(all_probs), all_clip_ids


def evaluate(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, str]],
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
    threshold: float = 0.5,
) -> dict[str, float]:
    avg_loss, targets, probs, clip_ids = _collect_predictions(
        model, loader, criterion, device, use_amp=use_amp
    )
    metrics = compute_classification_metrics(
        targets,
        probs,
        clip_ids=clip_ids,
        threshold=threshold,
    )
    metrics['loss'] = avg_loss
    return metrics


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    cfg: ExperimentConfig,
    epoch: int,
    metrics: dict[str, float],
    threshold: float = 0.5,
) -> None:
    torch.save(
        {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'config': cfg.to_dict(),
            'val_metrics': metrics,
            'threshold': threshold,
        },
        path,
    )


def run_training(cfg: ExperimentConfig, device_str: str | None = None) -> dict[str, Any]:
    seed_everything(cfg.train.seed)
    device = _select_device(device_str)
    use_amp = cfg.train.amp and device.type == 'cuda'

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_label = cfg.wandb.run_name or f'stgcn_{timestamp}'
    run_dir = Path(cfg.train.output_dir) / run_label
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'config.yaml').write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False),
        encoding='utf-8',
    )

    wb_run = None
    if cfg.wandb.enabled:
        wb_run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=run_label,
            tags=list(cfg.wandb.tags),
            config=cfg.to_dict(),
        )

    try:
        loaders = create_dataloaders(
            cfg.data,
            train_transform=SkeletonAugment(cfg.augment),
            splits=('train', 'val', 'test'),
        )
        model = STGCN(cfg.model).to(device)
        criterion = build_loss(cfg.loss).to(device)
        optimizer = AdamW(
            model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        scheduler = build_scheduler(optimizer, cfg.scheduler, total_epochs=cfg.train.epochs)
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(
            'Starting %s on %s (amp=%s, params=%d, train=%d, val=%d, test=%d)',
            run_label,
            device,
            use_amp,
            n_params,
            len(loaders['train'].dataset),  # type: ignore[arg-type]
            len(loaders['val'].dataset),  # type: ignore[arg-type]
            len(loaders['test'].dataset),  # type: ignore[arg-type]
        )

        best_score = float('-inf')
        best_epoch = 0
        epochs_no_improve = 0
        best_ckpt = run_dir / 'best.pt'
        last_val_metrics: dict[str, float] = {}

        for epoch in range(1, cfg.train.epochs + 1):
            current_lr = optimizer.param_groups[0]['lr']
            train_metrics = train_one_epoch(
                model,
                loaders['train'],
                criterion,
                optimizer,
                scaler,
                device,
                use_amp=use_amp,
                grad_clip=cfg.train.grad_clip,
            )
            val_metrics = evaluate(model, loaders['val'], criterion, device, use_amp=use_amp)
            last_val_metrics = val_metrics

            if isinstance(scheduler, ReduceLROnPlateau):
                step_metric = (
                    val_metrics['loss']
                    if cfg.scheduler.mode == 'min'
                    else val_metrics[cfg.train.monitor_metric]
                )
                scheduler.step(step_metric)
            elif scheduler is not None:
                scheduler.step()

            score = val_metrics[cfg.train.monitor_metric]
            if math.isnan(score):
                score = val_metrics['clip_f1']

            if score > best_score:
                best_score = score
                best_epoch = epoch
                epochs_no_improve = 0
                _save_checkpoint(best_ckpt, model, cfg, epoch, val_metrics)
            else:
                epochs_no_improve += 1

            logger.info(
                'Epoch %02d/%02d | lr=%.2e | train_loss=%.4f acc=%.3f | '
                'val_loss=%.4f clip_acc=%.3f clip_f1=%.3f clip_auc=%.3f',
                epoch,
                cfg.train.epochs,
                current_lr,
                train_metrics['loss'],
                train_metrics['window_acc'],
                val_metrics['loss'],
                val_metrics['clip_acc'],
                val_metrics['clip_f1'],
                val_metrics['clip_auc'],
            )

            if wb_run is not None:
                log_payload = {'epoch': epoch, 'lr': current_lr}
                log_payload.update({f'train/{k}': v for k, v in train_metrics.items()})
                log_payload.update({f'val/{k}': v for k, v in val_metrics.items()})
                wb_run.log(log_payload, step=epoch)

            if (
                cfg.train.early_stopping_patience is not None
                and epochs_no_improve >= cfg.train.early_stopping_patience
            ):
                logger.info(
                    'Early stopping at epoch %d (best %s=%.4f at epoch %d)',
                    epoch,
                    cfg.train.monitor_metric,
                    best_score,
                    best_epoch,
                )
                break

        _save_checkpoint(run_dir / 'last.pt', model, cfg, epoch, last_val_metrics)

        # Load best checkpoint, tune decision threshold on val, then evaluate on test
        best_threshold = 0.5
        if best_ckpt.exists():
            ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
            model.load_state_dict(ckpt['model_state_dict'])

            val_loss, val_targets, val_probs, val_clip_ids = _collect_predictions(
                model, loaders['val'], criterion, device, use_amp=use_amp
            )
            val_clip_y, val_clip_p = aggregate_clip_predictions(
                val_targets, val_probs, val_clip_ids
            )
            best_threshold = find_best_threshold(val_clip_y, val_clip_p)

            tuned_val_metrics = compute_classification_metrics(
                val_targets, val_probs, clip_ids=val_clip_ids, threshold=best_threshold
            )
            tuned_val_metrics['loss'] = val_loss
            ckpt['threshold'] = best_threshold
            ckpt['val_metrics'] = tuned_val_metrics
            torch.save(ckpt, best_ckpt)

            logger.info(
                'Tuned threshold on val (best epoch %d): thr=%.2f | '
                'val clip_acc=%.3f clip_f1=%.3f clip_auc=%.3f',
                best_epoch,
                best_threshold,
                tuned_val_metrics['clip_acc'],
                tuned_val_metrics['clip_f1'],
                tuned_val_metrics['clip_auc'],
            )

        test_metrics = evaluate(
            model,
            loaders['test'],
            criterion,
            device,
            use_amp=use_amp,
            threshold=best_threshold,
        )

        logger.info(
            'Test (best epoch %d, thr=%.2f) | loss=%.4f clip_acc=%.3f clip_f1=%.3f clip_auc=%.3f',
            best_epoch,
            best_threshold,
            test_metrics['loss'],
            test_metrics['clip_acc'],
            test_metrics['clip_f1'],
            test_metrics['clip_auc'],
        )
        if wb_run is not None:
            wb_run.summary['best_epoch'] = best_epoch
            wb_run.summary['best_threshold'] = best_threshold
            wb_run.summary[f'best_val/{cfg.train.monitor_metric}'] = best_score
            for k, v in test_metrics.items():
                wb_run.summary[f'test/{k}'] = v

        return {
            'run_dir': run_dir,
            'best_checkpoint': best_ckpt,
            'best_epoch': best_epoch,
            'best_score': best_score,
            'best_threshold': best_threshold,
            'test_metrics': test_metrics,
        }
    finally:
        if wb_run is not None:
            wb_run.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train ST-GCN aggression classifier')
    parser.add_argument(
        '--config',
        type=Path,
        default=Path('configs/stgcn_default.yaml'),
        help='Path to experiment YAML config',
    )
    parser.add_argument('--epochs', type=int, default=None, help='Override train.epochs')
    parser.add_argument('--device', type=str, default=None, help='Override device (cuda / cpu)')
    parser.add_argument('--run-name', type=str, default=None, help='Override run / W&B name')
    parser.add_argument('--no-wandb', action='store_true', help='Disable Weights & Biases logging')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)

    train_dict = asdict(cfg.train)
    if args.epochs is not None:
        train_dict['epochs'] = args.epochs

    wandb_dict = asdict(cfg.wandb)
    if args.no_wandb:
        wandb_dict['enabled'] = False
    if args.run_name is not None:
        wandb_dict['run_name'] = args.run_name

    cfg = ExperimentConfig(
        data=cfg.data,
        augment=cfg.augment,
        model=cfg.model,
        loss=cfg.loss,
        scheduler=cfg.scheduler,
        train=TrainConfig(**train_dict),
        wandb=WandbConfig(**wandb_dict),
    )
    run_training(cfg, device_str=args.device)


if __name__ == '__main__':
    main()
