from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from torch import nn

from src.models.graph import get_coco_graph
from src.skeleton import NUM_CHANNELS, NUM_JOINTS

DEFAULT_LAYERS: tuple[tuple[int, int], ...] = (
    (64, 1),
    (64, 1),
    (128, 2),
    (128, 1),
    (256, 2),
    (256, 1),
)


@dataclass(frozen=True)
class STGCNConfig:
    in_channels: int = NUM_CHANNELS
    num_joints: int = NUM_JOINTS
    num_classes: int = 1
    graph_strategy: str = 'spatial'
    layers: tuple[tuple[int, int], ...] = DEFAULT_LAYERS
    temporal_kernel: int = 9
    dropout: float = 0.3
    edge_importance: bool = True
    person_pooling: Literal['max', 'mean'] = 'max'

    def __post_init__(self) -> None:
        normalized_layers = tuple((int(ch), int(stride)) for ch, stride in self.layers)
        if not normalized_layers:
            raise ValueError('layers must contain at least one (out_channels, stride) pair')
        if any(ch <= 0 or stride <= 0 for ch, stride in normalized_layers):
            raise ValueError(f'Channel sizes and strides must be positive: {normalized_layers}')
        if self.temporal_kernel < 1 or self.temporal_kernel % 2 == 0:
            raise ValueError(
                f'temporal_kernel must be a positive odd int, got {self.temporal_kernel}'
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f'dropout must be in [0, 1), got {self.dropout}')
        if self.person_pooling not in ('max', 'mean'):
            raise ValueError(f'Unknown person_pooling: {self.person_pooling!r}')
        object.__setattr__(self, 'layers', normalized_layers)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'STGCNConfig':
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> 'STGCNConfig':
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a YAML mapping in {yaml_path}')
        section = raw.get('model', raw)
        if not isinstance(section, dict):
            raise ValueError(f'Expected "model" section to be a mapping in {yaml_path}')
        return cls.from_dict(section)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data['layers'] = [list(layer) for layer in self.layers]
        return data


class SpatialGraphConv(nn.Module):
    """Spatial graph convolution over K adjacency partitions."""

    def __init__(self, in_channels: int, out_channels: int, num_subsets: int) -> None:
        super().__init__()
        self.num_subsets = num_subsets
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels * num_subsets, kernel_size=1)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (N*M, C_in, T, V), adj: (K, V, V)
        n, _, t, v = x.shape
        x = self.conv(x).view(n, self.num_subsets, self.out_channels, t, v)
        return torch.einsum('nkctv,kvw->nctw', x, adj)


class STGCNBlock(nn.Module):
    """Spatio-temporal graph convolution block with residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_subsets: int,
        temporal_kernel: int = 9,
        stride: int = 1,
        dropout: float = 0.2,
        residual: bool = True,
    ) -> None:
        super().__init__()
        padding = (temporal_kernel - 1) // 2

        self.gcn = SpatialGraphConv(in_channels, out_channels, num_subsets)
        self.bn_spatial = nn.BatchNorm2d(out_channels)
        self.tcn = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(temporal_kernel, 1),
                stride=(stride, 1),
                padding=(padding, 0),
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )
        self.relu = nn.ReLU(inplace=True)

        self.residual: nn.Module | None
        if not residual:
            self.residual = None
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        res = 0 if self.residual is None else self.residual(x)
        x = self.relu(self.bn_spatial(self.gcn(x, adj)))
        x = self.tcn(x)
        return self.relu(x + res)


class STGCN(nn.Module):
    """Spatial-Temporal Graph Convolutional Network for skeleton-based action recognition."""

    adj: torch.Tensor

    def __init__(self, cfg: STGCNConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or STGCNConfig()
        adj = get_coco_graph(strategy=self.cfg.graph_strategy, normalize=True)
        num_subsets = adj.shape[0]
        self.register_buffer('adj', adj)

        self.data_bn = nn.BatchNorm1d(self.cfg.in_channels * self.cfg.num_joints)

        blocks: list[STGCNBlock] = []
        c_in = self.cfg.in_channels
        for idx, (c_out, stride) in enumerate(self.cfg.layers):
            blocks.append(
                STGCNBlock(
                    c_in,
                    c_out,
                    num_subsets=num_subsets,
                    temporal_kernel=self.cfg.temporal_kernel,
                    stride=stride,
                    dropout=self.cfg.dropout,
                    residual=idx > 0,
                )
            )
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)

        if self.cfg.edge_importance:
            self.edge_importance: nn.ParameterList | None = nn.ParameterList(
                [nn.Parameter(torch.ones_like(adj)) for _ in self.blocks]
            )
        else:
            self.edge_importance = None

        self.head = nn.Linear(c_in, self.cfg.num_classes)

    @classmethod
    def from_yaml(cls, path: str | Path) -> 'STGCN':
        return cls(STGCNConfig.from_yaml(path))

    def _pool_persons(self, feat: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        # feat: (N, M, C_out), active: (N, M) bool mask of non-empty person slots
        if self.cfg.person_pooling == 'max':
            any_active = active.any(dim=1)
            safe_mask = active.clone()
            safe_mask[~any_active, 0] = True
            masked = feat.masked_fill(~safe_mask.unsqueeze(-1), float('-inf'))
            return masked.amax(dim=1) * any_active.unsqueeze(-1).to(feat.dtype)

        weights = active.unsqueeze(-1).to(feat.dtype)
        denom = weights.sum(dim=1).clamp(min=1.0)
        return (feat * weights).sum(dim=1) / denom

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V, M)
        n, c, t, v, m = x.shape
        active = x.abs().sum(dim=(1, 2, 3)) > 0  # (N, M)

        # Normalize joint coordinates across time per person: (N*M, C*V, T)
        x = x.permute(0, 4, 1, 3, 2).contiguous().view(n * m, c * v, t)
        x = self.data_bn(x)
        x = x.view(n * m, c, v, t).permute(0, 1, 3, 2).contiguous()  # (N*M, C, T, V)

        for i, block in enumerate(self.blocks):
            eff_adj = (
                self.adj * self.edge_importance[i] if self.edge_importance is not None else self.adj
            )
            x = block(x, eff_adj)

        feat = x.mean(dim=(2, 3)).view(n, m, -1)
        pooled = self._pool_persons(feat, active)
        return self.head(pooled)
