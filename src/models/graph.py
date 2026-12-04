from collections import deque

import numpy as np
import torch

from src.skeleton import COCO_EDGES, NUM_JOINTS, TORSO_CORE

GRAPH_STRATEGIES = ('uniform', 'spatial')


def build_adjacency(
    num_nodes: int = NUM_JOINTS, edges: tuple[tuple[int, int], ...] = COCO_EDGES
) -> np.ndarray:
    """Build symmetric binary adjacency matrix with self-loops: shape (V, V)"""
    adj = np.eye(num_nodes, dtype=np.float32)
    for u, v in edges:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


def _hop_distances_to_core(adj: np.ndarray, core: tuple[int, ...] = TORSO_CORE) -> np.ndarray:
    """Shortest distance from every node to the torso core set."""
    n = adj.shape[0]
    dist = np.full(n, -1, dtype=np.int32)
    queue: deque[int] = deque()
    for node in core:
        dist[node] = 0
        queue.append(node)

    while queue:
        curr = queue.popleft()
        for nxt in np.flatnonzero(adj[curr] > 0):
            if dist[nxt] == -1:
                dist[nxt] = dist[curr] + 1
                queue.append(int(nxt))

    if (dist < 0).any():
        raise ValueError('Skeleton graph is disconnected')
    return dist


def _normalize_columns(adj: np.ndarray) -> np.ndarray:
    """Normalize incoming edges per column (A @ D^-1), safe for zero-degree columns."""
    degree = adj.sum(axis=0)
    inv_deg = np.where(degree > 0, 1.0 / np.maximum(degree, 1e-12), 0.0).astype(np.float32)
    return adj * inv_deg


def get_coco_graph(strategy: str = 'spatial', normalize: bool = True) -> torch.Tensor:
    """Return partitioned graph tensor A of shape (K, V, V) for ST-GCN."""
    if strategy not in GRAPH_STRATEGIES:
        raise ValueError(
            f'Unknown graph strategy: {strategy!r}. Expected one of {GRAPH_STRATEGIES}'
        )

    adj = build_adjacency()

    if strategy == 'uniform':
        part = _normalize_columns(adj) if normalize else adj
        return torch.from_numpy(part[None, ...])

    dist = _hop_distances_to_core(adj)
    a_root = np.zeros_like(adj)
    a_centripetal = np.zeros_like(adj)
    a_centrifugal = np.zeros_like(adj)

    for i in range(NUM_JOINTS):
        for j in np.flatnonzero(adj[i] > 0):
            if dist[j] == dist[i]:
                a_root[i, j] = 1.0
            elif dist[j] < dist[i]:
                a_centripetal[i, j] = 1.0
            else:
                a_centrifugal[i, j] = 1.0

    partitions = [a_root, a_centripetal, a_centrifugal]
    if normalize:
        partitions = [_normalize_columns(p) for p in partitions]

    return torch.from_numpy(np.stack(partitions, axis=0))
