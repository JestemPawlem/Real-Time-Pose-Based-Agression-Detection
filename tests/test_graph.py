import numpy as np
import pytest
import torch

from src.models.graph import build_adjacency, get_coco_graph
from src.skeleton import NUM_JOINTS


def test_adjacency_is_symmetric_with_self_loops():
    adj = build_adjacency()
    assert adj.shape == (NUM_JOINTS, NUM_JOINTS)
    assert np.array_equal(adj, adj.T)
    assert np.all(np.diag(adj) == 1.0)


def test_spatial_graph_partitions_cover_full_adjacency():
    raw_partitions = get_coco_graph(strategy='spatial', normalize=False).numpy()
    assert raw_partitions.shape == (3, NUM_JOINTS, NUM_JOINTS)
    assert np.array_equal(raw_partitions.sum(axis=0), build_adjacency())


def test_spatial_graph_is_left_right_symmetric():
    a = get_coco_graph(strategy='spatial', normalize=True)
    left_right_pairs = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
    for left, right in left_right_pairs:
        # Both sides must have identical self-loop, centripetal, and centrifugal weights
        assert torch.allclose(a[:, left, left], a[:, right, right])
        assert torch.allclose(a[:, left].sum(dim=-1), a[:, right].sum(dim=-1))


def test_normalized_columns_sum_to_one_or_zero():
    a = get_coco_graph(strategy='spatial', normalize=True).numpy()
    assert a.dtype == np.float32
    assert not np.isnan(a).any()
    col_sums = a.sum(axis=1)
    assert np.all((np.isclose(col_sums, 1.0)) | (np.isclose(col_sums, 0.0)))


def test_uniform_graph_shape():
    a = get_coco_graph(strategy='uniform', normalize=True)
    assert a.shape == (1, NUM_JOINTS, NUM_JOINTS)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        get_coco_graph(strategy='invalid')
