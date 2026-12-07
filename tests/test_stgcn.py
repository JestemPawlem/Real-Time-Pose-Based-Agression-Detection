from pathlib import Path

import pytest
import torch

from src.models.stgcn import STGCN, STGCNConfig
from src.skeleton import NUM_CHANNELS, NUM_JOINTS

DEFAULT_CONFIG_PATH = Path('configs/stgcn_default.yaml')


def test_stgcn_forward_shape_and_gradients():
    model = STGCN()
    x = torch.randn(4, NUM_CHANNELS, 64, NUM_JOINTS, 2)
    out = model(x)
    assert out.shape == (4, 1)
    assert not torch.isnan(out).any()

    out.sum().backward()
    assert model.head.weight.grad is not None
    assert model.edge_importance is not None
    assert model.edge_importance[0].grad is not None


@pytest.mark.parametrize('pooling', ['max', 'mean'])
def test_stgcn_ignores_empty_person_slots(pooling):
    model = STGCN(STGCNConfig(person_pooling=pooling)).eval()
    x_one = torch.randn(2, NUM_CHANNELS, 64, NUM_JOINTS, 1)
    x_padded = torch.cat([x_one, torch.zeros_like(x_one)], dim=-1)

    with torch.no_grad():
        out_one = model(x_one)
        out_padded = model(x_padded)

    assert torch.allclose(out_one, out_padded, atol=1e-6)


@pytest.mark.parametrize('pooling', ['max', 'mean'])
def test_stgcn_handles_all_zero_clip_without_nans(pooling):
    model = STGCN(STGCNConfig(person_pooling=pooling))
    x = torch.zeros(2, NUM_CHANNELS, 32, NUM_JOINTS, 2)
    out = model(x)
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert model.head.weight.grad is not None
    assert torch.isfinite(model.head.weight.grad).all()


def test_stgcn_loads_from_default_yaml():
    model = STGCN.from_yaml(DEFAULT_CONFIG_PATH)
    x = torch.randn(2, NUM_CHANNELS, 64, NUM_JOINTS, 2)
    assert model(x).shape == (2, 1)


def test_stgcn_custom_yaml_changes_architecture(tmp_path):
    cfg_file = tmp_path / 'tiny.yaml'
    cfg_file.write_text(
        'model:\n'
        '  graph_strategy: uniform\n'
        '  temporal_kernel: 5\n'
        '  dropout: 0.1\n'
        '  edge_importance: false\n'
        '  layers:\n'
        '    - [32, 1]\n'
        '    - [48, 2]\n',
        encoding='utf-8',
    )
    model = STGCN.from_yaml(cfg_file)
    assert len(model.blocks) == 2
    assert model.head.in_features == 48
    assert model.edge_importance is None
    assert model(torch.randn(2, NUM_CHANNELS, 32, NUM_JOINTS, 2)).shape == (2, 1)


def test_stgcn_config_rejects_unknown_yaml_key(tmp_path):
    bad_file = tmp_path / 'bad.yaml'
    bad_file.write_text('model:\n  dropuot: 0.2\n', encoding='utf-8')
    with pytest.raises(TypeError):
        STGCNConfig.from_yaml(bad_file)


@pytest.mark.parametrize(
    'kwargs',
    [
        {'layers': ()},
        {'temporal_kernel': 4},
        {'dropout': 1.0},
    ],
)
def test_stgcn_config_validation(kwargs):
    with pytest.raises(ValueError):
        STGCNConfig(**kwargs)
