from pathlib import Path

import pytest
import torch

from src.data.augmentations import AugmentConfig, SkeletonAugment
from src.skeleton import NUM_CHANNELS, NUM_JOINTS, Joint

DEFAULT_CONFIG_PATH = Path('configs/stgcn_default.yaml')


def _make_sample() -> torch.Tensor:
    # Person 0 active on frames 0..9, padded on 10..15; Person 1 completely empty
    x = torch.zeros((NUM_CHANNELS, 16, NUM_JOINTS, 2), dtype=torch.float32)
    x[0, :10, :, 0] = 0.2
    x[1, :10, :, 0] = -0.1
    x[2, :10, :, 0] = 0.9
    x[0, :10, Joint.L_WRIST, 0] = 0.35
    x[0, :10, Joint.R_WRIST, 0] = -0.15
    x[:, :10, Joint.L_ANKLE, 0] = 0.0  # missing joint
    return x


def test_disabled_augmentations_return_exact_copy():
    cfg = AugmentConfig(
        flip_prob=0.0,
        rotation_deg=0.0,
        scale_range=(1.0, 1.0),
        noise_std=0.0,
        joint_dropout_prob=0.0,
    )
    aug = SkeletonAugment(cfg)
    x = _make_sample()
    out = aug(x)
    assert torch.equal(out, x)
    assert out.data_ptr() != x.data_ptr()


def test_horizontal_flip_negates_x_and_swaps_left_right_joints():
    cfg = AugmentConfig(
        flip_prob=1.0,
        rotation_deg=0.0,
        scale_range=(1.0, 1.0),
        noise_std=0.0,
        joint_dropout_prob=0.0,
    )
    x = _make_sample()
    out = SkeletonAugment(cfg)(x)

    # R_WRIST gets negated L_WRIST, and vice versa
    assert out[0, 0, Joint.R_WRIST, 0] == pytest.approx(-0.35)
    assert out[0, 0, Joint.L_WRIST, 0] == pytest.approx(0.15)
    # Missing L_ANKLE moved to R_ANKLE and stays zero
    assert torch.all(out[:, :, Joint.R_ANKLE, 0] == 0)
    # Y and confidence stay intact on active joints
    assert out[1, 0, Joint.NOSE, 0] == pytest.approx(-0.1)
    assert out[2, 0, Joint.NOSE, 0] == pytest.approx(0.9)


def test_rotation_preserves_distance_from_origin():
    cfg = AugmentConfig(
        flip_prob=0.0,
        rotation_deg=45.0,
        scale_range=(1.0, 1.0),
        noise_std=0.0,
        joint_dropout_prob=0.0,
    )
    gen = torch.Generator().manual_seed(7)
    x = _make_sample()
    out = SkeletonAugment(cfg, generator=gen)(x)

    orig_norm = torch.linalg.norm(x[:2, :10, Joint.NOSE, 0], dim=0)
    rot_norm = torch.linalg.norm(out[:2, :10, Joint.NOSE, 0], dim=0)
    assert torch.allclose(orig_norm, rot_norm, atol=1e-6)
    assert not torch.allclose(x[:2, :10, Joint.NOSE, 0], out[:2, :10, Joint.NOSE, 0])


def test_joint_dropout_zeros_all_channels():
    cfg = AugmentConfig(
        flip_prob=0.0,
        rotation_deg=0.0,
        scale_range=(1.0, 1.0),
        noise_std=0.0,
        joint_dropout_prob=1.0,
    )
    out = SkeletonAugment(cfg)(_make_sample())
    assert torch.all(out == 0)


def test_all_augmentations_preserve_empty_slots_and_padded_frames():
    gen = torch.Generator().manual_seed(42)
    aug = SkeletonAugment(AugmentConfig(), generator=gen)
    x = _make_sample()
    out = aug(x)

    assert torch.all(out[:, :, :, 1] == 0)  # empty person slot stays zero
    assert torch.all(out[:, 10:, :, 0] == 0)  # padded frames stay zero
    assert torch.isfinite(out).all()


def test_augment_config_loads_from_default_yaml():
    aug = SkeletonAugment.from_yaml(DEFAULT_CONFIG_PATH)
    assert aug.cfg.flip_prob == pytest.approx(0.5)
    assert aug.cfg.rotation_deg == pytest.approx(10.0)


@pytest.mark.parametrize(
    'kwargs',
    [
        {'flip_prob': 1.2},
        {'rotation_deg': -5.0},
        {'scale_range': (1.2, 0.8)},
        {'noise_std': -0.01},
        {'joint_dropout_prob': -0.1},
    ],
)
def test_augment_config_validation(kwargs):
    with pytest.raises(ValueError):
        AugmentConfig(**kwargs)
