import numpy as np
import pytest

from src.pipeline.cache import ClipItem, build_cache, check_config, load_manifest, output_path
from src.pipeline.interpolation import interpolate_track
from src.pipeline.normalization import normalize_track
from src.pipeline.pose import filter_by_confidence
from src.pipeline.settings import PipelineConfig
from src.pipeline.tensor import build_window, clip_to_tensor, select_persons
from src.pipeline.windows import window_starts
from src.skeleton import NUM_JOINTS, Joint

FRAME = (320, 240)

MANIFEST = (
    'split,label,relative_path,source_group,width,height,fps,frame_count,duration_sec\n'
    'train,Fight,train/Fight/abc_0.avi,abc,640,360,30.0,150,5.0\n'
    'test,NonFight,val/NonFight/xyz_1.avi,xyz,1280,720,30.0,150,5.0\n'
)


def make_track(n_frames, present=None, x=100.0, y=80.0, conf=0.9, *, nan: bool = True):
    fill = np.nan if nan else 0.0
    tr = np.full((n_frames, NUM_JOINTS, 3), fill, np.float32)
    for f in range(n_frames) if present is None else present:
        tr[f, :, 0] = x + f
        tr[f, :, 1] = y
        tr[f, :, 2] = conf
    return tr


@pytest.fixture
def cfg(request):
    norm = getattr(request, 'param', 'isotropic')
    return PipelineConfig(
        window_t=16, window_stride=8, max_persons=2, max_gap=3, normalization=norm
    )


@pytest.fixture
def manifest_file(tmp_path):
    path = tmp_path / 'splits.csv'
    path.write_text(MANIFEST, encoding='utf-8')
    return path


# --- #16 sliding window ---
def test_window_starts_regular():
    assert window_starts(40, 16, 8) == [0, 8, 16, 24]


def test_window_starts_adds_last_window():
    assert window_starts(30, 16, 8) == [0, 8, 14]


def test_window_starts_short_and_empty_clip():
    assert window_starts(10, 16, 8) == [0]
    assert window_starts(0, 16, 8) == []


def test_window_starts_rwf_clip_with_defaults():
    defaults = PipelineConfig()
    assert window_starts(150, defaults.window_t, defaults.window_stride) == [0, 32, 64, 86]


def test_window_starts_rejects_bad_params():
    with pytest.raises(ValueError):
        window_starts(10, 0, 8)


def test_tensor_shape_and_dtype(cfg):
    tracks = {1: make_track(40), 2: make_track(40, x=200)}
    t = clip_to_tensor(tracks, 40, FRAME, cfg)
    assert t.shape == (4, 3, 16, NUM_JOINTS, 2)
    assert t.dtype == np.float32
    assert not np.isnan(t).any()


@pytest.mark.parametrize('cfg', ['image'], indirect=True)
def test_channels_order_x_y_conf(cfg):
    t = clip_to_tensor({1: make_track(16, x=160, y=120, conf=0.8)}, 16, FRAME, cfg)
    assert t[0, 0, 0, 0, 0] == pytest.approx(160 / 320 - 0.5)
    assert t[0, 1, 0, 0, 0] == pytest.approx(120 / 240 - 0.5)
    assert t[0, 2, 0, 0, 0] == pytest.approx(0.8)


def test_fewer_persons_than_m_is_zero_padded(cfg):
    t = clip_to_tensor({1: make_track(16)}, 16, FRAME, cfg)
    assert np.abs(t[..., 0]).sum() > 0
    assert np.all(t[..., 1] == 0)


def test_clip_without_people_gives_zero_window(cfg):
    t = clip_to_tensor({}, 20, FRAME, cfg)
    assert t.shape[1:] == (3, 16, NUM_JOINTS, 2)
    assert np.all(t == 0)


def test_short_clip_padded_with_zeros(cfg):
    t = clip_to_tensor({1: make_track(10)}, 10, FRAME, cfg)
    assert t.shape[0] == 1
    assert np.all(t[0, :, 10:] == 0)
    assert np.all(t[0, 2, :10, :, 0] > 0)


def test_select_most_visible_persons():
    tracks = {
        1: make_track(16, present=range(4), nan=False),
        2: make_track(16, nan=False),
        3: make_track(16, conf=0.5, nan=False),
    }
    assert select_persons(tracks, 0, 16, 2) == [2, 3]


def test_build_window_places_person_in_slot(cfg):
    w = build_window({7: make_track(16, nan=False)}, 0, cfg)
    assert w.shape == (3, 16, NUM_JOINTS, 2)
    assert np.all(w[2, :, :, 0] > 0)


def test_interpolation_fills_short_gap():
    out = interpolate_track(make_track(6, present=[0, 1, 4, 5]), max_gap=3)
    assert not np.isnan(out).any()
    assert out[2, 0, 0] == pytest.approx(102.0)
    assert out[3, 0, 0] == pytest.approx(103.0)


def test_interpolation_leaves_long_gap_empty():
    out = interpolate_track(make_track(10, present=[0, 9]), max_gap=3)
    assert np.all(out[1:9] == 0)


def test_interpolation_keeps_missing_joint_zero():
    tr = make_track(4, present=[0, 3])
    tr[0, 5] = 0.0
    out = interpolate_track(tr, max_gap=3)
    assert np.all(out[1:3, 5] == 0)


# --- #15 normalization ---
def test_normalize_image_range_and_zeros():
    out = normalize_track(make_track(5, present=[0, 1, 2], nan=False), FRAME, 'image')
    assert np.all(np.abs(out[:3, :, :2]) <= 0.5)
    assert np.all(out[3:] == 0)


def test_normalize_isotropic_preserves_aspect_ratio():
    tr = np.zeros((1, NUM_JOINTS, 3), np.float32)
    tr[..., 2] = 1.0
    tr[0, 0, :2] = (200, 160)
    out = normalize_track(tr, FRAME, 'isotropic')
    assert out[0, 0, 0] == pytest.approx(40 / 320)
    assert out[0, 0, 1] == pytest.approx(40 / 320)


def test_normalize_center_hips():
    tr = np.zeros((3, NUM_JOINTS, 3), np.float32)
    tr[..., 2] = 1.0
    tr[:, Joint.L_HIP, :2] = (90, 200)
    tr[:, Joint.R_HIP, :2] = (110, 200)
    tr[:, Joint.L_SHOULDER, :2] = (90, 100)
    tr[:, Joint.R_SHOULDER, :2] = (110, 100)
    out = normalize_track(tr, FRAME, 'center_hips')
    hip_mid = (out[0, Joint.L_HIP, :2] + out[0, Joint.R_HIP, :2]) / 2
    assert hip_mid == pytest.approx([0.0, 0.0], abs=1e-6)
    assert out[0, Joint.L_SHOULDER, 1] == pytest.approx(-1.0)


def test_normalize_center_hips_falls_back_when_hips_missing():
    tr = make_track(3, x=160, y=120, conf=1.0, nan=False)
    tr[:, [Joint.L_HIP, Joint.R_HIP]] = 0.0
    out = normalize_track(tr, FRAME, 'center_hips')
    assert out[0, 0, :2] == pytest.approx([0.0, 0.0])


def test_normalize_unknown_mode():
    with pytest.raises(ValueError):
        normalize_track(np.zeros((1, NUM_JOINTS, 3), np.float32), FRAME, 'xyz')


def test_filter_by_confidence():
    cfg = PipelineConfig(det_conf=0.5, kpt_conf=0.3)
    kpts = np.ones((2, NUM_JOINTS, 3), np.float32)
    kpts[0, 3, 2] = 0.1
    k, _, ids = filter_by_confidence(kpts, np.array([0.9, 0.2], np.float32), cfg, np.array([1, 2]))
    assert k.shape[0] == 1
    assert ids is not None
    assert list(ids) == [1]
    assert np.all(k[0, 3] == 0)
    assert kpts[0, 3, 2] == pytest.approx(0.1)


def test_load_manifest(manifest_file, tmp_path):
    items = load_manifest(manifest_file, tmp_path / 'raw')
    assert [(i.split, i.label) for i in items] == [('train', 1), ('test', 0)]
    assert items[1].video == tmp_path / 'raw' / 'val' / 'NonFight' / 'xyz_1.avi'
    assert len(load_manifest(manifest_file, tmp_path / 'raw', splits=['test'])) == 1


def test_output_path(manifest_file, tmp_path):
    item = load_manifest(manifest_file, tmp_path)[1]
    assert output_path(tmp_path / 'cache', item, 'npy') == tmp_path / 'cache/test/0/xyz_1.npy'


def test_check_config_blocks_mixed_settings(tmp_path):
    check_config(tmp_path, PipelineConfig(), overwrite=False)
    check_config(tmp_path, PipelineConfig(device='cpu'), overwrite=False)
    with pytest.raises(RuntimeError):
        check_config(tmp_path, PipelineConfig(window_t=32), overwrite=False)


def test_build_cache_merges_index_on_partial_runs(tmp_path, monkeypatch):
    cfg = PipelineConfig(window_t=16, window_stride=8)
    fake_tensor = np.zeros((2, 3, 16, NUM_JOINTS, 2), np.float32)

    monkeypatch.setattr('src.pipeline.cache.get_video_metadata', lambda _: object())
    monkeypatch.setattr('src.pipeline.cache.track_video', lambda m, p, c: ({}, FRAME, 16))
    monkeypatch.setattr('src.pipeline.cache.clip_to_tensor', lambda *a: fake_tensor)

    item_train = ClipItem(tmp_path / 'a.avi', 'train/Fight/a.avi', 'train', 1, 'a')
    item_val = ClipItem(tmp_path / 'b.avi', 'val/NonFight/b.avi', 'val', 0, 'b')

    build_cache([item_train], None, cfg, tmp_path / 'cache')
    index_file = build_cache([item_val], None, cfg, tmp_path / 'cache')

    lines = index_file.read_text(encoding='utf-8').strip().splitlines()
    assert len(lines) == 3
