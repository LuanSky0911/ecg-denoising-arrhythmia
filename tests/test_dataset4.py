"""Dataset IV: inter-patient, tách nhiễu theo thời gian, SNR thực, tái lập, cấu hình."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataset4 import Dataset4Data, check_inter_patient
from src.data.datasets_paper import CleanSegments, build_fixed_set, make_noisy, normalize_pair
from src.data.noise import load_noise
from src.data.splits import load_splits
from src.denoising.baselines import build_model, count_parameters
from src.denoising.common import build_data, check_batch_config, load_experiment_config
from src.denoising.train import train_one
from src.utils.config import load_config
from src.utils.metrics import snr_db

CONFIG = "configs/denoise_mpecgnet_dataset4.yaml"
PACED = {102, 104, 107, 217}
TYPES = ["bw", "ma", "em", "mix"]
TEST_SNRS = [-10.0, -5.0, -1.0, 0.0, 3.0, 5.0, 7.0, 10.0]
TINY = {"channels": 4, "num_tf_blocks": 1, "n_heads": 2, "dense_depth": 1}


def _synthetic(n_per_part: int = 8, length: int = 1024, eval_seed: int = 7) -> Dataset4Data:
    """Bản ghi giả: nhiễu train toàn dương, nhiễu test toàn âm, để nhận ra vùng nhiễu qua dấu phần dư."""
    rng = np.random.default_rng(0)
    records = np.repeat([101, 106, 100], n_per_part)
    t = np.arange(length) / 360
    clean = np.stack([np.sin(2 * np.pi * (1 + 0.05 * i) * t) + 0.2 for i in range(len(records))])
    idx = np.arange(len(records))
    segments = CleanSegments(clean, records, idx * length)
    pools = {k: rng.uniform(0.5, 1.5, 5000) for k in ("bw", "ma", "em")}
    test_pools = {k: -rng.uniform(0.5, 1.5, 3000) for k in ("bw", "ma", "em")}
    return Dataset4Data(
        segments=segments, split={"train": idx[:n_per_part], "val": idx[n_per_part:2 * n_per_part],
                                  "test": idx[2 * n_per_part:]},
        pools=pools, test_pools=test_pools, noise_types=TYPES, snr_train={"uniform": [-10, 10]},
        snr_eval=TEST_SNRS, eval_seed=eval_seed, snr_val={"uniform": [-10, 10]},
    )


@pytest.fixture(scope="module")
def real_full(raw_dirs):
    return build_data(load_experiment_config(CONFIG))


@pytest.fixture(scope="module")
def real_debug(real_full):
    return build_data(load_experiment_config(CONFIG, debug=True))


# ------------------------------------------------------------------ chia bản ghi
def test_split_guard_rejects_violations():
    s = load_splits()
    records = np.array([s.ds1_train[0], s.ds1_val[0], s.ds2[0]])
    ok = {"train": np.array([0]), "val": np.array([1]), "test": np.array([2])}
    check_inter_patient(records, ok, s)
    with pytest.raises(ValueError, match="không được phép"):  # DS2 lọt vào train
        check_inter_patient(records, {**ok, "train": np.array([0, 2])}, s)
    with pytest.raises(ValueError, match="không được phép"):  # val lọt vào train
        check_inter_patient(records, {**ok, "train": np.array([0, 1])}, s)
    with pytest.raises(ValueError, match="không được phép"):  # bản ghi máy tạo nhịp
        check_inter_patient(np.array([102, s.ds1_val[0], s.ds2[0]]), ok, s)


@pytest.mark.data
def test_real_records_and_counts(real_full):
    s = load_splits()
    assert sorted(s.ds1_val) == [101, 205, 207, 223]
    recs = {p: set(real_full.records(p).tolist()) for p in ("train", "val", "test")}
    assert recs["train"] == set(s.ds1) - {101, 205, 207, 223}
    assert recs["val"] == {101, 205, 207, 223}
    assert recs["test"] == set(s.ds2)
    assert not (recs["train"] & recs["val"] or recs["train"] & recs["test"] or recs["val"] & recs["test"])
    assert not (recs["train"] | recs["val"] | recs["test"]) & PACED
    assert not (recs["train"] | recs["val"]) & set(s.ds2)
    assert {p: len(v) for p, v in real_full.split.items()} == {"train": 18 * 634, "val": 4 * 634, "test": 22 * 634}
    assert real_full.segments.clean.shape[1] == 1024
    assert real_full.n_test_samples == 22 * 634 * 4 * 8
    assert len(real_full.segments.clean) == sum(len(v) for v in real_full.split.values())
    assert not (set(real_full.split["train"]) & set(real_full.split["val"]))


@pytest.mark.data
def test_real_mlii_selected_by_name_on_record_114(real_full):
    """Bản ghi 114 có MLII ở vị trí 2: phải lấy theo tên, không theo chỉ số."""
    import wfdb

    from src.denoising.common import data_dirs

    rec = wfdb.rdrecord(str(data_dirs(load_experiment_config(CONFIG))[0] / "114"))
    assert rec.sig_name.index("MLII") == 1
    seg = real_full.segments
    first = np.flatnonzero(seg.record == 114)[0]
    np.testing.assert_array_equal(seg.clean[first], rec.p_signal[:1024, 1])
    assert seg.start[first + 1] == 1024


# ------------------------------------------------------------------ vùng nhiễu
def test_noise_regions_by_residual_sign():
    """Đủ 4 loại nhiễu: train/val chỉ dùng nhiễu dương (70 %), test chỉ dùng nhiễu âm (30 %)."""
    d = _synthetic()
    clean, noisy = d.train_epoch(np.random.default_rng(0))
    assert np.all(noisy - clean > 0)
    for c, n in d.train_chunks(np.random.default_rng(1), 3):
        assert np.all(n - c > 0)
    val = d.fixed_set("val")
    assert set(val.noise_type) == set(TYPES) and np.all(val.noisy - val.clean > 0)
    for chunk in d.test_chunks():
        assert len(set(chunk.noise_type)) == 1 and np.all(chunk.noisy - chunk.clean < 0)


@pytest.mark.data
def test_real_noise_pools_disjoint_in_time(real_full, raw_dirs):
    for t in ("bw", "ma", "em"):
        full = load_noise(raw_dirs["nstdb"], t, channel=0)
        cut = int(round(len(full) * 0.7))
        np.testing.assert_array_equal(real_full.pools[t], full[:cut])
        np.testing.assert_array_equal(real_full.test_pools[t], full[cut:])
        assert len(real_full.pools[t]) + len(real_full.test_pools[t]) == len(full) == 650000


def _locate(residual: np.ndarray, full: np.ndarray) -> int:
    """Vị trí bắt đầu của đoạn `full` tỉ lệ với `residual`: tương quan chuẩn hóa lớn nhất (qua FFT)."""
    from scipy.signal import fftconvolve

    m = len(residual)
    r = residual / np.linalg.norm(residual)
    dot = fftconvolve(full, r[::-1], mode="valid")
    energy = np.sqrt(np.maximum(np.convolve(full ** 2, np.ones(m), mode="valid"), 1e-12))
    score = np.abs(dot) / energy
    best = int(np.argmax(score))
    assert score[best] > 0.999999
    return best


@pytest.mark.data
def test_real_noise_location_end_to_end(real_debug, raw_dirs):
    """Truy ngược đoạn nhiễu thật trong tín hiệu đã cộng: phải nằm đúng vùng thời gian."""
    full = load_noise(raw_dirs["nstdb"], "bw", channel=0)
    cut = 455000
    val = real_debug.fixed_set("val")
    for i in np.flatnonzero(val.noise_type == "bw")[:2]:
        assert _locate(val.noisy[i] - val.clean[i], full) + 1024 <= cut
    chunk = next(real_debug.test_chunks())
    assert chunk.noise_type[0] == "bw"
    for i in range(2):
        assert _locate(chunk.noisy[i] - chunk.clean[i], full) >= cut
    clean = real_debug.clean("train")
    noisy, types, _ = make_noisy(clean, real_debug.pools, ["bw"], real_debug.snr_train, np.random.default_rng(3))
    for i in range(2):
        assert _locate(noisy[i] - clean[i], full) + 1024 <= cut


# ------------------------------------------------------------------ SNR
def test_snr_exact_on_all_parts_synthetic():
    d = _synthetic()
    for chunk in d.test_chunks():
        assert np.all(np.abs(snr_db(chunk.clean, chunk.noisy) - chunk.snr) < 0.1)
    val = d.fixed_set("val")
    assert np.all(np.abs(snr_db(val.clean, val.noisy) - val.snr) < 0.1)


@pytest.mark.data
def test_real_snr_and_test_grid(real_debug):
    seen = set()
    for chunk in real_debug.test_chunks():
        seen.add((str(chunk.noise_type[0]), float(chunk.snr[0])))
        assert np.abs(snr_db(chunk.clean, chunk.noisy) - chunk.snr).max() < 0.1
    assert seen == {(t, s) for t in TYPES for s in TEST_SNRS}
    val = real_debug.fixed_set("val")
    assert np.abs(snr_db(val.clean, val.noisy) - val.snr).max() < 0.1
    assert val.snr.min() >= -10 and val.snr.max() <= 10
    clean = real_debug.clean("train").astype(np.float64)
    noisy, types, snrs = make_noisy(clean, real_debug.pools, real_debug.noise_types, real_debug.snr_train,
                                    np.random.default_rng(0))
    assert np.abs(snr_db(clean, noisy) - snrs).max() < 0.1


def test_train_snr_uniform_and_all_types_including_mix():
    d = _synthetic()
    clean = np.repeat(d.clean("train"), 200, axis=0)[:, :1024]
    _, types, snrs = make_noisy(clean, d.pools, d.noise_types, d.snr_train, np.random.default_rng(0))
    assert set(types) == set(TYPES)
    assert snrs.min() >= -10 and snrs.max() <= 10
    assert abs(snrs.mean()) < 0.6 and snrs.min() < -9 and snrs.max() > 9
    assert abs(snrs.std() - 20 / np.sqrt(12)) < 0.4  # độ lệch chuẩn của U[-10, 10]


# ------------------------------------------------------------------ tái lập
def test_reproducible_by_seed():
    a, b = _synthetic(), _synthetic()
    for x, y in zip(a.test_chunks(), b.test_chunks()):
        np.testing.assert_array_equal(x.noisy, y.noisy)
    np.testing.assert_array_equal(a.fixed_set("val").noisy, b.fixed_set("val").noisy)
    np.testing.assert_array_equal(a.fixed_set("val").snr, b.fixed_set("val").snr)
    e1, e2 = a.train_epoch(np.random.default_rng(5)), b.train_epoch(np.random.default_rng(5))
    np.testing.assert_array_equal(e1[1], e2[1])
    e3 = a.train_epoch(np.random.default_rng(6))
    assert np.abs(e1[1] - e3[1]).max() > 1e-3
    c = _synthetic(eval_seed=8)
    assert np.abs(next(a.test_chunks()).noisy - next(c.test_chunks()).noisy).max() > 1e-3
    assert np.abs(a.fixed_set("val").noisy - c.fixed_set("val").noisy).max() > 1e-3


def test_chunks_match_full_fixed_set_and_order_independent():
    d = _synthetic()
    full = d.fixed_set("test")
    assert len(full) == d.n_test_samples == 8 * 4 * 8
    ref = build_fixed_set(d.clean("test"), d.test_pools, TYPES, TEST_SNRS, d.eval_seed * 10 + 2)
    np.testing.assert_array_equal(full.noisy, ref.noisy)
    np.testing.assert_array_equal(full.noise_type, ref.noise_type)
    # val và test dùng hai vùng nhiễu và hai seed khác nhau
    assert d.fixed_set("val").noisy.shape == (8 * 4, 1024)


@pytest.mark.data
def test_real_full_val_shape_and_reproducible(real_full):
    val = real_full.fixed_set("val")
    assert val.noisy.shape == (2536 * 4, 1024)
    assert {str(t): int((val.noise_type == t).sum()) for t in TYPES} == {t: 2536 for t in TYPES}
    x, y, _, _ = normalize_pair(val.clean[::101], val.noisy[::101], "independent")
    assert np.isfinite(x).all() and np.isfinite(y).all() and x.min() >= 0 and y.max() <= 1


# ------------------------------------------------------------------ train chỉ dùng val, không dùng DS2
class _NoTest(Dataset4Data):
    def test_chunks(self):
        raise AssertionError("train không được đọc tập test")

    def fixed_set(self, part: str):
        if part == "test":
            raise AssertionError("train không được đọc tập test")
        return super().fixed_set(part)


def test_training_never_touches_test(tmp_path):
    d = _synthetic()
    data = _NoTest(**{k: getattr(d, k) for k in d.__dataclass_fields__})
    cfg = {
        "experiment": "t", "dataset": {"name": "dataset4", "normalization": "independent"},
        "models": {"mp_ecgnet": {**TINY, "batch_first": True}},
        "train": {"models": ["mp_ecgnet"], "seed": 0, "device": "cpu", "batch_size": 4, "micro_batch": 2,
                  "eval_batch_size": 4, "lr": 1e-3, "lr_scheduler": {"type": "exponential", "gamma": 0.99},
                  "max_epochs": 1, "patience": 8, "monitor": "complex", "save_best_rmse": True, "drop_last": True,
                  "chunk_size": None,
                  "mp_loss": {"weights": {"magnitude": 1, "phase": 1, "complex": 2, "si_snr": 1, "consistency": 0, "time": 0},
                              "balancer": {"enabled": True}}},
        "paths": {"checkpoints_dir": str(tmp_path / "ck"), "results_dir": str(tmp_path / "res"), "log_dir": str(tmp_path / "log")},
    }
    info = train_one("mp_ecgnet", cfg, data)
    assert info["best_epoch"] == 1
    assert (tmp_path / "ck" / "mp_ecgnet_independent_seed0_last.pt").exists()


# ------------------------------------------------------------------ config
def test_config_matches_decisions():
    cfg = load_config(CONFIG)
    bal = load_config("configs/denoise_mpecgnet_ds1_advisor_bal.yaml")
    m, t, d = cfg["models"]["mp_ecgnet"], cfg["train"], cfg["dataset"]
    assert m["batch_first"] is True and bal["models"]["mp_ecgnet"]["batch_first"] is False
    assert {k: v for k, v in m.items() if k != "batch_first"} == \
        {k: v for k, v in bal["models"]["mp_ecgnet"].items() if k != "batch_first"}
    check_batch_config(m, t)
    assert t["mp_loss"] == bal["train"]["mp_loss"] and t["mp_loss"]["weights"]["complex"] == 2
    for k in ("lr", "lr_scheduler", "weight_decay", "batch_size", "monitor", "patience"):
        assert t[k] == bal["train"][k]
    assert 0 < t["time_limit_hours"] < 12
    assert d["kind"] == "dataset4" and d["normalization"] == "noisy_ref" and d["noise_train_frac"] == 0.7
    assert cfg["eval"]["protocols"] == ["noisy_ref"]
    assert d["noise_types"] == TYPES and d["snr_train"] == {"uniform": [-10, 10]}
    assert [float(s) for s in d["snr_eval"]] == TEST_SNRS
    assert not set(cfg["paths"].values()) & set(bal["paths"].values())
    model = build_model("mp_ecgnet", m)
    assert count_parameters(model) == 2_263_300 and not model.batch_dependent


def test_model_output_independent_of_batch_mates_under_config():
    m = load_config(CONFIG)["models"]["mp_ecgnet"]
    torch.manual_seed(0)
    model = build_model("mp_ecgnet", {**m, **TINY}).eval()
    x = torch.rand(3, 1, 1024)
    x2 = x.clone()
    x2[1:] = torch.rand(2, 1, 1024)
    with torch.no_grad():
        torch.testing.assert_close(model(x)[0], model(x2)[0], atol=1e-5, rtol=0)
