import numpy as np
import pytest

from src.data.datasets_paper import (
    build_fixed_set, invert_minmax, make_noisy, minmax, normalize_pair, segment_signal, split_indices,
)
from src.utils.metrics import snr_db


def test_segment_signal_non_overlap_count():
    x = np.arange(650000)
    s = segment_signal(x, 1024)
    assert s.shape == (634, 1024)  # 650000 // 1024
    assert s[1, 0] == 1024 and s[-1, -1] == 634 * 1024 - 1


def test_segment_signal_overlap():
    s = segment_signal(np.arange(4096), 1024, hop=512)
    assert s.shape == (7, 1024) and s[1, 0] == 512


def test_split_disjoint_and_complete():
    sp = split_indices(9510, 0.05, 0.05, seed=42)
    allidx = np.concatenate(list(sp.values()))
    assert len(allidx) == len(set(allidx)) == 9510
    assert len(sp["test"]) == 476 and len(sp["val"]) == 452


def test_split_deterministic():
    a, b = split_indices(1000, 0.05, 0.05, 1), split_indices(1000, 0.05, 0.05, 1)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


@pytest.mark.parametrize("mode", ["independent", "noisy_ref"])
def test_normalize_pair_range_and_inverse(mode):
    rng = np.random.default_rng(0)
    clean = np.sin(np.linspace(0, 20, 1024))[None].repeat(3, 0) * 0.8 - 0.3
    noisy = clean + rng.normal(scale=0.5, size=clean.shape)
    x, y, lo, hi = normalize_pair(clean, noisy, mode)
    assert x.min() >= 0 and x.max() <= 1
    np.testing.assert_allclose(x.min(-1), 0, atol=1e-12)
    np.testing.assert_allclose(x.max(-1), 1, atol=1e-12)
    np.testing.assert_allclose(invert_minmax(x, lo, hi), noisy, atol=1e-12)
    if mode == "independent":
        np.testing.assert_allclose(y, minmax(clean))
    else:
        np.testing.assert_allclose(invert_minmax(y, lo, hi), clean, atol=1e-12)


def _synthetic_pools(rng):
    return {n: rng.normal(size=20000) * (i + 1) + np.sin(np.arange(20000) / 300) for i, n in enumerate(["bw", "ma", "em"])}


def test_fixed_set_all_combinations_and_snr():
    rng = np.random.default_rng(1)
    clean = np.sin(np.linspace(0, 40, 1024))[None].repeat(5, 0) + 0.1
    pools = _synthetic_pools(rng)
    fs = build_fixed_set(clean, pools, ["bw", "ma", "em"], [-1, 3, 7], seed=7)
    assert len(fs) == 5 * 9 and fs.noisy.shape == (45, 1024)
    assert set(zip(fs.noise_type, fs.snr)) == {(t, float(s)) for t in ["bw", "ma", "em"] for s in (-1, 3, 7)}
    assert np.all(np.abs(snr_db(fs.clean, fs.noisy) - fs.snr) < 0.1)
    fs2 = build_fixed_set(clean, pools, ["bw", "ma", "em"], [-1, 3, 7], seed=7)
    np.testing.assert_array_equal(fs.noisy, fs2.noisy)


def test_make_noisy_on_the_fly_snr():
    rng = np.random.default_rng(2)
    clean = np.sin(np.linspace(0, 40, 1024))[None].repeat(50, 0)
    noisy, types, snrs = make_noisy(clean, _synthetic_pools(rng), ["bw", "ma", "em"], {"values": [-1, 3, 7]}, rng)
    assert set(snrs) <= {-1.0, 3.0, 7.0} and set(types) <= {"bw", "ma", "em"}
    assert np.all(np.abs(snr_db(clean, noisy) - snrs) < 0.1)
    _, _, u = make_noisy(clean, _synthetic_pools(rng), ["bw"], {"uniform": [-10, -1]}, rng)
    assert u.min() >= -10 and u.max() <= -1


@pytest.mark.data
def test_dataset1_real(raw_dirs):
    from src.denoising.common import build_data, load_experiment_config

    cfg = load_experiment_config("configs/denoise_dataset1.yaml")
    data = build_data(cfg)
    assert data.segments.clean.shape == (9510, 1024)  # 15 x 634, không chồng lấp
    assert {k: len(v) for k, v in data.split.items()} == {"train": 8582, "val": 452, "test": 476}
    test = data.fixed_set("test")
    assert len(test) == 476 * 9
    sub = slice(None, None, 37)
    assert np.all(np.abs(snr_db(test.clean[sub], test.noisy[sub]) - test.snr[sub]) < 0.1)
    x, y, _, _ = normalize_pair(test.clean[sub], test.noisy[sub], "independent")
    assert x.min() >= 0 and x.max() <= 1 and y.min() >= 0 and y.max() <= 1


def test_fixed_set_list_snr_matches_phase1_stream():
    """Giữ tái lập Giai đoạn 1: với SNR rời rạc, dòng ngẫu nhiên giống cài đặt cũ."""
    from src.data.noise import add_noise, sample_noise

    rng = np.random.default_rng(3)
    clean = np.sin(np.linspace(0, 40, 1024))[None].repeat(4, 0) + 0.2
    pools = _synthetic_pools(rng)
    fs = build_fixed_set(clean, pools, ["bw", "ma"], [-1, 7], seed=11)
    old = []
    for ti, t in enumerate(["bw", "ma"]):
        for si, snr in enumerate([-1, 7]):
            r = np.random.default_rng([11, ti, si])
            old.append(np.stack([add_noise(c, sample_noise(pools, t, 1024, r), snr) for c in clean]))
    np.testing.assert_array_equal(fs.noisy, np.concatenate(old))


def test_fixed_set_uniform_snr_and_noise_channels():
    rng = np.random.default_rng(4)
    clean = (np.sin(np.linspace(0, 40, 1024))[None].repeat(6, 0) + 0.1).astype(np.float32)
    pools = {0: _synthetic_pools(rng), 1: {k: v * 0 + np.cos(np.arange(20000) / 7) for k, v in _synthetic_pools(rng).items()}}
    noise_ch = np.array([0, 1, 0, 1, 0, 1])
    fs = build_fixed_set(clean, pools, ["bw", "ma", "em"], {"uniform": [-10, 10]}, seed=5, noise_ch=noise_ch, repeats=2)
    assert len(fs) == 6 * 3 * 2
    assert fs.snr.min() >= -10 and fs.snr.max() <= 10 and len(np.unique(fs.snr)) > 30
    assert np.all(np.abs(snr_db(fs.clean, fs.noisy) - fs.snr) < 0.1)
    # đoạn dùng kênh 1 nhận nhiễu cos (đúng kênh): sai phân nhiễu tỉ lệ với cos
    resid = fs.noisy[1] - fs.clean[1]
    assert abs(np.corrcoef(resid[1:], resid[:-1])[0, 1]) > 0.9
    noisy, _, snrs = make_noisy(clean, pools, ["bw"], {"uniform": [-10, 10]}, rng, noise_ch)
    assert np.all(np.abs(snr_db(clean.astype(np.float64), noisy) - snrs) < 0.1)


def test_noise_channel_for_lead():
    from src.data.datasets_paper import noise_channel_for_lead

    assert noise_channel_for_lead(["MLII", "V1"], "MLII") == 0
    assert noise_channel_for_lead(["MLII", "V1"], "V1") == 1
    assert noise_channel_for_lead(["V5", "MLII"], "MLII") == 0  # bản ghi 114
    assert noise_channel_for_lead(["V5", "MLII"], "V5") == 1
    assert noise_channel_for_lead(["V5", "V2"], "V2") == 1      # 102, 104: theo vị trí


@pytest.mark.data
def test_dataset3_real(raw_dirs):
    from src.denoising.common import build_data, load_experiment_config
    from src.utils.config import load_config

    cfg = load_experiment_config("configs/denoise_dataset3.yaml", debug=True)  # 300 đoạn mỗi phần
    data = build_data(cfg)
    test_recs = set(load_config("configs/splits.yaml")["dataset3_test"])
    seg = data.segments
    assert len(seg.clean) == 48 * 2 * 634
    assert set(seg.record[data.split["test"]]) <= test_recs
    assert not set(seg.record[data.split["train"]]) & test_recs
    assert not set(seg.record[data.split["val"]]) & test_recs
    assert not set(data.split["train"]) & set(data.split["val"])
    # cả 2 kênh; 4 bản ghi test đều là MLII + V1
    assert set(seg.lead[np.isin(seg.record, list(test_recs))]) == {"MLII", "V1"}
    assert set(seg.noise_ch[seg.lead == "MLII"]) == {0}
    # nhiễu tách theo thời gian: test lấy 30 % cuối, train 70 % đầu, không giao nhau
    for ch in (0, 1):
        for t in data.noise_types:
            tr, te = data.pools[ch][t], data.test_pools[ch][t]
            assert len(tr) == 455000 and len(te) == 195000
    test = data.fixed_set("test")
    assert len(test) == len(data.split["test"]) * 3
    assert test.snr.min() >= -10 and test.snr.max() <= 10
    assert np.all(np.abs(snr_db(test.clean, test.noisy) - test.snr) < 0.1)
