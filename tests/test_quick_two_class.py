"""Test tối thiểu cho thí nghiệm sơ bộ N/S (dữ liệu giả, không cần dữ liệu thật)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.classification.quick_two_class import (
    RR_NAMES, RRMLP, SimpleCNN1D, assign_record_folds, build_beat_table, choose_val_records, class_weights, cut_beats,
    evaluate_groups, expand_samples, noisy_chunk, paired_bootstrap, rr_features, segment_counts, split_segments,
)


def _table():
    ann = {100: (np.array([50, 95, 500, 930, 1100]), np.array([0, 1, 0, 0, 1]))}
    return build_beat_table(np.array([100, 100]), np.array([0, 1024]), ann, 1024, 90, 110)


def test_beat_table_drops_boundary_beats():
    t = _table()
    # 50 thiếu đầu, 930 thiếu cuối (930 + 110 > 1024), 1100 ở đoạn 2 có rel = 76 < 90
    assert t["sample"].tolist() == [95, 500]
    assert t["rel"].tolist() == [95, 500]
    assert t["y"].tolist() == [1, 0]
    assert t["seg"].tolist() == [0, 0]


def test_expand_and_cut_same_beats_for_both_branches():
    t = _table()
    sample_seg = np.array([0, 1, 0])  # hai bản nhiễu của đoạn 0, một của đoạn 1 (không có nhịp)
    s, b = expand_samples(sample_seg, t["seg"])
    assert s.tolist() == [0, 0, 2, 2]
    assert b.tolist() == [0, 1, 0, 1]
    signals = np.random.default_rng(0).normal(size=(3, 1024))
    a = cut_beats(signals, s, t["rel"][b], 90, 110)
    assert a.shape == (4, 200)
    assert np.allclose(a.mean(axis=1), 0, atol=1e-5) and np.allclose(a.std(axis=1), 1, atol=1e-4)
    i = 0
    expected = signals[s[i], t["rel"][b[i]] - 90:t["rel"][b[i]] + 110]
    assert np.allclose(a[i], (expected - expected.mean()) / expected.std(), atol=1e-4)


def test_cut_beats_flat_signal_is_finite():
    assert np.isfinite(cut_beats(np.ones((1, 300)), np.array([0]), np.array([100]), 90, 110)).all()


def test_split_segments_partition_and_stratified():
    ids = np.arange(100, 300)
    counts = np.zeros(200, dtype=int)
    counts[:30] = np.random.default_rng(1).integers(1, 5, 30)
    fr = {"train": 0.6, "val": 0.2, "test": 0.2}
    sp = split_segments(ids, counts, fr, 0)
    assert sorted(np.concatenate(list(sp.values())).tolist()) == ids.tolist()
    assert not set(sp["train"]) & set(sp["test"]) and not set(sp["val"]) & set(sp["test"])
    assert abs(len(sp["train"]) - 120) <= 2 and abs(len(sp["val"]) - 40) <= 2
    lookup = dict(zip(ids.tolist(), counts.tolist()))
    total = counts.sum()
    for k, f in fr.items():
        got = sum(lookup[int(v)] for v in sp[k])
        assert abs(got - f * total) <= 4  # lệch tối đa một đoạn có S
    again = split_segments(ids, counts, fr, 0)
    assert all(np.array_equal(sp[k], again[k]) for k in sp)


def test_model_and_class_weights():
    model = SimpleCNN1D([4, 8, 8], 7, 0.0)
    assert model(torch.zeros(2, 1, 200)).shape == (2, 2)
    w = class_weights(np.array([0, 0, 0, 1]))
    assert w[1] == pytest.approx(3 * w[0])


def test_all_n_baseline_metrics():
    y = np.array([0, 0, 0, 1])
    pred = np.zeros(4, dtype=int)
    noise = np.array(["bw", "bw", "ma", "ma"])
    snr = np.array([3.0, 7.0, 3.0, 7.0])
    rows, conf = evaluate_groups(y, pred, noise, snr, ["N", "S"])
    total = {(r["metric"], r["class"]): r["value"] for r in rows if r["noise"] == "all" and r["snr"] == "all"}
    assert total[("f1", "S")] == 0.0
    assert total[("f1", "N")] == pytest.approx(6 / 7)
    assert total[("macro_f1", "all")] == pytest.approx(3 / 7)
    assert conf[0] == {"noise": "all", "snr": "all", "tn": 3, "fp": 0, "fn": 1, "tp": 0}


def test_rr_features_values_and_no_label_input():
    pos = np.array([0, 360, 720, 1440])
    f = rr_features(pos, 360, 2)
    assert f.shape == (4, len(RR_NAMES))
    avg = 4 / 3
    assert f[:, 0] == pytest.approx([1, 1, 1, 2])          # pre (nhịp đầu lấy post)
    assert f[:, 1] == pytest.approx([1, 1, 2, 2])          # post (nhịp cuối lấy pre)
    assert f[:, 2] == pytest.approx([1, 1, 1, 1.5])        # local: tối đa 2 khoảng ngay trước
    assert f[:, 3] == pytest.approx([avg] * 4)
    assert f[3, 4] == pytest.approx(2 / avg)


def test_record_folds_disjoint_and_spread_s():
    recs = np.arange(100, 115)
    s = np.array([380, 90, 70, 50, 50, 30, 3, 2, 1, 1, 0, 0, 0, 0, 0])
    beats = np.full(15, 2000)
    fold = assign_record_folds(recs, s, beats, 5)
    assert set(fold) == set(recs.tolist()) and set(fold.values()) == set(range(5))
    fold_s = [sum(int(s[i]) for i, r in enumerate(recs) if fold[int(r)] == k) for k in range(5)]
    assert min(fold_s) > 0
    train = [r for r in recs.tolist() if fold[r] != fold[100]]
    by_s = dict(zip(recs.tolist(), s.tolist()))
    val = choose_val_records(train, by_s, 2, 10, np.random.default_rng(0))
    assert len(val) == 2 and set(val) <= set(train) and any(by_s[r] > 0 for r in val)
    assert fold[100] not in {fold[r] for r in val}


def test_noisy_chunk_independent_of_chunking():
    clean = np.random.default_rng(0).normal(size=(4, 64))
    pools = {k: np.random.default_rng(i + 1).normal(size=500) for i, k in enumerate(("bw", "ma", "em"))}
    ids = np.arange(4)
    whole = noisy_chunk(clean, ids, pools, ["bw", "ma", "em"], [-1.0, 3.0, 7.0], 5)
    tail = noisy_chunk(clean[2:], ids[2:], pools, ["bw", "ma", "em"], [-1.0, 3.0, 7.0], 5)
    assert whole[0].shape == (12, 64) and whole[1].tolist()[:4] == [0, 0, 0, 1]
    assert np.array_equal(whole[0][6:], tail[0]) and np.array_equal(whole[2][6:], tail[2])


def test_model_with_rr_and_rr_only():
    assert SimpleCNN1D([4, 8], 7, 0.0, rr_dim=7)(torch.zeros(3, 1, 200), torch.zeros(3, 7)).shape == (3, 2)
    assert RRMLP(7, 8, 0.0)(torch.zeros(3, 7)).shape == (3, 2)


def test_bootstrap_identical_branches_gives_zero():
    y = np.array([0, 1, 0, 1, 0, 0])
    pred = np.array([0, 1, 1, 0, 0, 0])
    groups = np.array([0, 0, 1, 1, 2, 2])
    c = segment_counts(y, pred, groups, np.array([0, 1, 2]))
    assert c.sum() == 6 and c[0].tolist() == [1, 0, 0, 1]
    r = paired_bootstrap(c[None], c[None], 50, 0)
    assert r["d_macro_f1_lo"] == r["d_macro_f1_hi"] == 0.0


def test_branch_names_default_and_renamed():
    from src.classification.quick_two_class import COMPARISONS, FULL_BRANCHES, FULL_STYLE, branch_names

    d = branch_names()
    assert d["branches"] == FULL_BRANCHES and d["comparisons"] == COMPARISONS and d["style"] == FULL_STYLE
    u = branch_names("unet1d")
    assert u["branches"] == ("khong_loc", "unet1d", "khong_loc_rr", "unet1d_rr", "chi_rr")
    assert ("khong_loc", "unet1d") in u["comparisons"] and ("khong_loc_rr", "unet1d_rr") in u["comparisons"]
    assert u["filtered"] == ("unet1d", "unet1d_rr") and set(u["style"]) == {*u["branches"], "toan_N"}


def test_load_beat_arrays_filtered_key(tmp_path):
    from src.classification.quick_two_class import load_beat_arrays

    t = _table()
    rng = np.random.default_rng(0)
    x, den = rng.normal(size=(2, 1024)), rng.normal(size=(2, 1024))
    path = tmp_path / "chunk_00000.npz"
    np.savez(path, x=x, denoised=den, seg=np.array([0, 1]), noise=np.array(["bw", "ma"]), snr=np.array([-10.0, -1.0]))
    arr = load_beat_arrays([path], t, 90, 110, "unet1d")
    assert set(arr) == {"khong_loc", "unet1d", "beat", "noise", "snr"}
    assert np.allclose(arr["unet1d"], cut_beats(den, np.array([0, 0]), t["rel"], 90, 110))
    assert not np.allclose(arr["unet1d"], arr["khong_loc"])


def test_ds2_unet_config_matches_denoiser_protocol():
    from src.utils.config import load_config

    cfg = load_config("configs/classify_quick_ns_ds2_unet.yaml")
    src = load_config(cfg["denoise_config"])
    assert cfg["denoiser"]["protocol"] == src["dataset"]["normalization"] == "independent"
    assert set(cfg["full"]["snr"]) <= set(src["dataset"]["snr_eval"])
    assert cfg["full"]["noise_types"] == src["dataset"]["noise_types"]
    assert cfg["denoiser"]["model"] == cfg["denoiser"]["label"] == "unet1d"
