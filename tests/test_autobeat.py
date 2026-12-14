"""Test cho src/classification/autobeat.py: ghép đỉnh - annotation, RR từ đỉnh tự động, metric đầu-cuối, inter-patient."""
from __future__ import annotations

import numpy as np
import pytest

from src.classification.autobeat import (
    IGNORED, UNMATCHED, check_parts, continuous_layout, detection_counts, e2e_scores, extended_confusion, label_peaks,
    load_cfg, match_pairs, matched_scores, rr_from_peaks, noisy_test_combo, to_continuous,
)
from src.classification.ds1ds2_cnn import causal_rr_features
from src.data.aami import CLASS_TO_INDEX
from src.data.splits import load_splits

CLS = ["N", "S", "V"]
A = CLASS_TO_INDEX  # chỉ số AAMI


# --------------------------------------------------------------------------- ghép đỉnh - annotation
def test_match_pairs_nearest_one_to_one() -> None:
    ref = np.array([100, 200])
    det = np.array([95, 104, 260, 500])
    d = match_pairs(ref, det, tol=10)
    assert d.tolist() == [-1, 0, -1, -1]  # 104 cách 4 < 95 cách 5
    # một đỉnh nằm giữa hai annotation: ghép với annotation gần hơn, annotation kia không bị ghép lần hai
    d = match_pairs(np.array([100, 120]), np.array([112]), tol=20)
    assert d.tolist() == [1]


def test_match_pairs_agrees_with_rpeak_eval() -> None:
    from src.denoising.rpeak_eval import match_peaks

    rng = np.random.default_rng(0)
    for _ in range(30):
        ref = np.sort(rng.choice(5000, 40, replace=False))
        det = np.sort(rng.choice(5000, 55, replace=False))
        d = match_pairs(ref, det, tol=30)
        ref_hit, det_hit = match_peaks(ref, det, 30)
        assert np.array_equal(det_hit, d >= 0)
        hit = np.zeros(len(ref), dtype=bool)
        hit[d[d >= 0]] = True
        assert np.array_equal(hit, ref_hit)
        assert len(set(d[d >= 0].tolist())) == int((d >= 0).sum())
        assert np.all(np.abs(ref[d[d >= 0]] - det[d >= 0]) <= 30)


def test_label_peaks_classes_fp_fn_and_ignored() -> None:
    tol = 54  # 150 ms ở 360 Hz
    ann_pos = np.array([1000, 2000, 3000, 4000, 5000, 6000, 9990])
    ann_cls = np.array([A["N"], A["S"], A["V"], A["F"], A["N"], A["V"], A["N"]])
    n = 9980  # annotation 9990 nằm ngoài phần tín hiệu dùng được
    det = np.array([1010, 1040, 2050, 3100, 4005, 7000, 9975])
    label, missed = label_peaks(det, ann_pos, ann_cls, n, tol, CLS)
    # 1010 -> N; 1040 thừa (N đã ghép) -> đỉnh giả; 2050 -> S (lệch 50 <= 54); 3100 lệch 100 -> đỉnh giả
    # 4005 -> F -> bỏ qua; 7000 -> đỉnh giả; 9975 ghép annotation ngoài vùng -> bỏ qua
    assert label.tolist() == [0, UNMATCHED, 1, UNMATCHED, IGNORED, UNMATCHED, IGNORED]
    # sót: V@3000, N@5000, V@6000; F không tính; N@9990 ngoài vùng không tính
    assert missed.tolist() == [1, 0, 2]


# --------------------------------------------------------------------------- RR từ đỉnh tự động
def test_rr_from_peaks_uses_detected_positions() -> None:
    fs = 360
    det = np.array([100, 460, 820, 1360, 1720])  # RR 1, 1, 1.5, 1 s
    rr = rr_from_peaks(det, fs, local_window=10)
    assert np.allclose(rr, causal_rr_features(det, fs, 10))
    assert np.allclose(rr[:, 0], [1, 1, 1, 1.5, 1])          # pre-RR (nhịp đầu lấy RR đầu)
    assert np.allclose(rr[:, 1], [1, 1, 1.5, 1, 1])          # post-RR (nhịp cuối lấy pre-RR)
    assert np.allclose(rr[3, 3], (1 + 1 + 1.5) / 3)          # average lũy tiến
    # một đỉnh giả chen vào làm đổi RR của nhịp lân cận: RR thật sự phụ thuộc phát hiện
    det2 = np.sort(np.append(det, 1000))
    rr2 = rr_from_peaks(det2, fs, 10)
    assert np.isclose(rr2[3, 0], 0.5) and np.isclose(rr2[4, 0], 1.0)
    assert rr_from_peaks(np.array([5]), fs, 10).shape == (1, 8)


# --------------------------------------------------------------------------- metric đầu-cuối
def test_end_to_end_metric_counts_missed_as_fn_and_false_peaks_as_fp() -> None:
    k = 3
    # bản ghi 0: N->N, N->N, S->N, V->V, đỉnh giả dự đoán S, đỉnh F (bỏ qua); sót 1 V
    label = np.array([0, 0, 1, 2, UNMATCHED, IGNORED])
    pred = np.array([0, 0, 0, 2, 1, 2])
    rec = np.zeros(6, dtype=np.int64)
    missed = np.array([[0, 0, 1]])
    c = extended_confusion(label, pred, rec, missed, 1, k)
    assert c.shape == (1, 4, 4)
    assert c[0, 3, 1] == 1 and c[0, 2, 3] == 1 and c[0].sum() == 6  # đỉnh F không được đếm
    p, r, f = e2e_scores(c[0])
    # N: TP 2, dự đoán 3 (2 N + 1 S) -> +P 2/3; thật 2 -> Se 1
    assert np.isclose(p[0], 2 / 3) and np.isclose(r[0], 1.0)
    # S: TP 0, dự đoán 1 (đỉnh giả) -> F1 0; V: TP 1, dự đoán 1, thật 2 (1 sót) -> Se 0.5, +P 1
    assert np.isclose(f[1], 0.0)
    assert np.isclose(r[2], 0.5) and np.isclose(p[2], 1.0)
    # chỉ nhịp ghép được: V không sót, S không có FP từ đỉnh giả
    pm, rm, fm = matched_scores(c[0])
    assert np.isclose(rm[2], 1.0) and np.isclose(pm[1], 0.0) and np.isclose(pm[0], 2 / 3)


# --------------------------------------------------------------------------- tín hiệu liên tục
def test_continuous_layout_and_reassembly() -> None:
    sig = np.arange(3 * 8, dtype=float)
    seg = sig.reshape(3, 8)
    records = np.array([7, 7, 7, 9, 9, 9])
    starts = np.array([0, 8, 16, 0, 8, 16])
    rec_ids, idx = continuous_layout(records, starts, 8)
    assert rec_ids.tolist() == [7, 9]
    cont = to_continuous(np.concatenate([seg, seg + 100]), idx)
    assert np.array_equal(cont[0], sig) and np.array_equal(cont[1], sig + 100)
    with pytest.raises(ValueError):
        continuous_layout(np.array([7, 7]), np.array([0, 16]), 8)   # thiếu đoạn
    with pytest.raises(ValueError):
        continuous_layout(np.array([7, 7]), np.array([0, 4]), 8)    # chồng lấp


def test_detection_counts_joint_band() -> None:
    seg_len, band, n = 100, 5, 400
    ann_pos = np.array([50, 150, 250, 350])
    ann_cls = np.full(4, A["N"])
    det = np.array([52, 150, 199, 350])  # 199 gần mối nối 200 -> FP gần mối nối; 250 bị sót (không gần mối nối)
    c = detection_counts(det, ann_pos, ann_cls, n, tol=18, seg_len=seg_len, band=band)
    assert c[:3].tolist() == [3, 1, 1]
    assert c[13] == 1 and c[14] == 0 and c[15] == 1 and c[16] == 1


def test_noisy_combo_matches_test_chunks() -> None:
    from src.data.datasets_paper import CleanSegments
    from src.data.dataset4 import Dataset4Data

    rng = np.random.default_rng(1)
    clean = rng.normal(size=(6, 64))
    seg = CleanSegments(clean, np.array([1, 1, 1, 2, 2, 2]), np.array([0, 64, 128] * 2))
    pools = {t: rng.normal(size=2000) for t in ("bw", "ma", "em")}
    data = Dataset4Data(segments=seg, split={"train": np.array([0, 1, 2]), "val": np.array([], dtype=int),
                                             "test": np.array([3, 4, 5])},
                        pools=pools, noise_types=["bw", "mix"], snr_train={"uniform": [-1, 1]}, snr_eval=[-5.0, 5.0],
                        eval_seed=7, test_pools={t: rng.normal(size=2000) for t in ("bw", "ma", "em")})
    chunks = list(data.test_chunks())
    for ti in range(2):
        for si in range(2):
            assert np.array_equal(noisy_test_combo(data, ti, si), chunks[ti * 2 + si].noisy)


# --------------------------------------------------------------------------- không có DS2 trong train/val
def test_no_ds2_in_train_val() -> None:
    cfg = load_cfg("configs/classify_ds1ds2_autobeat.yaml", [], debug=False)
    from src.utils.config import load_config

    dcfg = load_config(cfg["_classify"]["denoise_config"])
    s = load_splits(dcfg["splits_config"])
    assert not (set(s.ds1_train) | set(s.ds1_val)) & (set(s.ds2) | set(s.paced))
    assert sorted(s.ds1_val) == [101, 205, 207, 223]
    dbg = cfg["debug"]["records"]
    assert set(dbg["train"]) <= set(s.ds1_train) and set(dbg["val"]) <= set(s.ds1_val) and set(dbg["test"]) <= set(s.ds2)
    # các điều kiện huấn luyện chỉ đọc phần train/val
    assert set(cfg["train_conditions"].values()) <= {"clean", "noisy", "filtered"}


def test_check_parts_rejects_ds2_in_train() -> None:
    from types import SimpleNamespace

    s = load_splits("configs/splits.yaml")
    rec = np.array([s.ds1_train[0], s.ds2[0], s.ds2[1]])
    data = SimpleNamespace(segments=SimpleNamespace(record=rec),
                           split={"train": np.array([0, 1]), "val": np.array([], dtype=int), "test": np.array([2])})
    with pytest.raises(ValueError):
        check_parts(data, s)
    data.split = {"train": np.array([0]), "val": np.array([], dtype=int), "test": np.array([1, 2])}
    check_parts(data, s)


def test_near_joint_and_missed_near_joint() -> None:
    from src.classification.autobeat import missed_near_joint, near_joint

    assert near_joint(np.array([3, 98, 100, 103, 150, 398]), 100, 5, 400).tolist() == [False, True, True, True, False, False]
    ann_pos = np.array([50, 101, 250])
    ann_cls = np.array([A["N"], A["V"], A["S"]])
    det = np.array([50])  # V@101 (gần mối nối) và S@250 (không gần) bị sót
    assert missed_near_joint(det, ann_pos, ann_cls, 400, 18, CLS, 100, 5).tolist() == [0, 0, 1]


def test_realign_peaks_moves_to_abs_max() -> None:
    from src.classification.autobeat import realign_peaks

    x = np.zeros(3600)
    x[1005] = -5.0  # QRS âm (kiểu nhịp V): cực đại |.| tại 1005
    x[2000] = 3.0
    out = realign_peaks(x, np.array([995, 2010]), {"fs": 360, "clean_method": "neurokit", "realign": 18})
    assert abs(int(out[0]) - 1005) <= 1 and abs(int(out[1]) - 2000) <= 1


def test_classical_filter_matches_dataset4_eval_and_restores_dc() -> None:
    from src.classification.autobeat import ClassicalFilter
    from src.denoising.baselines import classical_denoise

    ccfg = {"restore_dc": True, "bandpass": {"low": 0.5, "high": 40.0, "order": 4},
            "wavelet": {"wavelet": "sym8", "level": None, "sigma": "finest", "baseline": "approx_zero",
                        "baseline_cutoff": 0.7, "mode": "symmetric"}}
    x = np.random.default_rng(0).normal(0.3, 1.0, (3, 1024))
    out = ClassicalFilter("bandpass_wavelet", 360, ccfg)(x)
    ref = classical_denoise("bandpass_wavelet", x, 360, ccfg)
    np.testing.assert_allclose(out, ref - ref.mean(-1, keepdims=True) + x.mean(-1, keepdims=True))
    np.testing.assert_allclose(out.mean(-1), x.mean(-1))


def test_load_stored_pairs_only_same_beats(tmp_path) -> None:
    from types import SimpleNamespace

    from src.classification.autobeat import load_stored

    rec = np.array([100, 103])
    c = np.random.default_rng(0).integers(0, 9, (2, 1, 2, 2, 4, 4))
    ctx = SimpleNamespace(noises=["bw"], snrs=[0.0, 5.0], cfg={"_debug": False, "eval": {
        "stored_results": [{"results": str(tmp_path), "conditions": ["C2"]}]}})
    meta = {"record_ids": rec, "noises": np.array(["bw"]), "snrs": np.array([0.0, 5.0])}
    other = c.copy()
    other[..., :3, :3] = np.roll(c[..., :3, :3], 1, axis=-1)  # dự đoán khác, số nhịp thật mỗi lớp giữ nguyên
    np.savez(tmp_path / "counts.npz", **meta, C2__waveform_rr=other)
    np.savez(tmp_path / "counts_nojoint.npz", **meta, C2__waveform_rr=other)
    counts, nj = {("C3r", "waveform_rr"): c}, {("C3r", "waveform_rr"): c}
    load_stored(ctx, counts, nj, rec, lambda m: None)
    assert np.array_equal(counts[("C2", "waveform_rr")], other)
    bad = other.copy()
    bad[0, 0, 0, 0, 1, 1] += 1  # thêm một nhịp S: không cùng tập nhịp
    np.savez(tmp_path / "counts.npz", **meta, C2__waveform_rr=bad)
    with pytest.raises(RuntimeError):
        load_stored(ctx, {("C3r", "waveform_rr"): c}, {}, rec, lambda m: None)
