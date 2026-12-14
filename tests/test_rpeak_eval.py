"""Test chấm phát hiện R-peak: ghép cặp trong dung sai, không ghép trùng, loại annotation không phải nhịp, vùng chấm."""
import numpy as np
import pytest

from src.denoising.rpeak_eval import (
    N_BASE, beat_annotations, boot_metrics, detect_rpeaks, match_peaks, prf, score_segment, segment_annotations,
)

CLASSES = ["N", "S", "V", "F", "Q"]


def test_match_within_tolerance():
    ref = np.array([100, 400, 700])
    det = np.array([110, 425, 690])          # 10, 25, 10 mẫu
    rh, dh = match_peaks(ref, det, tol=18)
    assert rh.tolist() == [True, False, True]
    assert dh.tolist() == [True, False, True]
    rh, dh = match_peaks(ref, det, tol=25)   # biên dung sai tính là khớp
    assert rh.all() and dh.all()


def test_match_one_to_one_and_nearest():
    # Hai đỉnh quanh một annotation: chỉ một được ghép (gần hơn), đỉnh còn lại là FP.
    rh, dh = match_peaks(np.array([100]), np.array([95, 103]), tol=18)
    assert rh.tolist() == [True] and dh.tolist() == [False, True]
    # Một đỉnh giữa hai annotation: ghép với annotation gần hơn, annotation kia là FN.
    rh, dh = match_peaks(np.array([100, 130]), np.array([112]), tol=18)
    assert rh.tolist() == [True, False] and dh.tolist() == [True]
    # Ưu tiên toàn cục: annotation 100 lấy đỉnh 118 (cách 18) để 140 lấy 125 thì tệ hơn; tham lam theo khoảng cách
    # cho 125-140 (15) trước, rồi 100-118 (18).
    rh, dh = match_peaks(np.array([100, 140]), np.array([118, 125]), tol=18)
    assert rh.all() and dh.all()
    # Không có gì để ghép.
    rh, dh = match_peaks(np.array([], dtype=int), np.array([5]), tol=18)
    assert rh.size == 0 and dh.tolist() == [False]


def test_match_no_duplicates_random():
    rng = np.random.default_rng(0)
    for _ in range(50):
        ref = np.sort(rng.choice(2000, 15, replace=False))
        det = np.sort(rng.choice(2000, 20, replace=False))
        rh, dh = match_peaks(ref, det, tol=18)
        assert rh.sum() == dh.sum()          # ghép một-một
        # mỗi annotation đã ghép có một đỉnh đã ghép trong dung sai
        for r in ref[rh]:
            assert np.any(np.abs(det[dh] - r) <= 18)


def test_beat_annotations_drops_non_beats():
    symbols = ["+", "N", "~", "V", "|", "A", "x", '"', "F", "/", "!", "["]
    samples = np.arange(len(symbols)) * 100
    pos, cls = beat_annotations(symbols, samples, CLASSES)
    assert pos.tolist() == [100, 300, 500, 800, 900]
    assert [CLASSES[c] for c in cls] == ["N", "V", "S", "F", "Q"]
    pos, cls = beat_annotations(symbols, samples, ["N", "S", "V"])   # lớp ngoài danh sách -> -1, vẫn là nhịp
    assert cls.tolist() == [0, 2, 1, -1, -1]


def test_score_segment_margins_and_neighbours():
    L, tol, k = 1000, 18, len(CLASSES)
    ref = np.array([-10, 50, 300, 600, 980])            # -10: nhịp đoạn trước; 50 và 980 ngoài vùng chấm
    cls = np.array([0, 0, 2, 1, 0])
    det = np.array([5, 52, 305, 800, 975])              # 5 khớp nhịp -10 (ngoài vùng), 800 là FP
    out = score_segment(det, ref, cls, L, tol, margin=100, k=k, margin_end=50)
    tp, fp, fn = out[:N_BASE]
    assert (tp, fp, fn) == (1, 1, 1)                    # 300 TP, 600 FN, 800 FP
    assert out[N_BASE + 2] == 1 and out[N_BASE + 1] == 0   # TP lớp V, S bị lỡ
    assert out[N_BASE + k:].tolist() == [0, 1, 1, 0, 0]


def test_segment_annotations_relative_positions():
    ann = {7: (np.array([10, 1020, 1030, 1050, 2100]), np.array([0, 1, 2, 0, 0]))}
    out = segment_annotations(np.array([7, 7]), np.array([0, 1024]), ann, 1024, tol=18)
    assert out[0][0].tolist() == [10, 1020, 1030]       # 1030 < 1024 + 18
    assert out[1][0].tolist() == [-4, 6, 26]


def test_prf_and_bootstrap_identity():
    se, ppv, f1 = prf(90, 10, 10)
    assert se == pytest.approx(0.9) and ppv == pytest.approx(0.9) and f1 == pytest.approx(0.9)
    cc = np.zeros((2, 3, N_BASE + 10), dtype=np.int64)  # (seed, rec, F)
    cc[0, :, :3] = [[9, 1, 1], [5, 0, 5], [10, 0, 0]]
    cc[1, :, :3] = [[8, 2, 2], [5, 0, 5], [10, 0, 0]]
    m = boot_metrics(cc, np.ones((1, 3)))[0]
    f1_0 = prf(24, 1, 6)[2]
    f1_1 = prf(23, 2, 7)[2]
    assert m[2] == pytest.approx((f1_0 + f1_1) / 2)


def test_detect_rpeaks_synthetic():
    nk = pytest.importorskip("neurokit2")
    ecg = nk.ecg_simulate(duration=10, sampling_rate=360, heart_rate=70, noise=0.0, random_state=1)
    det, ok = detect_rpeaks(ecg[:1024], 360, "neurokit", "neurokit", pad=180)
    full, _ = detect_rpeaks(ecg, 360, "neurokit", "neurokit")
    assert ok
    # đệm giúp giữ cả nhịp trong 0.3 s đầu đoạn; các đỉnh khác trùng với phát hiện trên tín hiệu dài
    ref = full[(full > 120) & (full < 1000)]
    rh, _ = match_peaks(ref, det, tol=5)
    assert rh.all()
    assert det.min() >= 0 and det.max() < 1024
