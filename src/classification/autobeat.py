"""Phân loại N/S/V inter-patient DS1/DS2 với R-peak TỰ ĐỘNG: vị trí nhịp và RR lấy từ đỉnh neurokit2 phát hiện trên chính
tín hiệu mỗi điều kiện nhìn thấy; annotation chỉ dùng để gán nhãn và chấm điểm.

Thiết kế (siêu tham số: `configs/classify_ds1ds2_autobeat.yaml`; dữ liệu, nhiễu, cửa sổ nhịp, RR, CNN, huấn luyện: lấy nguyên
từ `classify_config` -> `denoise_config` Dataset IV, nên chỉ khác các thí nghiệm cũ ở nguồn vị trí nhịp/RR):

- **Tín hiệu liên tục.** Các đoạn 1024 mẫu của Dataset IV không chồng lấp và phủ liên tục từng bản ghi từ mẫu 0 (bỏ 784 mẫu cuối),
  `continuous_layout` kiểm tra lại điều này. Sạch / nhiễu / đã lọc đều được ghép theo bản ghi thành 649 216 mẫu. Nhiễu được cộng
  (và chỉnh SNR) độc lập theo đoạn như mọi thí nghiệm trước, nên ở mỗi mối nối hai đoạn nhiễu đổi đột ngột; MP-ECGNet khử theo
  đoạn rồi ghép. Ảnh hưởng mối nối được đo riêng (`joint_band_ms`).
- **Phát hiện:** `nk.ecg_clean` + `nk.ecg_peaks` (method neurokit) trên cả bản ghi liên tục (`rpeak_eval.detect_rpeaks`).
- **Gán nhãn:** ghép một-một đỉnh - annotation nhịp (mọi lớp AAMI) gần nhất trong ±150 ms (tham lam toàn cục, `match_pairs`).
  Đỉnh ghép với N/S/V -> nhãn đó. Đỉnh ghép với F/Q, hoặc với annotation nằm ngoài phần tín hiệu dùng được, -> bỏ qua (như code cũ:
  F/Q không được phân loại, không gộp). Đỉnh không ghép được -> đỉnh giả.
- **Nhịp và RR:** cùng cửa sổ `[p - before, p + after)` z-score, cùng 8 đặc trưng RR nhân quả (`causal_rr_features`) nhưng tính
  trên chuỗi đỉnh phát hiện (mọi đỉnh, kể cả đỉnh giả).
- **Metric đầu-cuối (chính):** confusion mở rộng `(K + 1) x (K + 1)`: hàng K = đỉnh giả (FP cho lớp mô hình dự đoán), cột K = nhịp
  annotation N/S/V không được phát hiện (FN của lớp đó). Metric "chỉ nhịp ghép được" dùng khối `K x K`.
- **Huấn luyện:** chỉ trên đỉnh ghép được N/S/V của DS1_train; chọn epoch theo macro-F1 đầu-cuối trên DS1_val (cùng loại tín hiệu).

Giai đoạn (`--stage`): denoise (GPU, cache float16) -> detect -> train -> evaluate -> report; mỗi giai đoạn chạy tiếp được.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.aami import AAMI_CLASSES
from src.utils.config import load_config, resolve_path, setup_console

STAGES = ("denoise", "detect", "train", "evaluate", "report")
SIGNALS = ("clean", "noisy", "filtered")
PARTS = ("train", "val", "test")
UNMATCHED = -1   # đỉnh không ghép được annotation nhịp nào: đỉnh giả
IGNORED = -2     # đỉnh ghép với F/Q hoặc annotation ngoài vùng dùng được: không phân loại, không chấm
ALL = "all"
N_DET = 3 + 2 * len(AAMI_CLASSES) + 4  # TP, FP, FN, TP theo lớp, số annotation theo lớp, FP/FN trong vùng mối nối, FP/FN tổng
_EPS = 1e-8


# =========================================================================== phần thuần numpy (có test)
def continuous_layout(records: np.ndarray, starts: np.ndarray, seg_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Bố cục ghép đoạn thành tín hiệu liên tục theo bản ghi.

    Args:
        records, starts: bản ghi và mẫu bắt đầu của từng đoạn (theo thứ tự trong phần).

    Returns:
        `(rec_ids, idx)`: `idx (n_rec, n_seg)` là chỉ số đoạn (trong phần) theo thứ tự thời gian.
        Ném `ValueError` nếu một bản ghi không phủ liên tục từ 0 (thiếu đoạn, chồng lấp) hoặc số đoạn khác nhau.
    """
    rec_ids = np.unique(records)
    rows = []
    for r in rec_ids:
        sel = np.flatnonzero(records == r)
        sel = sel[np.argsort(starts[sel], kind="stable")]
        if not np.array_equal(starts[sel], np.arange(len(sel)) * seg_len):
            raise ValueError(f"Bản ghi {r}: các đoạn không phủ liên tục từ mẫu 0 với bước {seg_len}.")
        rows.append(sel)
    if len({len(s) for s in rows}) > 1:
        raise ValueError("Các bản ghi có số đoạn khác nhau.")
    return rec_ids, np.stack(rows) if rows else np.empty((0, 0), dtype=np.int64)


def to_continuous(seg_signals: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """`(n_seg_phần, L)` -> `(n_rec, n_seg * L)` theo bố cục `idx`."""
    return seg_signals[idx].reshape(idx.shape[0], -1)


def match_pairs(ref: np.ndarray, det: np.ndarray, tol: int) -> np.ndarray:
    """Ghép một-một annotation `ref` với đỉnh `det` khi `|ref - det| <= tol`, ưu tiên cặp gần nhất (tham lam toàn cục).

    Cùng quy tắc và cách phá hòa với `src.denoising.rpeak_eval.match_peaks` (khoảng cách, chỉ số annotation, chỉ số đỉnh).

    Returns:
        `det_ref (len(det),)`: chỉ số annotation được ghép với mỗi đỉnh, -1 nếu không ghép được.
    """
    ref, det = np.asarray(ref, dtype=np.int64), np.asarray(det, dtype=np.int64)
    det_ref = np.full(len(det), -1, dtype=np.int64)
    if len(ref) == 0 or len(det) == 0:
        return det_ref
    order = np.argsort(det, kind="stable")
    ds = det[order]
    lo, hi = np.searchsorted(ds, ref - tol, "left"), np.searchsorted(ds, ref + tol, "right")
    cnt = hi - lo
    total = int(cnt.sum())
    if total == 0:
        return det_ref
    ri = np.repeat(np.arange(len(ref)), cnt)
    dj = np.repeat(lo, cnt) + (np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    dist = np.abs(ds[dj] - ref[ri])
    dorig = order[dj]
    ref_hit = np.zeros(len(ref), dtype=bool)
    for k in np.lexsort((dorig, ri, dist)):
        i, j = ri[k], dorig[k]
        if not ref_hit[i] and det_ref[j] < 0:
            ref_hit[i] = True
            det_ref[j] = i
    return det_ref


def task_remap(classes: list[str]) -> np.ndarray:
    """Chỉ số AAMI (0..4) -> chỉ số trong `classes`, -1 nếu không thuộc bài toán."""
    return np.array([classes.index(c) if c in classes else -1 for c in AAMI_CLASSES], dtype=np.int64)


def label_peaks(det: np.ndarray, ann_pos: np.ndarray, ann_aami: np.ndarray, n_samples: int, tol: int,
                classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Gán nhãn đỉnh phát hiện bằng annotation nhịp.

    Args:
        det: đỉnh phát hiện (mẫu, trong `[0, n_samples)`).
        ann_pos, ann_aami: mọi annotation nhịp của bản ghi (vị trí, chỉ số AAMI). Annotation `>= n_samples` (phần bị bỏ
            cuối bản ghi) vẫn tham gia ghép để đỉnh gần đó không bị tính là đỉnh giả, nhưng không được chấm.
        tol: dung sai ghép (mẫu).

    Returns:
        `(label, missed)`: `label (len(det),)` là chỉ số lớp bài toán, `UNMATCHED` hoặc `IGNORED`; `missed (K,)` số annotation
        thuộc bài toán trong `[0, n_samples)` không được ghép.
    """
    remap = task_remap(classes)
    det_ref = match_pairs(ann_pos, det, tol)
    label = np.full(len(det), UNMATCHED, dtype=np.int64)
    hit = det_ref >= 0
    ref = det_ref[hit]
    k_ref = remap[ann_aami[ref]]
    inside = (ann_pos[ref] >= 0) & (ann_pos[ref] < n_samples)
    label[hit] = np.where((k_ref >= 0) & inside, k_ref, IGNORED)
    ref_hit = np.zeros(len(ann_pos), dtype=bool)
    ref_hit[ref] = True
    k_all = remap[ann_aami]
    miss = (~ref_hit) & (k_all >= 0) & (ann_pos >= 0) & (ann_pos < n_samples)
    return label, np.bincount(k_all[miss], minlength=len(classes)).astype(np.int64)


def rr_from_peaks(det: np.ndarray, fs: int, local_window: int) -> np.ndarray:
    """8 đặc trưng RR (`ds1ds2_cnn.RR_NAMES`) của mọi đỉnh phát hiện, cùng định nghĩa nhân quả như cách cũ.

    Ít hơn 2 đỉnh (tín hiệu suy biến): RR = 1 s, mọi tỉ số = 1.
    """
    from src.classification.ds1ds2_cnn import RR_NAMES, causal_rr_features

    det = np.asarray(det, dtype=np.int64)
    if len(det) < 2:
        out = np.ones((len(det), len(RR_NAMES)), dtype=np.float32)
        return out
    return causal_rr_features(det, fs, local_window)


def cut_continuous(signals: np.ndarray, rec_index: np.ndarray, pos: np.ndarray, before: int, after: int,
                   pad_mode: str = "edge") -> np.ndarray:
    """Cắt cửa sổ `[p - before, p + after)` từ `signals (n_rec, n)` rồi z-score từng nhịp; đệm biên để mọi đỉnh cắt được."""
    from src.classification.quick_two_class import cut_beats

    padded = np.pad(np.asarray(signals, dtype=np.float32), ((0, 0), (before, after)), mode=pad_mode)
    return cut_beats(padded, rec_index, np.asarray(pos, dtype=np.int64) + before, before, after)


def extended_confusion(label: np.ndarray, pred: np.ndarray, rec_index: np.ndarray, missed: np.ndarray, n_rec: int,
                       k: int) -> np.ndarray:
    """Confusion đầu-cuối `(n_rec, K + 1, K + 1)`.

    Hàng: lớp thật 0..K-1, hàng K = đỉnh giả. Cột: lớp dự đoán 0..K-1, cột K = nhịp bị bỏ sót (không có đỉnh).
    Đỉnh `IGNORED` không được đếm. `missed (n_rec, K)`.
    """
    m = label != IGNORED
    row = np.where(label[m] == UNMATCHED, k, label[m])
    idx = (rec_index[m] * (k + 1) + row) * (k + 1) + pred[m]
    c = np.bincount(idx, minlength=n_rec * (k + 1) ** 2).reshape(n_rec, k + 1, k + 1)
    c[:, :k, k] += np.asarray(missed, dtype=np.int64).reshape(n_rec, k)
    return c


def e2e_scores(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(+P, Se, F1)` của K lớp từ confusion mở rộng `(..., K + 1, K + 1)`: đỉnh giả -> FP, nhịp sót -> FN. Mẫu số 0 -> 0."""
    k = c.shape[-1] - 1
    tp = np.diagonal(c, axis1=-2, axis2=-1)[..., :k].astype(np.float64)
    pred_tot = c.sum(axis=-2)[..., :k].astype(np.float64)
    true_tot = c.sum(axis=-1)[..., :k].astype(np.float64)
    return tp / np.maximum(pred_tot, 1), tp / np.maximum(true_tot, 1), 2 * tp / np.maximum(pred_tot + true_tot, 1)


def matched_scores(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Như `e2e_scores` nhưng chỉ trên nhịp ghép được (khối K x K)."""
    from src.classification.ds1ds2_cnn import scores_from_confusion

    k = c.shape[-1] - 1
    return scores_from_confusion(c[..., :k, :k])


SCORERS: dict[str, Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
    "e2e": e2e_scores, "matched": matched_scores}


def near_joint(p: np.ndarray, seg_len: int, band: int, n_samples: int) -> np.ndarray:
    """True nếu vị trí cách một mối nối đoạn (bội số dương của `seg_len`, bên trong tín hiệu) không quá `band` mẫu."""
    p = np.asarray(p, dtype=np.int64)
    r = np.mod(p, seg_len)
    d = np.minimum(r, seg_len - r)
    return (d <= band) & (p > band) & (p < n_samples - band)


def missed_near_joint(det: np.ndarray, ann_pos: np.ndarray, ann_aami: np.ndarray, n_samples: int, tol: int,
                      classes: list[str], seg_len: int, band: int) -> np.ndarray:
    """Số annotation thuộc bài toán bị sót (như `label_peaks`) nằm trong vùng mối nối, theo lớp `(K,)`."""
    remap = task_remap(classes)
    det_ref = match_pairs(ann_pos, det, tol)
    hit = np.zeros(len(ann_pos), dtype=bool)
    hit[det_ref[det_ref >= 0]] = True
    k_all = remap[ann_aami]
    m = (~hit) & (k_all >= 0) & (ann_pos >= 0) & (ann_pos < n_samples) & near_joint(ann_pos, seg_len, band, n_samples)
    return np.bincount(k_all[m], minlength=len(classes)).astype(np.int64)


def detection_counts(det: np.ndarray, ann_pos: np.ndarray, ann_aami: np.ndarray, n_samples: int, tol: int, seg_len: int,
                     band: int) -> np.ndarray:
    """Đếm phát hiện R-peak `(N_DET,)` trên một bản ghi liên tục, chấm mọi annotation nhịp trong `[0, n_samples)`.

    `[TP, FP, FN, TP lớp N..Q, số annotation N..Q, FP gần mối nối, FN gần mối nối, FP tổng, FN tổng]`;
    "gần mối nối" = cách bội số dương của `seg_len` (trong tín hiệu) không quá `band` mẫu.
    """
    det_ref = match_pairs(ann_pos, det, tol)
    ref_hit = np.zeros(len(ann_pos), dtype=bool)
    ref_hit[det_ref[det_ref >= 0]] = True
    inside = (ann_pos >= 0) & (ann_pos < n_samples)
    fp_mask = det_ref < 0
    fn_mask = (~ref_hit) & inside
    n_cls = len(AAMI_CLASSES)
    out = np.zeros(N_DET, dtype=np.int64)
    out[0] = np.count_nonzero(ref_hit & inside)
    out[1] = np.count_nonzero(fp_mask)
    out[2] = np.count_nonzero(fn_mask)
    out[3:3 + n_cls] = np.bincount(ann_aami[ref_hit & inside], minlength=n_cls)
    out[3 + n_cls:3 + 2 * n_cls] = np.bincount(ann_aami[inside], minlength=n_cls)

    out[3 + 2 * n_cls] = np.count_nonzero(fp_mask & near_joint(np.asarray(det), seg_len, band, n_samples))
    out[4 + 2 * n_cls] = np.count_nonzero(fn_mask & near_joint(ann_pos, seg_len, band, n_samples))
    out[5 + 2 * n_cls] = out[1]
    out[6 + 2 * n_cls] = out[2]
    return out


def prf(tp: Any, fp: Any, fn: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Se, +P, F1 phát hiện; mẫu số 0 -> nan."""
    tp, fp, fn = (np.asarray(v, dtype=np.float64) for v in (tp, fp, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / (tp + fn), tp / (tp + fp), 2 * tp / (2 * tp + fp + fn)


def noisy_test_combo(data: Any, ti: int, si: int) -> np.ndarray:
    """Tín hiệu nhiễu test của tổ hợp (loại nhiễu `ti`, SNR `si`), y hệt `Dataset4Data.test_chunks()` (cùng RNG)."""
    from src.data.noise import add_noise, sample_noise

    clean = data.clean("test").astype(np.float64)
    n, length = clean.shape
    rng = np.random.default_rng([data.eval_seed * 10 + 2, ti, si])
    t, snr = data.noise_types[ti], float(data.snr_eval[si])
    noisy = np.empty(clean.shape, dtype=np.float64)
    for i in range(n):
        noisy[i] = add_noise(clean[i], sample_noise(data.test_pools, t, length, rng), snr)
    return noisy


# =========================================================================== bảng nhịp của một tín hiệu
@dataclass
class BeatSet:
    """Đỉnh phát hiện của một tập tín hiệu (mỗi bản ghi một tín hiệu liên tục) cùng nhãn, RR, thống kê."""

    rec_ids: np.ndarray     # (n_rec,)
    record: np.ndarray      # (m,) chỉ số bản ghi trong rec_ids
    pos: np.ndarray         # (m,) vị trí đỉnh
    label: np.ndarray       # (m,) lớp bài toán | UNMATCHED | IGNORED
    rr: np.ndarray          # (m, 8) RR thô (giây / tỉ số)
    missed: np.ndarray      # (n_rec, K)
    det: np.ndarray         # (n_rec, N_DET) đếm phát hiện R-peak (dung sai rpeak)
    fails: int              # số lần neurokit lỗi

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **{k: getattr(self, k) for k in self.__dataclass_fields__})
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "BeatSet":
        with np.load(path) as z:
            return cls(**{k: (int(z[k]) if k == "fails" else z[k]) for k in cls.__dataclass_fields__})


def realign_peaks(x: np.ndarray, det: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """Dời mỗi đỉnh tới cực đại |nk.ecg_clean(x)| trong ±`realign` mẫu (biến thể chẩn đoán căn cửa sổ)."""
    import neurokit2 as nk

    c = np.abs(np.asarray(nk.ecg_clean(x, sampling_rate=p["fs"], method=p["clean_method"])))
    w = int(p["realign"])
    win = np.clip(det[:, None] + np.arange(-w, w + 1)[None, :], 0, len(c) - 1)
    return win[np.arange(len(det)), c[win].argmax(axis=1)]


def build_beat_set(signals: np.ndarray, rec_ids: np.ndarray, ann: dict[int, tuple[np.ndarray, np.ndarray]],
                   p: dict[str, Any]) -> BeatSet:
    """Phát hiện đỉnh trên từng tín hiệu liên tục, gán nhãn, tính RR và đếm phát hiện."""
    from src.denoising.rpeak_eval import detect_rpeaks

    parts: dict[str, list] = {k: [] for k in ("record", "pos", "label", "rr")}
    missed, det_counts, fails = [], [], 0
    n = signals.shape[1]
    for i, r in enumerate(rec_ids):
        det, ok = detect_rpeaks(signals[i], p["fs"], p["clean_method"], p["peaks_method"], p["pad"], p["pad_mode"])
        fails += not ok
        if p.get("realign", 0) > 0 and len(det):
            det = realign_peaks(signals[i], det, p)
        det = np.unique(det)
        pos, aami = ann[int(r)]
        lab, miss = label_peaks(det, pos, aami, n, p["label_tol"], p["classes"])
        parts["record"].append(np.full(len(det), i, dtype=np.int64))
        parts["pos"].append(det)
        parts["label"].append(lab)
        parts["rr"].append(rr_from_peaks(det, p["fs"], p["local_window"]))
        missed.append(miss)
        det_counts.append(detection_counts(det, pos, aami, n, p["rpeak_tol"], p["seg_len"], p["band"]))
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    return BeatSet(np.asarray(rec_ids, dtype=np.int64), cat["record"], cat["pos"], cat["label"], cat["rr"].astype(np.float32),
                   np.stack(missed), np.stack(det_counts), fails)


# =========================================================================== config và dữ liệu
def load_cfg(path: str, overrides: list[str], debug: bool) -> dict[str, Any]:
    """Đọc config, gộp các mục dùng chung từ `classify_config`; debug thu nhỏ và thêm hậu tố thư mục."""
    import yaml

    from src.denoising.common import _set_nested
    from src.pipeline.task_aware import read_config_tree

    cfg = read_config_tree(path)
    for ov in overrides:
        key, _, val = ov.partition("=")
        _set_nested(cfg, key.strip(), yaml.safe_load(val))
    ccfg = load_config(cfg["classify_config"])
    cfg["_classify"] = ccfg
    cfg["_debug"] = bool(debug)
    cfg["_train"] = {**ccfg["train"], **(cfg.get("train_overrides") or {})}
    cfg["_realizations"] = int(ccfg["noise_train"]["realizations"])
    cfg["_bootstrap"] = int(cfg["eval"]["bootstrap_samples"])
    if debug:
        d = cfg["debug"]
        cfg["_train"].update(max_epochs=int(d["max_epochs"]), seeds=list(d["seeds"]), device=d["device"])
        cfg["_realizations"] = int(d["realizations"])
        cfg["_bootstrap"] = int(d["bootstrap_samples"])
        cfg["denoiser"]["device"] = d["device"]
        cfg["paths"] = {k: v + d["suffix"] for k, v in cfg["paths"].items()}
    cfg["_seeds"] = [int(s) for s in cfg["_train"]["seeds"]]
    cfg["_classes"] = list(ccfg["tasks"][cfg["task"]])
    return cfg


@dataclass
class Ctx:
    """Dữ liệu dùng chung của mọi giai đoạn."""

    cfg: dict[str, Any]
    data: Any                                   # Dataset4Data
    layout: dict[str, tuple[np.ndarray, np.ndarray]]
    ann: dict[int, tuple[np.ndarray, np.ndarray]]
    fs: int
    seg_len: int
    params: dict[str, Any]
    cache: Path
    splits: Any

    @property
    def noises(self) -> list[str]:
        return list(self.data.noise_types)

    @property
    def snrs(self) -> list[float]:
        return [float(s) for s in self.data.snr_eval]

    def combos(self) -> Iterator[tuple[int, int, str]]:
        for ti, n in enumerate(self.noises):
            for si, s in enumerate(self.snrs):
                yield ti, si, f"{n}_{s:g}"


def build_ctx(cfg: dict[str, Any]) -> Ctx:
    """Dựng Dataset IV (đủ đoạn), chọn tập con liên tục khi debug, kiểm tra inter-patient và tính liên tục."""
    from src.classification.ds1ds2_cnn import load_all_annotations
    from src.data.dataset4 import Dataset4Data, check_inter_patient
    from src.data.splits import load_splits
    from src.denoising.common import build_data, data_dirs, load_experiment_config

    ccfg = cfg["_classify"]
    dcfg = load_experiment_config(ccfg["denoise_config"], [], debug=False)
    if dcfg["dataset"]["normalization"] != "noisy_ref":
        raise ValueError("Cần config khử nhiễu noisy_ref.")
    mitdb_dir, _, fs = data_dirs(dcfg)
    data = build_data(dcfg)
    if not isinstance(data, Dataset4Data):
        raise TypeError("Chỉ chạy trên Dataset IV.")
    splits = load_splits(dcfg["splits_config"])
    seg = data.segments
    if cfg["_debug"]:
        dbg, m = cfg["debug"], int(cfg["debug"]["segments_per_record"])
        new = {}
        for part in PARTS:
            idx = data.split[part]
            keep = [idx[(seg.record[idx] == r)][:m] for r in dbg["records"][part]]
            new[part] = np.sort(np.concatenate(keep))
        data.split = new
    check_inter_patient(seg.record, data.split, splits)
    check_parts(data, splits)
    seg_len = seg.clean.shape[-1]
    layout = {p: continuous_layout(seg.record[data.split[p]], seg.start[data.split[p]], seg_len) for p in PARTS}
    ann = load_all_annotations(mitdb_dir, sorted({int(r) for p in PARTS for r in layout[p][0]}))
    det = cfg["detector"]
    params = {"fs": fs, "clean_method": det["clean_method"], "peaks_method": det["peaks_method"],
              "pad": int(round(float(det["pad_ms"]) * fs / 1000)), "pad_mode": det["pad_mode"],
              "label_tol": int(round(float(cfg["matching"]["label_tolerance_ms"]) * fs / 1000)),
              "rpeak_tol": int(round(float(cfg["matching"]["rpeak_tolerance_ms"]) * fs / 1000)),
              "band": int(round(float(cfg["matching"]["joint_band_ms"]) * fs / 1000)), "seg_len": seg_len,
              "classes": cfg["_classes"], "local_window": int(cfg["_classify"]["rr"]["local_window"]),
              "realign": int(round(float(det.get("realign_ms") or 0) * fs / 1000))}
    cache = resolve_path(cfg["paths"]["cache_dir"])
    return Ctx(cfg, data, layout, ann, fs, seg_len, params, cache, splits)


def check_parts(data: Any, splits: Any) -> None:
    """Ném lỗi nếu train/val chứa bản ghi DS2 hoặc máy tạo nhịp, hay test chứa bản ghi DS1."""
    recs = {p: set(data.segments.record[data.split[p]].tolist()) for p in PARTS}
    bad = set(splits.ds2) | set(splits.paced)
    for p in ("train", "val"):
        if recs[p] & bad:
            raise ValueError(f"Phần {p} chứa bản ghi DS2/máy tạo nhịp: {sorted(recs[p] & bad)}")
    if recs["test"] & (set(splits.ds1) | set(splits.paced)):
        raise ValueError(f"Test chứa bản ghi DS1/máy tạo nhịp: {sorted(recs['test'] & (set(splits.ds1) | set(splits.paced)))}")


def versions(ctx: Ctx, part: str, signal: str) -> list[str]:
    """Tên các phiên bản tín hiệu của (phần, loại tín hiệu)."""
    if signal == "clean":
        return ["c"]
    if part == "train":
        return [f"r{r}" for r in range(ctx.cfg["_realizations"])]
    if part == "val":
        return [f"v{v}" for v in range(len(ctx.noises))]
    return [name for _, _, name in ctx.combos()]


def cache_key(ctx: Ctx) -> dict[str, Any]:
    """Mọi thứ quyết định nội dung cache; ghi vào `cache_dir/key.json` và kiểm tra mỗi lần chạy."""
    c = ctx.cfg
    return {"dataset": c["_classify"]["denoise_config"], "noise_train": c["_classify"]["noise_train"],
            "realizations": c["_realizations"], "denoiser": {k: c["denoiser"][k] for k in ("sha256_prefix", "model", "infer_amp")},
            "detector": c["detector"], "matching": c["matching"], "beats": c["_classify"]["beats"],
            "cut_pad_mode": c["beats"]["cut_pad_mode"], "rr": c["_classify"]["rr"], "task": c["_classes"],
            "split": {p: [int(v) for v in ctx.layout[p][0]] for p in PARTS}, "n_seg": int(ctx.layout["test"][1].shape[1])}


def check_cache(ctx: Ctx) -> None:
    key = json.loads(json.dumps(cache_key(ctx), default=str))
    path = ctx.cache / "key.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != key:
            raise RuntimeError(f"{path}: cache được tạo với cấu hình khác. Đổi paths.cache_dir hoặc xóa cache cũ. Dừng.")
    else:
        ctx.cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(key, indent=1), encoding="utf-8")


def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def filtered_path(ctx: Ctx, part: str, version: str) -> Path:
    name = "val" if part == "val" else version
    base = resolve_path(ctx.cfg["paths"]["filtered_dir"]) if ctx.cfg["paths"].get("filtered_dir") else ctx.cache / "filtered"
    return base / f"{part}_{name}.npy"


def beats_path(ctx: Ctx, part: str, signal: str, version: str) -> Path:
    return ctx.cache / "beats" / f"{part}_{signal}_{version}.npz"


def train_noisy(ctx: Ctx, r: int) -> np.ndarray:
    """Đoạn nhiễu train lần thứ `r`, y hệt `ds1ds2_cnn.prepare_train_val` (cùng seed noise_train)."""
    seed = int(ctx.cfg["_classify"]["noise_train"]["seed"])
    return ctx.data.train_epoch(np.random.default_rng([seed, r]))[1]


_VAL_CACHE: dict[int, Any] = {}


def val_fixed(ctx: Ctx) -> Any:
    """`fixed_set("val")` (4 loại nhiễu, khối theo loại nhiễu), giữ lại trong bộ nhớ một lần."""
    if id(ctx) not in _VAL_CACHE:
        _VAL_CACHE.clear()
        v = ctx.data.fixed_set("val")
        n = len(ctx.data.split["val"])
        if len(v) != n * len(ctx.noises) or not np.array_equal(v.seg, np.tile(np.arange(n), len(ctx.noises))):
            raise RuntimeError("Bố cục fixed_set('val') không như giả định (khối theo loại nhiễu).")
        _VAL_CACHE[id(ctx)] = v
    return _VAL_CACHE[id(ctx)]


def noisy_segments(ctx: Ctx, part: str, version: str) -> np.ndarray:
    """Đoạn nhiễu `(n_seg_phần, L)` float64 của một phiên bản."""
    if part == "train":
        return train_noisy(ctx, int(version[1:]))
    if part == "val":
        n = len(ctx.data.split["val"])
        v = int(version[1:])
        return val_fixed(ctx).noisy[v * n:(v + 1) * n]
    for ti, si, name in ctx.combos():
        if name == version:
            return noisy_test_combo(ctx.data, ti, si)
    raise KeyError(version)


def get_signals(ctx: Ctx, part: str, signal: str, version: str) -> np.ndarray:
    """Tín hiệu liên tục `(n_rec, n)` float64 (mV) của (phần, loại tín hiệu, phiên bản)."""
    idx = ctx.layout[part][1]
    if signal == "clean":
        return to_continuous(ctx.data.clean(part).astype(np.float64), idx)
    if signal == "noisy":
        return to_continuous(noisy_segments(ctx, part, version), idx)
    path = filtered_path(ctx, part, version)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có tín hiệu lọc {path}; chạy --stage denoise.")
    arr = np.load(path, mmap_mode="r")
    if part == "val":
        n = len(ctx.data.split["val"])
        v = int(version[1:])
        arr = arr[v * n:(v + 1) * n]
    return to_continuous(np.asarray(arr, dtype=np.float64), idx)


# =========================================================================== giai đoạn: denoise
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ClassicalFilter:
    """Bộ lọc cổ điển theo đoạn (mV -> mV), y hệt `src.denoising.evaluate` trên Dataset IV: `classical_denoise` với mục
    `classical` của denoise_config, `restore_dc` thì cộng lại trung bình tín hiệu nhiễu. Không có tham số học."""

    def __init__(self, name: str, fs: float, ccfg: dict[str, Any]):
        self.name, self.fs, self.ccfg = name, fs, ccfg
        self.model = None   # cho amp_mode (không dùng)

    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        from src.denoising.baselines import classical_denoise

        x = np.asarray(noisy, dtype=np.float64)
        out = classical_denoise(self.name, x, self.fs, self.ccfg)
        if self.ccfg.get("restore_dc", False):
            out = out - out.mean(axis=-1, keepdims=True) + x.mean(axis=-1, keepdims=True)
        return out


def stage_denoise(ctx: Ctx, log: Callable[[str], None]) -> None:
    """Lọc mọi đoạn nhiễu train/val/test theo đoạn (mV), lưu float16; bỏ qua file đã có. Bộ lọc: MP-ECGNet noisy_ref
    (mặc định) hoặc bộ lọc cổ điển khi `denoiser.model` là tên trong `baselines.classical_denoise` (vd bandpass_wavelet)."""
    import contextlib

    import torch

    from src.classification.ds1ds2_cnn import NoisyRefFilter
    from src.denoising.common import get_device, load_experiment_config
    from src.denoising.evaluate import CLASSICAL
    from src.pipeline.task_aware import amp_dtype, amp_mode

    dn = ctx.cfg["denoiser"]
    classical = dn["model"] in CLASSICAL
    if not classical:
        ck = resolve_path(dn["checkpoint"])
        sha = sha256_file(ck)
        if not sha.startswith(str(dn["sha256_prefix"])):
            raise ValueError(f"sha256 {sha[:16]} của {ck.name} khác {dn['sha256_prefix']}. Dừng.")
    jobs = [("train", v) for v in versions(ctx, "train", "filtered")] + [("val", "v0")] + \
           [("test", v) for v in versions(ctx, "test", "filtered")]
    todo = [(p, v) for p, v in jobs if not filtered_path(ctx, p, v).exists()]
    log(f"denoise: {len(jobs) - len(todo)}/{len(jobs)} đã có, còn {len(todo)}")
    if not todo:
        return
    if classical:
        dcfg = load_experiment_config(ctx.cfg["_classify"]["denoise_config"], [], debug=False)
        filt = ClassicalFilter(dn["model"], ctx.fs, dcfg["classical"])
        amp = None
        amp_mode = lambda *_: contextlib.nullcontext()  # noqa: E731
    else:
        filt = NoisyRefFilter(ck, dn["model"], get_device(dn["device"]), int(dn["batch_size"]))
        if filt.completed is False:
            raise ValueError("Checkpoint bộ khử nhiễu completed = False. Dừng.")
        amp = amp_dtype(dn.get("infer_amp"))
    max_bytes = float(ctx.cfg["cache"]["max_gb"]) * 1024 ** 3
    quality_path = filtered_path(ctx, "test", "x").parent / "quality.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    t0 = time.perf_counter()
    for i, (part, version) in enumerate(todo):
        tc = time.perf_counter()
        noisy = val_fixed(ctx).noisy if part == "val" else noisy_segments(ctx, part, version)
        out = np.empty(noisy.shape, dtype=np.float16)
        chunk = int(dn.get("chunk_segments", 2048))  # lọc theo khối: giới hạn RAM (máy ít bộ nhớ commit)
        sq_noisy, sq_out = np.empty(len(noisy)), np.empty(len(noisy))
        clean_all = ctx.data.clean(part) if part == "test" else None
        for a in range(0, len(noisy), chunk):
            with amp_mode(filt.model, amp):
                o = filt(noisy[a:a + chunk])
            out[a:a + chunk] = o.astype(np.float16)
            if clean_all is not None:
                c = clean_all[a:a + chunk].astype(np.float64)
                sq_noisy[a:a + chunk] = np.sqrt(((noisy[a:a + chunk] - c) ** 2).mean(axis=1))
                sq_out[a:a + chunk] = np.sqrt(((out[a:a + chunk].astype(np.float64) - c) ** 2).mean(axis=1))
            del o
        path = filtered_path(ctx, part, version)
        if _dir_bytes(ctx.cache) + out.nbytes > max_bytes:
            raise RuntimeError(f"Cache {ctx.cache} sẽ vượt {ctx.cfg['cache']['max_gb']} GB. Dừng.")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.save(f, out)
        tmp.replace(path)
        if part == "test":
            quality[version] = {"rmse_noisy_mv": float(sq_noisy.mean()), "rmse_filtered_mv": float(sq_out.mean())}
            quality_path.write_text(json.dumps(quality, indent=1), encoding="utf-8")
        if part == "val":
            _VAL_CACHE.clear()
        del noisy, out
        torch.cuda.empty_cache()
        el = time.perf_counter() - t0
        log(f"denoise {i + 1}/{len(todo)} {part}/{version}: {time.perf_counter() - tc:.0f} s, tổng {el / 60:.1f} phút, "
            f"còn ~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} phút")


# =========================================================================== giai đoạn: detect
def stage_detect(ctx: Ctx, log: Callable[[str], None]) -> None:
    """Phát hiện đỉnh, gán nhãn, RR cho mọi (phần, tín hiệu, phiên bản). Bỏ qua file đã có."""
    import warnings

    warnings.filterwarnings("ignore")
    jobs = [(p, s, v) for p in PARTS for s in SIGNALS for v in versions(ctx, p, s)]
    todo = [j for j in jobs if not beats_path(ctx, *j).exists()]
    log(f"detect: {len(jobs) - len(todo)}/{len(jobs)} đã có, còn {len(todo)}")
    t0 = time.perf_counter()
    for i, (part, signal, version) in enumerate(todo):
        sig = get_signals(ctx, part, signal, version)
        bs = build_beat_set(sig, ctx.layout[part][0], ctx.ann, ctx.params)
        bs.save(beats_path(ctx, part, signal, version))
        if (i + 1) % 10 == 0 or i + 1 == len(todo):
            tp, fp, fn = bs.det[:, :3].sum(axis=0)
            log(f"detect {i + 1}/{len(todo)} {part}/{signal}/{version}: {len(bs.pos)} đỉnh, F1 {prf(tp, fp, fn)[2]:.3f}, "
                f"lỗi {bs.fails}, {time.perf_counter() - t0:.0f} s")


# =========================================================================== giai đoạn: train
def _standardizer(rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rr.mean(axis=0, keepdims=True), np.maximum(rr.std(axis=0, keepdims=True), _EPS)


@dataclass
class Pack:
    """Nhịp đã cắt của một BeatSet (chỉ đỉnh không bị IGNORED)."""

    bs: BeatSet
    sel: np.ndarray          # chỉ số đỉnh được giữ trong bs
    wave: np.ndarray | None  # (m, before + after) float16
    label: np.ndarray
    rr: np.ndarray
    record: np.ndarray


def make_pack(ctx: Ctx, part: str, signal: str, version: str, with_wave: bool = True,
              signals: np.ndarray | None = None) -> Pack:
    """Nạp BeatSet và cắt nhịp từ tín hiệu tương ứng."""
    bs = BeatSet.load(beats_path(ctx, part, signal, version))
    if with_wave and signals is None:
        signals = get_signals(ctx, part, signal, version)
    return pack_from(ctx, bs, signals if with_wave else None)


def pack_from(ctx: Ctx, bs: BeatSet, sig: np.ndarray | None) -> Pack:
    """Pack từ BeatSet đã có và tín hiệu liên tục `(n_rec, n)` của nó (None: không cắt sóng)."""
    sel = np.flatnonzero(bs.label != IGNORED)
    wave = None
    if sig is not None:
        b = ctx.cfg["_classify"]["beats"]
        wave = cut_continuous(sig, bs.record[sel], bs.pos[sel], int(b["before"]), int(b["after"]),
                              ctx.cfg["beats"]["cut_pad_mode"]).astype(np.float16)
    return Pack(bs, sel, wave, bs.label[sel], bs.rr[sel], bs.record[sel])


def predict_pack(model: Any, pack: Pack, uses_wave: bool, uses_rr: bool, rr_mean: np.ndarray, rr_std: np.ndarray,
                 device: Any, ebs: int) -> np.ndarray:
    """Dự đoán mọi đỉnh của pack (kể cả đỉnh giả)."""
    from src.classification.quick_two_class import predict_labels

    wave = pack.wave.astype(np.float32) if uses_wave else None
    rr = ((pack.rr - rr_mean) / rr_std).astype(np.float32) if uses_rr else None
    return predict_labels(model, (wave, rr), device, ebs)


def pack_confusion(pack: Pack, pred: np.ndarray, k: int) -> np.ndarray:
    """Confusion mở rộng theo bản ghi `(n_rec, K + 1, K + 1)` của một pack."""
    return extended_confusion(pack.label, pred, pack.record, pack.bs.missed, len(pack.bs.rec_ids), k)


def fit_auto(factory: Callable[[], Any], train_packs: list[Pack], val_packs: list[Pack], uses_wave: bool, uses_rr: bool,
             rr_mean: np.ndarray, rr_std: np.ndarray, k: int, tcfg: dict[str, Any], seed: int, device: Any,
             history: list[dict[str, Any]], tag: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Như `ds1ds2_cnn.fit_classifier` (class-weighted CE, AdamW, epoch e dùng lần nhiễu (e-1) % R), nhưng mỗi lần nhiễu có
    tập nhịp riêng (đỉnh phát hiện khác nhau) và early stopping theo macro-F1 ĐẦU-CUỐI trên DS1_val."""
    import torch
    from torch import nn

    from src.classification.quick_two_class import class_weights
    from src.utils.seed import set_seed

    set_seed(seed)
    model = factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    y_all = np.concatenate([p.label[p.label >= 0] for p in train_packs])
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights(y_all, k), dtype=torch.float32, device=device))
    rng = np.random.default_rng(seed)
    bs, ebs = int(tcfg["batch_size"]), int(tcfg["eval_batch_size"])
    best: dict[str, Any] = {"best_epoch": 0, "best_val_macro_f1": -1.0}
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    epoch = 0
    for epoch in range(1, int(tcfg["max_epochs"]) + 1):
        p = train_packs[(epoch - 1) % len(train_packs)]
        m = p.label >= 0
        y_t = torch.as_tensor(p.label[m])
        wave_np = p.wave[m].astype(np.float32) if uses_wave else None
        aug = tcfg.get("augment") or {}
        if wave_np is not None and aug:
            # shortcut: dịch bằng np.roll trên cửa sổ đã z-score (mép bị cuộn vòng), đủ cho chẩn đoán
            sh = rng.integers(-int(aug.get("shift", 0)), int(aug.get("shift", 0)) + 1, size=len(wave_np))
            idx = (np.arange(wave_np.shape[1])[None, :] - sh[:, None]) % wave_np.shape[1]
            wave_np = np.take_along_axis(wave_np, idx, axis=1)
            wave_np += rng.normal(0, float(aug.get("noise_std", 0.0)), wave_np.shape).astype(np.float32)
        wave_t = torch.as_tensor(wave_np) if uses_wave else None
        rr_t = torch.as_tensor(((p.rr[m] - rr_mean) / rr_std).astype(np.float32)) if uses_rr else None
        perm = torch.as_tensor(rng.permutation(len(y_t)))
        model.train()
        total, seen = 0.0, 0
        for i in range(0, len(perm), bs):
            sel = perm[i:i + bs]
            if len(sel) < 2:
                continue
            args = [] if wave_t is None else [wave_t[sel, None].to(device)]
            if rr_t is not None:
                args.append(rr_t[sel].to(device))
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*args), y_t[sel].to(device))
            loss.backward()
            opt.step()
            total += float(loss) * len(sel)
            seen += len(sel)
        conf = sum(pack_confusion(vp, predict_pack(model, vp, uses_wave, uses_rr, rr_mean, rr_std, device, ebs), k).sum(axis=0)
                   for vp in val_packs)
        val_f1 = float(e2e_scores(conf)[2].mean())
        history.append({**tag, "epoch": epoch, "train_loss": total / max(seen, 1), "val_e2e_macro_f1": val_f1})
        if val_f1 > best["best_val_macro_f1"]:
            best.update(best_epoch=epoch, best_val_macro_f1=val_f1)
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best["best_epoch"] >= int(tcfg["patience"]):
            break
    model.load_state_dict(best_state)
    best.update(epochs_run=epoch, train_time_s=time.perf_counter() - t0)
    return model, best


def run_key(ctx: Ctx) -> str:
    c = ctx.cfg["_classify"]
    obj = [cache_key(ctx), c["model"], c["rr"], {k: v for k, v in ctx.cfg["_train"].items() if k not in ("seeds", "device")}]
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def ckpt_path(ctx: Ctx, cond: str, inp: str, seed: int) -> Path:
    return resolve_path(ctx.cfg["paths"]["checkpoints_dir"]) / run_key(ctx) / f"{cond}_{inp}_seed{seed}.pt"


def stage_train(ctx: Ctx, log: Callable[[str], None]) -> pd.DataFrame:
    """Huấn luyện mọi bộ phân loại (điều kiện huấn luyện x đầu vào x seed). Chỉ dùng DS1_train/DS1_val."""
    import torch

    from src.classification.ds1ds2_cnn import make_factory
    from src.denoising.common import get_device

    device = get_device(ctx.cfg["_train"]["device"])
    k = len(ctx.cfg["_classes"])
    rows, history = [], []
    for cond, signal in ctx.cfg["train_conditions"].items():
        needed = [(cond, inp, s) for inp in ctx.cfg["inputs"] for s in ctx.cfg["_seeds"]]
        if all(ckpt_path(ctx, *n).exists() for n in needed):
            for n in needed:
                ck = torch.load(ckpt_path(ctx, *n), map_location="cpu", weights_only=False)
                rows.append({"condition": cond, "input": n[1], "seed": n[2], **ck["info"]})
                history.extend(ck["history"])
            log(f"train {cond}: dùng checkpoint đã có")
            continue
        train_packs = [make_pack(ctx, "train", signal, v) for v in versions(ctx, "train", signal)]
        val_packs = [make_pack(ctx, "val", signal, v) for v in versions(ctx, "val", signal)]
        for p in train_packs + val_packs:
            if set(p.bs.rec_ids.tolist()) & (set(ctx.splits.ds2) | set(ctx.splits.paced)):
                raise ValueError("Tập huấn luyện/val chứa bản ghi DS2. Dừng.")
        rr_lab = np.concatenate([p.rr[p.label >= 0] for p in train_packs])
        rr_mean, rr_std = _standardizer(rr_lab)
        n_lab = [int((p.label >= 0).sum()) for p in train_packs]
        log(f"train {cond} ({signal}): {len(train_packs)} lần nhiễu, nhịp có nhãn/lần {min(n_lab)}-{max(n_lab)}, "
            f"val {len(val_packs)} phiên bản")
        for inp in ctx.cfg["inputs"]:
            uses_wave, uses_rr = inp != "rr_only", inp != "waveform"
            factory = make_factory(inp, k, ctx.cfg["_classify"]["model"], ctx.cfg["_classify"]["rr"])
            for seed in ctx.cfg["_seeds"]:
                path = ckpt_path(ctx, cond, inp, seed)
                if path.exists():
                    ck = torch.load(path, map_location="cpu", weights_only=False)
                    rows.append({"condition": cond, "input": inp, "seed": seed, **ck["info"]})
                    history.extend(ck["history"])
                    continue
                h: list[dict[str, Any]] = []
                model, info = fit_auto(factory, train_packs, val_packs, uses_wave, uses_rr, rr_mean, rr_std, k, ctx.cfg["_train"],
                                       seed, device, h, {"condition": cond, "input": inp, "seed": seed})
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                torch.save({"state_dict": model.state_dict(), "info": info, "history": h, "rr_mean": rr_mean, "rr_std": rr_std,
                            "classes": ctx.cfg["_classes"], "input": inp, "signal": signal}, tmp)
                tmp.replace(path)
                history.extend(h)
                rows.append({"condition": cond, "input": inp, "seed": seed, **info})
                log(f"train {cond}/{inp}/seed{seed}: epoch tốt nhất {info['best_epoch']}/{info['epochs_run']}, val e2e macro-F1 "
                    f"{info['best_val_macro_f1']:.4f}, {info['train_time_s']:.0f} s")
        del train_packs, val_packs
    out = resolve_path(ctx.cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "train_summary.csv", index=False)
    pd.DataFrame(history).to_csv(out / "train_history.csv", index=False)
    return frame


def load_classifiers(ctx: Ctx, device: Any) -> dict[tuple[str, str, int], dict[str, Any]]:
    import torch

    from src.classification.ds1ds2_cnn import make_factory

    k = len(ctx.cfg["_classes"])
    out = {}
    for cond in ctx.cfg["train_conditions"]:
        for inp in ctx.cfg["inputs"]:
            for seed in ctx.cfg["_seeds"]:
                path = ckpt_path(ctx, cond, inp, seed)
                if not path.exists():
                    raise FileNotFoundError(f"Chưa có {path}; chạy --stage train.")
                ck = torch.load(path, map_location=device, weights_only=False)
                model = make_factory(inp, k, ctx.cfg["_classify"]["model"], ctx.cfg["_classify"]["rr"])().to(device)
                model.load_state_dict(ck["state_dict"])
                model.eval()
                out[(cond, inp, seed)] = {"model": model, "rr_mean": ck["rr_mean"], "rr_std": ck["rr_std"]}
    return out


# =========================================================================== giai đoạn: evaluate
def stage_evaluate(ctx: Ctx, log: Callable[[str], None]) -> None:
    """Một lượt DS2: mọi điều kiện test x đầu vào x seed x tổ hợp; confusion mở rộng theo bản ghi. Chạy tiếp được."""
    from src.denoising.common import get_device

    device = get_device(ctx.cfg["_train"]["device"])
    clfs = load_classifiers(ctx, device)
    k = len(ctx.cfg["_classes"])
    seeds, noises, snrs = ctx.cfg["_seeds"], ctx.noises, ctx.snrs
    n_rec = len(ctx.layout["test"][0])
    ebs = int(ctx.cfg["_train"]["eval_batch_size"])
    tconds = ctx.cfg["test_conditions"]
    keys = [(c, i) for c in tconds for i in ctx.cfg["inputs"]]
    prog = resolve_path(ctx.cfg["paths"]["checkpoints_dir"]) / run_key(ctx) / "test_progress.npz"
    counts = {kk: np.zeros((len(seeds), len(noises), len(snrs), n_rec, k + 1, k + 1), dtype=np.int64) for kk in keys}
    counts_nj = {kk: np.zeros_like(v) for kk, v in counts.items()}  # độ nhạy: bỏ vùng mối nối đoạn
    finished = np.zeros((len(noises), len(snrs)), dtype=bool)
    if prog.exists():
        with np.load(prog) as z:
            finished = z["finished"]
            for kk in keys:
                counts[kk][:] = z[f"{kk[0]}__{kk[1]}"]
                counts_nj[kk][:] = z[f"nj__{kk[0]}__{kk[1]}"]
    by_signal: dict[str, list[str]] = {}
    for c, spec in tconds.items():
        by_signal.setdefault(spec["signal"], []).append(c)

    rec_ids = ctx.layout["test"][0]

    def predict_into(pack: Pack, signal: str, ti: int | None, si: int | None) -> None:
        lab_nj, miss_nj = nojoint_parts(ctx, pack)
        for cond in by_signal.get(signal, []):
            clf = tconds[cond]["classifier"]
            for inp in ctx.cfg["inputs"]:
                for s, seed in enumerate(seeds):
                    m = clfs[(clf, inp, seed)]
                    pred = predict_pack(m["model"], pack, inp != "rr_only", inp != "waveform", m["rr_mean"], m["rr_std"], device, ebs)
                    c = pack_confusion(pack, pred, k)
                    cnj = extended_confusion(lab_nj, pred, pack.record, miss_nj, len(rec_ids), k)
                    if ti is None:
                        counts[(cond, inp)][s] = c[None, None]
                        counts_nj[(cond, inp)][s] = cnj[None, None]
                    else:
                        counts[(cond, inp)][s, ti, si] = c
                        counts_nj[(cond, inp)][s, ti, si] = cnj

    if "clean" in by_signal:   # không phụ thuộc tổ hợp: tính lại mỗi lần (rẻ), lặp cho mọi tổ hợp
        predict_into(make_pack(ctx, "test", "clean", "c"), "clean", None, None)
    t0 = time.perf_counter()
    for ti, si, name in ctx.combos():
        if finished[ti, si]:
            continue
        for signal in ("noisy", "filtered"):
            if signal in by_signal:
                predict_into(make_pack(ctx, "test", signal, name), signal, ti, si)
        finished[ti, si] = True
        tmp = prog.with_name(prog.name + ".tmp.npz")
        prog.parent.mkdir(parents=True, exist_ok=True)
        np.savez(tmp, finished=finished, **{f"{a}__{b}": v for (a, b), v in counts.items()},
                 **{f"nj__{a}__{b}": v for (a, b), v in counts_nj.items()})
        tmp.replace(prog)
        log(f"evaluate {name}: {time.perf_counter() - t0:.0f} s")
    out = resolve_path(ctx.cfg["paths"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "counts.npz", record_ids=ctx.layout["test"][0], noises=np.array(noises), snrs=np.array(snrs),
                        classes=np.array(ctx.cfg["_classes"]), seeds=np.array(seeds),
                        **{f"{a}__{b}": v for (a, b), v in counts.items()})
    np.savez_compressed(out / "counts_nojoint.npz", record_ids=ctx.layout["test"][0], noises=np.array(noises), snrs=np.array(snrs),
                        **{f"{a}__{b}": v for (a, b), v in counts_nj.items()})
    log(f"evaluate xong -> {out / 'counts.npz'}")


def nojoint_parts(ctx: Ctx, pack: Pack, part: str = "test") -> tuple[np.ndarray, np.ndarray]:
    """Nhãn và số nhịp sót cho độ nhạy "bỏ vùng mối nối": đỉnh gần mối nối -> IGNORED, trừ nhịp sót gần mối nối."""
    p, bs = ctx.params, pack.bs
    n_sig = ctx.layout[part][1].shape[1] * ctx.seg_len
    lab_nj = np.where(near_joint(bs.pos[pack.sel], p["seg_len"], p["band"], n_sig), IGNORED, pack.label)
    miss_nj = bs.missed - np.stack([missed_near_joint(bs.pos[bs.record == i], *ctx.ann[int(r)], n_sig, p["label_tol"],
                                                      p["classes"], p["seg_len"], p["band"]) for i, r in enumerate(bs.rec_ids)])
    return lab_nj, miss_nj


def filter_chunked(filt: Any, noisy: np.ndarray, amp: Any = None, chunk: int = 2048) -> np.ndarray:
    """Lọc `(n, L)` mV -> mV theo khối (giới hạn RAM), suy luận với độ chính xác `amp`; trả float32."""
    from src.pipeline.task_aware import amp_mode

    out = np.empty(noisy.shape, dtype=np.float32)
    for a in range(0, len(noisy), chunk):
        with amp_mode(filt.model, amp):
            out[a:a + chunk] = filt(noisy[a:a + chunk])
    return out


def evaluate_filters(ctx: Ctx, filters: dict[str, list[Any]], clfs: dict[str, list[dict[str, Any]]], device: Any,
                     amp: Any, progress: Path, log: Callable[[str], None], deadline: float | None = None) -> dict[str, np.ndarray]:
    """DS2 cho các bộ lọc tùy ý, không lưu tín hiệu lọc: mỗi tổ hợp nhiễu -> lọc -> phát hiện + căn đỉnh -> CNN sóng + RR.

    Args:
        filters: điều kiện -> danh sách bộ lọc (`NoisyRefFilter`/`LoadedFilter`, hoặc None = không lọc), 1 bộ lọc dùng chung
            cho mọi seed CNN hoặc đúng một bộ lọc mỗi seed.
        clfs: điều kiện -> danh sách CNN theo seed (`{"model", "rr_mean", "rr_std"}`).
        progress: file npz lưu sau mỗi tổ hợp; có sẵn thì bỏ qua tổ hợp đã xong. `deadline` (time.time()): hết giờ -> ném
            `TimeLimitReached` trước tổ hợp tiếp theo.

    Returns:
        `{c: confusion mở rộng (seed, noise, snr, rec, K+1, K+1)}`, `{"nj__" + c: ... bỏ vùng mối nối}`, `{"det__" + c: đếm phát hiện
        (bộ lọc, noise, snr, rec, N_DET)}`, `{"quality__" + c: (bộ lọc, noise, snr, 2) RMSE mV, Pearson r trung bình đoạn}`.
    """
    from src.classification.ds1ds2_cnn import TimeLimitReached
    from src.utils.metrics import pearson_r, rmse

    k, noises, snrs = len(ctx.cfg["_classes"]), ctx.noises, ctx.snrs
    rec_ids, idx = ctx.layout["test"]
    ebs = int(ctx.cfg["_train"]["eval_batch_size"])
    res: dict[str, np.ndarray] = {}
    for c, fl in filters.items():
        n_s = len(clfs[c])
        if len(fl) not in (1, n_s):
            raise ValueError(f"{c}: {len(fl)} bộ lọc cho {n_s} CNN.")
        res[c] = np.zeros((n_s, len(noises), len(snrs), len(rec_ids), k + 1, k + 1), dtype=np.int64)
        res["nj__" + c] = np.zeros_like(res[c])
        res["det__" + c] = np.zeros((len(fl), len(noises), len(snrs), len(rec_ids), N_DET), dtype=np.int64)
        res["quality__" + c] = np.zeros((len(fl), len(noises), len(snrs), 2))
    finished = np.zeros((len(noises), len(snrs)), dtype=bool)
    if progress.exists():
        with np.load(progress) as z:
            finished = z["finished"]
            for key in res:
                res[key][:] = z[key]
    clean = ctx.data.clean("test").astype(np.float64)
    t0 = time.perf_counter()
    for ti, si, name in ctx.combos():
        if finished[ti, si]:
            continue
        if deadline is not None and time.time() > deadline:
            raise TimeLimitReached(f"Hết giờ trước tổ hợp DS2 {name}; tiến độ ở {progress.name}.")
        tc = time.perf_counter()
        noisy = noisy_test_combo(ctx.data, ti, si)
        for c, fl in filters.items():
            for j, f in enumerate(fl):
                out = noisy.astype(np.float32) if f is None else filter_chunked(f, noisy, amp)
                res["quality__" + c][j, ti, si] = [float(rmse(clean, out).mean()), float(pearson_r(clean, out).mean())]
                sig = to_continuous(out, idx)
                bs = build_beat_set(sig, rec_ids, ctx.ann, ctx.params)
                res["det__" + c][j, ti, si] = bs.det
                pack = pack_from(ctx, bs, sig)
                lab_nj, miss_nj = nojoint_parts(ctx, pack)
                for s in (range(len(clfs[c])) if len(fl) == 1 else [j]):
                    m = clfs[c][s]
                    pred = predict_pack(m["model"], pack, True, True, m["rr_mean"], m["rr_std"], device, ebs)
                    res[c][s, ti, si] = pack_confusion(pack, pred, k)
                    res["nj__" + c][s, ti, si] = extended_confusion(lab_nj, pred, pack.record, miss_nj, len(rec_ids), k)
                del out, sig, pack
        finished[ti, si] = True
        progress.parent.mkdir(parents=True, exist_ok=True)
        tmp = progress.with_name(progress.name + ".tmp.npz")
        np.savez(tmp, finished=finished, **res)
        tmp.replace(progress)
        log(f"DS2 {name}: {time.perf_counter() - tc:.0f} s (tổng {(time.perf_counter() - t0) / 60:.1f} phút)")
    return res


# =========================================================================== giai đoạn: report
def group_slices(noises: list[str], snrs: list[float]) -> list[tuple[str, str, tuple]]:
    """Nhóm gộp trên trục (noise, snr): tổng, từng SNR, từng loại nhiễu, từng tổ hợp."""
    out: list[tuple[str, str, tuple]] = [(ALL, ALL, (slice(None), slice(None)))]
    out += [(ALL, f"{s:g}", (slice(None), [j])) for j, s in enumerate(snrs)]
    out += [(n, ALL, ([i], slice(None))) for i, n in enumerate(noises)]
    out += [(n, f"{s:g}", ([i], [j])) for i, n in enumerate(noises) for j, s in enumerate(snrs)]
    return out


def gsum(c: np.ndarray, sel: tuple) -> np.ndarray:
    """`(seed, noise, snr, rec, ...)` -> `(seed, rec, ...)` gộp nhóm."""
    return c[:, sel[0]][:, :, sel[1]].sum(axis=(1, 2))


def metric_rows(counts: dict[tuple[str, str], np.ndarray], classes: list[str], seeds: list[int], noises: list[str],
                snrs: list[float], keep: np.ndarray | None = None, subset: str = "all",
                kinds: dict[str, Callable] | None = None) -> pd.DataFrame:
    """Metric dạng dài: điều kiện, đầu vào, seed, nhiễu, SNR, kiểu (e2e/matched), metric, lớp, giá trị."""
    rows = []
    for (cond, inp), c in counts.items():
        cc = c if keep is None else c[:, :, :, keep]
        for noise, snr, sel in group_slices(noises, snrs):
            tot = gsum(cc, sel).sum(axis=1)  # (seed, K+1, K+1)
            for kind, fn in (kinds or SCORERS).items():
                p, r, f = fn(tot)
                for s, seed in enumerate(seeds):
                    base = {"subset": subset, "condition": cond, "input": inp, "seed": seed, "noise": noise, "snr": snr,
                            "kind": kind}
                    rows.append({**base, "metric": "macro_f1", "class": ALL, "value": float(f[s].mean())})
                    for j, cl in enumerate(classes):
                        rows += [{**base, "metric": "precision", "class": cl, "value": float(p[s, j])},
                                 {**base, "metric": "recall", "class": cl, "value": float(r[s, j])},
                                 {**base, "metric": "f1", "class": cl, "value": float(f[s, j])}]
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = ["subset", "condition", "input", "noise", "snr", "kind", "metric", "class"]
    g = metrics.groupby(keys, sort=False)["value"]
    return g.agg(mean="mean", std="std", n_seeds="count").reset_index().fillna({"std": 0.0})


def boot_metric(group: np.ndarray, weights: np.ndarray, scorer: Callable) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`group (seed, rec, K+1, K+1)` -> theo bootstrap (trung bình seed): macro-F1 `(B,)`, F1/Se/+P `(B, K)`."""
    tot = np.einsum("br,srij->bsij", weights, group, optimize=True)
    p, r, f = scorer(tot)
    return f.mean(axis=(1, 2)), f.mean(axis=1), r.mean(axis=1), p.mean(axis=1)


def _ci(v: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def pair_rows(counts: dict[tuple[str, str], np.ndarray], pairs: list[list[str]], classes: list[str], noises: list[str],
              snrs: list[float], record_ids: np.ndarray, exclude: list[int], n_boot: int, seed: int,
              kinds: dict[str, Callable] | None = None) -> pd.DataFrame:
    """Hiệu B - A (đầu vào waveform_rr), bootstrap ghép cặp theo bản ghi, mọi bản ghi và khi bỏ `exclude`; e2e và matched."""
    from src.classification.ds1ds2_cnn import bootstrap_weights

    subsets = {"all": np.ones(len(record_ids), dtype=bool)}
    if exclude:
        subsets["excl_" + "_".join(map(str, exclude))] = ~np.isin(record_ids, exclude)
    rows = []
    for subset, keep in subsets.items():
        w = bootstrap_weights(int(keep.sum()), n_boot, seed)
        for noise, snr, sel in group_slices(noises, snrs):
            for kind, scorer in (kinds or SCORERS).items():
                cache: dict[str, tuple] = {}
                point: dict[str, tuple] = {}
                for a, b in pairs:
                    for c in (a, b):
                        if c not in cache:
                            g = gsum(counts[(c, "waveform_rr")][:, :, :, keep], sel)
                            cache[c] = boot_metric(g, w, scorer)
                            p, r, f = scorer(g.sum(axis=1))
                            point[c] = (f.mean(axis=1).mean(), f.mean(axis=0), r.mean(axis=0), p.mean(axis=0))
                    base = {"subset": subset, "kind": kind, "a": a, "b": b, "noise": noise, "snr": snr}
                    d = cache[b][0] - cache[a][0]
                    rows.append({**base, "metric": "macro_f1", "class": ALL, "point": float(point[b][0] - point[a][0]),
                                 "boot_mean": float(d.mean()), **dict(zip(("lo", "hi"), _ci(d)))})
                    for mi, mname in ((1, "f1"), (2, "recall"), (3, "precision")):
                        for j, cl in enumerate(classes):
                            if mname != "f1" and cl == "N":
                                continue
                            d = cache[b][mi][:, j] - cache[a][mi][:, j]
                            rows.append({**base, "metric": mname, "class": cl, "point": float(point[b][mi][j] - point[a][mi][j]),
                                         "boot_mean": float(d.mean()), **dict(zip(("lo", "hi"), _ci(d)))})
    return pd.DataFrame(rows)


def beat_stats(ctx: Ctx) -> pd.DataFrame:
    """Số đỉnh / nhịp theo (tín hiệu, tổ hợp) trên DS2: đỉnh, ghép N/S/V, bỏ qua (F/Q), đỉnh giả, sót, annotation."""
    classes = ctx.cfg["_classes"]
    rows = []
    for signal in SIGNALS:
        for v in versions(ctx, "test", signal):
            bs = BeatSet.load(beats_path(ctx, "test", signal, v))
            noise, snr = ("-", "-") if v == "c" else (v.rsplit("_", 1)[0], v.rsplit("_", 1)[1])
            row = {"signal": signal, "noise": noise, "snr": snr, "n_peaks": len(bs.pos),
                   "ignored_FQ": int((bs.label == IGNORED).sum()), "false_peaks": int((bs.label == UNMATCHED).sum()),
                   "neurokit_fail": bs.fails}
            for j, c in enumerate(classes):
                matched = int((bs.label == j).sum())
                missed = int(bs.missed[:, j].sum())
                row.update({f"matched_{c}": matched, f"missed_{c}": missed, f"annot_{c}": matched + missed})
            rows.append(row)
    return pd.DataFrame(rows)


def detection_tables(ctx: Ctx, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """R-peak Se/+P/F1 (dung sai rpeak) cho sạch / nhiễu / lọc theo nhiễu x SNR; hiệu ghép cặp bootstrap theo bản ghi;
    phân tích mối nối."""
    from src.classification.ds1ds2_cnn import bootstrap_weights

    noises, snrs = ctx.noises, ctx.snrs
    rec = ctx.layout["test"][0]
    det: dict[str, np.ndarray] = {}
    clean = BeatSet.load(beats_path(ctx, "test", "clean", "c")).det
    det["clean"] = np.broadcast_to(clean, (len(noises), len(snrs), *clean.shape))
    for signal in ("noisy", "filtered"):
        arr = np.zeros((len(noises), len(snrs), len(rec), N_DET), dtype=np.int64)
        for ti, si, name in ctx.combos():
            arr[ti, si] = BeatSet.load(beats_path(ctx, "test", signal, name)).det
        det[signal] = arr
    for name, d in (ctx.cfg["eval"].get("stored_rpeak") or {}).items():  # tín hiệu lọc của lần chạy khác (cùng nhiễu test)
        arr = np.zeros((len(noises), len(snrs), len(rec), N_DET), dtype=np.int64)
        for ti, si, combo in ctx.combos():
            bs = BeatSet.load(resolve_path(d) / f"test_filtered_{combo}.npz")
            if not np.array_equal(bs.rec_ids, rec):
                if ctx.cfg["_debug"]:
                    break
                raise RuntimeError(f"{d}: bản ghi DS2 khác lần chạy này.")
            arr[ti, si] = bs.det
        else:
            det[name] = arr
    exclude = [int(v) for v in ctx.cfg["eval"]["sensitivity_exclude_records"]]
    subsets = {"all": np.ones(len(rec), dtype=bool)}
    if exclude:
        subsets["excl_" + "_".join(map(str, exclude))] = ~np.isin(rec, exclude)
    rows, diff_rows, joint_rows = [], [], []
    ncls = len(AAMI_CLASSES)
    for subset, keep in subsets.items():
        w = bootstrap_weights(int(keep.sum()), n_boot, seed)
        for noise, snr, sel in group_slices(noises, snrs):
            boots = {}
            for signal, arr in det.items():
                g = arr[sel[0]][:, sel[1]][:, :, keep].sum(axis=(0, 1))  # (rec, F)
                tot = g.sum(axis=0)
                se, pp, f1 = prf(tot[0], tot[1], tot[2])
                bt = w @ g
                bse, bpp, bf1 = prf(bt[:, 0], bt[:, 1], bt[:, 2])
                boots[signal] = (bf1, bse, bpp)
                row = {"subset": subset, "signal": signal, "noise": noise, "snr": snr, "tp": int(tot[0]), "fp": int(tot[1]),
                       "fn": int(tot[2]), "se": float(se), "ppv": float(pp), "f1": float(f1),
                       **dict(zip(("f1_lo", "f1_hi"), _ci(bf1)))}
                for j, c in enumerate(AAMI_CLASSES):
                    row[f"se_{c}"] = float(tot[3 + j] / tot[3 + ncls + j]) if tot[3 + ncls + j] else float("nan")
                rows.append(row)
                if subset == "all" and noise == ALL and snr == ALL or (subset == "all" and noise != ALL and snr == ALL):
                    fpj, fnj, fpt, fnt = tot[3 + 2 * ncls:7 + 2 * ncls]
                    joint_rows.append({"signal": signal, "noise": noise, "fp_total": int(fpt), "fp_near_joint": int(fpj),
                                       "fn_total": int(fnt), "fn_near_joint": int(fnj)})
            for a, b in ctx.cfg["eval"]["rpeak_pairs"]:
                if a not in boots or b not in boots:
                    continue
                for mi, m in enumerate(("f1", "se", "ppv")):
                    d = boots[b][mi] - boots[a][mi]
                    pa = [r for r in rows if r["subset"] == subset and r["signal"] == a and r["noise"] == noise and r["snr"] == snr][0]
                    pb = [r for r in rows if r["subset"] == subset and r["signal"] == b and r["noise"] == noise and r["snr"] == snr][0]
                    diff_rows.append({"subset": subset, "a": a, "b": b, "noise": noise, "snr": snr, "metric": m,
                                      "point": pb[m] - pa[m], **dict(zip(("lo", "hi"), _ci(d)))})
    n = ctx.layout["test"][1].shape[1] * ctx.seg_len
    band = ctx.params["band"]
    n_joint = ctx.layout["test"][1].shape[1] - 1
    frac = (2 * band + 1) * n_joint / n
    joint = pd.DataFrame(joint_rows)
    joint["band_fraction_of_signal"] = frac
    with np.errstate(invalid="ignore", divide="ignore"):
        joint["fp_joint_share"] = joint.fp_near_joint / joint.fp_total
        joint["fn_joint_share"] = joint.fn_near_joint / joint.fn_total
    return pd.DataFrame(rows), pd.DataFrame(diff_rows), joint


def annotation_comparison(ctx: Ctx, summary: pd.DataFrame) -> pd.DataFrame:
    """Đặt cạnh nhau: cách cũ (vị trí nhịp + RR từ annotation) và cách tự động (e2e, matched), gộp mọi tổ hợp và theo SNR."""
    from src.classification.ds1ds2_cnn import scores_from_confusion

    rows = []
    classes = ctx.cfg["_classes"]
    for name, spec in ctx.cfg["eval"]["annotation_results"].items():
        path = resolve_path(spec["path"]) / "counts.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            if spec["key"] not in z.files:
                continue
            c = z[spec["key"]]
            snrs_old = [float(v) for v in z["snrs"]]
            noises_old = [str(v) for v in z["noises"]]
        if noises_old != ctx.noises or snrs_old != ctx.snrs:
            continue
        cond, _, inp = name.partition("/")
        inp = inp or "waveform_rr"
        for noise, snr, sel in group_slices(ctx.noises, ctx.snrs):
            if noise != ALL:
                continue
            tot = gsum(c, sel).sum(axis=1)
            p, r, f = scores_from_confusion(tot)
            vals = {"macro_f1": f.mean(axis=1)}
            for j, cl in enumerate(classes):
                vals[f"f1_{cl}"] = f[:, j]
                if cl != "N":
                    vals[f"se_{cl}"], vals[f"ppv_{cl}"] = r[:, j], p[:, j]
            for metric, v in vals.items():
                rows.append({"condition": cond, "input": inp, "snr": snr, "source": "annotation", "metric": metric,
                             "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0})
            for kind in ("e2e", "matched"):
                s = summary[(summary.subset == "all") & (summary.condition == cond) & (summary.input == inp)
                            & (summary.noise == ALL) & (summary.snr == snr) & (summary.kind == kind)]
                for metric in vals:
                    if metric == "macro_f1":
                        q = s[s.metric == "macro_f1"]
                    else:
                        mm, cl = metric.split("_")
                        q = s[(s.metric == {"f1": "f1", "se": "recall", "ppv": "precision"}[mm]) & (s["class"] == cl)]
                    if len(q):
                        rows.append({"condition": cond, "input": inp, "snr": snr, "source": f"auto_{kind}", "metric": metric,
                                     "mean": float(q["mean"].iloc[0]), "std": float(q["std"].iloc[0])})
    return pd.DataFrame(rows)


def _table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


METRIC_COLS = [("macro_f1", ALL, "macro-F1"), ("f1", "N", "F1 N"), ("f1", "S", "F1 S"), ("f1", "V", "F1 V"),
               ("recall", "S", "Se S"), ("precision", "S", "+P S"), ("recall", "V", "Se V"), ("precision", "V", "+P V")]


def _ms(s: pd.DataFrame, cond: str, inp: str, noise: str, snr: str, kind: str, metric: str, cls: str,
        subset: str = "all") -> str:
    r = s[(s.subset == subset) & (s.condition == cond) & (s.input == inp) & (s.noise == noise) & (s.snr == snr)
          & (s.kind == kind) & (s.metric == metric) & (s["class"] == cls)]
    return f"{r['mean'].iloc[0]:.3f} ± {r['std'].iloc[0]:.3f}" if len(r) else "n/a"


def _d(d: pd.DataFrame, a: str, b: str, kind: str, metric: str, cls: str, subset: str = "all", noise: str = ALL,
       snr: str = ALL) -> str:
    r = d[(d.subset == subset) & (d.a == a) & (d.b == b) & (d.kind == kind) & (d.metric == metric) & (d["class"] == cls)
          & (d.noise == noise) & (d.snr == snr)]
    if not len(r):
        return "n/a"
    r = r.iloc[0]
    star = " *" if (r.lo > 0 or r.hi < 0) else ""
    return f"{r.point:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]{star}"


def plot_curves(summary: pd.DataFrame, det: pd.DataFrame, conds: list[str], noises: list[str], out_dir: Path) -> None:
    """macro-F1, F1 S, F1 V (e2e) theo SNR, mỗi loại nhiễu một panel; R-peak F1 theo SNR. PNG 300 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    style = {"C0": ("-", "black"), "C1": (":", "gray"), "C2": ("--", "tab:green"), "C4": ("-", "tab:blue"),
             "C4r": ("-", "tab:orange"), "C3r": ("-", "tab:red")}
    panels = [*noises, ALL]
    for kind in ("e2e", "matched"):
        fig, axes = plt.subplots(3, len(panels), figsize=(3.0 * len(panels), 8.4), sharey="row", squeeze=False)
        for row, (metric, cls, label) in enumerate([("macro_f1", ALL, "macro-F1"), ("f1", "S", "F1 S"), ("f1", "V", "F1 V")]):
            for ax, n in zip(axes[row], panels):
                for c in conds:
                    r = summary[(summary.subset == "all") & (summary.condition == c) & (summary.input == "waveform_rr")
                                & (summary.noise == n) & (summary.kind == kind) & (summary.metric == metric)
                                & (summary["class"] == cls) & (summary.snr != ALL)].copy()
                    if r.empty:
                        continue
                    r["x"] = r.snr.astype(float)
                    r = r.sort_values("x")
                    fmt, color = style.get(c, ("-", None))
                    ax.errorbar(r.x, r["mean"], yerr=r["std"], fmt=fmt, color=color, marker="o", markersize=3, capsize=2, label=c)
                ax.set_title(f"{'gộp' if n == ALL else n}")
                ax.grid(alpha=0.3)
                if row == 2:
                    ax.set_xlabel("SNR (dB)")
            axes[row][0].set_ylabel(label)
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"N/S/V trên DS2, R-peak tự động ({'đầu-cuối' if kind == 'e2e' else 'chỉ nhịp ghép được'})", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"curves_{kind}.png", dpi=300)
        plt.close(fig)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.1), sharey=True, squeeze=False)
    dstyle = {"clean": ("-", "black"), "noisy": (":", "gray"), "filtered": ("-", "tab:blue"), "mpecgnet": ("--", "tab:orange")}
    for ax, n in zip(axes[0], panels):
        for s in dict.fromkeys(det.signal):
            fmt, color = dstyle.get(s, ("-", None))
            r = det[(det.subset == "all") & (det.signal == s) & (det.noise == n) & (det.snr != ALL)].copy()
            r["x"] = r.snr.astype(float)
            r = r.sort_values("x")
            ax.plot(r.x, r.f1, fmt, color=color, marker="o", markersize=3, label=s)
            ax.fill_between(r.x, r.f1_lo, r.f1_hi, color=color, alpha=0.15)
        ax.set_title("gộp" if n == ALL else n)
        ax.set_xlabel("SNR (dB)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("F1 phát hiện R-peak (±50 ms)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "rpeak_f1_vs_snr.png", dpi=300)
    plt.close(fig)


def load_stored(ctx: Ctx, counts: dict, counts_nj: dict, record_ids: np.ndarray, log: Callable[[str], None]) -> list[str]:
    """Thêm vào `counts`/`counts_nj` các điều kiện đã lưu (`eval.stored_results`: [{results, conditions}]) để ghép cặp.

    Chỉ nhận khi cùng bản ghi DS2, cùng lưới nhiễu x SNR, cùng số seed và cùng số nhịp annotation theo (nhiễu, SNR, bản ghi,
    lớp); sai khác thì ném lỗi (debug: bỏ qua, ghi chú). Điều kiện đã có trong lần chạy này không bị ghi đè.
    """
    notes = []
    ref = next(iter(counts.values()))
    for ent in ctx.cfg["eval"].get("stored_results") or []:
        d = resolve_path(ent["results"])
        try:
            with np.load(d / "counts.npz") as z, np.load(d / "counts_nojoint.npz") as znj:
                if not np.array_equal(z["record_ids"], record_ids) or [str(v) for v in z["noises"]] != ctx.noises \
                        or [float(v) for v in z["snrs"]] != ctx.snrs:
                    raise RuntimeError(f"{d}: bản ghi hoặc lưới nhiễu x SNR khác, không ghép cặp được.")
                for c in ent["conditions"]:
                    key = f"{c}__waveform_rr"
                    arr = z[key]
                    if arr.shape != ref.shape or not np.array_equal(arr[0, ..., :-1, :].sum(-1), ref[0, ..., :-1, :].sum(-1)):
                        raise RuntimeError(f"{d}: {key} khác số seed hoặc số nhịp annotation theo lớp, không ghép cặp được.")
                    if (c, "waveform_rr") not in counts:
                        counts[(c, "waveform_rr")], counts_nj[(c, "waveform_rr")] = arr, znj[key]
        except RuntimeError as e:
            if not ctx.cfg["_debug"]:
                raise
            notes.append(f"(debug) bỏ {ent['conditions']}: {e}")
            continue
        notes.append(f"{list(ent['conditions'])} nạp từ `{ent['results']}` (ghép cặp: cùng {len(record_ids)} bản ghi, lưới "
                     f"{len(ctx.noises)} x {len(ctx.snrs)}, cùng số nhịp annotation theo (nhiễu, SNR, bản ghi, lớp), nhiễu test "
                     "cùng `noisy_test_combo`).")
    for n in notes:
        log(n)
    return notes


def seed_diff_rows(metrics: pd.DataFrame, pairs: list[list[str]]) -> pd.DataFrame:
    """Hiệu B - A theo từng seed (e2e, gộp mọi tổ hợp, mọi bản ghi, waveform_rr): macro-F1, F1 S, F1 V."""
    m = metrics[(metrics.subset == "all") & (metrics.input == "waveform_rr") & (metrics.noise == ALL) & (metrics.snr == ALL)
                & (metrics.kind == "e2e")]
    vals = {"macro_f1": m[m.metric == "macro_f1"], "f1_S": m[(m.metric == "f1") & (m["class"] == "S")],
            "f1_V": m[(m.metric == "f1") & (m["class"] == "V")]}
    rows = []
    for a, b in pairs:
        for seed in sorted(m.seed.unique()):
            row = {"a": a, "b": b, "seed": int(seed)}
            for name, t in vals.items():
                va, vb = t[(t.condition == a) & (t.seed == seed)].value, t[(t.condition == b) & (t.seed == seed)].value
                row[name] = float(vb.iloc[0] - va.iloc[0]) if len(va) and len(vb) else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def stage_report(ctx: Ctx, log: Callable[[str], None], times: dict[str, float]) -> None:
    """Metric, bootstrap, so sánh với cách annotation, R-peak F1, hình, summary.md."""
    cfg = ctx.cfg
    out = resolve_path(cfg["paths"]["results_dir"])
    with np.load(out / "counts.npz") as z:
        record_ids = z["record_ids"]
        counts = {tuple(k.split("__")): z[k] for k in z.files if "__" in k}
    classes, seeds, noises, snrs = cfg["_classes"], cfg["_seeds"], ctx.noises, ctx.snrs
    exclude = [int(v) for v in cfg["eval"]["sensitivity_exclude_records"]]
    keep = ~np.isin(record_ids, exclude)
    nj_kind = {"e2e_nojoint": e2e_scores}
    with np.load(out / "counts_nojoint.npz") as z:
        counts_nj = {tuple(k.split("__")): z[k] for k in z.files if "__" in k}
    stored_notes = load_stored(ctx, counts, counts_nj, record_ids, log)
    metrics = pd.concat([metric_rows(counts, classes, seeds, noises, snrs),
                         metric_rows(counts, classes, seeds, noises, snrs, keep, "excl_" + "_".join(map(str, exclude))),
                         metric_rows(counts_nj, classes, seeds, noises, snrs, kinds=nj_kind)],
                        ignore_index=True)
    summary = summarize(metrics)
    n_boot, bseed = cfg["_bootstrap"], int(cfg["eval"]["bootstrap_seed"])
    pairs = [list(p) for p in cfg["eval"]["pairs"] if all((c, "waveform_rr") in counts for c in p)]  # debug: thiếu điều kiện đã lưu
    diffs = pd.concat([pair_rows(counts, pairs, classes, noises, snrs, record_ids, exclude, n_boot, bseed),
                       pair_rows(counts_nj, pairs, classes, noises, snrs, record_ids, [], n_boot, bseed, kinds=nj_kind)],
                      ignore_index=True)
    stats = beat_stats(ctx)
    det, det_diff, joint = detection_tables(ctx, n_boot, bseed)
    seed_diff = seed_diff_rows(metrics, pairs)
    seed_diff.to_csv(out / "seed_diff.csv", index=False)
    comp = annotation_comparison(ctx, summary)
    tr = pd.read_csv(out / "train_summary.csv") if (out / "train_summary.csv").exists() else pd.DataFrame()
    quality_path = filtered_path(ctx, "test", "x").parent / "quality.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}

    metrics.to_csv(out / "metrics.csv", index=False)
    summary.to_csv(out / "metrics_summary.csv", index=False)
    diffs.to_csv(out / "bootstrap_diff.csv", index=False)
    stats.to_csv(out / "beat_stats.csv", index=False)
    det.to_csv(out / "rpeak_detection.csv", index=False)
    det_diff.to_csv(out / "rpeak_detection_diff.csv", index=False)
    joint.to_csv(out / "rpeak_joint_analysis.csv", index=False)
    comp.to_csv(out / "annotation_vs_auto.csv", index=False)
    conds = sorted({*cfg["test_conditions"], *(c for c, _ in counts)})
    plot_curves(summary, det, conds, noises, out / "figures")

    warn = []
    s_all = summary[(summary.subset == "all")]
    for r in s_all[(s_all.metric == "macro_f1") & (s_all["mean"] > float(cfg["eval"]["too_good_macro_f1"]))].itertuples():
        warn.append(f"{r.condition}/{r.input}/{r.kind}/{r.noise}/{r.snr}: macro-F1 {r.mean:.3f}")
    for r in s_all[(s_all.metric == "f1") & (s_all["class"] == "S") & (s_all["mean"] > float(cfg["eval"]["too_good_f1_s"]))].itertuples():
        warn.append(f"{r.condition}/{r.input}/{r.kind}/{r.noise}/{r.snr}: F1 S {r.mean:.3f}")

    L: list[str] = [f"# N/S/V trên DS1/DS2 với R-peak tự động (`{cfg['experiment']}`)\n",
                    "Vị trí nhịp và 8 đặc trưng RR lấy từ đỉnh neurokit2 (`ecg_clean` + `ecg_peaks`, method neurokit) phát hiện trên "
                    "chính tín hiệu mỗi điều kiện nhìn thấy, chạy trên tín hiệu LIÊN TỤC của từng bản ghi (ghép 634 đoạn 1024 mẫu). "
                    f"Annotation chỉ dùng để gán nhãn (ghép một-một ±{cfg['matching']['label_tolerance_ms']} ms) và chấm điểm. "
                    "CNN, cửa sổ nhịp, định nghĩa RR, nhiễu train/val/test giống `ds1ds2_cnn`/`task_aware_mpecgnet_ds4`. "
                    f"Seed CNN {seeds}; bootstrap {n_boot} lần theo {len(record_ids)} bản ghi DS2.\n",
                    "**Đầu-cuối (e2e, metric chính):** nhịp annotation N/S/V không có đỉnh nào ghép được = FN của lớp đó; đỉnh không ghép "
                    "được annotation nhịp nào = FP cho lớp mô hình dự đoán. **Chỉ nhịp ghép được (matched):** confusion trên các đỉnh ghép "
                    "được N/S/V. Đỉnh ghép với F/Q bị bỏ qua (không phân loại, không chấm), như cách cũ.\n"]
    if stored_notes:
        L += [*[f"- {n}" for n in stored_notes], ""]
    if warn:
        L += ["## CẢNH BÁO: kết quả quá đẹp, kiểm tra rò rỉ\n", *[f"- {w}" for w in warn], ""]
    else:
        L += [f"Kiểm tra \"quá đẹp\" (macro-F1 > {cfg['eval']['too_good_macro_f1']}, F1 S > {cfg['eval']['too_good_f1_s']}): "
              "không nhóm nào vượt.\n"]
    for kind, title in (("e2e", "đầu-cuối"), ("matched", "chỉ nhịp ghép được"),
                        ("e2e_nojoint", "độ nhạy: đầu-cuối bỏ mọi đỉnh và nhịp sót trong vùng mối nối đoạn")):
        L += [f"## Bảng chính ({title}), gộp {len(noises) * len(snrs)} tổ hợp, trung bình ± SD {len(seeds)} seed\n",
              _table(["điều kiện", "đầu vào", *[m[2] for m in METRIC_COLS]],
                     [[c, i, *[_ms(summary, c, i, ALL, ALL, kind, m, k) for m, k, _ in METRIC_COLS]]
                      for i in cfg["inputs"] for c in conds])]
    for subset in ("all", "excl_" + "_".join(map(str, exclude))):
        for kind in ("e2e", "matched", "e2e_nojoint"):
            if kind == "e2e_nojoint" and subset != "all":
                continue
            L += [f"## Hiệu ghép cặp B − A (waveform_rr, {kind}, bản ghi `{subset}`), gộp mọi tổ hợp; bootstrap 95 %, * = CI không chứa 0\n",
                  _table(["B − A", "macro-F1", "F1 S", "F1 V", "Se S", "+P S", "Se V", "+P V"],
                         [[f"{b} − {a}", *[_d(diffs, a, b, kind, m, k, subset) for m, k in
                                          (("macro_f1", ALL), ("f1", "S"), ("f1", "V"), ("recall", "S"), ("precision", "S"),
                                           ("recall", "V"), ("precision", "V"))]] for a, b in pairs])]
    L.append("## Theo SNR (gộp 4 loại nhiễu, e2e, waveform_rr)\n")
    for metric, cls, label in (("macro_f1", ALL, "macro-F1"), ("f1", "S", "F1 S"), ("f1", "V", "F1 V")):
        L += [f"### {label}\n", _table(["SNR", *conds], [[f"{v:g}", *[_ms(summary, c, "waveform_rr", ALL, f"{v:g}", "e2e", metric, cls)
                                                                      for c in conds]] for v in snrs])]
    L.append("### Hiệu ghép cặp theo SNR (e2e, macro-F1 / F1 S / F1 V)\n")
    rows = []
    for a, b in pairs:
        for v in snrs:
            rows.append([f"{b} − {a}", f"{v:g}", *[_d(diffs, a, b, "e2e", m, k, snr=f"{v:g}") for m, k in
                                                    (("macro_f1", ALL), ("f1", "S"), ("f1", "V"))]])
    L.append(_table(["B − A", "SNR", "macro-F1", "F1 S", "F1 V"], rows))
    if len(seed_diff):
        L.append("### Hiệu theo từng seed (CNN seed i của B trừ seed i của A; e2e, gộp 32 tổ hợp, mọi bản ghi)\n")
        L.append(_table(["B − A", "seed", "macro-F1", "F1 S", "F1 V"],
                        [[f"{r.b} − {r.a}", str(r.seed), f"{r.macro_f1:+.3f}", f"{r.f1_S:+.3f}", f"{r.f1_V:+.3f}"]
                         for r in seed_diff.itertuples()]))
    L.append("### C2 và C4r theo loại nhiễu x SNR (e2e macro-F1)\n")
    for c in ("C2", "C3r", "C4r"):
        if c in conds:
            L.append(f"**{c}**\n")
            L.append(_table(["SNR", *noises, "gộp"], [[f"{v:g}", *[_ms(summary, c, "waveform_rr", n, f"{v:g}", "e2e", "macro_f1", ALL)
                                                                   for n in [*noises, ALL]]] for v in snrs]))
    if len(comp):
        L.append("## So sánh với cách cũ (vị trí nhịp + RR từ annotation)\n")
        L.append("Tập nhịp KHÁC NHAU (cách cũ: nhịp annotation nằm trọn trong đoạn 1024, ~80 % số nhịp DS2; cách mới: mọi đỉnh phát "
                 "hiện trên tín hiệu liên tục), nên KHÔNG ghép cặp được; chỉ đặt cạnh nhau. Hiệu = annotation − tự động e2e.\n")
        rows = []
        for (c, i) in comp[["condition", "input"]].drop_duplicates().itertuples(index=False):
            for metric in ("macro_f1", "f1_S", "f1_V"):
                def g(src: str, snr: str = ALL) -> float | None:
                    q = comp[(comp.condition == c) & (comp.input == i) & (comp.source == src) & (comp.metric == metric) & (comp.snr == snr)]
                    return float(q["mean"].iloc[0]) if len(q) else None
                a, e, m = g("annotation"), g("auto_e2e"), g("auto_matched")
                fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
                rows.append([c, i, metric, fmt(a), fmt(e), fmt(m), "n/a" if a is None or e is None else f"{a - e:+.3f}"])
        L.append(_table(["điều kiện", "đầu vào", "metric", "annotation", "tự động e2e", "tự động matched", "lạc quan (ann − e2e)"], rows))
    L.append("## Số đỉnh / nhịp trên DS2 theo tín hiệu (tổng 22 bản ghi; tổ hợp nhiễu: trung bình theo SNR, gộp 4 loại nhiễu)\n")
    st = stats.copy()
    st["snr_key"] = st.snr
    cols = ["n_peaks", "false_peaks", "ignored_FQ", *[f"matched_{c}" for c in classes], *[f"missed_{c}" for c in classes]]
    g = st.groupby(["signal", "snr_key"], sort=False)[cols].mean().reset_index()
    L.append(_table(["tín hiệu", "SNR", *cols], [[r.signal, str(r.snr_key), *[f"{getattr(r, c):.0f}" for c in cols]]
                                                  for r in g.itertuples()]))
    ann_tot = stats.iloc[0]
    L.append(f"Annotation trong phần dùng được (649 216 mẫu/bản ghi): " +
             ", ".join(f"{c} {int(ann_tot[f'annot_{c}'])}" for c in classes) + ".\n")
    L.append("## Phát hiện R-peak (±50 ms, mọi annotation nhịp, tín hiệu liên tục)\n")
    d0 = det[(det.subset == "all") & (det.noise == ALL)]
    dsig = list(dict.fromkeys(det.signal))
    L.append(_table(["SNR", *[f"F1 {s}" for s in dsig], *[f"Se {s}" for s in dsig], *[f"+P {s}" for s in dsig]],
                    [[str(v), *[f"{d0[(d0.signal == s) & (d0.snr == v)].f1.iloc[0]:.3f} [{d0[(d0.signal == s) & (d0.snr == v)].f1_lo.iloc[0]:.3f}, "
                                f"{d0[(d0.signal == s) & (d0.snr == v)].f1_hi.iloc[0]:.3f}]" for s in dsig],
                      *[f"{d0[(d0.signal == s) & (d0.snr == v)].se.iloc[0]:.3f}" for s in dsig],
                      *[f"{d0[(d0.signal == s) & (d0.snr == v)].ppv.iloc[0]:.3f}" for s in dsig]]
                     for v in [*[f"{x:g}" for x in snrs], ALL]]))
    L.append("F1 lọc theo loại nhiễu x SNR:\n")
    L.append(_table(["SNR", *noises], [[f"{v:g}", *[f"{det[(det.subset == 'all') & (det.signal == 'filtered') & (det.noise == n) & (det.snr == f'{v:g}')].f1.iloc[0]:.3f}"
                                                    for n in noises]] for v in snrs]))
    dd = det_diff[(det_diff.subset == "all") & (det_diff.metric == "f1") & (det_diff.noise == ALL)]
    L.append("Hiệu F1 phát hiện (bootstrap theo bản ghi):\n")
    L.append(_table(["B − A", *[f"{v:g}" for v in snrs], "gộp"],
                    [[f"{b} − {a}", *[(lambda r: f"{r.point:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")(dd[(dd.a == a) & (dd.b == b) & (dd.snr == v)].iloc[0])
                                      for v in [*[f"{x:g}" for x in snrs], ALL]]] for a, b in cfg["eval"]["rpeak_pairs"]
                     if a in dsig and b in dsig]))
    L.append("## Ảnh hưởng mối nối đoạn (nhiễu cộng theo đoạn 1024 mẫu)\n")
    L.append(f"Vùng ±{cfg['matching']['joint_band_ms']} ms quanh mối nối chiếm {joint.band_fraction_of_signal.iloc[0]:.1%} chiều dài tín hiệu. "
             "Tín hiệu sạch không có mối nối thật (ghép lại trùng tín hiệu gốc), nên tỉ lệ của nó là mức nền.\n")
    L.append(_table(["tín hiệu", "nhiễu", "FP", "FP gần mối nối", "tỉ lệ", "FN", "FN gần mối nối", "tỉ lệ"],
                    [[r.signal, r.noise, str(r.fp_total), str(r.fp_near_joint), f"{r.fp_joint_share:.1%}", str(r.fn_total),
                      str(r.fn_near_joint), f"{r.fn_joint_share:.1%}"] for r in joint.itertuples()]))
    if quality:
        L.append("## Chất lượng tín hiệu lọc (RMSE mV trung bình theo đoạn, gộp theo SNR)\n")
        q = pd.DataFrame([{"combo": k, "snr": k.rsplit("_", 1)[1], **v} for k, v in quality.items()])
        g = q.groupby("snr", sort=False)[["rmse_noisy_mv", "rmse_filtered_mv"]].mean()
        L.append(_table(["SNR", "RMSE nhiễu", "RMSE lọc"], [[s, f"{r.rmse_noisy_mv:.3f}", f"{r.rmse_filtered_mv:.3f}"]
                                                           for s, r in g.iterrows()]))
    if len(tr):
        L.append("## Huấn luyện (chọn epoch theo macro-F1 đầu-cuối trên DS1_val)\n")
        L.append(_table(["điều kiện", "đầu vào", "seed", "epoch tốt nhất", "epoch chạy", "val e2e macro-F1"],
                        [[r.condition, r.input, str(r.seed), str(r.best_epoch), str(r.epochs_run), f"{r.best_val_macro_f1:.3f}"]
                         for r in tr.itertuples()]))
    L += ["## Hạn chế\n",
          *([f"- Bộ lọc `{cfg['denoiser']['model']}` (cổ điển, không học), theo đoạn 1024 mẫu như Dataset IV; tín hiệu 'filtered' "
             "trong file này là tín hiệu của bộ lọc đó."] if cfg["denoiser"].get("checkpoint") is None else
            ["- MP-ECGNet 1 seed huấn luyện; suy luận fp16 (C4r cũ dùng bộ lọc fp32 trên Kaggle)."]),
          "- Nhiễu cộng theo đoạn 1024 mẫu với SNR theo đoạn: ở mối nối nhiễu đổi đột ngột (xem bảng mối nối). Không phải nhiễu liên tục thật.",
          "- Bộ phát hiện neurokit mặc định, không tinh chỉnh; vị trí đỉnh có thể lệch R thật (cửa sổ không căn đúng R như cách cũ).",
          "- Đỉnh giả được tính FP cho lớp dự đoán; bộ phân loại không được học lớp 'không phải nhịp' (đỉnh giả không có nhãn khi huấn luyện).",
          "- Annotation không phải nhịp (`|`, `~`, ...) bị bỏ qua: đỉnh ở đó tính là đỉnh giả.",
          "- F/Q không phân loại (bỏ qua đỉnh ghép với F/Q, không tính nhịp F/Q bị sót).",
          "- Không khẳng định giá trị lâm sàng.", ""]
    L += ["## Thời gian\n", *[f"- {k}: {v:.0f} s" for k, v in times.items()], ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    if warn:
        log("CẢNH BÁO quá đẹp:\n" + "\n".join(warn))
    log(f"report -> {out / 'summary.md'}")


# =========================================================================== chạy
def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", default="all", choices=[*STAGES, "all"])
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="override dạng a.b=value")
    args = parser.parse_args()
    cfg = load_cfg(args.config, args.set, args.debug)

    def log(msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    t0 = time.perf_counter()
    ctx = build_ctx(cfg)
    check_cache(ctx)
    log(f"dữ liệu: {', '.join(f'{p} {len(ctx.layout[p][0])} bản ghi x {ctx.layout[p][1].shape[1]} đoạn' for p in PARTS)}; "
        f"{time.perf_counter() - t0:.0f} s")
    stages = STAGES if args.stage == "all" else (args.stage,)
    times_path = resolve_path(cfg["paths"]["results_dir"]) / "times.json"
    times = json.loads(times_path.read_text(encoding="utf-8")) if times_path.exists() else {}
    for st in stages:
        ts = time.perf_counter()
        if st == "denoise":
            stage_denoise(ctx, log)
        elif st == "detect":
            stage_detect(ctx, log)
        elif st == "train":
            stage_train(ctx, log)
        elif st == "evaluate":
            stage_evaluate(ctx, log)
        elif st == "report":
            stage_report(ctx, log, times)
        if st != "report":
            times[st] = times.get(st, 0.0) + time.perf_counter() - ts
            times_path.parent.mkdir(parents=True, exist_ok=True)
            times_path.write_text(json.dumps(times, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
