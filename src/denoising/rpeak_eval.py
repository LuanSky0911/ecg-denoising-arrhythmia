"""Phát hiện R-peak bằng neurokit2 sau khử nhiễu trên DS2: Se, +P, F1 (dung sai ±50 ms so với annotation nhịp).

Câu hỏi: tín hiệu lọc bởi C7 (fine-tune chung U-Net + CNN) có dùng được cho tác vụ khác tốt hơn tín hiệu nhiễu (C1),
bộ lọc cổ điển bandpass + wavelet (BPW) và U-Net thuần (C4) không. Tham chiếu: tín hiệu sạch (trần), C6 (task-aware,
CNN đóng băng). C2 không cho ra tín hiệu nên không có điều kiện này.

Thiết kế (siêu tham số trong `configs/rpeak_eval_heavy.yaml`):
- Dữ liệu, nhiễu test: đúng `Dataset4Data.test_chunks()` của `denoise_config` (đoạn 1024 mẫu DS2, nhiễu NSTDB 30 % cuối,
  SNR tính theo đoạn). Đầu ra bộ lọc học sâu ở thang mV như `NoisyRefFilter` (noisy_ref).
- Phát hiện **theo từng đoạn**: `nk.ecg_clean` rồi `nk.ecg_peaks` (method mặc định 'neurokit'). Không ghép đoạn liên tiếp
  vì nhiễu được cộng (và chuẩn hóa SNR) độc lập từng đoạn, ghép lại tạo bước nhảy giả ở biên đoạn, gây đỉnh giả và (qua
  khoảng trễ tối thiểu giữa hai đỉnh của neurokit) có thể che mất đỉnh thật gần biên, thiệt cho điều kiện nhiễu hơn.
  Đoạn được đệm phản xạ `pad_ms` mỗi bên (bộ phát hiện 'neurokit' luôn bỏ đỉnh trong 0.3 s đầu tín hiệu).
- Chấm: ghép cặp một-một đỉnh phát hiện với annotation nhịp (mọi nhãn nhịp AAMI, loại annotation không phải nhịp) trong
  dung sai, ưu tiên cặp gần nhất. Chỉ chấm annotation và đỉnh trong `[edge_margin_start_ms, 1024 mẫu - edge_margin_end_ms)`
  (đầu đoạn: sóng T của nhịp bị cắt dễ thành đỉnh giả; cuối đoạn: QRS bị cắt dở); annotation lân cận ngoài vùng chấm vẫn
  tham gia ghép để đỉnh của chúng không bị tính là FP.
- Kiểm tra trên tín hiệu sạch: F1 theo đoạn phải >= `min_clean_f1` và lệch F1 phát hiện trên toàn bản ghi không quá
  `max_segment_record_gap`.
- Bootstrap ghép cặp theo bản ghi DS2 cho hiệu F1/Se/+P giữa điều kiện; C6/C7 lấy trung bình metric của 3 seed.

Chạy:
    python -m src.denoising.rpeak_eval --config configs/rpeak_eval_heavy.yaml [--debug] [--benchmark 300]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.aami import AAMI_CLASSES, map_annotations
from src.utils.config import load_config, resolve_path, setup_console

# torch và các module dùng torch chỉ nạp trong tiến trình chính (hàm bên dưới): tiến trình con chạy neurokit2 được tạo
# bằng spawn và nạp lại module này, nạp torch ở đó tốn ~0.5 GB bộ nhớ cam kết mỗi tiến trình (đã làm hết paging file).

N_BASE = 3  # TP, FP, FN; sau đó TP theo lớp (K), số annotation theo lớp (K)
COND_LABEL = {"clean": "Sạch (trần)", "C1": "C1 nhiễu", "BPW": "Bandpass + wavelet", "C4": "C4 U-Net thuần",
              "C6": "C6 task-aware (CNN đóng băng)", "C7": "C7 task-aware chung"}
COND_STYLE = {"clean": ("-", "black"), "C1": (":", "gray"), "BPW": ("--", "tab:green"), "C4": ("-", "tab:blue"),
              "C6": ("-", "tab:red"), "C7": ("-", "tab:orange")}


# --------------------------------------------------------------------------- ghép cặp và chấm
def beat_annotations(symbols: list[str], samples: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Annotation nhịp `(vị trí, chỉ số lớp trong classes)`; annotation không phải nhịp (`+`, `~`, `|`, `x`, ...) bị loại.

    Dùng đúng bảng ánh xạ AAMI của `src.data.aami` (như `load_all_annotations`).
    """
    pos, y = map_annotations(symbols, samples)
    remap = np.array([classes.index(c) if c in classes else -1 for c in AAMI_CLASSES], dtype=np.int64)
    return pos, remap[y]


def load_beat_annotations(mitdb_dir: Path, records: list[int], classes: list[str]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """`{bản ghi: (vị trí, lớp)}` từ annotation `atr`, chỉ giữ annotation nhịp (`beat_annotations`)."""
    import wfdb

    out = {}
    for r in records:
        a = wfdb.rdann(str(mitdb_dir / str(r)), "atr")
        out[int(r)] = beat_annotations(a.symbol, a.sample, classes)
    return out


def match_peaks(ref: np.ndarray, det: np.ndarray, tol: int) -> tuple[np.ndarray, np.ndarray]:
    """Ghép một-một annotation `ref` với đỉnh `det` khi `|ref - det| <= tol`, ưu tiên cặp gần nhất (tham lam toàn cục).

    Returns:
        `(ref_hit, det_hit)`: mảng bool, mỗi annotation/đỉnh được ghép tối đa một lần.
    """
    ref, det = np.asarray(ref, dtype=np.int64), np.asarray(det, dtype=np.int64)
    ref_hit, det_hit = np.zeros(len(ref), dtype=bool), np.zeros(len(det), dtype=bool)
    if len(ref) == 0 or len(det) == 0:
        return ref_hit, det_hit
    order = np.argsort(det, kind="stable")
    ds = det[order]
    lo, hi = np.searchsorted(ds, ref - tol, "left"), np.searchsorted(ds, ref + tol, "right")
    cand = [(abs(int(ds[j]) - int(r)), i, int(order[j])) for i, (r, a, b) in enumerate(zip(ref, lo, hi)) for j in range(a, b)]
    for _, i, j in sorted(cand):
        if not ref_hit[i] and not det_hit[j]:
            ref_hit[i] = det_hit[j] = True
    return ref_hit, det_hit


def score_segment(det: np.ndarray, ref: np.ndarray, ref_cls: np.ndarray, seg_len: int, tol: int, margin: int,
                  k: int, margin_end: int | None = None) -> np.ndarray:
    """Đếm `[TP, FP, FN, TP lớp 0..k-1, số annotation lớp 0..k-1]` trong vùng chấm `[margin, seg_len - margin_end)`.

    `margin_end = None`: bằng `margin`.

    `ref` gồm cả annotation lân cận ngoài vùng chấm (vị trí tương đối, có thể âm hoặc >= seg_len) để ghép; chỉ annotation
    trong vùng chấm được tính TP/FN, chỉ đỉnh trong vùng chấm chưa ghép được tính FP. `ref_cls = -1`: không thuộc lớp nào.
    """
    ref_hit, det_hit = match_peaks(ref, det, tol)
    hi = seg_len - (margin if margin_end is None else margin_end)
    in_ref = (ref >= margin) & (ref < hi)
    in_det = (det >= margin) & (det < hi)
    out = np.zeros(N_BASE + 2 * k, dtype=np.int64)
    out[0] = np.count_nonzero(ref_hit & in_ref)
    out[1] = np.count_nonzero(~det_hit & in_det)
    out[2] = np.count_nonzero(~ref_hit & in_ref)
    cls = ref_cls[in_ref]
    valid = cls >= 0
    out[N_BASE:N_BASE + k] = np.bincount(cls[valid & ref_hit[in_ref]], minlength=k)[:k]
    out[N_BASE + k:] = np.bincount(cls[valid], minlength=k)[:k]
    return out


def prf(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Se = TP/(TP+FN), +P = TP/(TP+FP), F1 = 2TP/(2TP+FP+FN). Mẫu số 0 -> nan."""
    tp, fp, fn = (np.asarray(v, dtype=np.float64) for v in (tp, fp, fn))
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / (tp + fn), tp / (tp + fp), 2 * tp / (2 * tp + fp + fn)


def segment_annotations(records: np.ndarray, starts: np.ndarray, ann: dict[int, tuple[np.ndarray, np.ndarray]],
                        seg_len: int, tol: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Annotation nhịp của từng đoạn, vị trí tương đối, gồm cả nhịp trong `tol` mẫu ngoài hai biên."""
    out = []
    for r, s in zip(records, starts):
        pos, cls = ann[int(r)]
        a, b = np.searchsorted(pos, s - tol, "left"), np.searchsorted(pos, s + seg_len + tol, "left")
        out.append(((pos[a:b] - s).astype(np.int64), cls[a:b]))
    return out


# --------------------------------------------------------------------------- phát hiện (tiến trình con)
_W: dict[str, Any] = {}


def _init_worker(seg_ann: list[tuple[np.ndarray, np.ndarray]], params: dict[str, Any]) -> None:
    import neurokit2  # noqa: F401  nạp sẵn một lần mỗi tiến trình

    warnings.filterwarnings("ignore")
    _W["ann"], _W["p"] = seg_ann, params


def detect_rpeaks(x: np.ndarray, fs: int, clean_method: str, peaks_method: str, pad: int = 0,
                  pad_mode: str = "reflect") -> tuple[np.ndarray, bool]:
    """`nk.ecg_clean` rồi `nk.ecg_peaks` trên đoạn đã đệm `pad` mẫu mỗi bên; trả vị trí đỉnh trong đoạn gốc.

    Đệm vì bộ phát hiện 'neurokit' khởi tạo danh sách đỉnh bằng [0] và bỏ mọi đỉnh trong `mindelay` (0.3 s) đầu tín
    hiệu: không đệm thì nhịp ở 0.3 s đầu mỗi đoạn luôn bị mất. Lỗi (tín hiệu suy biến) -> không có đỉnh, `ok = False`.
    """
    import neurokit2 as nk

    x = np.asarray(x, dtype=np.float64)
    try:
        xp = np.pad(x, (pad, pad), mode=pad_mode) if pad else x
        c = nk.ecg_clean(xp, sampling_rate=fs, method=clean_method)
        _, info = nk.ecg_peaks(c, sampling_rate=fs, method=peaks_method)
        det = np.asarray(info["ECG_R_Peaks"], dtype=np.int64) - pad
        return det[(det >= 0) & (det < len(x))], True
    except Exception:  # noqa: BLE001
        return np.empty(0, dtype=np.int64), False


def _score_block(args: tuple[int, np.ndarray]) -> tuple[np.ndarray, int]:
    """Phát hiện + chấm một khối đoạn liên tiếp (chỉ số đầu `i0`). Trả `(counts (n, F), số lần lỗi)`."""
    i0, x = args
    p = _W["p"]
    out = np.zeros((len(x), N_BASE + 2 * p["k"]), dtype=np.int64)
    fails = 0
    for j, seg in enumerate(x):
        det, ok = detect_rpeaks(seg, p["fs"], p["clean_method"], p["peaks_method"], p["pad"], p["pad_mode"])
        fails += not ok
        ref, cls = _W["ann"][i0 + j]
        out[j] = score_segment(det, ref, cls, len(seg), p["tol"], p["margin"], p["k"], p["margin_end"])
    return out, fails


def score_signals(pool: ProcessPoolExecutor, x: np.ndarray, chunk: int) -> tuple[np.ndarray, int]:
    """Chấm mọi đoạn `x (n, L)` song song; `counts (n, F)`."""
    tasks = [(i, np.ascontiguousarray(x[i:i + chunk], dtype=np.float32)) for i in range(0, len(x), chunk)]
    res = list(pool.map(_score_block, tasks))
    return np.concatenate([r[0] for r in res]), sum(r[1] for r in res)


def full_record_check(mitdb_dir: Path, lead: str, ann: dict[int, tuple[np.ndarray, np.ndarray]], record_ids: np.ndarray,
                      clean_by_rec: np.ndarray, params: dict[str, Any]) -> pd.DataFrame:
    """Đối chiếu trên tín hiệu sạch: phát hiện trên toàn bản ghi (không cắt đoạn, chấm mọi annotation) so với theo đoạn.

    Nếu hai cách gần nhau thì phần thiếu so với 1 là do bộ phát hiện, không do cắt đoạn/chấm.
    """
    from src.data.mitdb import read_lead

    rows = []
    for i, r in enumerate(record_ids):
        sig, _ = read_lead(mitdb_dir, int(r), lead)
        det, _ = detect_rpeaks(sig, params["fs"], params["clean_method"], params["peaks_method"])
        pos = ann[int(r)][0]
        rh, dh = match_peaks(pos, det, params["tol"])
        tp, fp, fn = int(rh.sum()), int((~dh).sum()), int((~rh).sum())
        st, sp, sn = (int(v) for v in clean_by_rec[i, :N_BASE])
        rows.append({"record": int(r), "tp_record": tp, "fp_record": fp, "fn_record": fn,
                     "f1_record": float(prf(tp, fp, fn)[2]), "tp_segment": st, "fp_segment": sp, "fn_segment": sn,
                     "f1_segment": float(prf(st, sp, sn)[2])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- bộ lọc
def build_filters(cfg: dict[str, Any], dcfg: dict[str, Any], device: Any) -> tuple[dict[str, list], list[str]]:
    """`{điều kiện: [hàm noisy (n, L) mV -> (n, L) mV, mỗi seed một hàm]}` cho các điều kiện có bộ lọc, kèm ghi chú nguồn."""
    from src.denoising.baselines import classical_denoise
    from src.denoising.common import data_dirs
    from src.pipeline.task_aware import load_base_unet, load_finetuned

    _, _, fs = data_dirs(dcfg)
    notes: list[str] = []
    conds = cfg["conditions"]
    filters: dict[str, list] = {}
    if "C1" in conds:
        filters["C1"] = [lambda x: x]
    if "BPW" in conds:
        ccfg = dcfg["classical"]

        def bpw(x: np.ndarray) -> np.ndarray:
            out = classical_denoise("bandpass_wavelet", x, fs, ccfg)
            if ccfg.get("restore_dc", False):  # như src.denoising.evaluate: bộ lọc bỏ DC, cộng lại trung bình tín hiệu nhiễu
                out = out - out.mean(axis=-1, keepdims=True) + x.mean(axis=-1, keepdims=True)
            return out
        filters["BPW"] = [bpw]
        notes.append(f"BPW: `classical_denoise('bandpass_wavelet')` với mục `classical` của `{cfg['denoise_config']}`.")
    base = None
    if any(c in conds for c in ("C4", *cfg.get("finetuned", {}))):
        base = load_base_unet(cfg, device)
        notes.append(f"C4: `{cfg['unet']['checkpoint']}` sha256 {base.digest}.")
    if "C4" in conds:
        filters["C4"] = [base]
    for cond, fc in (cfg.get("finetuned") or {}).items():
        if cond not in conds:
            continue
        d, lam = resolve_path(fc["checkpoints_dir"]), float(fc["lambda"])
        fl = []
        for s in fc["seeds"]:
            p = d / f"ft_lam{lam:g}_seed{int(s)}.pt"
            info = load_finetuned(p, base, device, int(cfg["unet"]["batch_size"]), unet_only=True)
            bad = [why for ok, why in (
                (info.get("base_sha") == base.digest, f"U-Net cơ sở {info.get('base_sha')} khác {base.digest}"),
                (info.get("mode", "frozen") == fc["mode"], f"mode {info.get('mode', 'frozen')} khác {fc['mode']}"),
                (float(info["lambda"]) == lam and int(info["seed"]) == int(s), "lambda/seed khác tên file")) if not ok]
            if bad:
                raise ValueError(f"{p}: {'; '.join(bad)}")
            fl.append(info["filter"])
        filters[cond] = fl
        notes.append(f"{cond}: U-Net trong `{fc['checkpoints_dir']}/ft_lam{lam:g}_seed{{{','.join(map(str, fc['seeds']))}}}.pt` "
                     f"(mode {fc['mode']}, eval mode, U-Net cơ sở sha256 khớp).")
    return filters, notes


# --------------------------------------------------------------------------- tổng hợp
def cond_counts(counts: dict[str, np.ndarray], clean: np.ndarray | None, c: str, n_noise: int, n_snr: int) -> np.ndarray:
    """Counts `(seed, noise, snr, rec, F)` của điều kiện c; `clean (rec, F)` được lặp cho mọi tổ hợp."""
    if c == "clean":
        return np.broadcast_to(clean, (1, n_noise, n_snr, *clean.shape))
    return counts[c]


def metric_table(counts: dict[str, np.ndarray], clean: np.ndarray, conds: list[str], noises: list[str],
                 snrs: list[float], classes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng Se/+P/F1 theo (điều kiện, seed, nhiễu, SNR) kèm dòng gộp 'all' và dòng 'mean' (trung bình seed), và Se theo lớp."""
    k = len(classes)
    rows, crow = [], []
    subsets = [("all", "all", slice(None), slice(None))]
    subsets += [(n, "all", [i], slice(None)) for i, n in enumerate(noises)]
    subsets += [("all", f"{s:g}", slice(None), [j]) for j, s in enumerate(snrs)]
    subsets += [(n, f"{s:g}", [i], [j]) for i, n in enumerate(noises) for j, s in enumerate(snrs)]
    for c in conds:
        cc = cond_counts(counts, clean, c, len(noises), len(snrs))
        n_seed = cc.shape[0]
        for noise, snr, ni, si in subsets:
            tot = cc[:, ni][:, :, si].sum(axis=(1, 2, 3))  # (seed, F)
            se, ppv, f1 = prf(tot[:, 0], tot[:, 1], tot[:, 2])
            cls_se = tot[:, N_BASE:N_BASE + k] / np.maximum(tot[:, N_BASE + k:], 1)
            for j in range(n_seed):
                seed = "-" if n_seed == 1 else str(j)
                rows.append({"condition": c, "seed": seed, "noise": noise, "snr": snr, "tp": int(tot[j, 0]),
                             "fp": int(tot[j, 1]), "fn": int(tot[j, 2]), "se": se[j], "ppv": ppv[j], "f1": f1[j]})
            if n_seed > 1:
                rows.append({"condition": c, "seed": "mean", "noise": noise, "snr": snr, "tp": float(tot[:, 0].mean()),
                             "fp": float(tot[:, 1].mean()), "fn": float(tot[:, 2].mean()), "se": se.mean(),
                             "ppv": ppv.mean(), "f1": f1.mean(), "f1_sd": f1.std(ddof=1)})
            for ci, cl in enumerate(classes):
                crow.append({"condition": c, "noise": noise, "snr": snr, "class": cl, "n": int(tot[0, N_BASE + k + ci]),
                             "se": float(cls_se[:, ci].mean()) if tot[0, N_BASE + k + ci] else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(crow)


def boot_metrics(cc: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """`cc (seed, rec, F)`, `weights (B, rec)` -> `(B, 3)` Se, +P, F1 (trung bình seed của metric gộp theo bản ghi rút)."""
    tot = np.einsum("br,srf->bsf", weights, cc[..., :N_BASE].astype(np.float64), optimize=True)
    return np.stack(prf(tot[..., 0], tot[..., 1], tot[..., 2]), axis=-1).mean(axis=1)


def paired_bootstrap(counts: dict[str, np.ndarray], clean: np.ndarray, pairs: list[list[str]], noises: list[str],
                     snrs: list[float], record_ids: np.ndarray, n_boot: int, seed: int, exclude: list[int]) -> pd.DataFrame:
    """Hiệu B - A (Se, +P, F1) gộp / theo nhiễu / theo SNR, bootstrap ghép cặp theo bản ghi; mọi bản ghi và bỏ `exclude`."""
    from src.classification.ds1ds2_cnn import bootstrap_weights

    rows = []
    subsets = [("all", "all", slice(None), slice(None))]
    subsets += [(n, "all", [i], slice(None)) for i, n in enumerate(noises)]
    subsets += [("all", f"{s:g}", slice(None), [j]) for j, s in enumerate(snrs)]
    for subset, keep in (("all", np.ones(len(record_ids), bool)), (f"excl_{'_'.join(map(str, exclude))}",
                                                                     ~np.isin(record_ids, exclude))):
        if subset != "all" and keep.all():
            continue
        w = bootstrap_weights(int(keep.sum()), n_boot, seed)
        ones = np.ones((1, int(keep.sum())))
        for a, b in pairs:
            ca = cond_counts(counts, clean, a, len(noises), len(snrs))[:, :, :, keep]
            cb = cond_counts(counts, clean, b, len(noises), len(snrs))[:, :, :, keep]
            for noise, snr, ni, si in subsets:
                ga, gb = ca[:, ni][:, :, si].sum(axis=(1, 2)), cb[:, ni][:, :, si].sum(axis=(1, 2))
                point = boot_metrics(gb, ones)[0] - boot_metrics(ga, ones)[0]
                diff = boot_metrics(gb, w) - boot_metrics(ga, w)
                for mi, m in enumerate(("se", "ppv", "f1")):
                    lo, hi = np.nanpercentile(diff[:, mi], [2.5, 97.5])
                    rows.append({"a": a, "b": b, "records": subset, "noise": noise, "snr": snr, "metric": m,
                                 "diff": float(point[mi]), "ci_lo": float(lo), "ci_hi": float(hi)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- hình, báo cáo
def plot_f1_vs_snr(table: pd.DataFrame, conds: list[str], noises: list[str], snrs: list[float], path: Path,
                   metric: str = "f1", ylabel: str = "F1 phát hiện R-peak") -> None:
    """Mỗi loại nhiễu một ô (+ ô gộp): metric theo SNR, mỗi điều kiện một đường (C6/C7: trung bình ± sd 3 seed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [*noises, "all"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.2), sharey=True)
    xs = np.array(snrs, dtype=float)
    for ax, noise in zip(np.atleast_1d(axes), panels):
        for c in conds:
            t = table[(table.condition == c) & (table.noise == noise) & (table.snr != "all")
                      & table.seed.isin(["-", "mean"])]
            t = t.set_index("snr").loc[[f"{s:g}" for s in snrs]]
            ls, color = COND_STYLE.get(c, ("-", None))
            ax.plot(xs, t[metric].to_numpy(float), ls, color=color, marker="o", ms=3, lw=1.2, label=COND_LABEL.get(c, c))
            if metric == "f1" and "f1_sd" in t and t["f1_sd"].notna().any():
                sd = t["f1_sd"].to_numpy(float)
                ax.fill_between(xs, t[metric].to_numpy(float) - sd, t[metric].to_numpy(float) + sd, color=color, alpha=0.15)
        ax.set_title("gộp 4 loại nhiễu" if noise == "all" else noise, fontsize=9)
        ax.set_xlabel("SNR đầu vào (dB)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel(ylabel, fontsize=8)
    np.atleast_1d(axes)[-1].legend(fontsize=6, loc="lower right")
    fig.suptitle(f"{ylabel} trên DS2 (neurokit2, ±50 ms)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _fmt(r: pd.Series, m: str) -> str:
    sd = r.get("f1_sd") if m == "f1" else None
    return f"{r[m]:.3f}" + (f" ± {sd:.3f}" if sd is not None and pd.notna(sd) else "")


def _row(table: pd.DataFrame, c: str, noise: str = "all", snr: str = "all") -> pd.Series:
    t = table[(table.condition == c) & (table.noise == noise) & (table.snr == snr) & table.seed.isin(["-", "mean"])]
    return t.iloc[0]


def write_summary(path: Path, ctx: dict[str, Any]) -> None:
    """summary.md tiếng Việt: thiết kế, bảng gộp, theo nhiễu/SNR, Se theo lớp, hiệu ghép cặp, hạn chế."""
    t, ct, d = ctx["table"], ctx["class_table"], ctx["diffs"]
    conds, noises, snrs = ctx["conds"], ctx["noises"], ctx["snrs"]
    L = [f"# Phát hiện R-peak sau khử nhiễu trên DS2 ({ctx['experiment']})", "",
         "Nghiên cứu/giáo dục, không phải đánh giá lâm sàng.", "",
         "## Thiết kế",
         f"- Dữ liệu: `{ctx['denoise_config']}` (`Dataset4Data.test_chunks()`), {ctx['n_seg']} đoạn 1024 mẫu DS2 "
         f"({len(ctx['records'])} bản ghi), nhiễu {', '.join(noises)} × SNR {', '.join(f'{s:g}' for s in snrs)} dB.",
         f"- Phát hiện theo từng đoạn: `nk.ecg_clean(method='{ctx['clean_method']}')` rồi `nk.ecg_peaks(method="
         f"'{ctx['peaks_method']}')` (neurokit2 {ctx['nk_version']}).",
         f"- Chấm: ghép một-một với annotation nhịp AAMI (loại annotation không phải nhịp), dung sai ±{ctx['tol_ms']:g} ms, "
         f"chỉ chấm annotation/đỉnh trong [{ctx['margin_ms'][0]:g} ms, 1024 mẫu − {ctx['margin_ms'][1]:g} ms) của mỗi đoạn; "
         f"đoạn được đệm phản xạ {ctx['pad_ms']:g} ms mỗi bên trước khi phát hiện. {ctx['n_ref']} annotation được chấm mỗi tổ hợp "
         f"(trên {ctx['n_ann_total']} annotation nhịp thuộc các đoạn).",
         "- Gộp: cộng TP/FP/FN qua tổ hợp và bản ghi rồi tính Se, +P, F1; C6/C7: trung bình (± sd) metric của 3 seed.",
         f"- Bootstrap {ctx['n_boot']} lần theo bản ghi DS2 (ghép cặp), khoảng 95 % percentile.",
         *[f"- {n}" for n in ctx["notes"]],
         f"- Thời gian chạy: {ctx['elapsed_min']:.1f} phút; lỗi neurokit (coi như không có đỉnh): {ctx['fails']}.", "",
         "## Kiểm tra trên tín hiệu sạch", "",
         f"Theo đoạn: Se {_row(t, 'clean').se:.4f}, +P {_row(t, 'clean').ppv:.4f}, F1 {_row(t, 'clean').f1:.4f} "
         f"(ngưỡng config {ctx['min_clean_f1']}). Đối chiếu phát hiện trên toàn bản ghi sạch (không cắt đoạn, chấm mọi "
         f"annotation): F1 {ctx['f1_rec']:.4f}. Bản ghi F1 < 0.97:", "",
         "| Bản ghi | F1 toàn bản ghi | +P toàn bản ghi | Se toàn bản ghi | F1 theo đoạn |", "|---|---|---|---|---|"]
    rc = ctx["rec_check"]
    for _, r in rc[rc.f1_record < 0.97].iterrows():
        se_r, pp_r, _ = prf(r.tp_record, r.fp_record, r.fn_record)
        L.append(f"| {int(r.record)} | {r.f1_record:.3f} | {pp_r:.3f} | {se_r:.3f} | {r.f1_segment:.3f} |")
    L += ["",
         "## Gộp 20 tổ hợp" if len(noises) * len(snrs) == 20 else "## Gộp mọi tổ hợp", "",
         "| Điều kiện | Se | +P | F1 |", "|---|---|---|---|"]
    for c in conds:
        r = _row(t, c)
        L.append(f"| {COND_LABEL.get(c, c)} | {r.se:.3f} | {r.ppv:.3f} | {_fmt(r, 'f1')} |")
    L += ["", "## F1 theo loại nhiễu (gộp SNR)", "", "| Điều kiện | " + " | ".join(noises) + " |",
          "|---|" + "---|" * len(noises)]
    for c in conds:
        L.append(f"| {COND_LABEL.get(c, c)} | " + " | ".join(f"{_row(t, c, n).f1:.3f}" for n in noises) + " |")
    L += ["", "## F1 theo SNR (gộp loại nhiễu)", "", "| Điều kiện | " + " | ".join(f"{s:g} dB" for s in snrs) + " |",
          "|---|" + "---|" * len(snrs)]
    for c in conds:
        L.append(f"| {COND_LABEL.get(c, c)} | " + " | ".join(f"{_row(t, c, 'all', f'{s:g}').f1:.3f}" for s in snrs) + " |")
    shown = [cl for cl in ctx["classes"] if ct[(ct.condition == "clean") & (ct.noise == "all") & (ct.snr == "all")
                                                & (ct["class"] == cl)].n.iloc[0] > 0]
    L += ["", "## Se theo lớp nhịp (gộp)", "", "| Điều kiện | " + " | ".join(
        f"{cl} (n={int(ct[(ct.condition == 'clean') & (ct.noise == 'all') & (ct.snr == 'all') & (ct['class'] == cl)].n.iloc[0])})"
        for cl in shown) + " |", "|---|" + "---|" * len(shown)]
    for c in conds:
        L.append(f"| {COND_LABEL.get(c, c)} | " + " | ".join(
            f"{ct[(ct.condition == c) & (ct.noise == 'all') & (ct.snr == 'all') & (ct['class'] == cl)].se.iloc[0]:.3f}"
            for cl in shown) + " |")
    L += ["", "## Hiệu ghép cặp (B − A), 95 % CI bootstrap theo bản ghi", ""]
    for rec in d.records.unique():
        L += [f"### Bản ghi: {'tất cả' if rec == 'all' else rec.replace('excl_', 'bỏ ')}", "",
              "| B − A | ΔF1 | ΔSe | Δ+P |", "|---|---|---|---|"]
        for a, b in ctx["pairs"]:
            g = d[(d.a == a) & (d.b == b) & (d.records == rec) & (d.noise == "all") & (d.snr == "all")].set_index("metric")
            L.append(f"| {b} − {a} | " + " | ".join(
                f"{g.loc[m, 'diff']:+.3f} [{g.loc[m, 'ci_lo']:+.3f}, {g.loc[m, 'ci_hi']:+.3f}]" for m in ("f1", "se", "ppv")) + " |")
        L.append("")
    L += ["### ΔF1 theo loại nhiễu và theo SNR (mọi bản ghi)", "",
          "| B − A | " + " | ".join(noises) + " | " + " | ".join(f"{s:g} dB" for s in snrs) + " |",
          "|---|" + "---|" * (len(noises) + len(snrs))]
    for a, b in ctx["pairs"]:
        g = d[(d.a == a) & (d.b == b) & (d.records == "all") & (d.metric == "f1")]
        cells = [g[(g.noise == n) & (g.snr == "all")].iloc[0] for n in noises]
        cells += [g[(g.noise == "all") & (g.snr == f"{s:g}")].iloc[0] for s in snrs]
        L.append(f"| {b} − {a} | " + " | ".join(f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" for r in cells) + " |")
    L += ["", "## Hạn chế", *[f"- {x}" for x in ctx["limitations"]], "",
          "Tệp: `metrics.csv` (Se/+P/F1 theo điều kiện × seed × nhiễu × SNR, kèm dòng gộp), `class_se.csv`, `diffs.csv`, "
          "`counts.npz` (TP/FP/FN theo bản ghi), `clean_per_record.csv`, `figures/f1_vs_snr.png`, `figures/se_vs_snr.png`, `figures/ppv_vs_snr.png`."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


LIMITATIONS = [
    "Đoạn chỉ 1024 mẫu (2.84 s) và phát hiện theo từng đoạn: neurokit2 thiếu ngữ cảnh dài (ngưỡng thích nghi, khoảng trễ "
    "tối thiểu giữa hai đỉnh), và khoảng 7 % vùng mỗi đoạn (sát biên) không được chấm. Kết quả trên bản ghi liên tục với "
    "khử nhiễu cửa sổ trượt có thể khác.",
    "Nhiễu cộng và chuẩn hóa SNR theo từng đoạn (như mọi thí nghiệm Dataset IV), không theo toàn bản ghi.",
    "Chỉ một bộ phát hiện (neurokit2 'neurokit', mặc định), không tinh chỉnh cho từng điều kiện; bộ phát hiện khác có thể "
    "xếp hạng khác.",
    "Vị trí annotation do người gán; dung sai ±50 ms. Một số nhịp V có QRS âm/rộng có thể lệch đỉnh > 50 ms dù phát hiện đúng.",
    "U-Net thuần (C4) chỉ 1 seed; C6/C7 3 seed nhưng cùng một U-Net cơ sở. Khoảng bootstrap theo 22 bản ghi chỉ mang tính "
    "tham khảo; các tổ hợp nhiễu dùng chung bản ghi nên không độc lập.",
    "F1 R-peak chỉ đo một khía cạnh của tín hiệu lọc; không phải đánh giá chất lượng đọc của bác sĩ, không khẳng định giá trị "
    "lâm sàng.",
]


# --------------------------------------------------------------------------- chạy
def load_cfg(path: str, debug: bool) -> dict[str, Any]:
    """Đọc config; debug: ít đoạn, ít SNR, CPU, ít bootstrap, hậu tố thư mục kết quả."""
    cfg = load_config(path)
    cfg["_debug"] = bool(debug)
    if debug:
        d = cfg["debug"]
        cfg["eval"].update(snrs=d["snrs"], device=d["device"], workers=int(d["workers"]),
                           bootstrap_samples=int(d["bootstrap_samples"]))
        cfg["paths"] = {k: v + d["suffix"] for k, v in cfg["paths"].items()}
    return cfg


def prepare_data(cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Dataset IV (`Dataset4Data`) của `denoise_config` (debug: giới hạn số đoạn mỗi phần)."""
    from src.data.dataset4 import Dataset4Data
    from src.denoising.common import build_data, load_experiment_config

    dcfg = load_experiment_config(cfg["denoise_config"], [], debug=False)
    if cfg["_debug"]:
        dcfg["_debug"] = True
        dcfg.setdefault("debug", {})["max_segments"] = int(cfg["debug"]["max_segments"])
    data = build_data(dcfg)
    if not isinstance(data, Dataset4Data):
        raise TypeError("Chỉ chạy trên Dataset IV (DS2).")
    return data, dcfg


def run(cfg: dict[str, Any], benchmark: int | None = None) -> None:
    """Toàn bộ: kiểm tra sạch, 20 tổ hợp × điều kiện, tổng hợp, bootstrap, hình, summary."""
    import neurokit2 as nk

    from src.denoising.common import data_dirs, get_device
    from src.utils.seed import set_seed

    t_start = time.perf_counter()
    set_seed(int(cfg["eval"]["seed"]))
    data, dcfg = prepare_data(cfg)
    _, _, fs = data_dirs(dcfg)
    mitdb_dir = data_dirs(dcfg)[0]
    sc = cfg["scoring"]
    classes = list(sc["classes"])
    k = len(classes)
    ms = lambda v: int(round(float(v) * fs / 1000))  # noqa: E731
    tol, margin, margin_end = ms(sc["tolerance_ms"]), ms(sc["edge_margin_start_ms"]), ms(sc["edge_margin_end_ms"])
    test_idx = data.split["test"]
    recs, starts = data.segments.record[test_idx], data.segments.start[test_idx]
    seg_len = data.segments.clean.shape[-1]
    record_ids = np.unique(recs)
    ann = load_beat_annotations(mitdb_dir, record_ids.tolist(), classes)
    seg_ann = segment_annotations(recs, starts, ann, seg_len, tol)
    rec_index = np.searchsorted(record_ids, recs)
    device = get_device(cfg["eval"]["device"])
    filters, notes = build_filters(cfg, dcfg, device)
    noises = [n for n in data.noise_types if cfg["eval"]["noises"] is None or n in cfg["eval"]["noises"]]
    snrs = [float(s) for s in data.snr_eval if cfg["eval"]["snrs"] is None or float(s) in [float(v) for v in cfg["eval"]["snrs"]]]
    det_cfg = cfg["detector"]
    params = {"fs": fs, "tol": tol, "margin": margin, "margin_end": margin_end, "k": k,
              "clean_method": det_cfg["clean_method"], "peaks_method": det_cfg["peaks_method"],
              "pad": ms(det_cfg["pad_ms"]), "pad_mode": det_cfg["pad_mode"]}
    workers, chunk = int(cfg["eval"]["workers"]), int(cfg["eval"]["task_chunk"])
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"DS2: {len(test_idx)} đoạn, {len(record_ids)} bản ghi; tol {tol} mẫu, margin {margin}/{margin_end} mẫu; "
          f"điều kiện {list(filters)}; {workers} tiến trình; thiết bị {device}", flush=True)

    def by_record(seg_counts: np.ndarray) -> np.ndarray:
        out = np.zeros((len(record_ids), seg_counts.shape[1]), dtype=np.int64)
        np.add.at(out, rec_index, seg_counts)
        return out

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(seg_ann, params)) as pool:
        if benchmark:
            chunk0 = next(iter(data.test_chunks()))
            n = min(benchmark, len(test_idx))
            for c, fl in filters.items():
                t0 = time.perf_counter()
                out = fl[0](chunk0.noisy[:n])
                t1 = time.perf_counter()
                score_signals(pool, out, max(1, n // workers))
                t2 = time.perf_counter()
                print(f"{c}: lọc {1000 * (t1 - t0) / n:.3f} ms/đoạn, phát hiện+chấm {1000 * (t2 - t1) / n:.3f} ms/đoạn "
                      f"(song song {workers})", flush=True)
            return

        # 1. Kiểm tra trên tín hiệu sạch
        t0 = time.perf_counter()
        clean_seg, fails_clean = score_signals(pool, data.clean("test"), chunk)
        clean = by_record(clean_seg)
        se, ppv, f1 = prf(*clean[:, :N_BASE].sum(axis=0))
        cls_se = clean[:, N_BASE:N_BASE + k].sum(0) / np.maximum(clean[:, N_BASE + k:].sum(0), 1)
        print(f"Sạch: Se {se:.4f} +P {ppv:.4f} F1 {f1:.4f}; Se lớp {dict(zip(classes, np.round(cls_se, 4)))}; "
              f"{time.perf_counter() - t0:.0f} s", flush=True)
        rec_check = full_record_check(mitdb_dir, dcfg["dataset"]["lead"], ann, record_ids, clean, params)
        f1_rec = float(prf(*rec_check[["tp_record", "fp_record", "fn_record"]].sum().to_numpy())[2])
        print(f"Sạch, phát hiện trên toàn bản ghi (đối chiếu): F1 {f1_rec:.4f}", flush=True)
        if not cfg["_debug"]:
            if f1 < float(sc["min_clean_f1"]):
                raise RuntimeError(f"F1 trên tín hiệu sạch {f1:.4f} < {sc['min_clean_f1']}: xem lại cách phát hiện/chấm.")
            if abs(f1 - f1_rec) > float(sc["max_segment_record_gap"]):
                raise RuntimeError(f"F1 sạch theo đoạn {f1:.4f} lệch toàn bản ghi {f1_rec:.4f}: xem lại cách phát hiện/chấm.")

        # 2. Các điều kiện nhiễu
        n_slot = {c: len(fl) for c, fl in filters.items()}
        counts = {c: np.zeros((n, len(noises), len(snrs), len(record_ids), N_BASE + 2 * k), dtype=np.int64)
                  for c, n in n_slot.items()}
        fails = {c: 0 for c in filters}
        fails["clean"] = fails_clean
        prog = out_dir / "progress.npz"
        finished = np.zeros((len(noises), len(snrs)), dtype=bool)
        if prog.exists():
            with np.load(prog, allow_pickle=False) as z:
                if z["finished"].shape == finished.shape:
                    finished = z["finished"].copy()
                    for c in counts:
                        counts[c][:] = z[c]
                    fails.update(json.loads(str(z["fails"])))
                    print(f"Tiếp tục: {int(finished.sum())} tổ hợp đã xong.", flush=True)
        t0 = time.perf_counter()
        for chunk_set in data.test_chunks():
            noise, snr = str(chunk_set.noise_type[0]), float(chunk_set.snr[0])
            if noise not in noises or snr not in snrs:
                continue
            ti, si = noises.index(noise), snrs.index(snr)
            if finished[ti, si]:
                continue
            for c, fl in filters.items():
                for j, f in enumerate(fl):
                    out = np.asarray(f(chunk_set.noisy), dtype=np.float32)
                    seg_counts, nf = score_signals(pool, out, chunk)
                    counts[c][j, ti, si] = by_record(seg_counts)
                    fails[c] += nf
            finished[ti, si] = True
            tmp = prog.with_name("progress.tmp.npz")
            np.savez(tmp, finished=finished, fails=json.dumps(fails), **counts)
            tmp.replace(prog)
            line = ", ".join(f"{c} {prf(*counts[c][:, ti, si, :, :N_BASE].sum(axis=(0, 1)))[2]:.3f}" for c in counts)
            print(f"[{int(finished.sum())}/{finished.size}] {noise} {snr:g} dB: F1 {line}; "
                  f"{time.perf_counter() - t0:.0f} s", flush=True)

    # 3. Tổng hợp
    conds = [c for c in cfg["conditions"] if c == "clean" or c in counts]
    table, class_table = metric_table(counts, clean, conds, noises, snrs, classes)
    pairs = [p for p in cfg["eval"]["pairs"] if all(c in conds for c in p)]
    diffs = paired_bootstrap(counts, clean, pairs, noises, snrs, record_ids, int(cfg["eval"]["bootstrap_samples"]),
                             int(cfg["eval"]["bootstrap_seed"]), [int(r) for r in cfg["eval"]["sensitivity_exclude_records"]])
    table.to_csv(out_dir / "metrics.csv", index=False)
    rec_check.to_csv(out_dir / "clean_per_record.csv", index=False)
    class_table.to_csv(out_dir / "class_se.csv", index=False)
    diffs.to_csv(out_dir / "diffs.csv", index=False)
    np.savez_compressed(out_dir / "counts.npz", record_ids=record_ids, clean=clean, noises=np.array(noises),
                        snrs=np.array(snrs), fields=np.array(["tp", "fp", "fn", *[f"tp_{c}" for c in classes],
                                                              *[f"n_{c}" for c in classes]]), **counts)
    for m, lab in (("f1", "F1 phát hiện R-peak"), ("se", "Se phát hiện R-peak"), ("ppv", "+P phát hiện R-peak")):
        plot_f1_vs_snr(table, conds, noises, snrs, out_dir / "figures" / f"{m}_vs_snr.png", m, lab)
    elapsed = (time.perf_counter() - t_start) / 60
    ctx = {"experiment": cfg["paths"]["results_dir"], "denoise_config": cfg["denoise_config"], "n_seg": len(test_idx),
           "records": record_ids, "noises": noises, "snrs": snrs, "clean_method": params["clean_method"],
           "peaks_method": params["peaks_method"], "nk_version": nk.__version__, "tol_ms": float(sc["tolerance_ms"]),
           "margin_ms": (float(sc["edge_margin_start_ms"]), float(sc["edge_margin_end_ms"])), "pad_ms": float(det_cfg["pad_ms"]),
           "n_ref": int(clean[:, 0].sum() + clean[:, 2].sum()), "rec_check": rec_check, "f1_rec": f1_rec,
           "n_ann_total": int(sum(int(((a[0] >= 0) & (a[0] < seg_len)).sum()) for a in seg_ann)),
           "n_boot": int(cfg["eval"]["bootstrap_samples"]), "notes": notes, "elapsed_min": elapsed, "fails": fails,
           "min_clean_f1": sc["min_clean_f1"], "table": table, "class_table": class_table, "diffs": diffs, "conds": conds,
           "classes": classes, "pairs": pairs, "limitations": LIMITATIONS}
    write_summary(out_dir / "summary.md", ctx)
    (out_dir / "run_info.json").write_text(json.dumps({"elapsed_min": elapsed, "fails": fails, "workers": workers,
                                                       "device": str(device), "debug": cfg["_debug"]}, indent=2),
                                           encoding="utf-8")
    prog.unlink(missing_ok=True)
    print(f"Xong: {out_dir} ({elapsed:.1f} phút)", flush=True)


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rpeak_eval_heavy.yaml")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--benchmark", type=int, default=None, help="đo tốc độ trên N đoạn đầu, không ghi kết quả")
    args = ap.parse_args()
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    run(load_cfg(args.config, args.debug), args.benchmark)


if __name__ == "__main__":
    main()
