"""Chẩn đoán vì sao nhánh lọc + RR kém hơn không lọc + RR trong `quick_ns_ds1_full`. Vẫn là sơ bộ.

Phần A (không huấn luyện): so sánh nhịp sạch / nhiễu / đã lọc ở vùng sóng P và vùng QRS, tách N, S và SNR.
Phần B (huấn luyện): chạy lại các nhánh với số epoch cố định, không dùng val để chọn mô hình, trên đúng phân
fold của lần trước. Dữ liệu lấy từ cache; thiếu khối cache thì dừng chứ không chạy lại MP-ECGNet.

Chạy:
    python -m src.classification.quick_ns_diag --config configs/classify_quick_ns_ds1_diag.yaml [--debug] [--part a|b|all]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.classification.quick_two_class import (
    ALL, BASELINE, COMPARISONS, FULL_BRANCHES, RR_NAMES, RRMLP, SimpleCNN1D, _ms, _sha256, _table, build_beat_table,
    counts_scores, evaluate_groups, expand_samples, fit_model, load_annotations, load_config_with_debug, macro_f1,
    paired_bootstrap, predict_labels, prepare_chunks, rr_table_for_beats, segment_counts, standardize, summarize,
)
from src.utils.config import load_config, resolve_path, setup_console

_EPS = 1e-8
SIGNALS = ("clean", "noisy", "denoised")
CNN_BRANCHES = ("khong_loc", "mp_ecgnet", "khong_loc_rr", "mp_ecgnet_rr")


# --------------------------------------------------------------------------- hàm đo
def ms_window(window_ms: list[float], fs: int, before: int) -> tuple[int, int]:
    """Đổi cửa sổ (ms, tính từ R) thành chỉ số `[đầu, cuối)` trong nhịp có R ở chỉ số `before`."""
    lo, hi = before + round(window_ms[0] * fs / 1000), before + round(window_ms[1] * fs / 1000)
    if lo < 0 or hi <= lo:
        raise ValueError(f"Cửa sổ {window_ms} ms nằm ngoài nhịp (R ở mẫu {before}, fs {fs}).")
    return lo, hi


def zscore_beats(x: np.ndarray) -> np.ndarray:
    """Z-score từng nhịp, đúng đầu vào của CNN."""
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), _EPS)


def window_metrics(ref: np.ndarray, est: np.ndarray, lo: int, hi: int) -> dict[str, np.ndarray]:
    """Metric từng nhịp trên cửa sổ `[lo, hi)`: RMSE và Pearson so với `ref`, biên độ đỉnh-đỉnh và năng lượng
    (trung bình bình phương sau khi trừ trung bình cửa sổ) của `est`. Cửa sổ phẳng có Pearson NaN."""
    r, e = ref[:, lo:hi].astype(np.float64), est[:, lo:hi].astype(np.float64)
    rc, ec = r - r.mean(axis=1, keepdims=True), e - e.mean(axis=1, keepdims=True)
    den = np.sqrt((rc ** 2).sum(axis=1) * (ec ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        pearson = np.where(den > 0, (rc * ec).sum(axis=1) / den, np.nan)
    return {"rmse": np.sqrt(((r - e) ** 2).mean(axis=1)), "pearson": pearson,
            "amplitude": e.max(axis=1) - e.min(axis=1), "energy": (ec ** 2).mean(axis=1)}


def pick_examples(y: np.ndarray, record: np.ndarray, n: int, min_s: int, seed: int) -> np.ndarray:
    """Chọn `n` mẫu S bằng seed, lần lượt qua các bản ghi đủ `min_s` mẫu S, không xem tín hiệu."""
    rng = np.random.default_rng(seed)
    recs, counts = np.unique(record[y == 1], return_counts=True)
    recs = recs[counts >= min_s] if (counts >= min_s).any() else recs
    picked: list[int] = []
    for k in range(n):
        cand = np.setdiff1d(np.flatnonzero((y == 1) & (record == recs[k % len(recs)])), picked)
        if len(cand):
            picked.append(int(rng.choice(cand)))
    return np.asarray(picked, dtype=np.int64)


def decide(row: dict[str, float], previous_gap: float, gap_ratio: float) -> str:
    """Áp tiêu chí đã ghi trong config lên hiệu lọc+RR - không lọc+RR."""
    if row["d_macro_f1_hi"] < 0 and row["d_f1_s_hi"] < 0:
        return "kem_ro"
    contains = row["d_macro_f1_lo"] <= 0 <= row["d_macro_f1_hi"] and row["d_f1_s_lo"] <= 0 <= row["d_f1_s_hi"]
    if contains and abs(row["d_macro_f1_mean"]) < gap_ratio * abs(previous_gap):
        return "bien_mat"
    return "khong_ro"


def load_fold_splits(path: Path, records: list[int]) -> dict[int, dict[str, list[int]]]:
    """Đọc phân fold đã dùng ở lần trước; train là các bản ghi còn lại."""
    splits: dict[int, dict[str, list[int]]] = {}
    for r in pd.read_csv(path).itertuples():
        test = [int(v) for v in str(r.test_records).split()]
        val = [int(v) for v in str(r.val_records).split()]
        train = [v for v in records if v not in test and v not in val]
        if set(test) & set(val):
            raise RuntimeError(f"Fold {r.fold}: bản ghi ở cả val và test.")
        splits[int(r.fold)] = {"train": train, "val": val, "test": test}
    return splits


def record_comparison(counts: dict[str, np.ndarray], keep: np.ndarray, n_boot: int, seed: int) -> list[dict[str, Any]]:
    """Bootstrap theo bản ghi cho các cặp nhánh trên các bản ghi `keep`."""
    return [{"a": a, "b": b, **paired_bootstrap(counts[a][:, keep], counts[b][:, keep], n_boot, seed)}
            for a, b in COMPARISONS if a in counts and b in counts]


def branch_scores(counts: dict[str, np.ndarray], keep: np.ndarray) -> pd.DataFrame:
    """macro-F1, F1 S, recall S (trung bình ± độ lệch chuẩn seed) từ số đếm theo bản ghi."""
    rows = []
    for b, c in counts.items():
        tot = c[:, keep].sum(axis=1)
        v = np.array([[*counts_scores(t), t[3] / max(t[2] + t[3], 1)] for t in tot])
        std = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros(3)
        rows.append({"branch": b, "macro_f1": v[:, 0].mean(), "macro_f1_std": std[0], "f1_s": v[:, 1].mean(),
                     "f1_s_std": std[1], "recall_s": v[:, 2].mean(), "recall_s_std": std[2]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- dữ liệu
def load_context(cfg: dict[str, Any]) -> dict[str, Any]:
    """Dựng lại đoạn, bảng nhịp, bảng RR và kiểm tra cache khử nhiễu (không chạy mô hình)."""
    from src.denoising.common import build_data, data_dirs, load_experiment_config

    src = load_config_with_debug(cfg["source"]["config"], False)
    dcfg = load_experiment_config(src["denoise_config"], [], debug=False)
    mitdb_dir, _, fs = data_dirs(dcfg)
    data = build_data(dcfg)
    digest = _sha256(resolve_path(src["denoiser"]["checkpoint"]))
    chunks = prepare_chunks(src, data, digest, allow_denoise=False)
    classes = list(src["beats"]["classes"])
    before, after = int(src["beats"]["before"]), int(src["beats"]["after"])
    records = sorted(set(int(r) for r in data.segments.record))
    ann = load_annotations(mitdb_dir, records, classes)
    beats = build_beat_table(data.segments.record, data.segments.start, ann, data.segments.clean.shape[-1], before, after)
    return {"src": src, "data": data, "digest": digest, "chunks": chunks, "classes": classes, "before": before,
            "after": after, "records": records, "beats": beats, "fs": fs, "mitdb_dir": mitdb_dir}


def load_all_signals(ctx: dict[str, Any]) -> dict[str, np.ndarray]:
    """Đọc cache theo khối, cắt nhịp ở thang min-max của từng đoạn cho sạch, nhiễu và đã lọc."""
    from src.data.datasets_paper import minmax

    beats, before, after = ctx["beats"], ctx["before"], ctx["after"]
    parts: dict[str, list[np.ndarray]] = {k: [] for k in (*SIGNALS, "beat", "noise", "snr")}
    offsets = np.arange(-before, after)[None, :]
    for path in ctx["chunks"]["paths"]:
        with np.load(path) as z:
            seg = z["seg"]
            s, b = expand_samples(seg, beats["seg"])
            win = offsets + beats["rel"][b][:, None]
            clean = minmax(ctx["data"].segments.clean[seg]).astype(np.float32)
            parts["clean"].append(clean[s[:, None], win])
            parts["noisy"].append(z["x"][s[:, None], win])
            parts["denoised"].append(z["denoised"][s[:, None], win])
            parts["beat"].append(b)
            parts["noise"].append(z["noise"][s])
            parts["snr"].append(z["snr"][s])
    return {k: np.concatenate(v) for k, v in parts.items()}


# --------------------------------------------------------------------------- phần A
def run_part_a(cfg: dict[str, Any], ctx: dict[str, Any], sig: dict[str, np.ndarray], out_dir: Path) -> dict[str, Any]:
    """Đo và vẽ phần A. Trả về bảng tổng hợp."""
    pa, fs, before = cfg["part_a"], ctx["fs"], ctx["before"]
    windows = {"P": ms_window(pa["p_window_ms"], fs, before), "QRS": ms_window(pa["qrs_window_ms"], fs, before)}
    beats, classes = ctx["beats"], ctx["classes"]
    y, rec = beats["y"][sig["beat"]], beats["record"][sig["beat"]]
    z = {k: zscore_beats(sig[k]) for k in SIGNALS}
    scales = {"zscore_nhip": z, "minmax_doan": {k: sig[k] for k in SIGNALS}}
    rows = []
    base = pd.DataFrame({"cls": np.asarray(classes)[y], "snr": sig["snr"], "record": rec})
    for scale, arrays in scales.items():
        for wname, (lo, hi) in windows.items():
            clean_m = window_metrics(arrays["clean"], arrays["clean"], lo, hi)
            for name in ("noisy", "denoised"):
                m = window_metrics(arrays["clean"], arrays[name], lo, hi)
                df = base.assign(rmse=m["rmse"], pearson=m["pearson"], amplitude=m["amplitude"], energy=m["energy"],
                                 clean_amplitude=clean_m["amplitude"], clean_energy=clean_m["energy"])
                for snr_key, part in [(ALL, df), *[(f"{v:g}", g) for v, g in df.groupby("snr")]]:
                    for cls, g in part.groupby("cls"):
                        per_rec = g.groupby("record")[["rmse", "pearson"]].mean()
                        rows.append({
                            "scale": scale, "window": wname, "signal": name, "cls": cls, "snr": snr_key, "n": len(g),
                            "rmse": g.rmse.mean(), "pearson": g.pearson.mean(),
                            "amplitude_ratio": g.amplitude.mean() / max(g.clean_amplitude.mean(), _EPS),
                            "energy_ratio": g.energy.mean() / max(g.clean_energy.mean(), _EPS),
                            "rmse_record_std": per_rec.rmse.std(), "pearson_record_std": per_rec.pearson.std()})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "part_a_signal_metrics.csv", index=False)

    # So sánh cặp theo bản ghi: lọc có tốt hơn nhiễu chưa lọc không, ở thang CNN nhìn thấy.
    pair_rows = []
    for wname, (lo, hi) in windows.items():
        n_m, d_m = (window_metrics(z["clean"], z[k], lo, hi) for k in ("noisy", "denoised"))
        df = base.assign(d_rmse=d_m["rmse"] - n_m["rmse"], d_pearson=d_m["pearson"] - n_m["pearson"])
        for cls, g in df.groupby("cls"):
            pr = g.groupby("record")[["d_rmse", "d_pearson"]].mean()
            pair_rows.append({"window": wname, "cls": cls, "n_records": len(pr),
                              "d_rmse": g.d_rmse.mean(), "records_rmse_better": int((pr.d_rmse < 0).sum()),
                              "d_pearson": g.d_pearson.mean(), "records_pearson_better": int((pr.d_pearson > 0).sum())})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out_dir / "part_a_paired_by_record.csv", index=False)
    examples = pick_examples(y, rec, int(pa["n_examples"]), int(pa["example_min_s"]), int(pa["example_seed"]))
    plot_part_a(z, y, sig["snr"], rec, sig["noise"], examples, windows, classes, fs, before, out_dir / "figures")
    return {"table": table, "pairs": pairs, "windows": windows, "examples": examples}


def plot_part_a(z: dict[str, np.ndarray], y: np.ndarray, snr: np.ndarray, rec: np.ndarray, noise: np.ndarray,
                examples: np.ndarray, windows: dict[str, tuple[int, int]], classes: list[str], fs: int, before: int,
                out_dir: Path) -> None:
    """Hình trung bình nhịp có phân tán (trung bình ± 1 độ lệch chuẩn) và hình nhịp S ví dụ, PNG 300 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    t = (np.arange(z["clean"].shape[1]) - before) * 1000 / fs
    colors = {"clean": "tab:orange", "noisy": "tab:green", "denoised": "tab:blue"}
    labels = {"clean": "sạch", "noisy": "nhiễu", "denoised": "đã lọc"}
    shades = {"P": "tab:purple", "QRS": "tab:gray"}

    def shade(ax: Any) -> None:
        for w, (lo, hi) in windows.items():
            ax.axvspan(t[lo], t[hi - 1], color=shades[w], alpha=0.12)

    snrs = np.unique(snr)
    fig, axes = plt.subplots(len(classes), len(snrs), figsize=(3.6 * len(snrs), 2.8 * len(classes)), sharex=True, sharey=True, squeeze=False)
    for i, c in enumerate(classes):
        for j, s in enumerate(snrs):
            m = (y == i) & (snr == s)
            ax = axes[i][j]
            for k in SIGNALS:
                mean, std = z[k][m].mean(axis=0), z[k][m].std(axis=0)
                ax.plot(t, mean, color=colors[k], lw=1, label=labels[k])
                ax.fill_between(t, mean - std, mean + std, color=colors[k], alpha=0.15)
            shade(ax)
            ax.set_title(f"{c}, SNR {s:g} dB, n = {int(m.sum())}", fontsize=9)
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("Thời gian so với R (ms)")
    for row in axes:
        row[0].set_ylabel("z-score theo nhịp")
    fig.suptitle("Trung bình nhịp ± 1 độ lệch chuẩn; tím: vùng P, xám: vùng QRS", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "mean_beats.png", dpi=300)
    plt.close(fig)

    if len(examples):
        fig, axes = plt.subplots(len(examples), 1, figsize=(7, 1.9 * len(examples)), sharex=True, squeeze=False)
        for ax, i in zip(axes[:, 0], examples):
            for k in SIGNALS:
                ax.plot(t, z[k][i], color=colors[k], lw=1, label=labels[k])
            shade(ax)
            ax.set_title(f"Bản ghi {rec[i]}, nhiễu {noise[i]}, SNR {snr[i]:g} dB", fontsize=9)
            ax.grid(alpha=0.3)
        axes[0, 0].legend(fontsize=7)
        axes[-1, 0].set_xlabel("Thời gian so với R (ms)")
        fig.tight_layout()
        fig.savefig(out_dir / "example_s_beats.png", dpi=300)
        plt.close(fig)


# --------------------------------------------------------------------------- phần B
def run_part_b(cfg: dict[str, Any], ctx: dict[str, Any], sig: dict[str, np.ndarray], out_dir: Path) -> dict[str, Any]:
    """Huấn luyện số epoch cố định trên đúng phân fold cũ, rồi so với lần early stopping."""
    from src.denoising.common import get_device

    src, beats, records, classes = ctx["src"], ctx["beats"], ctx["records"], ctx["classes"]
    src_res = resolve_path(cfg["source"]["results_dir"])
    splits = load_fold_splits(src_res / "fold_assignment.csv", records)
    b = sig["beat"]
    y, rec, noise, snr = beats["y"][b], beats["record"][b], sig["noise"], sig["snr"]
    rr = rr_table_for_beats(ctx["mitdb_dir"], records, beats, ctx["fs"], int(src["rr"]["local_window"]))[b]
    # Đầu vào CNN giống lần trước: z-score từ tín hiệu nhiễu và đã lọc (không dùng tín hiệu sạch).
    waves = {"khong_loc": zscore_beats(sig["noisy"]), "mp_ecgnet": zscore_beats(sig["denoised"])}

    pb, tcfg, mc = cfg["part_b"], src["train"], src["model"]
    seeds = [int(v) for v in cfg.get("_seeds", tcfg["seeds"])]
    bs = int(tcfg["batch_size"])
    device = get_device(cfg.get("_device", tcfg["device"]))
    sub = int(cfg.get("_train_subsample", 1))
    key = hashlib.sha256(json.dumps([ctx["digest"], ctx["chunks"]["dir"].name, pb["fixed_epochs"], src["model"], src["rr"], src["beats"],
                                     {k: v for k, v in tcfg.items() if k != "seeds"}, splits, sub, cfg.get("_epochs")],
                                    sort_keys=True, default=str).encode()).hexdigest()[:12]
    run_dir = resolve_path(cfg["paths"]["cache_dir"]) / f"fixed_{key}"
    run_dir.mkdir(parents=True, exist_ok=True)

    preds: dict[tuple[str, int], np.ndarray] = {}
    train_rows = []
    for branch in FULL_BRANCHES:
        epochs = int(cfg.get("_epochs") or pb["fixed_epochs"]["chi_rr" if branch == "chi_rr" else "cnn"])
        train_cfg = {**tcfg, "max_epochs": epochs, "early_stopping": False}
        wave = None if branch == "chi_rr" else waves["mp_ecgnet" if branch.startswith("mp") else "khong_loc"]
        use_rr = branch.endswith("rr")
        for seed in seeds:
            full = np.full(len(y), -1, dtype=np.int64)
            for k, sp in splits.items():
                tr_m, te_m = np.isin(rec, sp["train"]), np.isin(rec, sp["test"])
                path = run_dir / f"{branch}_fold{k}_seed{seed}.npz"
                if path.exists():
                    with np.load(path) as z:
                        pred, info = z["pred"], json.loads(str(z["train_info"]))
                    if len(pred) != int(te_m.sum()):
                        raise RuntimeError(f"{path}: số dự đoán không khớp tập test. Dừng.")
                else:
                    tr_i = np.flatnonzero(tr_m)[::sub]
                    rr_tr, rr_te = standardize(rr[tr_i], rr[te_m]) if use_rr else (None, None)
                    pick = lambda m: None if wave is None else wave[m]  # noqa: E731
                    if branch == "chi_rr":
                        factory = lambda: RRMLP(len(RR_NAMES), int(src["rr"]["mlp_hidden"]), float(mc["dropout"]))  # noqa: E731
                    else:
                        factory = lambda: SimpleCNN1D(list(mc["channels"]), int(mc["kernel_size"]), float(mc["dropout"]),  # noqa: E731
                                                      rr_dim=len(RR_NAMES) if use_rr else 0)
                    model, info = fit_model(factory, (pick(tr_i), rr_tr), y[tr_i], (None, None), y[:0], train_cfg, seed, device)
                    pred = predict_labels(model, (pick(te_m), rr_te), device, bs)
                    del model
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, pred=pred, train_info=json.dumps(info))
                    tmp.replace(path)
                full[te_m] = pred
                train_rows.append({"branch": branch, "seed": seed, "fold": k, **info})
                print(f"{branch} seed {seed} fold {k}: {info['epochs_run']} epoch, test macro-F1 "
                      f"{macro_f1(y[te_m], pred):.4f}, {info['train_time_s']:.0f} s", flush=True)
            if (full < 0).any():
                raise RuntimeError("Có mẫu không thuộc test của fold nào.")
            preds[(branch, seed)] = full
    preds[(BASELINE, 0)] = np.zeros(len(y), dtype=np.int64)

    rows, conf = [], []
    for (branch, seed), p in preds.items():
        m, c = evaluate_groups(y, p, noise, snr, classes)
        rows.extend({"branch": branch, "seed": seed, **r} for r in m)
        conf.extend({"branch": branch, "seed": seed, **r} for r in c)
    metrics = pd.DataFrame(rows)
    summary = summarize(metrics)
    metrics.to_csv(out_dir / "part_b_metrics.csv", index=False)
    summary.to_csv(out_dir / "part_b_metrics_summary.csv", index=False)
    pd.DataFrame(conf).to_csv(out_dir / "part_b_confusion.csv", index=False)
    pd.DataFrame(train_rows).to_csv(out_dir / "part_b_train_summary.csv", index=False)

    # Số đếm theo bản ghi cho hai lần chạy; dự đoán early stopping đọc từ cache của lần trước.
    rec_ids = np.array(records)
    fixed = {bn: np.stack([segment_counts(y, preds[(bn, sd)], rec, rec_ids) for sd in seeds]) for bn in FULL_BRANCHES}
    old_paths = sorted((resolve_path(src["paths"]["cache_dir"])).glob("cnn_*/predictions.csv.gz"))
    if len(old_paths) != 1:
        raise RuntimeError(f"Cần đúng một file dự đoán early stopping, thấy {len(old_paths)}.")
    old_df = pd.read_csv(old_paths[0])
    if not np.array_equal(old_df["y"].to_numpy(), y) or not np.array_equal(old_df["record"].to_numpy(), rec):
        raise RuntimeError("Thứ tự nhịp khác lần early stopping. Dừng.")
    old_seeds = [int(v) for v in tcfg["seeds"]]
    early = {bn: np.stack([segment_counts(y, old_df[f"{bn}_s{sd}"].to_numpy(), rec, rec_ids) for sd in old_seeds]) for bn in FULL_BRANCHES}

    n_boot, seed_b = int(cfg["eval"]["bootstrap_samples"]), int(cfg["eval"]["bootstrap_seed"])
    excl = [int(v) for v in cfg["eval"]["sensitivity_exclude_records"]]
    keep_all, keep_ex = np.ones(len(rec_ids), dtype=bool), ~np.isin(rec_ids, excl)
    res: dict[str, Any] = {"excl": excl}
    frames, boots = [], []
    for run_name, counts in (("early_stopping", early), ("epoch_co_dinh", fixed)):
        for scope, keep in (("tat_ca", keep_all), ("bo_" + "_".join(map(str, excl)), keep_ex)):
            frames.append(branch_scores(counts, keep).assign(run=run_name, scope=scope))
            boots.extend({"run": run_name, "scope": scope, **r} for r in record_comparison(counts, keep, n_boot, seed_b))
    scores, boot_df = pd.concat(frames, ignore_index=True), pd.DataFrame(boots)
    scores.to_csv(out_dir / "part_b_early_vs_fixed.csv", index=False)
    boot_df.to_csv(out_dir / "part_b_bootstrap.csv", index=False)

    pick = lambda run, scope: boot_df[(boot_df.run == run) & (boot_df.scope == scope) & (boot_df.a == "khong_loc_rr") & (boot_df.b == "mp_ecgnet_rr")].iloc[0]  # noqa: E731
    old_row, new_row = pick("early_stopping", "tat_ca"), pick("epoch_co_dinh", "tat_ca")
    res.update(scores=scores, boot=boot_df, summary=summary, seeds=seeds,
               verdict=decide(new_row.to_dict(), float(old_row.d_macro_f1_mean), float(pb["gap_ratio"])),
               verdict_ex=decide(pick("epoch_co_dinh", "bo_" + "_".join(map(str, excl))).to_dict(),
                                 float(pick("early_stopping", "bo_" + "_".join(map(str, excl))).d_macro_f1_mean), float(pb["gap_ratio"])),
               train_rows=pd.DataFrame(train_rows))
    return res


# --------------------------------------------------------------------------- báo cáo
VERDICTS = {
    "kem_ro": "Lọc + RR vẫn kém rõ: theo tiêu chí đã định, khả năng do bộ lọc cao hơn do cách huấn luyện.",
    "bien_mat": "Khoảng cách biến mất: theo tiêu chí đã định, nhiều khả năng do cách huấn luyện.",
    "khong_ro": "Không rõ: kết quả không rơi vào hai trường hợp đã định trước.",
}


def write_summary(path: Path, cfg: dict[str, Any], a: dict[str, Any] | None, b: dict[str, Any] | None, elapsed: float) -> None:
    """Ghi summary.md."""
    lines = ["# Chẩn đoán nhánh lọc + RR (quick_ns_ds1_full)\n", "**SƠ BỘ, không phải C2/C5/RQ2.**\n",
             f"Thời gian chạy lượt ghi file này: {elapsed / 60:.1f} phút (phần đã có cache không tính lại).\n"]
    if a is not None:
        pa, t = cfg["part_a"], a["table"]
        lines += ["## Phần A: tín hiệu\n",
                  f"Cửa sổ P: {pa['p_window_ms']} ms so với R; cửa sổ QRS: {pa['qrs_window_ms']} ms. Thang `zscore_nhip` là đúng đầu "
                  "vào CNN, thang `minmax_doan` là thang của MP-ECGNet. Tỉ lệ biên độ và năng lượng là so với tín hiệu sạch "
                  "cùng thang. Với nhịp S đến sớm, cửa sổ P có thể chứa cả sóng T của nhịp trước.\n"]
        for scale in ("zscore_nhip", "minmax_doan"):
            sub = t[t.scale == scale]
            rows = []
            for cls in sorted(sub.cls.unique()):
                for snr in [ALL, *sorted((v for v in sub.snr.unique() if v != ALL), key=float)]:
                    for w in ("P", "QRS"):
                        n = sub[(sub.cls == cls) & (sub.snr == snr) & (sub.window == w) & (sub.signal == "noisy")].iloc[0]
                        d = sub[(sub.cls == cls) & (sub.snr == snr) & (sub.window == w) & (sub.signal == "denoised")].iloc[0]
                        rows.append([cls, snr, w, str(n.n), f"{n.rmse:.3f}", f"{d.rmse:.3f}", f"{n.pearson:.3f}", f"{d.pearson:.3f}",
                                     f"{n.amplitude_ratio:.2f}", f"{d.amplitude_ratio:.2f}", f"{n.energy_ratio:.2f}", f"{d.energy_ratio:.2f}"])
            lines += [f"### Thang {scale}\n", _table(
                ["lớp", "SNR", "vùng", "n", "RMSE nhiễu", "RMSE lọc", "r nhiễu", "r lọc", "biên độ nhiễu", "biên độ lọc",
                 "năng lượng nhiễu", "năng lượng lọc"], rows)]
        p = a["pairs"]
        lines += ["### Lọc so với nhiễu theo bản ghi (thang z-score, gộp SNR)\n", _table(
            ["vùng", "lớp", "hiệu RMSE", "bản ghi RMSE tốt hơn", "hiệu r", "bản ghi r tốt hơn"],
            [[r.window, r.cls, f"{r.d_rmse:+.3f}", f"{r.records_rmse_better}/{r.n_records}", f"{r.d_pearson:+.3f}",
              f"{r.records_pearson_better}/{r.n_records}"] for r in p.itertuples()]),
            "Hình: `figures/mean_beats.png`, `figures/example_s_beats.png`.\n"]
    if b is not None:
        pb = cfg["part_b"]
        lines += ["## Phần B: early stopping so với epoch cố định\n",
                  f"Epoch cố định: CNN {pb['fixed_epochs']['cnn']}, chỉ RR {pb['fixed_epochs']['chi_rr']}, lấy từ best_epoch theo val của "
                  "lần trước (xem config). Train trên đúng các bản ghi train cũ, không dùng val, lấy mô hình ở epoch cuối.\n"]
        for scope in b["scores"]["scope"].unique():
            s = b["scores"][b["scores"]["scope"] == scope]
            rows = []
            for br in FULL_BRANCHES:
                e, f = s[(s.run == "early_stopping") & (s.branch == br)].iloc[0], s[(s.run == "epoch_co_dinh") & (s.branch == br)].iloc[0]
                rows.append([br, f"{e.macro_f1:.3f} ± {e.macro_f1_std:.3f}", f"{f.macro_f1:.3f} ± {f.macro_f1_std:.3f}",
                             f"{e.f1_s:.3f} ± {e.f1_s_std:.3f}", f"{f.f1_s:.3f} ± {f.f1_s_std:.3f}",
                             f"{e.recall_s:.3f} ± {e.recall_s_std:.3f}", f"{f.recall_s:.3f} ± {f.recall_s_std:.3f}"])
            lines += [f"### Phạm vi: {scope}\n", _table(
                ["nhánh", "macro-F1 early", "macro-F1 cố định", "F1 S early", "F1 S cố định", "recall S early", "recall S cố định"], rows)]
            bt = b["boot"][b["boot"]["scope"] == scope]
            lines += [f"Bootstrap {cfg['eval']['bootstrap_samples']} lần theo bản ghi, 95 %, chỉ để tham khảo vì có rất ít bản ghi:\n", _table(
                ["lần chạy", "B - A", "hiệu macro-F1", "hiệu F1 S"],
                [[r.run, f"{r.b} - {r.a}", f"{r.d_macro_f1_mean:+.3f} [{r.d_macro_f1_lo:+.3f}, {r.d_macro_f1_hi:+.3f}]",
                  f"{r.d_f1_s_mean:+.3f} [{r.d_f1_s_lo:+.3f}, {r.d_f1_s_hi:+.3f}]"] for r in bt.itertuples()])]
        rows = [[snr, *[_ms(b["summary"], br, ALL, snr, "macro_f1", ALL) for br in FULL_BRANCHES]]
                for snr in sorted((v for v in b["summary"].snr.unique() if v != ALL), key=float)]
        lines += ["### Epoch cố định, macro-F1 theo SNR\n", _table(["SNR", *FULL_BRANCHES], rows),
                  "## Kết luận theo tiêu chí ghi trước trong config\n", f"- Toàn bộ bản ghi: {VERDICTS[b['verdict']]}",
                  f"- Khi bỏ bản ghi {b['excl']}: {VERDICTS[b['verdict_ex']]}\n"]
    lines += ["## Hạn chế\n",
              "- MP-ECGNet đã học từ khoảng 95 % số đoạn này; chỉ 15 bản ghi; không phải inter-patient DS1/DS2; giả định N/S chưa xác nhận.",
              "- Epoch cố định lấy từ best_epoch của lần trước, vốn nhiễu do val khó (bản ghi 202); một con số chung chưa chắc hợp với mọi nhánh.",
              "- Bootstrap theo bản ghi chỉ để tham khảo; độ lệch chuẩn chỉ phản ánh seed CNN với phép chia cố định.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def load_diag_config(path: str, debug: bool) -> dict[str, Any]:
    """Đọc config; debug giảm seed, epoch, số mẫu train và đổi thư mục đầu ra."""
    cfg = copy.deepcopy(load_config(path))
    if debug:
        d = cfg["debug"]
        cfg.update(_seeds=d["seeds"], _device=d["device"], _epochs=d["epochs"], _train_subsample=d["train_subsample"])
        cfg["eval"]["bootstrap_samples"] = d["bootstrap_samples"]
        cfg["paths"] = {k: v + d["suffix"] for k, v in cfg["paths"].items()}
    return cfg


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--part", choices=["a", "b", "all"], default="all")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    t0 = time.perf_counter()
    cfg = load_diag_config(args.config, args.debug)
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    ctx = load_context(cfg)
    sig = load_all_signals(ctx)
    print(f"{len(sig['beat'])} mẫu nhịp, sau {time.perf_counter() - t0:.0f} s", flush=True)
    a = run_part_a(cfg, ctx, sig, out_dir) if args.part in ("a", "all") else None
    if a is not None:
        print(f"Xong phần A, sau {time.perf_counter() - t0:.0f} s", flush=True)
    b = run_part_b(cfg, ctx, sig, out_dir) if args.part in ("b", "all") else None
    write_summary(out_dir / "summary.md", cfg, a, b, time.perf_counter() - t0)
    print(f"-> {out_dir}; tổng {(time.perf_counter() - t0) / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
