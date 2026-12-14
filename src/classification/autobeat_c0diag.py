"""Chẩn đoán vì sao C0 (CNN học trên tín hiệu sạch) không còn là cận trên trong `autobeat` (chỉ đọc cache/kết quả, không huấn luyện).

1. Độ lệch đỉnh neurokit - annotation R (ms) theo lớp N/S/V, trên sạch DS1/DS2 và nhiễu/lọc DS2 (0 và -10 dB).
2. Phân rã C0 so với C4r: F1 theo lớp và theo bản ghi (đầu-cuối, chỉ nhịp ghép được).

Chạy: python -m src.classification.autobeat_c0diag --config configs/classify_ds1ds2_autobeat.yaml --out results/ds1ds2_autobeat_c0diag
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.classification.autobeat import (
    BeatSet, beats_path, build_ctx, e2e_scores, load_cfg, match_pairs, matched_scores, task_remap,
)
from src.utils.config import resolve_path, setup_console


def offsets(ctx, part: str, signal: str, version: str) -> pd.DataFrame:
    """Lệch (đỉnh - annotation, ms) của mọi đỉnh ghép được với annotation N/S/V (dung sai gán nhãn)."""
    bs = BeatSet.load(beats_path(ctx, part, signal, version))
    remap = task_remap(ctx.cfg["_classes"])
    rows = []
    for i, r in enumerate(bs.rec_ids):
        pos, aami = ctx.ann[int(r)]
        det = bs.pos[bs.record == i]
        ref = match_pairs(pos, det, ctx.params["label_tol"])
        m = ref >= 0
        k = remap[aami[ref[m]]]
        keep = k >= 0
        rows.append(pd.DataFrame({"record": int(r), "class": np.array(ctx.cfg["_classes"])[k[keep]],
                                  "offset_ms": (det[m][keep] - pos[ref[m]][keep]) * 1000.0 / ctx.fs}))
    df = pd.concat(rows, ignore_index=True)
    return df.assign(part=part, signal=signal, version=version)


def offset_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["part", "signal", "version", "class"], sort=False)["offset_ms"]
    out = g.agg(n="count", median="median", mean="mean", std="std",
                q05=lambda v: np.percentile(v, 5), q95=lambda v: np.percentile(v, 95),
                abs_gt_25ms=lambda v: float((np.abs(v) > 25).mean()),
                abs_gt_50ms=lambda v: float((np.abs(v) > 50).mean())).reset_index()
    return out


def breakdown(counts_path: Path, classes: list[str], conds: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """F1 theo lớp (gộp) và theo bản ghi (từ số đếm trung bình seed), C0/C4r..., đầu-cuối và matched."""
    with np.load(counts_path) as z:
        rec = z["record_ids"]
        counts = {c: z[f"{c}__waveform_rr"] for c in conds}
    pooled, per_rec = [], []
    for c, arr in counts.items():
        for kind, fn in (("e2e", e2e_scores), ("matched", matched_scores)):
            tot = arr.sum(axis=(1, 2, 3))  # (seed, K+1, K+1)
            p, r, f = fn(tot)
            for s in range(len(tot)):
                pooled.append({"condition": c, "kind": kind, "seed": s, "macro_f1": f[s].mean(),
                               **{f"f1_{k}": f[s, j] for j, k in enumerate(classes)},
                               **{f"se_{k}": r[s, j] for j, k in enumerate(classes)},
                               **{f"ppv_{k}": p[s, j] for j, k in enumerate(classes)}})
            byr = arr.sum(axis=(1, 2)).mean(axis=0)  # (rec, K+1, K+1)
            _, _, f = fn(byr)
            for i, rr in enumerate(rec):
                true = byr[i].sum(axis=-1)[:len(classes)]
                per_rec.append({"condition": c, "kind": kind, "record": int(rr),
                                **{f"n_{k}": float(true[j]) for j, k in enumerate(classes)},
                                **{f"f1_{k}": (float(f[i, j]) if true[j] > 0 else np.nan) for j, k in enumerate(classes)}})
    return pd.DataFrame(pooled), pd.DataFrame(per_rec)


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=None, help="thư mục kết quả autobeat (mặc định paths.results_dir)")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.set, False)
    ctx = build_ctx(cfg)
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("train", "clean", "c"), ("val", "clean", "c"), ("test", "clean", "c")]
    jobs += [("test", s, f"{n}_{v}") for s in ("noisy", "filtered") for n in ctx.noises for v in ("0", "-10")]
    df = pd.concat([offsets(ctx, *j) for j in jobs], ignore_index=True)
    summ = offset_summary(df)
    summ.to_csv(out / "offsets_summary.csv", index=False)
    # độ lệch theo bản ghi (sạch), để thấy bản ghi nào lệch nhiều
    df[df.signal == "clean"].groupby(["part", "record", "class"])["offset_ms"].agg(["count", "median", "std"]).reset_index() \
        .to_csv(out / "offsets_clean_by_record.csv", index=False)
    res = resolve_path(args.results or cfg["paths"]["results_dir"])
    pooled, per_rec = breakdown(res / "counts.npz", cfg["_classes"], list(cfg["test_conditions"]))
    pooled.to_csv(out / "c0_vs_c4r_pooled.csv", index=False)
    per_rec.to_csv(out / "c0_vs_c4r_by_record.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(summ[summ.version.isin(["c", "bw_0", "em_-10", "mix_0"])].round(2).to_string(index=False))
    print(pooled.groupby(["condition", "kind"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())


if __name__ == "__main__":
    main()
