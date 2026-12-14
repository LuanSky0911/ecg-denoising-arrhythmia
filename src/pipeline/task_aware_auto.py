"""Pha 2 (RQ3): C6/C7 task-aware với MP-ECGNet Dataset IV, vị trí nhịp và RR từ R-PEAK TỰ ĐỘNG (neurokit2 + căn đỉnh ±50 ms).

Khác `src.pipeline.task_aware` (annotation) đúng ở nguồn vị trí nhịp/RR; fine-tune, loss (gốc MP-ECGNet + lambda * CE qua
balancer), chọn lambda/epoch, chế độ frozen (C6) / joint (C7) dùng lại nguyên code của `task_aware.fine_tune`:

- **Huấn luyện (phương án c):** đầu mỗi khối `finetune.refresh_every` epoch, sinh một lần nhiễu DS1_train (seed
  `[noise_seed, seed, 100000 + khối]`), lọc bằng bộ khử nhiễu HIỆN TẠI (suy luận `denoiser.infer_amp`), ghép theo bản ghi,
  phát hiện + căn đỉnh, gán nhãn ±150 ms, RR từ đỉnh -> bảng nhịp cho các epoch trong khối (cùng nhiễu đó; thứ tự đoạn vẫn đổi
  mỗi epoch). Khối 0 dùng bộ khử nhiễu thuần. CE chỉ trên nhịp có cửa sổ nằm trọn trong đoạn 1024 (cắt khả vi theo đoạn); RR
  tính trên cả bản ghi. Annotation chỉ để gán nhãn.
- **Val (chọn epoch/lambda):** DS1_val nhiễu cố định (một loại nhiễu mỗi đoạn), lọc -> phát hiện + căn đỉnh -> macro-F1
  ĐẦU-CUỐI (nhịp sót = FN, đỉnh giả = FP).
- **CNN:** C0 của Pha 1 đã căn đỉnh (`autobeat_config`, 3 seed), C6 đóng băng; C7 khởi tạo từ C0 cùng seed.
- **DS2:** `autobeat.evaluate_filters` (không lưu tín hiệu lọc); C0/C1/C2/C4/C4r (và C6/L0 cho C7) nạp từ kết quả đã lưu để
  ghép cặp; C1 được tính lại để kiểm tra nhất quán với kết quả đã lưu.

Chạy:
    python -m src.pipeline.task_aware_auto --config configs/task_aware_mpecgnet_ds4_auto.yaml [--debug] [--time-limit-hours H]
    ... --benchmark-refresh          # đo một lần làm mới bảng nhịp + một lần val trên dữ liệu thật, không ghi gì
    ... --export-rpeak               # (local) ghi đếm phát hiện R-peak sạch/nhiễu/lọc của Pha 1 cho báo cáo Pha 2
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.classification import autobeat as ab
from src.classification.ds1ds2_cnn import TimeLimitReached, bootstrap_weights
from src.classification.quick_two_class import class_weights
from src.data.datasets_paper import apply_minmax
from src.pipeline import task_aware as ta
from src.utils.config import resolve_path, setup_console
from src.utils.metrics import pearson_r, rmse

INPUT = "waveform_rr"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cfg(path: str, overrides: list[str], debug: bool) -> dict[str, Any]:
    """Config task_aware (kế thừa base_config) + config autobeat (`autobeat_config`, cùng chế độ debug)."""
    cfg = ta.load_cfg(path, overrides, debug)
    cfg["_auto"] = ab.load_cfg(cfg["autobeat_config"], [], debug)
    if not set(cfg["_seeds"]) <= set(cfg["_auto"]["_seeds"]):
        raise ValueError(f"Seed {cfg['_seeds']} không có trong C0 autobeat {cfg['_auto']['_seeds']}.")
    if float(cfg["finetune"].get("oversample_sv", 1.0)) != 1.0:
        raise ValueError("R-peak tự động: chỉ hỗ trợ finetune.oversample_sv = 1.")
    return cfg


def load_c0(actx: ab.Ctx, seeds: list[int], device: torch.device) -> dict[int, dict[str, Any]]:
    """CNN C0 (sóng + RR) của Pha 1 đã căn đỉnh, đóng băng, theo seed."""
    c = dataclasses.replace(actx, cfg={**actx.cfg, "train_conditions": {"C0": "clean"}, "inputs": [INPUT], "_seeds": seeds})
    loaded = ab.load_classifiers(c, device)
    return {s: {**loaded[("C0", INPUT, s)], "model": ta.freeze_classifier(loaded[("C0", INPUT, s)]["model"])} for s in seeds}


# --------------------------------------------------------------------------- huấn luyện: bảng nhịp từ đỉnh tự động
def segment_pack(actx: ab.Ctx, bs: ab.BeatSet, before: int, after: int, k: int) -> tuple[ta.TrainPack, dict[str, int]]:
    """TrainPack (vị trí trong đoạn) từ BeatSet trên tín hiệu train liên tục: chỉ nhịp có nhãn N/S/V nằm trọn trong một đoạn."""
    idx = actx.layout["train"][1]
    seg_len = actx.seg_len
    m = bs.label >= 0
    rec, pos = bs.record[m], bs.pos[m]
    s, rel = pos // seg_len, pos % seg_len
    fit = (rel >= before) & (rel + after <= seg_len)
    seg = idx[rec[fit], s[fit]]
    y = bs.label[m][fit]
    n_seg = idx.size
    pack = ta.TrainPack(ta.BeatIndex(seg, n_seg), rel[fit].astype(np.int64), bs.rr[m][fit], y.astype(np.int64),
                        np.full(n_seg, 1.0 / n_seg), class_weights(y, k))
    stats = {"peaks": int(len(bs.pos)), "labeled": int(m.sum()), "kept": int(fit.sum()), "false_peaks": int((bs.label == ab.UNMATCHED).sum()),
             "missed": int(bs.missed.sum())}
    return pack, stats


class AutoTrain:
    """Nhiễu train + bảng nhịp phát hiện trên đầu ra bộ khử nhiễu, làm mới mỗi `refresh_every` epoch (xem docstring module)."""

    def __init__(self, actx: ab.Ctx, noise_seed: int, refresh_every: int, amp: Any, before: int, after: int, k: int):
        self.actx, self.noise_seed, self.every, self.amp = actx, int(noise_seed), max(int(refresh_every), 1), amp
        self.before, self.after, self.k = before, after, k
        self._b0: tuple[int, tuple] | None = None   # (seed, dữ liệu khối 0 lọc bằng bộ khử nhiễu thuần)
        self._cur: tuple[tuple[int, int], tuple] | None = None

    def _block(self, seed: int, block: int, filt: Any) -> tuple[np.ndarray, np.ndarray, ta.TrainPack]:
        t0 = time.perf_counter()
        clean, noisy = self.actx.data.train_epoch(np.random.default_rng([self.noise_seed, seed, 100000 + block]))
        out = ab.filter_chunked(filt, noisy, self.amp)
        bs = ab.build_beat_set(ab.to_continuous(out, self.actx.layout["train"][1]), self.actx.layout["train"][0],
                               self.actx.ann, self.actx.params)
        pack, st = segment_pack(self.actx, bs, self.before, self.after, self.k)
        log(f"làm mới đỉnh (seed {seed}, khối {block}): {st}, nhịp {np.bincount(pack.y, minlength=self.k).tolist()}, "
            f"{time.perf_counter() - t0:.0f} s")
        return clean, noisy, pack

    def initial_pack(self, seed: int, base: Any) -> ta.TrainPack:
        """Bảng nhịp khối 0 (bộ khử nhiễu thuần), dùng cho trọng số CE và các epoch 1..refresh_every.

        Gọi ở đầu MỖI lần fine-tune: xóa khối đang giữ (đã lọc bằng mô hình của lần fine-tune trước, ví dụ lambda khác cùng seed).
        """
        self._cur = None
        if self._b0 is None or self._b0[0] != seed:
            self._b0 = (seed, self._block(seed, 0, base))
        return self._b0[1][2]

    def epoch_data(self, seed: int, epoch: int, filt: Any) -> tuple[np.ndarray, np.ndarray, ta.TrainPack]:
        block = (epoch - 1) // self.every
        if block == 0 and self._b0 is not None and self._b0[0] == seed:
            return self._b0[1]
        if self._cur is None or self._cur[0] != (seed, block):
            self._cur = None  # giải phóng khối cũ trước khi sinh khối mới
            self._cur = ((seed, block), self._block(seed, block, filt))
        return self._cur[1]


@dataclasses.dataclass
class AutoVal:
    """DS1_val nhiễu cố định, mỗi đoạn một loại nhiễu (như `val_one_noise`), xếp theo đoạn để ghép liên tục."""

    actx: ab.Ctx
    clean: np.ndarray
    noisy: np.ndarray
    y: np.ndarray        # nhãn annotation N/S/V của val (chỉ để in thống kê)

    @classmethod
    def build(cls, actx: ab.Ctx, one_noise: bool) -> "AutoVal":
        v = actx.data.fixed_set("val")
        if one_noise:
            types = np.array(actx.noises)
            keep = np.flatnonzero(v.noise_type == types[v.seg % len(types)])
        else:
            raise ValueError("R-peak tự động: cần finetune.val_one_noise = true (mỗi đoạn val đúng một lần để ghép liên tục).")
        order = keep[np.argsort(v.seg[keep], kind="stable")]
        if not np.array_equal(v.seg[order], np.arange(len(actx.data.split["val"]))):
            raise RuntimeError("Val một loại nhiễu không phủ đủ mỗi đoạn đúng một lần.")
        remap = ab.task_remap(actx.cfg["_classes"])
        y = np.concatenate([remap[actx.ann[int(r)][1]] for r in actx.layout["val"][0]])
        return cls(actx, v.clean[order], v.noisy[order], y[y >= 0])

    def validate(self, filt: Any, clf: dict, vp: Any, td: Any, device: torch.device, ebs: int, amp: Any = None) -> dict[str, float]:
        """Thay `task_aware.validate`: macro-F1 ĐẦU-CUỐI trên đỉnh phát hiện + căn từ tín hiệu lọc; MSE noisy_ref, RMSE mV, r."""
        out = ab.filter_chunked(filt, self.noisy, amp).astype(np.float64)
        lo, hi = self.noisy.min(axis=-1, keepdims=True), self.noisy.max(axis=-1, keepdims=True)
        mse = float(np.mean((apply_minmax(out, lo, hi) - apply_minmax(self.clean, lo, hi)) ** 2))
        sig = ab.to_continuous(out, self.actx.layout["val"][1])
        bs = ab.build_beat_set(sig, self.actx.layout["val"][0], self.actx.ann, self.actx.params)
        pack = ab.pack_from(self.actx, bs, sig)
        pred = ab.predict_pack(clf["model"], pack, True, True, clf["rr_mean"], clf["rr_std"], device, ebs)
        k = len(self.actx.cfg["_classes"])
        _, _, f = ab.e2e_scores(ab.pack_confusion(pack, pred, k).sum(axis=0))
        res = {"val_macro_f1": float(f.mean()), "val_mse": mse, "val_rmse": float(np.sqrt(mse)),
               "val_rmse_mv": float(rmse(self.clean, out).mean()), "val_pearson": float(pearson_r(self.clean, out).mean()),
               "val_false_peaks": int((bs.label == ab.UNMATCHED).sum()), "val_missed": int(bs.missed.sum())}
        res.update({f"val_f1_{c}": float(f[i]) for i, c in enumerate(self.actx.cfg["_classes"])})
        return res


# --------------------------------------------------------------------------- chạy
def ft_key(cfg: dict[str, Any], actx: ab.Ctx, base: Any) -> str:
    return ta._key(["ft_auto", ab.run_key(actx), base.digest, cfg["task"],
                    {k: v for k, v in cfg["finetune"].items() if k not in ("lambdas", "device")},
                    ta.den_cfg(cfg).get("infer_amp"), cfg["_debug"]])


def setup(cfg: dict[str, Any]) -> tuple[ab.Ctx, ta.TaskData, torch.device, Any]:
    """Dữ liệu liên tục (autobeat), TaskData tối thiểu cho fine_tune, thiết bị, bộ khử nhiễu thuần."""
    from src.denoising.common import get_device, load_experiment_config

    actx = ab.build_ctx(cfg["_auto"])
    ccfg = cfg["_classify"]
    dcfg = load_experiment_config(ccfg["denoise_config"], [], debug=False)
    td = ta.TaskData(actx.data, {}, list(cfg["_auto"]["_classes"]), int(ccfg["beats"]["before"]), int(ccfg["beats"]["after"]),
                     {}, actx.splits, dcfg)
    device = get_device(cfg["finetune"]["device"])
    return actx, td, device, ta.load_base_unet(cfg, device)


def run(cfg: dict[str, Any]) -> None:
    times: dict[str, float] = {}
    t0 = time.perf_counter()
    actx, td, device, base = setup(cfg)
    fc, joint, seeds = ta.ft_condition(cfg), ta.is_joint(cfg), list(cfg["_seeds"])
    clfs = load_c0(actx, seeds, device)
    key = ft_key(cfg, actx, base)
    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"]) / f"ft_{key}"
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fcfg = cfg["finetune"]
    amp = ta.infer_amp(cfg)
    auto = AutoTrain(actx, fcfg["noise_seed"], int(fcfg.get("refresh_every", 5)), amp, td.before, td.after, len(td.classes))
    aval = AutoVal.build(actx, bool(fcfg.get("val_one_noise")))
    log(f"{fc} ({'joint' if joint else 'frozen'}), seed {seeds}, lambda {cfg['_lambdas']}, refresh_every {auto.every}; "
        f"C0 autobeat run_key {ab.run_key(actx)}; MP-ECGNet sha {base.digest}; fine-tune -> {ckpt_dir}")
    times["dữ liệu"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    from src.denoising.train import _writer
    writer = _writer(resolve_path(cfg["paths"]["log_dir"]) / key)
    pack0 = auto.initial_pack(int(fcfg["select_seed"]), base)
    chosen, runs, ft_frame = ta.run_finetunes(cfg, td, base, clfs, ckpt_dir, device, writer, vp=aval, pack=pack0,
                                              ft_kwargs={"auto": auto, "validate_fn": aval.validate})
    if writer is not None:
        writer.close()
    ft_frame.attrs["history"].to_csv(out_dir / "finetune_history.csv", index=False)
    ft_frame.to_csv(out_dir / "finetune_summary.csv", index=False)
    times["fine-tune (lần chạy này)"] = time.perf_counter() - t0
    del auto

    t0 = time.perf_counter()
    ctrl = fcfg.get("control_lambda")
    filters: dict[str, list] = {"C1": [None]}
    cnn: dict[str, list] = {"C1": [clfs[s] for s in seeds]}
    if cfg["eval"].get("recompute_c4", False):
        filters["C4"], cnn["C4"] = [base], [clfs[s] for s in seeds]
    if ctrl is not None:
        filters["L0"] = [runs[(float(ctrl), s)]["filter"] for s in ta.control_seeds(cfg)]
        cnn["L0"] = [clfs[s] for s in seeds]
    filters[fc] = [runs[(chosen, s)]["filter"] for s in seeds]
    cnn[fc] = [runs[(chosen, s)]["clf"] if joint else clfs[s] for s in seeds]
    res = ab.evaluate_filters(actx, filters, cnn, device, amp, ckpt_dir / f"test_progress_lam{chosen:g}.npz", log,
                              cfg.get("_deadline"))
    rec_ids = actx.layout["test"][0]
    meta = {"record_ids": rec_ids, "noises": np.array(actx.noises), "snrs": np.array(actx.snrs)}
    np.savez_compressed(out_dir / "counts.npz", **meta, **{f"{c}__{INPUT}": res[c] for c in filters})
    np.savez_compressed(out_dir / "counts_nojoint.npz", **meta, **{f"{c}__{INPUT}": res["nj__" + c] for c in filters})
    np.savez_compressed(out_dir / "rpeak_quality.npz", **meta, **{k: v for k, v in res.items() if k.startswith(("det__", "quality__"))})
    times["đánh giá DS2"] = time.perf_counter() - t0
    report(cfg, actx, out_dir, ft_frame, chosen, times)


# --------------------------------------------------------------------------- báo cáo
def _load(path: Path, keys: list[str], meta: dict[str, Any]) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        for m in ("record_ids", "noises", "snrs"):
            if not np.array_equal(np.asarray(z[m]).astype(str), np.asarray(meta[m]).astype(str)):
                raise RuntimeError(f"{path}: {m} khác thí nghiệm này, không ghép cặp được.")
        return {k: z[f"{k}__{INPUT}"] for k in keys if f"{k}__{INPUT}" in z.files}


def rpeak_table(det: dict[str, np.ndarray], record_ids: np.ndarray, snrs: list[float], pairs: list[list[str]], n_boot: int,
                seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """F1/Se/+P phát hiện theo SNR (gộp nhiễu, gộp bộ lọc) + hiệu B - A bootstrap theo bản ghi. `det[c]`: (filter, noise, snr, rec, F)."""
    w = bootstrap_weights(len(record_ids), n_boot, seed)
    rows, drows, boots = [], [], {}
    groups = [(ALL_, slice(None)), *[(f"{v:g}", [j]) for j, v in enumerate(snrs)]]
    for c, d in det.items():
        for name, sel in groups:
            g = d[:, :, sel].sum(axis=(0, 1, 2))  # (rec, F)
            se, pp, f1 = ab.prf(*g.sum(axis=0)[:3])
            bt = w @ g
            bf = ab.prf(bt[:, 0], bt[:, 1], bt[:, 2])[2]
            boots[(c, name)] = bf
            rows.append({"signal": c, "snr": name, "f1": float(f1), "se": float(se), "ppv": float(pp),
                         "f1_lo": float(np.percentile(bf, 2.5)), "f1_hi": float(np.percentile(bf, 97.5))})
    t = pd.DataFrame(rows)
    for a, b in pairs:
        if a not in det or b not in det:
            continue
        for name, _ in groups:
            d = boots[(b, name)] - boots[(a, name)]
            pa = t[(t.signal == a) & (t.snr == name)].f1.iloc[0]
            pb = t[(t.signal == b) & (t.snr == name)].f1.iloc[0]
            drows.append({"a": a, "b": b, "snr": name, "point": pb - pa, "lo": float(np.percentile(d, 2.5)),
                          "hi": float(np.percentile(d, 97.5))})
    return t, pd.DataFrame(drows)


ALL_ = ab.ALL


def report(cfg: dict[str, Any], actx: ab.Ctx, out_dir: Path, ft_frame: pd.DataFrame | None, chosen: float,
           times: dict[str, float]) -> None:
    """Gộp điều kiện đã lưu (ghép cặp) + điều kiện mới, metric đầu-cuối, bootstrap, R-peak F1, summary.md."""
    ev = cfg["eval"]
    classes, seeds, noises, snrs = list(actx.cfg["_classes"]), list(cfg["_seeds"]), actx.noises, actx.snrs
    with np.load(out_dir / "counts.npz") as z:
        meta = {m: z[m] for m in ("record_ids", "noises", "snrs")}
        new = {k.split("__")[0]: z[k] for k in z.files if "__" in k}
    with np.load(out_dir / "counts_nojoint.npz") as z:
        new_nj = {k.split("__")[0]: z[k] for k in z.files if "__" in k}
    record_ids = meta["record_ids"]
    counts, counts_nj, notes = {}, {}, []
    for ent in ev["stored_results"]:
        d = resolve_path(ent["results"])
        got = _load(d / "counts.npz", list(ent["conditions"]), meta)
        got_nj = _load(d / "counts_nojoint.npz", list(ent["conditions"]), meta)
        for c, arr in got.items():
            if arr.shape[0] < len(seeds):
                raise RuntimeError(f"{d}: {c} có {arr.shape[0]} seed < {len(seeds)}.")
            counts[c], counts_nj[c] = arr[:len(seeds)], got_nj[c][:len(seeds)]
        notes.append(f"Nạp {sorted(got)} từ `{ent['results']}` (ghép cặp: cùng bản ghi, lưới nhiễu x SNR, nhiễu test).")
    consistency = {}
    for c, arr in new.items():
        if c in counts:  # tính lại (C1): phải trùng kết quả đã lưu
            same = float((arr == counts[c]).all(axis=(-1, -2)).mean())
            consistency[c] = {"identical": bool(np.array_equal(arr, counts[c])), "frac_cells_identical": same}
            continue
        counts[c], counts_nj[c] = arr, new_nj[c]
    cc = {(c, INPUT): v for c, v in counts.items()}
    cnj = {(c, INPUT): v for c, v in counts_nj.items()}
    exclude = [int(v) for v in ev["sensitivity_exclude_records"]]
    keep = ~np.isin(record_ids, exclude)
    nj = {"e2e_nojoint": ab.e2e_scores}
    metrics = pd.concat([ab.metric_rows(cc, classes, seeds, noises, snrs),
                         ab.metric_rows(cc, classes, seeds, noises, snrs, keep, "excl_" + "_".join(map(str, exclude))),
                         ab.metric_rows(cnj, classes, seeds, noises, snrs, kinds=nj)], ignore_index=True)
    summary = ab.summarize(metrics)
    n_boot, bseed = int(cfg["eval"]["bootstrap_samples"]), int(ev["bootstrap_seed"])
    pairs = [list(p) for p in ev["pairs"] if p[0] in counts and p[1] in counts]
    diffs = pd.concat([ab.pair_rows(cc, pairs, classes, noises, snrs, record_ids, exclude, n_boot, bseed),
                       ab.pair_rows(cnj, pairs, classes, noises, snrs, record_ids, [], n_boot, bseed, kinds=nj)],
                      ignore_index=True)
    # R-peak: sạch/nhiễu/lọc thuần của Pha 1 (đã căn) + bộ lọc mới (và bộ lọc đã lưu, ví dụ C6/L0 cho C7)
    det: dict[str, np.ndarray] = {}
    qual: dict[str, np.ndarray] = {}
    rp = ev.get("rpeak_reference")
    if rp and resolve_path(rp).exists():
        with np.load(resolve_path(rp)) as z:
            n_n, n_s = len(noises), len(snrs)
            det["clean"] = np.broadcast_to(z["clean"], (1, n_n, n_s, *z["clean"].shape))
            det["C1 (nhiễu)"] = z["noisy"][None]
            det["C4 (MP-ECGNet thuần)"] = z["filtered"][None]
    else:
        notes.append(f"Không có `{rp}`: bảng R-peak không có sạch/C4 tham chiếu.")
    for src in [*[resolve_path(e["results"]) for e in ev["stored_results"]], out_dir]:
        p = src / "rpeak_quality.npz"
        if p.exists():
            with np.load(p) as z:
                for k in z.files:
                    if k.startswith("det__") and k[5:] != "C1":
                        det[k[5:]] = z[k]
                    if k.startswith("quality__"):
                        qual[k[9:]] = z[k]
    rp_pairs = [[a, b] for a, b in ev.get("rpeak_pairs", []) if a in det and b in det]
    rtab, rdiff = rpeak_table(det, record_ids, snrs, rp_pairs, n_boot, bseed)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    diffs.to_csv(out_dir / "bootstrap_diff.csv", index=False)
    rtab.to_csv(out_dir / "rpeak_detection.csv", index=False)
    rdiff.to_csv(out_dir / "rpeak_detection_diff.csv", index=False)
    warn = [f"{r.condition}/{r.kind}/{r.noise}/{r.snr}: macro-F1 {r.mean:.3f}" for r in summary[
        (summary.subset == "all") & (summary.metric == "macro_f1") & (summary["mean"] > float(ev["too_good_macro_f1"]))].itertuples()]
    warn += [f"{r.condition}/{r.kind}/{r.noise}/{r.snr}: F1 S {r.mean:.3f}" for r in summary[
        (summary.subset == "all") & (summary.metric == "f1") & (summary["class"] == "S")
        & (summary["mean"] > float(ev["too_good_f1_s"]))].itertuples()]
    (out_dir / "criteria.json").write_text(json.dumps({"condition": ta.ft_condition(cfg), "chosen_lambda": chosen,
                                                       "consistency": consistency, "warnings": warn, "notes": notes},
                                                      indent=2, ensure_ascii=False), encoding="utf-8")
    conds = [c for c in ev["report_conditions"] if c in counts]
    L = [f"# {cfg['report']['title'].format(classes='/'.join(classes))} — R-PEAK TỰ ĐỘNG + căn đỉnh\n",
         "Vị trí nhịp và RR từ neurokit2 + căn đỉnh ±50 ms trên chính tín hiệu mỗi điều kiện (huấn luyện: đầu ra bộ khử nhiễu "
         f"hiện tại, làm mới mỗi {cfg['finetune'].get('refresh_every')} epoch; val/DS2: tín hiệu lọc). Annotation chỉ để gán nhãn "
         f"(±{actx.cfg['matching']['label_tolerance_ms']} ms) và chấm. Lambda chọn {chosen:g}. Seed CNN {seeds}; bootstrap "
         f"{n_boot} lần theo {len(record_ids)} bản ghi DS2. Đầu-cuối: nhịp sót = FN, đỉnh giả = FP.\n", *[f"- {n}" for n in notes], ""]
    L += [f"Nhất quán C1 tính lại / đã lưu: {json.dumps(consistency, ensure_ascii=False)}\n"]
    L += (["## CẢNH BÁO quá đẹp\n", *[f"- {w}" for w in warn], ""] if warn else ["Kiểm tra quá đẹp: không nhóm nào vượt.\n"])
    for kind, title in (("e2e", "đầu-cuối"), ("matched", "chỉ nhịp ghép được"), ("e2e_nojoint", "độ nhạy bỏ vùng mối nối")):
        L += [f"## Bảng chính ({title}), gộp {len(noises) * len(snrs)} tổ hợp, trung bình ± SD seed\n",
              ab._table(["điều kiện", *[m[2] for m in ab.METRIC_COLS]],
                        [[c, *[ab._ms(summary, c, INPUT, ab.ALL, ab.ALL, kind, m, k) for m, k, _ in ab.METRIC_COLS]] for c in conds])]
    for subset, kind in (("all", "e2e"), ("excl_" + "_".join(map(str, exclude)), "e2e"), ("all", "e2e_nojoint")):
        L += [f"## Hiệu ghép cặp B − A ({kind}, bản ghi `{subset}`), bootstrap 95 %, * = CI không chứa 0\n",
              ab._table(["B − A", "macro-F1", "F1 S", "F1 V", "Se S", "+P S", "Se V", "+P V"],
                        [[f"{b} − {a}", *[ab._d(diffs, a, b, kind, m, k, subset) for m, k in
                                          (("macro_f1", ab.ALL), ("f1", "S"), ("f1", "V"), ("recall", "S"), ("precision", "S"),
                                           ("recall", "V"), ("precision", "V"))]] for a, b in pairs])]
    L.append("## Theo SNR (gộp loại nhiễu, đầu-cuối)\n")
    for metric, cls, label in (("macro_f1", ab.ALL, "macro-F1"), ("f1", "S", "F1 S"), ("f1", "V", "F1 V")):
        L += [f"### {label}\n", ab._table(["SNR", *conds], [[f"{v:g}", *[ab._ms(summary, c, INPUT, ab.ALL, f"{v:g}", "e2e", metric, cls)
                                                                         for c in conds]] for v in snrs])]
    rows = [[f"{b} − {a}", f"{v:g}", *[ab._d(diffs, a, b, "e2e", m, k, snr=f"{v:g}") for m, k in
                                       (("macro_f1", ab.ALL), ("f1", "S"), ("f1", "V"))]]
            for a, b in [p for p in ev.get("snr_table_pairs", []) if list(p) in pairs] for v in snrs]
    if rows:
        L += ["### Hiệu theo SNR (đầu-cuối)\n", ab._table(["B − A", "SNR", "macro-F1", "F1 S", "F1 V"], rows)]
    L.append("## Phát hiện R-peak (±50 ms, tín hiệu liên tục, sau căn đỉnh)\n")
    sigs = list(dict.fromkeys(rtab.signal))
    L.append(ab._table(["SNR", *sigs], [[v, *[(lambda r: f"{r.f1.iloc[0]:.3f} [{r.f1_lo.iloc[0]:.3f}, {r.f1_hi.iloc[0]:.3f}]")(
        rtab[(rtab.signal == s) & (rtab.snr == v)]) for s in sigs]] for v in [*[f"{x:g}" for x in snrs], ab.ALL]]))
    if len(rdiff):
        L.append(ab._table(["B − A", *[f"{x:g}" for x in snrs], "gộp"],
                           [[f"{b} − {a}", *[(lambda r: f"{r.point.iloc[0]:+.3f} [{r.lo.iloc[0]:+.3f}, {r.hi.iloc[0]:+.3f}]")(
                               rdiff[(rdiff.a == a) & (rdiff.b == b) & (rdiff.snr == v)]) for v in [*[f"{x:g}" for x in snrs], ab.ALL]]]
                            for a, b in rp_pairs]))
    if qual:
        L.append("## Chất lượng tín hiệu (RMSE mV / Pearson r trung bình đoạn, gộp loại nhiễu và bộ lọc)\n")
        L.append(ab._table(["SNR", *qual], [[f"{v:g}", *[f"{q[:, :, j, 0].mean():.3f} / {q[:, :, j, 1].mean():.3f}" for q in qual.values()]]
                                            for j, v in enumerate(snrs)]))
    if ft_frame is not None and len(ft_frame):
        cols = [c for c in ("lambda", "seed", "mode", "best_epoch", "epochs_run", "best_val_macro_f1", "init_val_macro_f1",
                            "best_val_rmse", "best_val_pearson", "train_time_s") if c in ft_frame.columns]
        L += ["## Fine-tune (chọn epoch theo macro-F1 đầu-cuối DS1_val)\n",
              ab._table(cols, [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in r] for r in ft_frame[cols].itertuples(index=False)])]
    L += ["## Hạn chế\n",
          "- Bảng nhịp huấn luyện làm mới mỗi khối epoch, cùng một lần nhiễu trong khối (ít lần nhiễu hơn bản annotation, nơi nhiễu đổi "
          "mỗi epoch); chạy tiếp giữa khối thì khối đó được tính lại bằng bộ khử nhiễu lúc chạy tiếp.",
          "- CE chỉ trên nhịp nằm trọn trong đoạn 1024 (cắt khả vi theo đoạn); RR tính trên cả bản ghi.",
          "- MP-ECGNet thuần 1 seed huấn luyện; suy luận fp16. Không khẳng định giá trị lâm sàng.", ""]
    L += ["## Thời gian\n", *[f"- {k}: {v:.0f} s" for k, v in times.items()], ""]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")
    if warn:
        log("CẢNH BÁO quá đẹp: " + "; ".join(warn))
    log(f"-> {out_dir / 'summary.md'}")


# --------------------------------------------------------------------------- tiện ích
def export_rpeak(cfg: dict[str, Any]) -> None:
    """(Local) đếm phát hiện của Pha 1 đã căn: sạch (rec, F), nhiễu/lọc (noise, snr, rec, F) -> `eval.rpeak_reference`."""
    actx = ab.build_ctx(cfg["_auto"])
    out = {"clean": ab.BeatSet.load(ab.beats_path(actx, "test", "clean", "c")).det}
    for s in ("noisy", "filtered"):
        arr = np.zeros((len(actx.noises), len(actx.snrs), len(actx.layout["test"][0]), ab.N_DET), dtype=np.int64)
        for ti, si, name in actx.combos():
            arr[ti, si] = ab.BeatSet.load(ab.beats_path(actx, "test", s, name)).det
        out[s] = arr
    path = resolve_path(cfg["eval"]["rpeak_reference"])
    np.savez_compressed(path, record_ids=actx.layout["test"][0], noises=np.array(actx.noises), snrs=np.array(actx.snrs), **out)
    log(f"-> {path}")


def benchmark_refresh(cfg: dict[str, Any]) -> None:
    """Đo một lần làm mới bảng nhịp train (seed select_seed, bộ khử nhiễu thuần) và một lần val, không ghi gì."""
    actx, td, device, base = setup(cfg)
    clfs = load_c0(actx, [int(cfg["finetune"]["select_seed"])], device)
    amp = ta.infer_amp(cfg)
    auto = AutoTrain(actx, cfg["finetune"]["noise_seed"], 1, amp, td.before, td.after, len(td.classes))
    t = time.perf_counter()
    auto.initial_pack(int(cfg["finetune"]["select_seed"]), base)
    t_ref = time.perf_counter() - t
    aval = AutoVal.build(actx, True)
    t = time.perf_counter()
    r = aval.validate(base, next(iter(clfs.values())), aval, td, device, int(ta.den_cfg(cfg)["batch_size"]), amp)
    t_val = time.perf_counter() - t
    log(f"BENCHMARK: làm mới {t_ref:.1f} s ({len(actx.data.split['train'])} đoạn), val {t_val:.1f} s ({len(aval.noisy)} đoạn); "
        f"val epoch 0: {json.dumps({k: round(v, 4) for k, v in r.items()})}")


def main() -> None:
    setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--time-limit-hours", type=float, default=None)
    ap.add_argument("--benchmark-refresh", action="store_true")
    ap.add_argument("--export-rpeak", action="store_true")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.set, args.debug)
    if args.time_limit_hours is not None:
        cfg["_deadline"] = time.time() + 3600.0 * args.time_limit_hours
    if args.export_rpeak:
        export_rpeak(cfg)
        return
    if args.benchmark_refresh:
        benchmark_refresh(cfg)
        return
    try:
        run(cfg)
    except TimeLimitReached as e:
        print(f"DỪNG THEO GIỚI HẠN THỜI GIAN: {e}", flush=True)
        raise SystemExit(3) from e


if __name__ == "__main__":
    main()
