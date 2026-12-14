"""Đánh giá các phương pháp khử nhiễu (cổ điển, FCN-DAE, U-Net 1D, MP-ECGNet) trên tập test
cố định của Dataset I/II/III/IV.

Dataset IV có 446 336 mẫu test nên được duyệt theo từng tổ hợp (loại nhiễu, SNR) để giới hạn RAM;
`per_segment.csv.gz` có thêm cột `record`. Dataset I/II/III vẫn xử lý toàn bộ test một lượt.

Dataset III có SNR liên tục U[-10, 10]: metric theo SNR được gom theo bin `eval.snr_bin_width`
dB (cột `snr` = tâm bin, SNR thực ở cột `snr_db` và tên kênh ở cột `lead` của
`per_segment.csv.gz`). `eval.checkpoint_dirs` cho phép nạp checkpoint baseline từ thí nghiệm khác.

Hai giao thức (xem `docs/paper_details.md` Q2):
- `independent` (**metric chính**, so với bài báo): đầu vào = nhiễu min-max theo chính nó,
  mục tiêu = sạch min-max theo chính nó; RMSE trên thang [0, 1]. Bộ lọc cổ điển lọc trên
  thang mV rồi min-max lại đầu ra (ở thang mV, nếu `classical.restore_dc` thì cộng lại
  trung bình của tín hiệu nhiễu vì bộ lọc thông cao loại bỏ DC). Mô hình học sâu dùng checkpoint huấn luyện ở chế độ này.
- `noisy_ref` (metric phụ): cả hai chuẩn hóa theo min/max của tín hiệu nhiễu; RMSE trên
  thang chuẩn hóa này và trên thang mV (sau khi khôi phục bằng min/max nhiễu), SNR_imp và
  PRD trên thang mV. Mô hình học sâu dùng checkpoint huấn luyện ở chế độ `noisy_ref`.

Pearson r được tính ở cả hai giao thức. Mỗi metric tính theo từng đoạn rồi lấy trung bình.
Phương pháp "noisy" = không khử nhiễu (mốc tham chiếu).

Đầu ra (`paths.results_dir`): `metrics.csv` (dạng dài), `per_segment.csv.gz`, `summary.md`,
`figures/` (ví dụ sạch / nhiễu / khử nhiễu, RMSE và SNR_imp theo SNR; PNG 300 dpi).

Chạy:
    python -m src.denoising.evaluate --config configs/denoise_dataset1.yaml [--debug]
"""
from __future__ import annotations

import argparse
import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.dataset4 import Dataset4Data
from src.data.datasets_paper import SampleSplitData, apply_minmax, invert_minmax, minmax, normalize_pair
from src.denoising.baselines import DEEP_MODEL_NAMES, build_model, classical_denoise
from src.denoising.common import (
    build_data, checkpoint_path, data_dirs, get_device, load_experiment_config, predict,
)
from src.utils.config import resolve_path, setup_console
from src.utils.metrics import pearson_r, prd, rmse, snr_improvement
from src.utils.plotting import plot_denoise_example, plot_metric_vs_snr

warnings.filterwarnings("ignore", message="Using padding='same' with even kernel")
CLASSICAL = ("bandpass", "wavelet", "bandpass_wavelet")
PAPER_RMSE = {  # RMSE trung bình bài báo GVHD báo cáo (Bảng III-V)
    "dataset1": {"FCN-DAE (Chiang 2019)": 0.052, "DCGAN-LSTM (Wang 2023)": 0.033, "MP-ECGNet (bài gốc)": 0.027},
    "dataset2": {"MP-ECGNet (bài gốc)": 0.034},
    "dataset3": {"MP-ECGNet (bài gốc)": 0.069},
}


def snr_groups(snr: np.ndarray, bin_width: float | None) -> np.ndarray:
    """Nhóm SNR để tổng hợp: giữ nguyên nếu `bin_width` None (SNR rời rạc), ngược lại thay bằng
    tâm của bin rộng `bin_width` dB (SNR liên tục, Dataset III; ví dụ 5 dB -> -7.5, -2.5, 2.5, 7.5)."""
    if not bin_width:
        return snr
    w = float(bin_width)
    return (np.floor(snr / w) + 0.5) * w


def load_deep_model(cfg: dict[str, Any], name: str, protocol: str, device: torch.device) -> torch.nn.Module | None:
    """Nạp checkpoint của mô hình `name` huấn luyện ở chế độ chuẩn hóa `protocol` (None nếu chưa có)."""
    path = checkpoint_path(cfg, name, protocol, int(cfg["train"]["seed"]), for_eval=True)
    if not path.exists():
        print(f"[bỏ qua] chưa có checkpoint {path}")
        return None
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(name, ck["model_cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    if getattr(model, "batch_dependent", False):  # đầu ra phụ thuộc batch -> phải đúng batch huấn luyện
        ebs, train_bs = cfg["train"].get("eval_batch_size"), ck["config"]["train"]["batch_size"]
        if ebs is None or int(ebs) != int(train_bs):
            raise ValueError(f"{path.name}: batch_first=False cần train.eval_batch_size = batch huấn luyện "
                             f"{train_bs} (đang là {ebs}).")
    return model


def denoise_outputs(
    method: str, protocol: str, clean: np.ndarray, noisy: np.ndarray, cfg: dict[str, Any], fs: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Trả về `(out_norm, out_mv)` của một phương pháp theo giao thức, hoặc None nếu thiếu checkpoint."""
    x, _, lo, hi = normalize_pair(clean, noisy, protocol)
    if method == "noisy":
        return x, noisy
    if method in CLASSICAL:
        out_mv = classical_denoise(method, noisy, fs, cfg["classical"])
        if cfg["classical"].get("restore_dc", False):  # bộ lọc bỏ DC; ước lượng DC bằng trung bình tín hiệu nhiễu
            out_mv = out_mv - out_mv.mean(axis=-1, keepdims=True) + noisy.mean(axis=-1, keepdims=True)
        out_n = minmax(out_mv) if protocol == "independent" else apply_minmax(out_mv, lo, hi)
        return out_n, out_mv
    if method in DEEP_MODEL_NAMES:
        model = load_deep_model(cfg, method, protocol, device)
        if model is None:
            return None
        out_n = predict(model, x, device, int(cfg["train"].get("eval_batch_size", 512)),
                        cfg["train"].get("eval_batch_order_seed"))
        return out_n, invert_minmax(out_n, lo, hi)
    raise ValueError(f"Phương pháp không hợp lệ: {method}")


def pick_examples(noise_type: np.ndarray, seg: np.ndarray, snr: np.ndarray, types: list[str], ex_seg: int) -> dict[str, int]:
    """Mẫu minh họa cho mỗi loại nhiễu: đoạn `ex_seg` ở SNR thấp nhất. Nếu không có tổ hợp đó (giao
    thức `sample`, không phải mọi đoạn đều có đủ loại nhiễu): mẫu đầu tiên có SNR thấp nhất của loại
    nhiễu ấy. Loại nhiễu không có mẫu nào thì bỏ qua."""
    out = {}
    for t in types:
        cand = np.flatnonzero((noise_type == t) & (seg == ex_seg))
        if len(cand) == 0:
            cand = np.flatnonzero(noise_type == t)
        if len(cand):
            out[t] = int(cand[np.argmin(snr[cand])])
    return out


def segment_metrics(protocol: str, clean: np.ndarray, noisy: np.ndarray, y: np.ndarray,
                    out_n: np.ndarray, out_mv: np.ndarray) -> dict[str, np.ndarray]:
    """Metric theo từng đoạn cho một giao thức."""
    m = {"rmse_norm": rmse(y, out_n), "pearson_r": pearson_r(clean, out_n)}
    if protocol == "noisy_ref":
        m.update({"rmse_mv": rmse(clean, out_mv), "snr_imp_db": snr_improvement(clean, noisy, out_mv),
                  "prd_pct": prd(clean, out_mv)})
    return m


def aggregate(per_seg: pd.DataFrame) -> pd.DataFrame:
    """Trung bình ± độ lệch chuẩn theo (method, protocol, noise, snr), thêm hàng gộp 'all'."""
    metrics = [c for c in per_seg.columns if c not in ("method", "protocol", "noise", "snr", "seg", "snr_db", "lead", "record")]
    long = per_seg.melt(id_vars=["method", "protocol", "noise", "snr"], value_vars=metrics,
                        var_name="metric").dropna(subset=["value"])
    long["snr"] = long["snr"].map(lambda s: f"{float(s):g}")
    frames = []
    for keys in (["noise", "snr"], ["noise"], ["snr"], []):
        g = long.groupby(["method", "protocol", "metric", *keys])["value"].agg(["mean", "std", "count"]).reset_index()
        for k in ("noise", "snr"):
            if k not in keys:
                g[k] = "all"
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    return out[["method", "protocol", "noise", "snr", "metric", "mean", "std", "count"]]


def _pivot_md(df: pd.DataFrame, protocol: str, metric: str, methods: list[str], digits: int = 4) -> str:
    """Bảng markdown: hàng = phương pháp, cột = (noise/snr) + trung bình."""
    sub = df[(df.protocol == protocol) & (df.metric == metric)].copy()
    if sub.empty:
        return f"_(không có: giao thức `{protocol}` không được đánh giá)_\n"
    sub["col"] = np.where((sub.noise == "all") & (sub.snr == "all"), "mean",
                          sub.noise + "/" + sub.snr)
    keep = sub[(sub.noise != "all") & (sub.snr != "all") | (sub.col == "mean")]
    by_snr = sub[(sub.noise == "all") & (sub.snr != "all")].assign(col=lambda d: "SNR " + d.snr)
    by_noise = sub[(sub.noise != "all") & (sub.snr == "all")].assign(col=lambda d: d.noise.str.upper())
    table = pd.concat([keep, by_snr, by_noise]).pivot_table(index="method", columns="col", values="mean")
    snr_cols = sorted([c for c in table.columns if c.startswith("SNR ")], key=lambda c: float(c[4:]))
    noise_cols = [c for c in table.columns if c.isupper() and not c.startswith("SNR ")]
    combo = sorted([c for c in table.columns if "/" in c], key=lambda c: (c.split("/")[0], float(c.split("/")[1])))
    table = table.reindex([m for m in methods if m in table.index])[[*combo, *snr_cols, *noise_cols, "mean"]]
    header = "| method | " + " | ".join(table.columns) + " |\n|---|" + "---|" * len(table.columns) + "\n"
    rows = "".join("| " + m + " | " + " | ".join(f"{v:.{digits}f}" for v in r) + " |\n" for m, r in table.iterrows())
    return header + rows


def write_summary(df: pd.DataFrame, cfg: dict[str, Any], methods: list[str], train_info: pd.DataFrame | None) -> str:
    """Tạo nội dung summary.md."""
    ds = cfg["dataset"]
    lines = [f"# Kết quả khử nhiễu — {cfg['experiment']} ({ds['name']})\n",
             f"Test cố định: {ds['noise_types']} x SNR {ds['snr_eval']} dB"
             + (f" (SNR liên tục, gom bin {cfg['eval']['snr_bin_width']} dB theo tâm bin)"
                if cfg["eval"].get("snr_bin_width") else "") + ". "
             "Metric tính theo từng đoạn 1024 mẫu rồi lấy trung bình.\n",
             "## Metric chính — RMSE thang [0,1], chuẩn hóa độc lập (giao thức `independent`)\n",
             _pivot_md(df, "independent", "rmse_norm", methods),
             f"\nMốc của bài báo GVHD ({ds['name']}, trung bình): "
             + (", ".join(f"{k} = {v}" for k, v in PAPER_RMSE.get(ds["name"], {}).items()) or "không có") + ".\n",
             "\n## Pearson r (giao thức `independent`)\n", _pivot_md(df, "independent", "pearson_r", methods),
             "\n## Metric phụ — chuẩn hóa theo min/max tín hiệu nhiễu (giao thức `noisy_ref`)\n"]
    for metric, title, d in (("rmse_norm", "RMSE thang [0,1] (min/max nhiễu)", 4), ("rmse_mv", "RMSE (mV)", 4),
                             ("snr_imp_db", "SNR_imp (dB)", 2), ("prd_pct", "PRD (%)", 1),
                             ("pearson_r", "Pearson r", 4)):
        lines += [f"\n### {title}\n", _pivot_md(df, "noisy_ref", metric, methods, d)]
    if train_info is not None and len(train_info):
        cols = list(train_info.columns)
        lines += ["\n## Huấn luyện\n", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r) + " |"
                  for r in train_info.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config, args.set, args.debug)
    _, _, fs = data_dirs(cfg)
    device = get_device(cfg["train"]["device"])
    data = build_data(cfg)
    leak = None
    if isinstance(data, Dataset4Data):
        chunks = data.test_chunks()
        print(f"Test: {len(data.split['test'])} đoạn sạch x {len(data.noise_types)} loại nhiễu x "
              f"SNR {data.snr_eval} = {data.n_test_samples} mẫu, duyệt theo từng tổ hợp", flush=True)
    else:
        test = data.fixed_set("test")
        if isinstance(data, SampleSplitData):
            leak = data.leakage_report()
            print(f"Test (split_level=sample): {len(test)} mẫu cố định từ {leak['test_unique_segments']} đoạn sạch. "
                  f"RÒ RỈ THEO ĐOẠN: {leak['test_segments_in_train']} đoạn sạch trong test cũng có ở train "
                  f"({leak['test_samples_in_train']}/{len(test)} mẫu test).", flush=True)
        else:
            print(f"Test: {len(data.split['test'])} đoạn sạch x {len(data.noise_types)} loại nhiễu x "
                  f"SNR {data.snr_eval} = {len(test)} mẫu", flush=True)
        chunks = [test]
    lead = data.segments.lead

    methods = list(cfg["eval"]["methods"])
    # mẫu minh họa: đoạn test `example_seg` ở SNR thấp nhất có được, mỗi loại nhiễu một hình
    ex_seg = int(cfg["eval"].get("example_seg", 0))
    examples: dict[str, dict[str, Any]] = {}
    rows = []
    for test in chunks:
        snr_group = snr_groups(test.snr, cfg["eval"].get("snr_bin_width"))
        extra_col = {} if lead is None else {"lead": lead[data.split["test"]][test.seg]}
        if isinstance(data, Dataset4Data):
            extra_col["record"] = data.records("test")[test.seg]
        ex_idx = pick_examples(test.noise_type, test.seg, test.snr, data.noise_types, ex_seg)
        ex_idx = {t: i for t, i in ex_idx.items() if t not in examples or test.snr[i] < examples[t]["snr"]}
        if "independent" in cfg["eval"]["protocols"]:
            x_ind, y_ind, _, _ = normalize_pair(test.clean, test.noisy, "independent")
            for t, i in ex_idx.items():
                examples[t] = {"snr": float(test.snr[i]), "x": x_ind[i].copy(), "y": y_ind[i].copy(), "outputs": {}}
            del x_ind, y_ind
        for protocol in cfg["eval"]["protocols"]:
            _, y, _, _ = normalize_pair(test.clean, test.noisy, protocol)
            for method in methods:
                res = denoise_outputs(method, protocol, test.clean, test.noisy, cfg, fs, device)
                if res is None:
                    continue
                m = segment_metrics(protocol, test.clean, test.noisy, y, *res)
                if protocol == "independent" and method != "noisy":
                    for t, i in ex_idx.items():
                        examples[t]["outputs"][method] = res[0][i].copy()
                rows.append(pd.DataFrame({"method": method, "protocol": protocol, "noise": test.noise_type,
                                          "snr": snr_group, "snr_db": test.snr, "seg": test.seg, **extra_col, **m}))
                tag = f" {test.noise_type[0]}/{test.snr[0]:g}dB" if isinstance(data, Dataset4Data) else ""
                print(f"{protocol:12s} {method:18s}{tag} RMSE_norm={m['rmse_norm'].mean():.4f}"
                      + (f" RMSE_mV={m['rmse_mv'].mean():.4f} SNRimp={m['snr_imp_db'].mean():.2f}dB "
                         f"PRD={m['prd_pct'].mean():.1f}%" if "rmse_mv" in m else "")
                      + f" r={m['pearson_r'].mean():.4f}", flush=True)
    per_seg = pd.concat(rows, ignore_index=True)
    agg = aggregate(per_seg)

    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seg.to_csv(out_dir / "per_segment.csv.gz", index=False)
    agg.to_csv(out_dir / "metrics.csv", index=False)
    tpath = out_dir / "train_summary.csv"
    train_info = pd.read_csv(tpath) if tpath.exists() else None
    summary = write_summary(agg, cfg, methods, train_info)
    if leak is not None:
        summary += (f"\n## Rò rỉ theo đoạn (split_level=sample)\n\n{leak['test_segments_in_train']}/"
                    f"{leak['test_unique_segments']} đoạn sạch của test cũng có ở train "
                    f"({leak['test_samples_in_train']}/{leak['test_samples']} mẫu test). "
                    "RMSE của giao thức này không phải kết quả tổng quát hóa sang đoạn chưa thấy.\n")
        (out_dir / "split_leakage.json").write_text(json.dumps(leak, indent=2), encoding="utf-8")
    (out_dir / "summary.md").write_text(summary, encoding="utf-8")
    fig_dir = out_dir / "figures"
    if "independent" in cfg["eval"]["protocols"]:
        for t, ex in examples.items():
            plot_denoise_example(ex["y"], ex["x"], ex["outputs"], f"{cfg['dataset']['name']} — {t.upper()}, "
                                 f"SNR {ex['snr']:.3g} dB, đoạn test #{ex_seg}", fig_dir / f"example_{t}.png", fs)
        plot_metric_vs_snr(agg, "independent", "rmse_norm", methods, fig_dir / "rmse_vs_snr.png", "RMSE [0,1]")
    if "noisy_ref" in cfg["eval"]["protocols"]:
        plot_metric_vs_snr(agg, "noisy_ref", "snr_imp_db", [m for m in methods if m != "noisy"],
                           fig_dir / "snr_imp_vs_snr.png", "SNR_imp (dB)")
    print(f"-> {out_dir / 'metrics.csv'}\n-> {out_dir / 'summary.md'}\n-> {fig_dir}")


if __name__ == "__main__":
    main()
