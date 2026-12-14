"""Hình cho báo cáo khử nhiễu (PNG 300 dpi)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_denoise_example(clean: np.ndarray, noisy: np.ndarray, outputs: dict[str, np.ndarray],
                         title: str, path: str | Path, fs: int = 360) -> None:
    """Một đoạn: sạch / nhiễu / đầu ra từng phương pháp (thang [0,1]), mỗi đường một hàng."""
    rows = [("clean", clean, "tab:orange"), ("noisy", noisy, "tab:green")]
    rows += [(k, v, "tab:blue") for k, v in outputs.items()]
    t = np.arange(len(clean)) / fs
    fig, axes = plt.subplots(len(rows), 1, figsize=(8, 1.3 * len(rows)), sharex=True)
    for ax, (name, sig, color) in zip(axes, rows):
        ax.plot(t, sig, color=color, lw=0.8)
        if name not in ("clean", "noisy"):
            ax.plot(t, clean, color="tab:orange", lw=0.6, alpha=0.5)
            ax.set_title(f"{name} (RMSE {np.sqrt(np.mean((sig - clean) ** 2)):.3f})", fontsize=8)
        else:
            ax.set_title(name, fontsize=8)
        ax.set_ylim(-0.1, 1.1)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Thời gian (s)", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_metric_vs_snr(agg: pd.DataFrame, protocol: str, metric: str, methods: list[str],
                       path: str | Path, ylabel: str) -> None:
    """Metric (trung bình) theo SNR cho từng phương pháp; mỗi loại nhiễu một ô + ô trung bình."""
    sub = agg[(agg.protocol == protocol) & (agg.metric == metric) & (agg.snr != "all")]
    noises = [n for n in sub.noise.unique() if n != "all"] + ["all"]
    fig, axes = plt.subplots(1, len(noises), figsize=(3.2 * len(noises), 3), sharey=True)
    for ax, noise in zip(np.atleast_1d(axes), noises):
        for m in methods:
            d = sub[(sub.method == m) & (sub.noise == noise)].copy()
            if d.empty:
                continue
            d["snr_f"] = d.snr.astype(float)
            d = d.sort_values("snr_f")
            ax.plot(d.snr_f, d["mean"], marker="o", ms=3, label=m)
        ax.set_title("trung bình" if noise == "all" else noise.upper(), fontsize=9)
        ax.set_xlabel("SNR đầu vào (dB)", fontsize=8)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(ylabel, fontsize=8)
    np.atleast_1d(axes)[-1].legend(fontsize=7)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
