"""Thí điểm C6 (RQ3): fine-tune U-Net 1D theo nhiệm vụ phân loại N/S/V, nhiễu cực nặng [-20, -10] dB.

Luồng (siêu tham số trong `configs/task_aware_unet_heavy.yaml`):
1. **C0**: CNN sóng + RR (cùng kiến trúc/huấn luyện với C2 trong `ds1ds2_cnn.py`) học trên nhịp SẠCH DS1_train,
   chọn epoch theo macro-F1 trên DS1_val sạch.
2. **Fine-tune**: đoạn nhiễu -> U-Net (khởi tạo từ checkpoint thuần) -> đoạn lọc (mV, `invert_minmax` theo tín hiệu nhiễu)
   -> cắt nhịp quanh R bằng indexing khả vi (`cut_beats_torch`, khớp `cut_beats` numpy) -> CNN C0 đóng băng -> CE trọng số lớp.
   `L = MSE(đầu ra, sạch; thang noisy_ref) + lambda * CE`. BN của U-Net giữ thống kê cố định. Chọn epoch theo macro-F1 N/S/V
   trên DS1_val nhiễu cố định; chọn lambda trên DS1_val (seed `select_seed`). Đối chứng lambda = 0 cùng quy trình.
3. **DS2 một lần cuối**: C0 (sạch), C1 (nhiễu), C4 (U-Net thuần), L0 (lambda = 0), C6, cộng C2 nạp từ `eval.c2_results`
   (chỉ khi ghép cặp được: cùng bản ghi, cùng lưới, cùng số nhịp theo lớp). Bootstrap ghép cặp theo bản ghi.

Chế độ **joint (C7)**, `finetune.mode: joint` (`configs/task_aware_joint_unet_heavy.yaml`, kế thừa config C6 qua
`base_config`): cùng luồng, nhưng CNN (khởi tạo từ C0) cũng nhận gradient của CE và được cập nhật (train mode: BN cập nhật,
dropout bật; optimizer có nhóm tham số riêng cho CNN). Mỗi lần fine-tune cho ra một cặp (U-Net, CNN); DS2 phân loại tín hiệu
C7 bằng CNN C7 cùng seed. Các điều kiện cũ (C2, C4r, C6, L0) nạp từ `counts.npz` của các lần chạy trước khi ghép cặp được
(`eval.paired_results`). Thêm metric độ trung thành: tỉ lệ biên độ QRS (peak-to-peak trong cửa sổ quanh R) lọc / sạch.

Bộ khử nhiễu tổng quát (mục `denoiser`, hoặc `unet` ở config thí điểm cũ): U-Net 1D hoặc **MP-ECGNet** (C6/C7 chính thức
của RQ3, `configs/task_aware_mpecgnet_ds4.yaml`, `configs/task_aware_joint_mpecgnet_ds4.yaml`). MP-ECGNet nhận/trả tín hiệu thời
gian `(B, 1, L)`; STFT/iSTFT là phép torch khả vi bên trong mô hình, nên cùng đường cắt nhịp khả vi dùng được nguyên vẹn.
Loss khử nhiễu chọn bằng `finetune.denoise_loss`:
- `mse` (mặc định, thí điểm U-Net): `MSE(thang noisy_ref) + lambda * CE`.
- `mp`: loss gốc của MP-ECGNet (magnitude, phase, complex, SI-SNR theo `train.mp_loss` của denoise_config) kết hợp bằng
  balancer EnCodec trên (biên độ, pha) đầu ra decoder, CE là thêm một thành phần của balancer với trọng số
  `lambda * tổng trọng số khử nhiễu`. Vì balancer chuẩn hóa mỗi gradient theo chuẩn EMA của chính nó, gradient vào bộ khử nhiễu
  tỉ lệ với `ĝ_khử_nhiễu + lambda * ĝ_CE` (mỗi ĝ đã chuẩn hóa): CE chiếm tỉ lệ `lambda / (1 + lambda)` chuẩn gradient.
  EMA của các loss khử nhiễu khởi tạo từ trạng thái balancer lưu trong checkpoint thuần. `lambda = 0`: đúng loss huấn luyện gốc.
Tùy chọn tốc độ cho MP-ECGNet: `denoiser.infer_amp` (autocast khi suy luận val/DS2, STFT/iSTFT vẫn fp32), `finetune.amp`
(autocast khi huấn luyện, fp16 có GradScaler), `finetune.steps_per_epoch` (epoch = tập con ngẫu nhiên của DS1_train),
`finetune.val_one_noise` (mỗi đoạn val một loại nhiễu, luân phiên), `finetune.control_seeds` (đối chứng lambda = 0 với ít seed,
bộ lọc dùng chung cho mọi seed CNN như C4), `eval.recompute_c4: false` + `eval.qrs_from` / `eval.example_from` (nạp C4/C6 từ
lần chạy trước thay vì lọc lại DS2).

Bộ khử nhiễu và bộ phân loại chỉ thấy bệnh nhân DS1 (`check_tables`, `check_no_ds2`).

Chạy:
    python -m src.pipeline.task_aware --config configs/task_aware_unet_heavy.yaml [--debug] [--set a.b=v] [--time-limit-hours H]
    python -m src.pipeline.task_aware --config configs/task_aware_unet_heavy.yaml --benchmark 50   # đo tốc độ, không ghi gì
    python -m src.pipeline.task_aware --config configs/task_aware_joint_unet_heavy.yaml [--debug]   # C7
    python -m src.pipeline.task_aware --config configs/task_aware_mpecgnet_ds4.yaml [--debug]        # C6 MP-ECGNet
    python -m src.pipeline.task_aware --config configs/task_aware_joint_mpecgnet_ds4.yaml [--debug]  # C7 MP-ECGNet
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.classification.ds1ds2_cnn import (
    ALL, BASELINE, PARTS, NoisyRefFilter, TimeLimitReached, _standardizer, _table, bootstrap_tables, bootstrap_weights,
    build_table, check_tables, confusion_by_record, fit_classifier, load_all_annotations, make_factory, metric_rows,
    scores_from_confusion, summarize, task_mask, too_good,
)
from src.classification.quick_two_class import class_weights, cut_beats, expand_samples, macro_f1, predict_labels
from src.data.dataset4 import Dataset4Data
from src.data.datasets_paper import apply_minmax, normalize_pair
from src.data.splits import load_splits
from src.denoising.common import _set_nested, build_data, data_dirs, get_device, load_experiment_config
from src.denoising.losses import Balancer, mp_losses
from src.utils.config import load_config, resolve_path, setup_console
from src.utils.metrics import pearson_r, rmse, snr_db
from src.utils.seed import set_seed

_EPS = 1e-8
COND_LABEL = {"C0": "C0 sạch", "C1": "C1 nhiễu", "C2": "C2 CNN học trên nhiễu", "C4": "C4 U-Net thuần",
              "C4r": "C4r CNN học lại trên tín hiệu lọc U-Net", "L0": "lambda=0 (chỉ MSE)", "C6": "C6 task-aware",
              "C7": "C7 task-aware chung (mở băng CNN)"}
COND_STYLE = {"C0": ("-", "black"), "C1": (":", "gray"), "C2": ("--", "tab:green"), "C4": ("-", "tab:blue"),
              "C4r": ("--", "tab:cyan"), "L0": ("-.", "tab:purple"), "C6": ("-", "tab:red"), "C7": ("-", "tab:orange")}
FILTERED = ("C4", "L0", "C6")


def cond_labels(cfg: dict[str, Any]) -> dict[str, str]:
    """Nhãn điều kiện cho bảng/hình: mặc định `COND_LABEL`, ghi đè bằng `report.labels` (ví dụ C4 = MP-ECGNet thuần)."""
    return {**COND_LABEL, **((cfg.get("report") or {}).get("labels") or {})}
FINETUNE_DEFAULTS = {"mode": "frozen", "condition": "C6"}  # config C6 cũ không có các khóa này


def is_joint(cfg: dict[str, Any]) -> bool:
    """`finetune.mode == "joint"`: CNN cũng được cập nhật (C7); mặc định `frozen` (C6)."""
    mode = str(cfg["finetune"].get("mode", FINETUNE_DEFAULTS["mode"]))
    if mode not in ("frozen", "joint"):
        raise ValueError(f"finetune.mode = {mode}, cần frozen hoặc joint.")
    return mode == "joint"


def ft_condition(cfg: dict[str, Any]) -> str:
    """Tên điều kiện của mô hình fine-tune trong kết quả (C6 hoặc C7)."""
    return str(cfg["finetune"].get("condition", FINETUNE_DEFAULTS["condition"]))


def den_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Mục cấu hình bộ khử nhiễu: `denoiser` (tổng quát) hoặc `unet` (config thí điểm cũ)."""
    d = cfg.get("denoiser") or cfg.get("unet")
    if d is None:
        raise KeyError("Config cần mục `denoiser` (hoặc `unet`).")
    return d


def denoise_loss_kind(cfg: dict[str, Any]) -> str:
    """`finetune.denoise_loss`: `mse` (mặc định, thí điểm) hoặc `mp` (loss gốc MP-ECGNet + balancer)."""
    kind = str(cfg["finetune"].get("denoise_loss") or "mse")
    if kind not in ("mse", "mp"):
        raise ValueError(f"finetune.denoise_loss = {kind}, cần mse hoặc mp.")
    return kind


AMP_DTYPES = {None: None, "fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def amp_dtype(name: str | None) -> torch.dtype | None:
    """`null`/`fp32` -> None (fp32), `fp16`, `bf16`."""
    if name not in AMP_DTYPES:
        raise ValueError(f"amp = {name}, cần null, fp32, fp16 hoặc bf16.")
    return AMP_DTYPES[name]


@contextlib.contextmanager
def amp_mode(model: nn.Module, dtype: torch.dtype | None):
    """Tạm đặt `model.amp_dtype` (MP-ECGNet: autocast phần mạng, STFT/iSTFT fp32). Mô hình không hỗ trợ: chỉ nhận fp32."""
    if not hasattr(model, "amp_dtype"):
        if dtype is not None:
            raise ValueError(f"{type(model).__name__} không hỗ trợ mixed precision (amp_dtype).")
        yield
        return
    old = model.amp_dtype
    model.amp_dtype = dtype
    try:
        yield
    finally:
        model.amp_dtype = old


# --------------------------------------------------------------------------- độ trung thành biên độ QRS
def qrs_ptp(signals: np.ndarray, sample_idx: np.ndarray, rel: np.ndarray, half: int) -> np.ndarray:
    """Biên độ đỉnh-đỉnh (mV) trong cửa sổ `rel ± half` mẫu của từng nhịp, `signals (M, L)`."""
    win = signals[sample_idx[:, None], rel[:, None] + np.arange(-half, half + 1)[None, :]]
    return win.max(axis=1) - win.min(axis=1)


def qrs_log2_ratio(clean: np.ndarray, out: np.ndarray, sample_idx: np.ndarray, rel: np.ndarray, half: int,
                   min_clean_ptp: float) -> np.ndarray:
    """`log2(ptp(out) / ptp(clean))` theo nhịp; NaN nếu QRS sạch quá nhỏ (< `min_clean_ptp` mV) để tránh chia gần 0."""
    ref = qrs_ptp(clean, sample_idx, rel, half)
    got = qrs_ptp(out, sample_idx, rel, half)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.log2(np.maximum(got, _EPS) / ref)
    return np.where(ref >= min_clean_ptp, r, np.nan)


def qrs_hist(log2_ratio: np.ndarray, y: np.ndarray, k: int, edges: np.ndarray) -> np.ndarray:
    """Histogram `(K, n_bins)` của log2 tỉ lệ theo lớp; giá trị ngoài dải dồn vào bin biên, NaN bị bỏ."""
    ok = np.isfinite(log2_ratio)
    v = np.clip(log2_ratio[ok], edges[0], np.nextafter(edges[-1], edges[0]))
    b = np.searchsorted(edges, v, side="right") - 1
    return np.bincount(y[ok] * (len(edges) - 1) + b, minlength=k * (len(edges) - 1)).reshape(k, len(edges) - 1)


def hist_quantiles(hist: np.ndarray, edges: np.ndarray, qs: tuple[float, ...] = (0.25, 0.5, 0.75)) -> list[float]:
    """Phân vị từ histogram (nội suy tuyến tính trong bin); histogram rỗng -> NaN."""
    n = hist.sum()
    if n == 0:
        return [float("nan")] * len(qs)
    cdf = np.concatenate([[0.0], np.cumsum(hist)]) / n
    return [float(np.interp(q, cdf, edges)) for q in qs]


def qrs_edges(qcfg: dict[str, Any]) -> np.ndarray:
    lim = float(qcfg["log2_range"])
    return np.linspace(-lim, lim, int(qcfg["bins"]) + 1)


def qrs_table(hists: dict[str, np.ndarray], classes: list[str], noises: list[str], edges: np.ndarray) -> pd.DataFrame:
    """Tỉ lệ biên độ QRS (lọc / sạch): trung vị và IQR theo (điều kiện, lớp, loại nhiễu | gộp), gộp SNR và seed.

    `hists[c]` có dạng `(slot seed, noise, snr, K, bins)`.
    """
    rows = []
    for c, h in hists.items():
        for ni, noise in [(None, ALL), *enumerate(noises)]:
            sub = h if ni is None else h[:, [ni]]
            for k, cl in enumerate(classes):
                hk = sub[..., k, :].reshape(-1, h.shape[-1]).sum(axis=0)
                q1, med, q3 = hist_quantiles(hk, edges)
                rows.append({"condition": c, "class": cl, "noise": noise, "n_beats": int(hk.sum()),
                             "ratio_median": 2.0 ** med, "ratio_q25": 2.0 ** q1, "ratio_q75": 2.0 ** q3})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- phần khả vi
def cut_beats_torch(signals: torch.Tensor, sample_idx: torch.Tensor, rel: torch.Tensor, before: int, after: int) -> torch.Tensor:
    """Bản torch khả vi của `cut_beats`: cắt `(n, before + after)` từ `signals (M, L)` rồi z-score từng nhịp.

    Indexing nâng cao giữ gradient về `signals`. Độ lệch chuẩn quần thể (ddof 0) chặn dưới `_EPS` như bản numpy;
    chặn trên phương sai (`clamp_min(_EPS**2)`) để nhịp phẳng không sinh NaN khi lan truyền ngược.
    """
    offs = torch.arange(-before, after, device=signals.device)
    x = signals[sample_idx[:, None], rel[:, None] + offs[None, :]]
    mean = x.mean(dim=1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=1, keepdim=True)
    return (x - mean) / torch.sqrt(var.clamp_min(_EPS ** 2))


def freeze_classifier(model: nn.Module) -> nn.Module:
    """Đóng băng bộ phân loại: không nhận gradient, chế độ eval (dropout tắt, BN dùng thống kê đã học)."""
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()


def set_denoiser_train_mode(model: nn.Module, freeze_bn_stats: bool) -> None:
    """`train()` cho U-Net, rồi đưa các lớp BatchNorm về eval để running mean/var không đổi (gamma/beta vẫn học)."""
    model.train()
    if freeze_bn_stats:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()


def setup_models(base_unet: nn.Module, clf_model: nn.Module, fcfg: dict[str, Any], joint: bool,
                 device: torch.device) -> tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    """`(U-Net, CNN, Adam)` cho fine-tune. U-Net luôn là bản sao học được của `base_unet`.

    frozen: CNN chính là `clf_model` (đã đóng băng), optimizer chỉ có U-Net (giống hệt thí điểm C6).
    joint: CNN là bản sao học được của `clf_model` (bản gốc không đổi); hai nhóm tham số, CNN dùng `lr_classifier`
    (null = `lr`) và `weight_decay_classifier` (null = `weight_decay`).
    """
    unet = copy.deepcopy(base_unet).to(device)
    for p in unet.parameters():
        p.requires_grad_(True)
    lr, wd = float(fcfg["lr"]), float(fcfg["weight_decay"])
    if not joint:
        return unet, clf_model, torch.optim.Adam(unet.parameters(), lr=lr, weight_decay=wd)
    model = copy.deepcopy(clf_model).to(device)
    for p in model.parameters():
        p.requires_grad_(True)
    lr_c = float(fcfg.get("lr_classifier") or lr)
    wd_c = wd if fcfg.get("weight_decay_classifier") is None else float(fcfg["weight_decay_classifier"])
    opt = torch.optim.Adam([{"params": list(unet.parameters())},
                            {"params": list(model.parameters()), "lr": lr_c, "weight_decay": wd_c}], lr=lr, weight_decay=wd)
    return unet, model, opt


def set_train_modes(unet: nn.Module, clf_model: nn.Module, freeze_bn_stats: bool, joint: bool) -> None:
    """Chế độ khi huấn luyện: U-Net train (BN cố định nếu `freeze_bn_stats`); CNN train (BN cập nhật, dropout bật) nếu joint,
    ngược lại giữ eval (đóng băng)."""
    set_denoiser_train_mode(unet, freeze_bn_stats)
    if joint:
        clf_model.train()
    else:
        clf_model.eval()


def task_aware_loss(unet: nn.Module, clf: nn.Module, x: torch.Tensor, y: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
                    beat_seg: torch.Tensor, beat_rel: torch.Tensor, rr: torch.Tensor, labels: torch.Tensor, lam: float,
                    ce: nn.Module, before: int, after: int) -> tuple[torch.Tensor, float, float]:
    """`(loss, mse, ce)` cho một batch đoạn.

    Args:
        x, y: đoạn nhiễu / sạch đã min-max theo tín hiệu nhiễu (`noisy_ref`), `(B, L)`.
        lo, hi: min/max của tín hiệu nhiễu `(B, 1)`, để đưa đầu ra về mV trước khi cắt nhịp như `NoisyRefFilter`.
        beat_seg, beat_rel: vị trí đoạn trong batch và vị trí R trong đoạn của từng nhịp.
        rr, labels: RR đã chuẩn hóa theo C0 và nhãn 0..K-1.
        lam: hệ số CE. `lam == 0`: loss đúng bằng MSE; CE chỉ tính để ghi log, không có gradient.
    """
    out = unet(x[:, None])[:, 0]
    mse = torch.mean((out - y) ** 2)
    if len(labels) == 0:
        return mse, float(mse), float("nan")
    with torch.set_grad_enabled(lam != 0 and torch.is_grad_enabled()):
        out_mv = out * (hi - lo).clamp_min(_EPS) + lo
        beats = cut_beats_torch(out_mv, beat_seg, beat_rel, before, after)
        ce_val = ce(clf(beats[:, None], rr), labels)
    loss = mse + lam * ce_val if lam != 0 else mse
    return loss, float(mse), float(ce_val)


class TaskObjective:
    """Loss khử nhiễu + lambda * CE cho một bước, tự lan truyền ngược (để dùng được balancer của MP-ECGNet).

    `kind = "mse"`: đúng `task_aware_loss` của thí điểm, `loss.backward()`.
    `kind = "mp"`: các loss gốc MP-ECGNet (`mp_losses` trên thang noisy_ref) + CE là một thành phần của `Balancer` với trọng
    số `lambda * sum(trọng số khử nhiễu)`; balancer tính gradient lên (biên độ, pha) đầu ra decoder rồi lan vào mô hình. CE
    đi qua iSTFT -> mV -> cắt nhịp khả vi -> CNN. Chế độ joint: CNN nhận `lambda * dCE/dθ` (Adam bất biến với hệ số chung).
    `lambda = 0`: CE chỉ ghi log, gradient đúng bằng huấn luyện gốc.

    Args:
        mp_cfg: `train.mp_loss` của denoise_config (`weights`, `balancer`); chỉ dùng khi `kind = "mp"`.
        balancer_state: trạng thái EMA của balancer trong checkpoint thuần (`criterion_state["balancer"]`), hoặc None.
        scaler: `torch.amp.GradScaler` khi huấn luyện fp16, ngược lại None.
    """

    def __init__(self, kind: str, lam: float, ce: nn.Module, before: int, after: int, mp_cfg: dict[str, Any] | None = None,
                 balancer_state: dict[str, Any] | None = None, scaler: Any = None):
        self.kind, self.lam, self.ce, self.before, self.after, self.scaler = kind, float(lam), ce, before, after, scaler
        self.balancer: Balancer | None = None
        if kind == "mp":
            mp_cfg = mp_cfg or {}
            w = {k: float(v) for k, v in (mp_cfg.get("weights") or {}).items() if float(v) > 0}
            if not w:
                raise ValueError("finetune.denoise_loss = mp cần train.mp_loss.weights trong denoise_config.")
            self.den_weights = w
            bcfg = dict(mp_cfg.get("balancer") or {})
            if not bcfg.pop("enabled", True):
                raise ValueError("denoise_loss = mp giả định balancer bật như khi huấn luyện MP-ECGNet.")
            weights = {**w, **({"ce": self.lam * sum(w.values())} if self.lam != 0 else {})}
            self.balancer = Balancer(weights, **bcfg)
            if balancer_state:
                st = {k: {n: v for n, v in balancer_state[k].items() if n in w} for k in ("ema_total", "ema_count")}
                self.balancer.load_state_dict(st)
        elif kind != "mse":
            raise ValueError(kind)

    def state_dict(self) -> dict[str, Any]:
        return {"balancer": self.balancer.state_dict() if self.balancer else None,
                "scaler": self.scaler.state_dict() if self.scaler is not None else None}

    def load_state_dict(self, st: dict[str, Any] | None) -> None:
        if not st:
            return
        if self.balancer is not None and st.get("balancer"):
            self.balancer.load_state_dict(st["balancer"])
        if self.scaler is not None and st.get("scaler"):
            self.scaler.load_state_dict(st["scaler"])

    def _gs(self) -> float:
        return float(self.scaler.get_scale()) if self.scaler is not None else 1.0

    def backward(self, unet: nn.Module, clf: nn.Module, clf_trainable: bool, x: torch.Tensor, y: torch.Tensor,
                 lo: torch.Tensor, hi: torch.Tensor, beat_seg: torch.Tensor, beat_rel: torch.Tensor, rr: torch.Tensor,
                 labels: torch.Tensor) -> tuple[float, float, float]:
        """Forward + backward một batch đoạn `(B, L)` (thang noisy_ref). Trả về `(loss, khử nhiễu, CE)` để ghi log."""
        if self.kind == "mse":
            loss, mse, ce_v = task_aware_loss(unet, clf, x, y, lo, hi, beat_seg, beat_rel, rr, labels, self.lam, self.ce,
                                              self.before, self.after)
            (self.scaler.scale(loss) if self.scaler is not None else loss).backward()
            return float(loss), mse, ce_v
        if self.scaler is not None:
            # balancer tự lan truyền ngược (không qua scaler.scale(loss)): khởi tạo hệ số của GradScaler bằng API công khai,
            # nếu không scaler.step báo "_scale is None" ở bước đầu
            self.scaler.scale(torch.ones((), device=x.device))
        out = unet.enhance(x)
        losses = mp_losses(out, y, unet.stft_cfg, tuple(self.den_weights))
        den = sum(self.den_weights[k] * float(v) for k, v in losses.items())
        ce_v = float("nan")
        if len(labels):
            with torch.set_grad_enabled(self.lam != 0 and torch.is_grad_enabled()):
                out_mv = out["wav"] * (hi - lo).clamp_min(_EPS) + lo
                beats = cut_beats_torch(out_mv, beat_seg, beat_rel, self.before, self.after)
                ce_t = self.ce(clf(beats[:, None], rr), labels)
            ce_v = float(ce_t)
            if self.lam != 0:
                if clf_trainable:
                    params = [p for p in clf.parameters() if p.requires_grad]
                    grads = torch.autograd.grad(ce_t, params, retain_graph=True)
                    for p, g in zip(params, grads):
                        g = g * (self.lam * self._gs())
                        p.grad = g if p.grad is None else p.grad + g
                losses["ce"] = ce_t
        self.balancer.backward(losses, [out["mag"], out["pha"]], backprop_scale=self._gs())
        return den + (self.lam * ce_v if self.lam != 0 and math.isfinite(ce_v) else 0.0), den, ce_v


class BeatIndex:
    """Tra nhanh các nhịp (đã lọc theo bài toán) của một tập đoạn: CSR theo chỉ số đoạn."""

    def __init__(self, seg: np.ndarray, n_seg: int):
        self.order = np.argsort(seg, kind="stable")
        self.counts = np.bincount(seg, minlength=n_seg)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])

    def gather(self, segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(chỉ số nhịp, vị trí đoạn trong segs)` của mọi nhịp thuộc `segs` (theo thứ tự segs)."""
        if len(segs) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        beats = np.concatenate([self.order[self.offsets[s]:self.offsets[s + 1]] for s in segs])
        return beats.astype(np.int64), np.repeat(np.arange(len(segs)), self.counts[segs]).astype(np.int64)


# --------------------------------------------------------------------------- dữ liệu
@dataclass
class TaskData:
    """Mọi thứ dùng chung: dữ liệu Dataset IV, bảng nhịp, bài toán, cửa sổ nhịp."""

    data: Dataset4Data
    tables: dict[str, dict[str, np.ndarray]]
    classes: list[str]
    before: int
    after: int
    masks: dict[str, tuple[np.ndarray, np.ndarray]]  # phần -> (mask nhịp thuộc bài toán, nhãn 0..K-1)
    splits: Any
    dcfg: dict[str, Any]


def check_no_ds2(td: TaskData) -> None:
    """Ném lỗi nếu đoạn hoặc nhịp train/val chứa bản ghi DS2 hay máy tạo nhịp (ngoài `check_tables`)."""
    bad = set(td.splits.ds2) | set(td.splits.paced)
    for part in ("train", "val"):
        recs = set(td.data.records(part).tolist()) | set(td.tables[part]["record"].tolist())
        if recs & bad:
            raise ValueError(f"Phần {part} chứa bản ghi DS2/máy tạo nhịp: {sorted(recs & bad)}")


def prepare(cfg: dict[str, Any]) -> TaskData:
    """Dựng Dataset IV và bảng nhịp như `ds1ds2_cnn.run`, kiểm tra inter-patient."""
    ccfg = cfg["_classify"]
    dcfg = load_experiment_config(ccfg["denoise_config"], [], debug=False)
    if dcfg["dataset"]["normalization"] != "noisy_ref":
        raise ValueError("Cần config khử nhiễu noisy_ref.")
    if cfg["_debug"]:
        dcfg["_debug"] = True
        dcfg.setdefault("debug", {})["max_segments"] = int(cfg["debug"]["max_segments"])
    mitdb_dir, _, fs = data_dirs(dcfg)
    data = build_data(dcfg)
    if not isinstance(data, Dataset4Data):
        raise TypeError("Thí nghiệm này chỉ chạy trên Dataset IV.")
    splits = load_splits(dcfg["splits_config"])
    ann = load_all_annotations(mitdb_dir, sorted({int(r) for r in data.segments.record}))
    before, after = int(ccfg["beats"]["before"]), int(ccfg["beats"]["after"])
    seg_len = data.segments.clean.shape[-1]
    tables = {}
    for part in PARTS:
        rec, start = data.segments.record[data.split[part]], data.segments.start[data.split[part]]
        tables[part] = build_table(rec, start, ann, seg_len, before, after, fs, int(ccfg["rr"]["local_window"]))
    check_tables(tables, splits.ds1_train, splits.ds1_val, splits.ds2, splits.paced)
    classes = list(ccfg["tasks"][cfg["task"]])
    masks = {p: task_mask(tables[p]["y"], classes) for p in PARTS}
    td = TaskData(data, tables, classes, before, after, masks, splits, dcfg)
    check_no_ds2(td)
    return td


@dataclass
class ValPack:
    """DS1_val nhiễu cố định (như `prepare_train_val` của C2) và nhịp của bài toán."""

    clean: np.ndarray
    noisy: np.ndarray
    sample: np.ndarray   # chỉ số mẫu val của từng nhịp
    rel: np.ndarray
    rr_raw: np.ndarray
    y: np.ndarray


def make_val_pack(td: TaskData, one_noise: bool = False) -> ValPack:
    """Tập val nhiễu cố định (`fixed_set("val")`, SNR theo `snr_val`, vùng 70 % đầu NSTDB) và nhịp N/S/V tương ứng.

    `one_noise=True`: mỗi đoạn val chỉ giữ MỘT loại nhiễu, luân phiên theo chỉ số đoạn (`seg % số loại nhiễu`), tất định;
    mọi nhịp val vẫn có mặt đúng một lần, số mẫu giảm theo số loại nhiễu (val nhanh hơn cho bộ lọc nặng).
    """
    val = td.data.fixed_set("val")
    if one_noise:
        types = list(td.data.noise_types)
        want = np.array(types)[val.seg % len(types)]
        keep = np.flatnonzero(val.noise_type == want)
        val = type(val)(val.clean[keep], val.noisy[keep], val.noise_type[keep], val.snr[keep], val.seg[keep])
    table = td.tables["val"]
    samples, beats = expand_samples(val.seg, table["seg"])
    mask, _ = task_mask(table["y"][beats], td.classes)
    beats, samples = beats[mask], samples[mask]
    _, y = task_mask(table["y"][beats], td.classes)
    return ValPack(val.clean, val.noisy, samples, table["rel"][beats], table["rr"][beats], y)


# --------------------------------------------------------------------------- C0
def train_c0(cfg: dict[str, Any], td: TaskData, ckpt_dir: Path, device: torch.device, writer: Any) -> tuple[dict[int, dict], pd.DataFrame]:
    """CNN sóng + RR trên nhịp SẠCH DS1_train, chọn epoch theo DS1_val sạch. Có checkpoint thì nạp lại."""
    ccfg = cfg["_classify"]
    tcfg = dict(ccfg["train"])
    if cfg["_debug"]:
        tcfg["max_epochs"] = int(cfg["debug"]["c0_max_epochs"])
    k = len(td.classes)
    tr, va = td.tables["train"], td.tables["val"]
    (tr_mask, y_tr), (va_mask, y_va) = td.masks["train"], td.masks["val"]
    rr_mean, rr_std = _standardizer(tr["rr"][tr_mask])
    rr_tr, rr_va = (tr["rr"][tr_mask] - rr_mean) / rr_std, (va["rr"][va_mask] - rr_mean) / rr_std
    wave_tr = cut_beats(td.data.clean("train"), tr["seg"][tr_mask], tr["rel"][tr_mask], td.before, td.after)
    wave_va = cut_beats(td.data.clean("val"), va["seg"][va_mask], va["rel"][va_mask], td.before, td.after)
    factory = make_factory(cfg["input"], k, ccfg["model"], ccfg["rr"])
    out, rows = {}, []
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for seed in cfg["_seeds"]:
        path = ckpt_dir / f"c0_seed{seed}.pt"
        if path.exists():
            ck = torch.load(path, map_location=device, weights_only=False)
            model = factory().to(device)
            model.load_state_dict(ck["state_dict"])
            info = ck["info"]
            print(f"Dùng C0 đã có: {path.name}", flush=True)
        else:
            def on_epoch(epoch: int, loss: float, f1: float, seed: int = seed) -> None:
                if writer is not None:
                    writer.add_scalar(f"c0/seed{seed}/train_loss", loss, epoch)
                    writer.add_scalar(f"c0/seed{seed}/val_macro_f1", f1, epoch)
            model, info = fit_classifier(factory, lambda e: wave_tr, rr_tr, y_tr, (wave_va, rr_va), y_va, k, tcfg, seed, device,
                                         on_epoch)
            tmp = path.with_name(path.name + ".tmp")
            torch.save({"state_dict": model.state_dict(), "info": info, "rr_mean": rr_mean, "rr_std": rr_std,
                        "classes": td.classes, "input": cfg["input"]}, tmp)
            tmp.replace(path)
            print(f"C0 seed {seed}: epoch tốt nhất {info['best_epoch']}/{info['epochs_run']}, val sạch macro-F1 "
                  f"{info['best_val_macro_f1']:.4f}, {info['train_time_s']:.0f} s", flush=True)
        out[seed] = {"model": freeze_classifier(model), "rr_mean": rr_mean, "rr_std": rr_std}
        rows.append({"seed": seed, **info})
    return out, pd.DataFrame(rows)


# --------------------------------------------------------------------------- U-Net
class LoadedFilter(NoisyRefFilter):
    """`NoisyRefFilter` với mô hình đã có trong bộ nhớ (U-Net sau fine-tune); `__call__` giữ nguyên (mV -> mV)."""

    def __init__(self, model: nn.Module, device: torch.device, batch_size: int, name: str):  # noqa: D107
        self.model, self.device, self.batch_size, self.name = model.eval(), device, batch_size, name
        self.digest, self.trained_dataset, self.completed = "in_memory", {}, True


def load_base_unet(cfg: dict[str, Any], device: torch.device) -> NoisyRefFilter:
    """Bộ khử nhiễu thuần (C4: U-Net hoặc MP-ECGNet), kiểm tra noisy_ref/Dataset IV và sha256 (12 ký tự đầu)."""
    ucfg = den_cfg(cfg)
    f = NoisyRefFilter(ucfg["checkpoint"], ucfg["model"], device, int(ucfg["batch_size"]), name="C4")
    want = ucfg.get("sha256_prefix")
    if want and not (f.digest.startswith(str(want)) or str(want).startswith(f.digest)):
        raise ValueError(f"sha256 checkpoint bộ khử nhiễu {f.digest} khác {want} trong config. Dừng.")
    if f.completed is False:
        raise ValueError("Checkpoint bộ khử nhiễu có completed = False (huấn luyện chưa xong). Dừng.")
    return f


def infer_amp(cfg: dict[str, Any]) -> torch.dtype | None:
    """Độ chính xác khi suy luận bộ khử nhiễu (val, DS2): `denoiser.infer_amp`, mặc định fp32."""
    return amp_dtype(den_cfg(cfg).get("infer_amp"))


def validate(filt: NoisyRefFilter, clf: dict, vp: ValPack, td: TaskData, device: torch.device, ebs: int,
             amp: torch.dtype | None = None) -> dict[str, float]:
    """Metric DS1_val: macro-F1 N/S/V (CNN đóng băng trên nhịp đã lọc), MSE thang noisy_ref, RMSE mV, Pearson r."""
    with amp_mode(filt.model, amp):
        out = filt(vp.noisy)
    lo, hi = vp.noisy.min(axis=-1, keepdims=True), vp.noisy.max(axis=-1, keepdims=True)
    mse = float(np.mean((apply_minmax(out, lo, hi) - apply_minmax(vp.clean, lo, hi)) ** 2))
    wave = cut_beats(out, vp.sample, vp.rel, td.before, td.after)
    rr = ((vp.rr_raw - clf["rr_mean"]) / clf["rr_std"]).astype(np.float32)
    pred = predict_labels(clf["model"], (wave, rr), device, ebs)
    k = len(td.classes)
    _, _, f = scores_from_confusion(np.bincount(vp.y * k + pred, minlength=k * k).reshape(k, k))
    res = {"val_macro_f1": macro_f1(vp.y, pred, k), "val_mse": mse, "val_rmse": float(np.sqrt(mse)),
           "val_rmse_mv": float(rmse(vp.clean, out).mean()), "val_pearson": float(pearson_r(vp.clean, out).mean())}
    res.update({f"val_f1_{c}": float(f[i]) for i, c in enumerate(td.classes)})
    return res


@dataclass
class TrainPack:
    """Nhịp N/S/V của DS1_train theo đoạn, RR chuẩn hóa theo C0, trọng số CE."""

    index: BeatIndex
    rel: np.ndarray
    rr_raw: np.ndarray
    y: np.ndarray
    seg_weight: np.ndarray  # xác suất rút đoạn (đều nếu oversample_sv = 1)
    ce_weight: np.ndarray


def make_train_pack(td: TaskData, oversample_sv: float) -> TrainPack:
    """Bảng nhịp train của bài toán và trọng số rút đoạn (đoạn có nhịp không phải N nhân `oversample_sv`)."""
    tr = td.tables["train"]
    mask, y = td.masks["train"]
    n_seg = len(td.data.split["train"])
    seg = tr["seg"][mask]
    has_minor = np.zeros(n_seg, dtype=bool)
    has_minor[seg[y > 0]] = True
    w = np.where(has_minor, float(oversample_sv), 1.0)
    return TrainPack(BeatIndex(seg, n_seg), tr["rel"][mask], tr["rr"][mask], y, w / w.sum(),
                     class_weights(y, len(td.classes)))


def epoch_order(rng: np.random.Generator, pack: TrainPack) -> np.ndarray:
    """Thứ tự đoạn một epoch: hoán vị (không cân bằng) hoặc rút có hoàn lại theo trọng số."""
    n = len(pack.seg_weight)
    if np.allclose(pack.seg_weight, 1.0 / n):
        return rng.permutation(n)
    return rng.choice(n, size=n, replace=True, p=pack.seg_weight)


def make_objective(cfg: dict[str, Any], lam: float, ce: nn.Module, td: TaskData, device: torch.device) -> TaskObjective:
    """`TaskObjective` theo `finetune.denoise_loss` / `finetune.amp`. mp: trọng số + balancer từ `train.mp_loss` của
    denoise_config, EMA khởi tạo từ `criterion_state` của checkpoint thuần nếu `finetune.balancer_init: checkpoint`."""
    fcfg = cfg["finetune"]
    kind = denoise_loss_kind(cfg)
    amp = fcfg.get("amp")
    amp_dtype(amp)  # kiểm tra giá trị
    scaler = torch.amp.GradScaler(device.type) if amp == "fp16" else None
    if kind == "mse":
        return TaskObjective("mse", lam, ce, td.before, td.after, scaler=scaler)
    state = None
    if str(fcfg.get("balancer_init") or "fresh") == "checkpoint":
        ck = torch.load(resolve_path(den_cfg(cfg)["checkpoint"]), map_location="cpu", weights_only=False)
        state = (ck.get("criterion_state") or {}).get("balancer")
        if not state:
            raise ValueError("finetune.balancer_init = checkpoint nhưng checkpoint không có criterion_state.balancer.")
    return TaskObjective("mp", lam, ce, td.before, td.after, td.dcfg["train"].get("mp_loss"), state, scaler)


def fine_tune(cfg: dict[str, Any], td: TaskData, base: NoisyRefFilter, clf: dict, vp: ValPack, pack: TrainPack, lam: float,
              seed: int, path: Path, device: torch.device, writer: Any, deadline: float | None,
              max_epochs: int | None = None, save: bool = True, auto: Any = None,
              validate_fn: Callable[..., dict[str, float]] | None = None) -> dict[str, Any]:
    """Fine-tune một bộ khử nhiễu (U-Net hoặc MP-ECGNet, khởi tạo từ `base`) với `lam`. Chọn epoch theo val macro-F1.

    Chế độ `frozen` (C6): CNN `clf` đóng băng. Chế độ `joint` (C7): một bản sao CNN của `clf` (C0) cũng được tối ưu bằng
    cùng loss (nhóm tham số riêng, lr `finetune.lr_classifier`), ở train mode (BN cập nhật, dropout bật) khi huấn luyện;
    `clf` gốc không bị đổi. Epoch được chọn lưu cả cặp (bộ khử nhiễu, CNN). Loss: `TaskObjective` (`finetune.denoise_loss`).

    Ghi `<path>` (best, kèm định dạng checkpoint noisy_ref/dataset4 để dùng lại qua `NoisyRefFilter`) và `<path>_last.pt`
    mỗi epoch để chạy tiếp. Nhiễu epoch e: `default_rng([noise_seed, seed, e])`, nên lambda khác nhau cùng seed thấy cùng
    nhiễu và thứ tự đoạn (đối chứng ghép cặp). `finetune.steps_per_epoch`: chỉ lấy chừng ấy bước đầu của thứ tự ngẫu nhiên
    (tập con khác nhau mỗi epoch). Hết giờ: ghi trạng thái rồi ném `TimeLimitReached`.

    R-peak tự động (`src.pipeline.task_aware_auto`): `auto` cung cấp nhiễu train + bảng nhịp phát hiện trên đầu ra bộ khử nhiễu
    hiện tại (`auto.initial_pack`, `auto.epoch_data`), `validate_fn` thay `validate`. Cả hai None: đúng luồng annotation cũ.
    """
    fcfg = cfg["finetune"]
    joint = is_joint(cfg)
    n_epochs = int(max_epochs or fcfg["max_epochs"])
    bs, ebs = int(fcfg["batch_size"]), int(den_cfg(cfg)["batch_size"])
    last_path = path.with_name(path.stem + "_last.pt")
    tag = f"ft{'_joint' if joint else ''}/lam{lam:g}_seed{seed}"
    t_amp, v_amp = amp_dtype(fcfg.get("amp")), infer_amp(cfg)
    set_seed(seed)
    vfn = validate_fn or validate
    if auto is not None:
        pack = auto.initial_pack(seed, base)
    unet, model, opt = setup_models(base.model, clf["model"], fcfg, joint, device)
    cur = {**clf, "model": model}  # CNN dùng khi huấn luyện và validate (C0 đóng băng, hoặc bản sao đang học)
    trainable = [p for p in [*unet.parameters(), *model.parameters()] if p.requires_grad]
    ce = nn.CrossEntropyLoss(weight=torch.as_tensor(pack.ce_weight, dtype=torch.float32, device=device))
    obj = make_objective(cfg, lam, ce, td, device)
    rr_all = torch.as_tensor(((pack.rr_raw - clf["rr_mean"]) / clf["rr_std"]).astype(np.float32))
    y_all, rel_all = torch.as_tensor(pack.y), torch.as_tensor(pack.rel)
    filt = LoadedFilter(unet, device, ebs, f"lam{lam:g}")
    history: list[dict[str, Any]] = []
    start, best = 1, None
    if save and last_path.exists():
        st = torch.load(last_path, map_location=device, weights_only=False)
        unet.load_state_dict(st["model"])
        if joint:
            model.load_state_dict(st["classifier"])
        opt.load_state_dict(st["optimizer"])
        obj.load_state_dict(st.get("objective"))
        history, best, start = st["history"], st["best"], st["epoch"] + 1
        print(f"[{tag}] chạy tiếp từ epoch {st['epoch']} <- {last_path.name}", flush=True)
    if best is None:
        row = {"epoch": 0, **vfn(filt, cur, vp, td, device, ebs, v_amp)}
        history.append(row)
        best = {"epoch": 0, "val_macro_f1": row["val_macro_f1"] if fcfg["select_include_init"] else -1.0,
                "state": copy.deepcopy(unet.state_dict()), "metrics": row,
                "clf_state": copy.deepcopy(model.state_dict()) if joint else None}
        print(f"[{tag}] epoch 0 (bộ khử nhiễu thuần{' + C0' if joint else ''}): val macro-F1 {row['val_macro_f1']:.4f}, "
              f"RMSE {row['val_rmse']:.4f}, r {row['val_pearson']:.3f}", flush=True)
    caps = [int(v) for v in (fcfg.get("max_steps_per_epoch"), fcfg.get("steps_per_epoch")) if v]
    max_steps = min(caps) if caps else None
    for epoch in range(start, n_epochs + 1):
        if deadline is not None and history:
            last_t = float(history[-1].get("epoch_time_s", 0.0))
            if time.time() + 1.2 * last_t > deadline:
                raise TimeLimitReached(f"[{tag}] hết giờ trước epoch {epoch}; trạng thái ở {last_path.name}.")
        te = time.perf_counter()
        rng = np.random.default_rng([int(fcfg["noise_seed"]), seed, epoch])
        if auto is None:
            clean, noisy = td.data.train_epoch(rng)
        else:
            clean, noisy, new_pack = auto.epoch_data(seed, epoch, filt)
            if new_pack is not pack:  # bảng nhịp mới (làm mới đỉnh): dựng lại tensor nhịp
                pack = new_pack
                rr_all = torch.as_tensor(((pack.rr_raw - clf["rr_mean"]) / clf["rr_std"]).astype(np.float32))
                y_all, rel_all = torch.as_tensor(pack.y), torch.as_tensor(pack.rel)
        x, yt, lo, hi = normalize_pair(clean, noisy, "noisy_ref")
        order = epoch_order(rng, pack)
        del clean, noisy
        set_train_modes(unet, model, bool(fcfg["freeze_bn_stats"]), joint)
        sums = {"loss": 0.0, "mse": 0.0, "ce": 0.0}
        n_seen = n_ce = steps = 0
        t_steps = 0.0
        with amp_mode(unet, t_amp):
            for i in range(0, len(order), bs):
                sel = order[i:i + bs]
                beats, local = pack.index.gather(sel)
                ts = time.perf_counter()
                to = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
                opt.zero_grad(set_to_none=True)
                loss_v, mse_v, ce_v = obj.backward(
                    unet, model, joint, to(x[sel]), to(yt[sel]), to(lo[sel]), to(hi[sel]),
                    torch.as_tensor(local, device=device), rel_all[beats].to(device), rr_all[beats].to(device),
                    y_all[beats].to(device))
                if obj.scaler is not None:
                    if fcfg.get("grad_clip"):
                        obj.scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(trainable, float(fcfg["grad_clip"]))
                    obj.scaler.step(opt)
                    obj.scaler.update()
                else:
                    if fcfg.get("grad_clip"):
                        torch.nn.utils.clip_grad_norm_(trainable, float(fcfg["grad_clip"]))
                    opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_steps += time.perf_counter() - ts
                sums["loss"] += loss_v * len(sel)
                sums["mse"] += mse_v * len(sel)
                if len(beats):
                    sums["ce"] += ce_v * len(beats)
                    n_ce += len(beats)
                n_seen += len(sel)
                steps += 1
                if max_steps and steps >= max_steps:
                    break
        del x, yt
        tv = time.perf_counter()
        row = {"epoch": epoch, "train_loss": sums["loss"] / max(n_seen, 1), "train_mse": sums["mse"] / max(n_seen, 1),
               "train_ce": sums["ce"] / max(n_ce, 1), **vfn(filt, cur, vp, td, device, ebs, v_amp)}
        row.update(steps=steps, step_time_s=t_steps / max(steps, 1), val_time_s=time.perf_counter() - tv,
                   epoch_time_s=time.perf_counter() - te)
        if obj.balancer is not None:
            row.update({f"bal_{k}": v for k, v in obj.balancer.metrics.items()})
        history.append(row)
        improved = row["val_macro_f1"] > best["val_macro_f1"]
        if improved:
            best = {"epoch": epoch, "val_macro_f1": row["val_macro_f1"], "state": copy.deepcopy(unet.state_dict()), "metrics": row,
                    "clf_state": copy.deepcopy(model.state_dict()) if joint else None}
        if writer is not None:
            for key in ("train_loss", "train_mse", "train_ce", "val_macro_f1", "val_rmse", "val_pearson", "val_f1_S", "val_f1_V"):
                if key in row:
                    writer.add_scalar(f"{tag}/{key}", row[key], epoch)
        print(f"[{tag}] epoch {epoch:2d} loss {row['train_loss']:.5f} ({obj.kind} {row['train_mse']:.5f}, ce {row['train_ce']:.4f}) "
              f"| val macro-F1 {row['val_macro_f1']:.4f} F1 V {row.get('val_f1_V', float('nan')):.3f} RMSE {row['val_rmse']:.4f} "
              f"r {row['val_pearson']:.3f} | {row['epoch_time_s']:.1f} s ({steps} bước, {row['step_time_s'] * 1000:.0f} ms/bước, "
              f"val {row['val_time_s']:.1f} s)" + (" *" if improved else ""), flush=True)
        if save:
            tmp = last_path.with_name(last_path.name + ".tmp")
            torch.save({"model": unet.state_dict(), "optimizer": opt.state_dict(), "history": history, "best": best,
                        "epoch": epoch, "objective": obj.state_dict(),
                        **({"classifier": model.state_dict()} if joint else {})}, tmp)
            tmp.replace(last_path)
        patience = fcfg.get("patience")
        if patience and epoch - best["epoch"] >= int(patience):
            break
    info = {"lambda": lam, "seed": seed, "mode": "joint" if joint else "frozen", "denoise_loss": obj.kind,
            "best_epoch": best["epoch"], "epochs_run": len(history) - 1,
            **{f"best_{k}": v for k, v in best["metrics"].items() if k.startswith("val_")},
            "init_val_macro_f1": history[0]["val_macro_f1"], "init_val_rmse": history[0]["val_rmse"],
            "init_val_pearson": history[0]["val_pearson"],
            "train_time_s": float(sum(h.get("epoch_time_s", 0.0) for h in history))}
    if save:
        ck0 = torch.load(resolve_path(den_cfg(cfg)["checkpoint"]), map_location="cpu", weights_only=False)
        tmp = path.with_name(path.name + ".tmp")
        extra = {"classifier_state_dict": best["clf_state"], "classifier_rr_mean": clf["rr_mean"],
                 "classifier_rr_std": clf["rr_std"], "classes": td.classes} if joint else {}
        torch.save({"state_dict": best["state"], "model_cfg": ck0["model_cfg"], "normalization": "noisy_ref",
                    "config": ck0.get("config", {}), "completed": True, "base_checkpoint_sha256_12": base.digest,
                    "task_aware": info, "history": history, **extra}, tmp)
        tmp.replace(path)
    unet.load_state_dict(best["state"])
    info["history"] = history
    info["filter"] = LoadedFilter(unet, device, ebs, f"lam{lam:g}_seed{seed}")
    if joint:
        model.load_state_dict(best["clf_state"])
        info["clf"] = {**clf, "model": freeze_classifier(model)}
    return info


def load_finetuned(path: Path, base: NoisyRefFilter, device: torch.device, ebs: int, clf: dict | None = None,
                   unet_only: bool = False) -> dict[str, Any]:
    """Nạp kết quả fine-tune đã xong từ checkpoint best. Checkpoint joint: cần `clf` (C0 cùng seed) làm khung CNN.

    `unet_only=True`: chỉ nạp U-Net (bỏ qua CNN của checkpoint joint), ví dụ để đánh giá riêng tín hiệu lọc.
    """
    ck = torch.load(path, map_location=device, weights_only=False)
    unet = copy.deepcopy(base.model).to(device)
    unet.load_state_dict(ck["state_dict"])
    info = dict(ck["task_aware"])
    info["history"] = ck["history"]
    info["base_sha"] = ck.get("base_checkpoint_sha256_12")
    info["filter"] = LoadedFilter(unet, device, ebs, path.stem)
    if ck.get("classifier_state_dict") is not None and not unet_only:
        if clf is None:
            raise ValueError(f"{path.name} là checkpoint joint: cần CNN khung để nạp bộ phân loại.")
        model = copy.deepcopy(clf["model"]).to(device)
        model.load_state_dict(ck["classifier_state_dict"])
        info["clf"] = {**clf, "model": freeze_classifier(model)}
    return info


def ft_path(ckpt_dir: Path, lam: float, seed: int) -> Path:
    return ckpt_dir / f"ft_lam{lam:g}_seed{seed}.pt"


def control_seeds(cfg: dict[str, Any]) -> list[int]:
    """Seed của đối chứng lambda = 0: `finetune.control_seeds` (null = mọi seed). Một seed: bộ lọc đối chứng dùng chung cho
    mọi seed CNN trên DS2 (như C4); nhiều seed: phải đúng bằng danh sách seed."""
    seeds = list(cfg["_seeds"])
    cs = cfg["finetune"].get("control_seeds")
    if cs is None:
        return seeds
    cs = [int(s) for s in cs]
    if not (len(cs) == 1 and cs[0] in seeds) and cs != seeds:
        raise ValueError(f"finetune.control_seeds = {cs}: cần một seed thuộc {seeds} hoặc đúng {seeds}.")
    return cs


def run_finetunes(cfg: dict[str, Any], td: TaskData, base: NoisyRefFilter, clfs: dict[int, dict], ckpt_dir: Path,
                  device: torch.device, writer: Any, vp: Any = None, pack: Any = None,
                  ft_kwargs: dict[str, Any] | None = None) -> tuple[float, dict[tuple[float, int], dict], pd.DataFrame]:
    """Lưới lambda với `select_seed`, chọn lambda theo DS1_val, chạy lambda đó và đối chứng lambda = 0 cho mọi seed.

    `finetune.control_lambda: null` bỏ đối chứng (C7 dùng lại lambda0 của C6).
    """
    fcfg = cfg["finetune"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if vp is None:  # luồng annotation; R-peak tự động truyền vp/pack/ft_kwargs riêng
        vp = make_val_pack(td, bool(fcfg.get("val_one_noise")))
        pack = make_train_pack(td, float(fcfg["oversample_sv"]))
    print(f"Fine-tune: {len(pack.seg_weight)} đoạn DS1_train, {len(pack.y)} nhịp {'/'.join(td.classes)} "
          f"{np.bincount(pack.y, minlength=len(td.classes)).tolist()}, trọng số CE {np.round(pack.ce_weight, 3).tolist()}; "
          f"val {len(vp.noisy)} mẫu, {len(vp.y)} nhịp {np.bincount(vp.y, minlength=len(td.classes)).tolist()}", flush=True)
    runs: dict[tuple[float, int], dict] = {}

    def get(lam: float, seed: int) -> dict:
        if (lam, seed) not in runs:
            p = ft_path(ckpt_dir, lam, seed)
            if p.exists():
                runs[(lam, seed)] = load_finetuned(p, base, device, int(den_cfg(cfg)["batch_size"]), clfs[seed])
                print(f"Dùng fine-tune đã có: {p.name}", flush=True)
            else:
                runs[(lam, seed)] = fine_tune(cfg, td, base, clfs[seed], vp, pack, lam, seed, p, device, writer, cfg.get("_deadline"),
                                              **(ft_kwargs or {}))
        return runs[(lam, seed)]

    s0 = int(fcfg["select_seed"])
    lambdas = [float(v) for v in cfg["_lambdas"]]
    for lam in lambdas:
        get(lam, s0)
    scores = {lam: runs[(lam, s0)]["best_val_macro_f1"] for lam in lambdas}
    chosen = max(lambdas, key=lambda v: (scores[v], -v))  # hòa thì lấy lambda nhỏ hơn
    sel = {"select_seed": s0, "val_macro_f1": {f"{k:g}": v for k, v in scores.items()}, "chosen_lambda": chosen}
    (ckpt_dir / "lambda_selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"Chọn lambda = {chosen:g} theo DS1_val (seed {s0}): {sel['val_macro_f1']}", flush=True)
    ctrl = fcfg.get("control_lambda")
    ctrl_seeds = control_seeds(cfg)
    for seed in cfg["_seeds"]:
        get(chosen, seed)
        if ctrl is not None and seed in ctrl_seeds:
            get(float(ctrl), seed)
    rows = [{k: v for k, v in r.items() if k not in ("history", "filter", "clf", "base_sha")} for r in runs.values()]
    hist = [{"lambda": lam, "seed": seed, **h} for (lam, seed), r in runs.items() for h in r["history"]]
    frame = pd.DataFrame(rows)
    frame.attrs["history"] = pd.DataFrame(hist)
    frame.attrs["selection"] = sel
    return chosen, runs, frame


# --------------------------------------------------------------------------- DS2
def _counts_template(n_seeds: int, n_noise: int, n_snr: int, n_rec: int, k: int) -> np.ndarray:
    return np.zeros((n_seeds, n_noise, n_snr, n_rec, k, k), dtype=np.int64)


def evaluate_ds2(cfg: dict[str, Any], td: TaskData, clfs: dict[int, dict], filters: dict[str, list[NoisyRefFilter]],
                 record_ids: np.ndarray, device: torch.device, progress: Path | None,
                 cond_clfs: dict[str, list[dict]] | None = None) -> tuple[dict, pd.DataFrame, dict, dict[str, np.ndarray]]:
    """Một lượt qua mọi tổ hợp test (loại nhiễu x SNR): confusion `(seed, noise, snr, rec, K, K)` cho C0, C1 và mọi bộ lọc trong `filters`.

    `filters[c]` có một bộ lọc (dùng chung cho mọi seed CNN, như C4) hoặc một bộ lọc mỗi seed (L0, C6, C7). Mặc định nhịp
    lọc được phân loại bằng CNN C0 cùng seed; `cond_clfs[c]` (mỗi seed một CNN) thay thế cho điều kiện c (C7: CNN học chung).
    Tín hiệu sạch chỉ dùng cho C0 và để đo chất lượng. Nếu có `eval.qrs`: histogram log2 tỉ lệ biên độ QRS (lọc / sạch)
    `(slot seed, noise, snr, K, bins)` cho C1 và mọi bộ lọc.
    """
    test = td.tables["test"]
    mask, y = td.masks["test"]
    k, seeds = len(td.classes), cfg["_seeds"]
    noises, snrs = list(td.data.noise_types), [float(s) for s in td.data.snr_eval]
    rec_index = np.searchsorted(record_ids, test["record"][mask])
    seg, rel = test["seg"][mask], test["rel"][mask]
    ebs = int(cfg["_classify"]["train"]["eval_batch_size"])
    cond_clfs = cond_clfs or {}
    amp = infer_amp(cfg)
    conds = ["C0", "C1", *filters]
    counts = {c: _counts_template(len(seeds), len(noises), len(snrs), len(record_ids), k) for c in conds}
    qcfg = cfg["eval"].get("qrs")
    hists: dict[str, np.ndarray] = {}
    if qcfg:
        edges = qrs_edges(qcfg)
        _, _, fs = data_dirs(td.dcfg)
        half = int(round(float(qcfg["half_window_ms"]) * fs / 1000.0))
        if half > min(td.before, td.after - 1):
            raise ValueError("eval.qrs.half_window_ms vượt cửa sổ nhịp: có thể ra ngoài đoạn.")
        hists = {c: np.zeros((len(filters.get(c, [None])), len(noises), len(snrs), k, len(edges) - 1), dtype=np.int64)
                 for c in ["C1", *filters]}
    quality: list[dict[str, Any]] = []
    finished = np.zeros((len(noises), len(snrs)), dtype=bool)
    if progress is not None and progress.exists():
        with np.load(progress, allow_pickle=False) as z:
            finished = z["finished"]
            for c in conds:
                counts[c][:] = z[c]
            for c in hists:
                hists[c][:] = z[f"qrs__{c}"]
        quality = json.loads(progress.with_suffix(".json").read_text(encoding="utf-8"))

    def classify(beats: np.ndarray, clf: dict) -> np.ndarray:
        rr = ((test["rr"][mask] - clf["rr_mean"]) / clf["rr_std"]).astype(np.float32)
        pred = predict_labels(clf["model"], (beats, rr), device, ebs)
        return confusion_by_record(y, pred, rec_index, len(record_ids), k)

    def clf_for(c: str, j: int) -> dict:
        return cond_clfs[c][j] if c in cond_clfs else clfs[seeds[j]]

    clean_beats = cut_beats(td.data.clean("test"), seg, rel, td.before, td.after)
    c0 = [classify(clean_beats, clfs[s]) for s in seeds]
    ex_cfg = cfg["eval"]["example"]
    example: dict[str, Any] = {}
    t0 = time.perf_counter()
    deadline, last_combo = cfg.get("_deadline"), 0.0
    for ci, chunk in enumerate(td.data.test_chunks()):
        ti, si = divmod(ci, len(snrs))
        noise, snr = noises[ti], snrs[si]
        if str(chunk.noise_type[0]) != noise or float(chunk.snr[0]) != snr:
            raise RuntimeError("Thứ tự tổ hợp test không khớp.")
        want_example = noise == ex_cfg["noise"] and snr == float(ex_cfg["snr"])
        if finished[ti, si] and not want_example:
            continue
        if deadline is not None and progress is not None and time.time() + 1.2 * last_combo > deadline:
            # tiến độ các tổ hợp đã xong nằm trong `progress`; chạy lại thì nạp lại mô hình từ checkpoint và làm tiếp
            raise TimeLimitReached(f"hết giờ khi đánh giá DS2 ({int(finished.sum())}/{finished.size} tổ hợp xong); "
                                   f"tiến độ ở {progress.name}.")
        tc = time.perf_counter()
        outs: dict[str, list[np.ndarray]] = {c: [run_filter(f, chunk.noisy, amp) for f in fl] for c, fl in filters.items()}
        if want_example:
            example = pick_example(cfg, td, chunk, outs)
        if finished[ti, si]:
            continue
        snr_in = snr_db(chunk.clean, chunk.noisy)
        quality.append({"condition": "C1", "seed": -1, "noise": noise, "snr": f"{snr:g}",
                        "rmse_mv": float(rmse(chunk.clean, chunk.noisy).mean()),
                        "pearson": float(pearson_r(chunk.clean, chunk.noisy).mean()), "snr_imp_db": 0.0})
        noisy_beats = cut_beats(chunk.noisy, seg, rel, td.before, td.after)
        for j, s in enumerate(seeds):
            counts["C0"][j, ti, si] = c0[j]
            counts["C1"][j, ti, si] = classify(noisy_beats, clfs[s])
            for c, fl in filters.items():
                out = outs[c][0 if len(fl) == 1 else j]
                counts[c][j, ti, si] = classify(cut_beats(out, seg, rel, td.before, td.after), clf_for(c, j))
        if hists:
            for c, ol in [("C1", [chunk.noisy]), *outs.items()]:
                for j, out in enumerate(ol):
                    lr = qrs_log2_ratio(chunk.clean, out, seg, rel, half, float(qcfg["min_clean_ptp_mv"]))
                    hists[c][j, ti, si] = qrs_hist(lr, y, k, edges)
        for c, ol in outs.items():
            for j, out in enumerate(ol):
                quality.append({"condition": c, "seed": seeds[j] if len(ol) > 1 else -1, "noise": noise, "snr": f"{snr:g}",
                                "rmse_mv": float(rmse(chunk.clean, out).mean()),
                                "pearson": float(pearson_r(chunk.clean, out).mean()),
                                "snr_imp_db": float((snr_db(chunk.clean, out) - snr_in).mean())})
        finished[ti, si] = True
        if progress is not None:
            tmp = progress.with_name(progress.name + ".tmp.npz")
            np.savez(tmp, finished=finished, **counts, **{f"qrs__{c}": h for c, h in hists.items()})
            tmp.replace(progress)
            progress.with_suffix(".json").write_text(json.dumps(quality), encoding="utf-8")
        last_combo = time.perf_counter() - tc
        print(f"Test {ci + 1}/{len(noises) * len(snrs)} ({noise}, {snr:g} dB): {time.perf_counter() - t0:.0f} s", flush=True)
        del outs, chunk
    return {(cfg["task"], c): v for c, v in counts.items()}, pd.DataFrame(quality), example, hists


def run_filter(f: NoisyRefFilter, noisy: np.ndarray, amp: torch.dtype | None) -> np.ndarray:
    """Lọc (mV -> mV) với độ chính xác suy luận `amp` (MP-ECGNet: autocast phần mạng)."""
    with amp_mode(f.model, amp):
        return f(noisy)


def pick_example(cfg: dict[str, Any], td: TaskData, chunk: Any, outs: dict[str, list[np.ndarray]]) -> dict[str, Any]:
    """Vài nhịp V của DS2 ở một tổ hợp: cửa sổ mV của sạch / nhiễu / mọi bộ lọc (bộ lọc theo seed: seed `example.seed`)."""
    ex = cfg["eval"]["example"]
    test = td.tables["test"]
    from src.data.aami import AAMI_CLASSES
    idx = np.flatnonzero(test["y"] == AAMI_CLASSES.index("V"))
    if len(idx) == 0:
        return {}
    idx = np.sort(np.random.default_rng(int(ex["pick_seed"])).choice(idx, min(int(ex["n_beats"]), len(idx)), replace=False))
    j = cfg["_seeds"].index(int(ex["seed"])) if int(ex["seed"]) in cfg["_seeds"] else 0
    win = np.arange(-td.before, td.after)[None, :] + test["rel"][idx][:, None]
    take = lambda sig: sig[test["seg"][idx][:, None], win]  # noqa: E731
    shown = [c for c in cfg["eval"].get("example_conditions", list(outs)) if c in outs]
    return {"clean": take(chunk.clean), "noisy": take(chunk.noisy),
            **{c: take(outs[c][j if len(outs[c]) > 1 else 0]) for c in shown}, "conditions": np.array(shown),
            "record": test["record"][idx], "sample": test["sample"][idx], "noise": ex["noise"], "snr": float(ex["snr"]),
            "seed": int(ex["seed"])}


def load_paired(path_dir: str, key: str, counts: dict, task: str, record_ids: np.ndarray, noises: list[str],
                snrs: list[float], label: str) -> tuple[np.ndarray | None, str]:
    """Nạp confusion `key` từ `<path_dir>/counts.npz` nếu ghép cặp được với lần chạy này: cùng bản ghi, cùng lưới, cùng số
    nhịp thật theo (nhiễu, SNR, bản ghi, lớp) so với C1 vừa tính. Không ghép được thì trả `None` và lý do."""
    path = resolve_path(path_dir) / "counts.npz"
    shown = f"{path_dir}/counts.npz"
    if not path.exists():
        return None, f"Không có {shown}: bỏ {label}."
    with np.load(path) as z:
        if key not in z.files:
            return None, f"{shown} không có {key}: bỏ {label}."
        if not np.array_equal(z["record_ids"], record_ids):
            return None, f"{shown}: danh sách bản ghi DS2 khác (thường do --debug): bỏ {label}."
        if list(z["noises"]) != noises or [float(v) for v in z["snrs"]] != snrs:
            return None, f"{shown}: lưới loại nhiễu x SNR khác: bỏ {label}."
        arr = z[key]
    mine = counts[(task, "C1")][0].sum(axis=-1)
    if arr.shape[1:] != counts[(task, "C1")].shape[1:] or not np.array_equal(arr[0].sum(axis=-1), mine):
        return None, f"{shown}: số nhịp thật theo (nhiễu, SNR, bản ghi, lớp) khác: không cùng tập nhịp, bỏ {label}."
    return arr, (f"{label} nạp từ `{shown}` (`{key}`, {arr.shape[0]} seed): cùng {len(record_ids)} bản ghi, cùng lưới "
                 f"{len(noises)} x {len(snrs)}, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng "
                 f"`Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.")


def load_c2(cfg: dict[str, Any], counts: dict, record_ids: np.ndarray, noises: list[str], snrs: list[float]) -> tuple[np.ndarray | None, str]:
    """Nạp confusion C2 (CNN học trên nhiễu) nếu ghép cặp được."""
    return load_paired(cfg["eval"]["c2_results"], f"{cfg['task']}__{cfg['eval']['c2_input']}", counts, cfg["task"], record_ids,
                       noises, snrs, "C2")


def compare_counts(fresh: np.ndarray, stored: np.ndarray) -> dict[str, Any]:
    """So confusion tính lại với confusion đã lưu: trùng hoàn toàn, hay lệch bao nhiêu nhịp (theo seed)."""
    if fresh.shape != stored.shape:
        return {"identical": False, "note": f"khác kích thước {fresh.shape} / {stored.shape}"}
    diff = np.abs(fresh.astype(np.int64) - stored.astype(np.int64)).sum() / 2  # mỗi nhịp đổi dự đoán làm lệch 2 ô
    return {"identical": bool(np.array_equal(fresh, stored)), "beats_changed": int(diff), "beats_total": int(stored.sum()),
            "frac_changed": float(diff / max(stored.sum(), 1))}


# --------------------------------------------------------------------------- báo cáo
def paired_diffs(cfg: dict[str, Any], counts: dict, record_ids: np.ndarray, noises: list[str], snrs: list[float],
                 tasks: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Khoảng bootstrap 95 % theo bản ghi và hiệu ghép cặp, trên mọi bản ghi và khi bỏ `sensitivity_exclude_records`."""
    exclude = [int(v) for v in cfg["eval"]["sensitivity_exclude_records"]]
    pairs = [tuple(p) for p in cfg["eval"]["pairs"]]
    n_boot, bseed = int(cfg["eval"]["bootstrap_samples"]), int(cfg["eval"]["bootstrap_seed"])
    cis, diffs = [], []
    for subset, keep in (("all", np.ones(len(record_ids), bool)), ("excl_" + "_".join(map(str, exclude)), ~np.isin(record_ids, exclude))):
        sub = {k: v[:, :, :, keep] for k, v in counts.items()}
        w = bootstrap_weights(int(keep.sum()), n_boot, bseed)
        ci, diff = bootstrap_tables(sub, tasks, noises, snrs, w, cfg["experiment"], pairs)
        cis.append(ci.assign(subset=subset))
        diffs.append(diff.assign(subset=subset))
    return pd.concat(cis, ignore_index=True), pd.concat(diffs, ignore_index=True)


def plot_curves(summary: pd.DataFrame, cfg: dict[str, Any], noises: list[str], out_dir: Path) -> None:
    """F1 V, F1 S và macro-F1 theo SNR, mỗi loại nhiễu một panel, mỗi đường một điều kiện. PNG 300 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    labels = cond_labels(cfg)
    panels = [*noises, ALL]
    for metric, cls, label in (("f1", "V", "F1 V"), ("macro_f1", ALL, "macro-F1 N/S/V"), ("f1", "S", "F1 S")):
        fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.2), sharey=True, squeeze=False)
        for ax, n in zip(axes[0], panels):
            for cond, (ls, color) in COND_STYLE.items():
                r = summary[(summary.input == cond) & (summary.noise == n) & (summary.metric == metric)
                            & (summary["class"] == cls) & (summary.snr != ALL)].copy()
                if r.empty:
                    continue
                r["x"] = r.snr.astype(float)
                r = r.sort_values("x")
                ax.errorbar(r.x, r["mean"], yerr=r["std"], ls=ls, marker="o", color=color, capsize=2, markersize=3,
                            label=labels[cond])
            ax.set_title("gộp" if n == ALL else n)
            ax.set_xlabel("SNR (dB)")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(label)
        axes[0][0].legend(fontsize=6)
        fig.suptitle(f"{label} trên DS2 (trung bình ± SD 3 seed CNN)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"{metric}_{cls}_vs_snr.png", dpi=300)
        plt.close(fig)


def plot_example(example: dict[str, Any], fs: int, out_path: Path, labels: dict[str, str] | None = None) -> None:
    """Vài nhịp V: hàng đầu tín hiệu nhiễu và sạch, mỗi hàng sau là sạch cùng một bộ lọc (mV), cùng trục y trong một cột."""
    if not example:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conds = [str(c) for c in example.get("conditions", ["C4", "C6"]) if str(c) in example]
    n = len(example["record"])
    t = np.arange(example["clean"].shape[1]) / fs * 1000
    fig, axes = plt.subplots(1 + len(conds), n, figsize=(3.2 * n, 2.1 * (1 + len(conds))), squeeze=False, sharex=True)
    for i in range(n):
        a = axes[0][i]
        a.plot(t, example["noisy"][i], color="0.6", lw=0.7, label="nhiễu")
        a.plot(t, example["clean"][i], color="k", lw=1.0, label="sạch")
        a.set_title(f"bản ghi {example['record'][i]}, mẫu {example['sample'][i]}", fontsize=8)
        lo = min(example["clean"][i].min(), *(example[c][i].min() for c in conds))
        hi = max(example["clean"][i].max(), *(example[c][i].max() for c in conds))
        pad = 0.05 * (hi - lo + 1e-6)
        for r, c in enumerate(conds, start=1):
            b = axes[r][i]
            b.plot(t, example["clean"][i], color="k", lw=1.0, label="sạch")
            b.plot(t, example[c][i], color=COND_STYLE.get(c, ("-", "tab:red"))[1], lw=1.0, label=(labels or COND_LABEL).get(c, c))
            b.set_ylim(lo - pad, hi + pad)
        axes[-1][i].set_xlabel("ms")
    for r in range(1 + len(conds)):
        axes[r][0].legend(fontsize=6)
    fig.suptitle(f"Nhịp V trên DS2, {example['noise']} {example['snr']:g} dB (bộ lọc theo seed: seed {example['seed']})",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _ms(s: pd.DataFrame, cond: str, noise: str, snr: str, metric: str, cls: str) -> str:
    r = s[(s.input == cond) & (s.noise == noise) & (s.snr == snr) & (s.metric == metric) & (s["class"] == cls)]
    return f"{r['mean'].iloc[0]:.3f} ± {r['std'].iloc[0]:.3f}" if len(r) else "n/a"


def _diff(d: pd.DataFrame, a: str, b: str, metric: str, cls: str, subset: str = "all", noise: str = ALL,
          snr: str = ALL) -> pd.Series | None:
    r = d[(d.a == a) & (d.b == b) & (d.metric == metric) & (d["class"] == cls) & (d.subset == subset) & (d.noise == noise)
          & (d.snr == snr)]
    return r.iloc[0] if len(r) else None


def _fmt_d(r: pd.Series | None) -> str:
    return "n/a" if r is None else f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def _verdict(r: pd.Series | None) -> str:
    if r is None:
        return "không có dữ liệu"
    return "lớn hơn có ý nghĩa" if r["lo"] > 0 else ("nhỏ hơn có ý nghĩa" if r["hi"] < 0 else "tương đương (CI chứa 0)")


CRITERIA_DEFAULTS = {"minimum": ["C4", "C6"], "good_vs": "C2", "pearson_ref": "C4", "control": "L0"}


def criteria(cfg: dict[str, Any], diff: pd.DataFrame, quality: pd.DataFrame) -> tuple[list[str], dict[str, Any]]:
    """Tiêu chí chốt trước (`eval.criteria`, mặc định như C6), với F = điều kiện fine-tune (C6 hoặc C7):
    tối thiểu CI(F1 V B - A) > 0 với `[A, B] = minimum`; tốt nếu F ≈ hoặc > `good_vs` (macro-F1 và F1 V);
    ràng buộc Pearson r F >= `pearson_ref` - max_pearson_drop. `control` (nếu có) chỉ để tham khảo."""
    cc = {**CRITERIA_DEFAULTS, **(cfg["eval"].get("criteria") or {})}
    ft = ft_condition(cfg)
    lines, res = [], {}
    a, b = cc["minimum"]
    r = _diff(diff, a, b, "f1", "V")
    kmin = f"min_f1v_{b}_gt_{a}".lower()
    res[kmin] = bool(r is not None and r["lo"] > 0)
    lines.append(f"- **Tối thiểu, CI(F1 V {b} - {a}) > 0:** {_fmt_d(r)} -> "
                 f"**{'ĐẠT' if res[kmin] else ('KHÔNG ĐÁNH GIÁ ĐƯỢC' if r is None else 'KHÔNG ĐẠT')}**")
    alt = cc.get("minimum_or_vs")
    if alt:  # tối thiểu thay thế: F ≈ (CI chứa 0) hoặc > alt ở cả F1 V và macro-F1
        ra, rm = _diff(diff, alt, ft, "f1", "V"), _diff(diff, alt, ft, "macro_f1", ALL)
        ok_alt = ra is not None and rm is not None and ra["hi"] >= 0 and rm["hi"] >= 0
        res[f"min_alt_{ft}_ge_{alt}".lower()] = bool(ok_alt)
        res["minimum_ok"] = bool(res[kmin] or ok_alt)
        lines.append(f"- **Tối thiểu (hoặc), {ft} ≈ hoặc > {alt} (F1 V và macro-F1):** F1 V {_fmt_d(ra)}, macro-F1 {_fmt_d(rm)} -> "
                     f"**{'ĐẠT' if ok_alt else ('KHÔNG ĐÁNH GIÁ ĐƯỢC' if ra is None or rm is None else 'KHÔNG ĐẠT')}**; "
                     f"tiêu chí tối thiểu chung: **{'ĐẠT' if res['minimum_ok'] else 'KHÔNG ĐẠT'}**")
    g = cc["good_vs"]
    for metric, cls, label in (("f1", "V", "F1 V"), ("macro_f1", ALL, "macro-F1")):
        r = _diff(diff, g, ft, metric, cls)
        res[f"{ft}_vs_{g}_{metric}".lower()] = _verdict(r)
        good = r is not None and r["hi"] >= 0
        lines.append(f"- **Tốt, {ft} ≈ hoặc > {g} ({label}):** {ft} - {g} = {_fmt_d(r)}: {ft} {_verdict(r)} so với {g} -> "
                     f"**{'ĐẠT' if good else ('KHÔNG ĐÁNH GIÁ ĐƯỢC' if r is None else 'KHÔNG ĐẠT')}**")
    ref = cc["pearson_ref"]
    q = quality[quality.condition.isin([ref, ft])].groupby("condition")["pearson"].mean()
    drop = float(q.get(ref, np.nan) - q.get(ft, np.nan))
    lim = float(cfg["eval"]["max_pearson_drop"])
    pr, pf = float(q.get(ref, np.nan)), float(q.get(ft, np.nan))
    res[f"pearson_{ref.lower()}"], res[f"pearson_{ft.lower()}"], res["pearson_ok"] = pr, pf, bool(drop <= lim)
    lines.append(f"- **Ràng buộc, Pearson r {ft} không giảm quá {lim} so với {ref}:** {ref} {pr:.3f}, {ft} {pf:.3f} "
                 f"(giảm {drop:+.3f}) -> **{'ĐẠT' if res['pearson_ok'] else 'KHÔNG ĐẠT'}**")
    if cc.get("control"):
        r = _diff(diff, cc["control"], ft, "f1", "V")
        lines.append(f"- Đối chứng (không phải tiêu chí): F1 V {ft} - {cc['control']} = {_fmt_d(r)} ({_verdict(r)}).")
    return lines, res


def write_summary(out_dir: Path, ctx: dict[str, Any]) -> None:
    """summary.md tiếng Việt: tiêu chí, bảng chính, hiệu ghép cặp, chất lượng tín hiệu, huấn luyện, hạn chế."""
    cfg, s, d, noises, snrs = ctx["cfg"], ctx["summary"], ctx["diff"], ctx["noises"], ctx["snrs"]
    COND = cond_labels(cfg)  # noqa: N806
    conds = [c for c in COND if c in set(s.input)]
    classes = ctx["classes"]
    n_combo = len(noises) * len(snrs)
    title = (cfg.get("report") or {}).get("title") or "Thí điểm C6: U-Net task-aware, nhiễu cực nặng, CNN {classes} sóng + RR"
    L = [f"# {title.format(classes='/'.join(classes))}\n"]
    if cfg["_debug"]:
        L += ["**CHẠY DEBUG: vài chục đoạn, ít epoch. Số liệu chỉ để kiểm tra pipeline, KHÔNG dùng làm kết quả.**\n"]
    L += [ctx["protocol"], ""]
    if ctx["warnings"]:
        L += ["## CẢNH BÁO: kết quả quá đẹp, kiểm tra rò rỉ trước khi báo cáo\n", *[f"- {w}" for w in ctx["warnings"]], ""]
    else:
        L += [f"Kiểm tra quá đẹp (macro-F1 > {cfg['eval']['too_good_macro_f1']}, F1 S > {cfg['eval']['too_good_f1_s']}): "
              "không có nhóm nào vượt.\n"]
    L += [f"## Tiêu chí chốt trước (gộp {n_combo} tổ hợp, mọi bản ghi DS2, bootstrap 95 % theo bản ghi)\n", *ctx["criteria_lines"], ""]
    L += [*[f"- {x}" for x in ctx.get("paired_notes", [ctx.get("c2_note", "")])], ""]
    L += [f"## Gộp {n_combo} tổ hợp (trung bình ± SD giữa seed CNN)\n"]
    mets = [("macro_f1", ALL, "macro-F1"), *[("f1", c, f"F1 {c}") for c in classes],
            *[(m, c, f"{lab} {c}") for c in classes if c != "N" for m, lab in (("recall", "Se"), ("precision", "+P"))]]
    L.append(_table(["điều kiện", *[m[2] for m in mets]], [[COND[c], *[_ms(s, c, ALL, ALL, m, k) for m, k, _ in mets]] for c in conds]))
    for metric, cls, label in (("f1", "V", "F1 V"), ("macro_f1", ALL, "macro-F1"), ("f1", "S", "F1 S")):
        rows = [[f"{v:g}", *[_ms(s, c, ALL, f"{v:g}", metric, cls) for c in conds]] for v in snrs]
        rows += [[n, *[_ms(s, c, n, ALL, metric, cls) for c in conds]] for n in noises]
        L += [f"### {label} theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)\n", _table(["SNR / nhiễu", *[COND[c] for c in conds]], rows)]
    L += ["## Hiệu ghép cặp B - A (bootstrap theo bản ghi, 95 %)\n"]
    for subset in d.subset.unique():
        rows = []
        for a, b in [tuple(p) for p in cfg["eval"]["pairs"]]:
            for metric, cls in (("macro_f1", ALL), *[("f1", c) for c in classes]):
                r = _diff(d, a, b, metric, cls, subset)
                if r is not None:
                    rows.append([f"{b} - {a}", "macro-F1" if metric == "macro_f1" else f"F1 {cls}", _fmt_d(r)])
        L += [f"### Tập bản ghi `{subset}`, gộp {n_combo} tổ hợp\n", _table(["B - A", "metric", "hiệu [CI]"], rows)]
    for a, b in [tuple(p) for p in cfg["eval"].get("snr_table_pairs", [["C4", "C6"], ["C2", "C6"]])]:
        if _diff(d, a, b, "f1", "V") is None:
            continue
        rows = [[f"{v:g}", *[_fmt_d(_diff(d, a, b, "f1", "V", "all", n, f"{v:g}")) for n in noises],
                 _fmt_d(_diff(d, a, b, "f1", "V", "all", ALL, f"{v:g}"))] for v in snrs]
        L += [f"### F1 V {b} - {a} theo SNR x loại nhiễu\n", _table(["SNR", *noises, "gộp"], rows)]
    q = ctx["quality"]
    if len(q):
        qa = q.groupby(["condition", "noise"])[["rmse_mv", "pearson", "snr_imp_db"]].mean().reset_index()
        tot = q.groupby("condition")[["rmse_mv", "pearson", "snr_imp_db"]].mean().reset_index().assign(noise=ALL)
        qa = pd.concat([qa, tot], ignore_index=True)
        rows = [[COND.get(r.condition, r.condition), r.noise, f"{r.rmse_mv:.3f}", f"{r.pearson:.3f}", f"{r.snr_imp_db:.2f}"]
                for r in qa.itertuples()]
        L += ["## Chất lượng tín hiệu trên DS2 (trung bình theo đoạn, rồi theo SNR và seed)\n",
              _table(["điều kiện", "nhiễu", "RMSE mV", "Pearson r", "SNR_imp dB"], rows)]
    for sec in ctx.get("extra_sections", []):
        L += [sec, ""]
    ft = ctx["ft_frame"]
    L += ["## Huấn luyện (chỉ DS1)\n", "C0 (CNN trên nhịp sạch, chọn epoch theo DS1_val sạch):\n",
          _table(["seed", "epoch tốt nhất", "epoch chạy", "val sạch macro-F1", "giây"],
                 [[str(r.seed), str(r.best_epoch), str(r.epochs_run), f"{r.best_val_macro_f1:.4f}", f"{r.train_time_s:.0f}"]
                  for r in ctx["c0_frame"].itertuples()]),
          f"Chọn lambda trên DS1_val (seed {ctx['selection']['select_seed']}): {ctx['selection']['val_macro_f1']} -> "
          f"**lambda = {ctx['selection']['chosen_lambda']:g}**.\n",
          _table(["lambda", "seed", "epoch tốt nhất", "val macro-F1 epoch 0 -> best", "val F1 V best", "val RMSE 0 -> best",
                  "val r 0 -> best", "giây"],
                 [[f"{r['lambda']:g}", str(r['seed']), f"{r['best_epoch']}/{r['epochs_run']}",
                   f"{r['init_val_macro_f1']:.4f} -> {r['best_val_macro_f1']:.4f}", f"{r.get('best_val_f1_V', float('nan')):.3f}",
                   f"{r['init_val_rmse']:.4f} -> {r['best_val_rmse']:.4f}", f"{r['init_val_pearson']:.3f} -> {r['best_val_pearson']:.3f}",
                   f"{r['train_time_s']:.0f}"] for _, r in ft.sort_values(["lambda", "seed"]).iterrows()])]
    L += ["## Thời gian\n", *[f"- {k}: {v:.0f} s" for k, v in ctx["times"].items()], "", "## Thiết kế và hạn chế\n",
          *[f"- {x}" for x in ctx["notes"]], ""]
    (out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")


NOTES = [
    "Cắt nhịp khả vi: đầu ra U-Net (thang noisy_ref) -> mV bằng min/max của tín hiệu nhiễu -> indexing nâng cao tại "
    "`rel + [-before, after)` -> z-score (ddof 0, chặn 1e-8), khớp `cut_beats` numpy (`tests/test_task_aware.py`).",
    "CNN C0 đóng băng (requires_grad = False, eval: dropout tắt, BN cố định); gradient CE chỉ đi vào U-Net qua nhịp đã cắt.",
    "BN của U-Net giữ running mean/var của checkpoint thuần (eval), gamma/beta vẫn học. U-Net không có dropout.",
    "MSE trên thang noisy_ref như khi huấn luyện U-Net; CE có trọng số lớp nghịch tần suất trên nhịp N/S/V DS1_train.",
    "RR lấy từ annotation (không chịu ảnh hưởng nhiễu), chuẩn hóa bằng trung bình/độ lệch chuẩn DS1_train như C0 và C2.",
    "Nhịp có cửa sổ vượt biên đoạn 1024 mẫu bị bỏ theo quy tắc hiện có (khoảng 80 % số nhịp DS2 được đánh giá). F, Q không phân loại.",
    "Chọn epoch và lambda chỉ trên DS1_val (nhiễu cố định, cùng vùng 70 % NSTDB với train). DS2 chỉ đánh giá một lần cuối.",
    "Epoch 0 (U-Net thuần) là ứng viên chọn epoch: nếu fine-tune không cải thiện val thì C6 của seed đó trùng C4.",
    "Đối chứng lambda = 0 cùng seed thấy đúng cùng nhiễu và thứ tự đoạn với C6, cùng số epoch, cùng quy tắc chọn epoch.",
    "C4 là MỘT U-Net (1 seed huấn luyện) dùng với 3 CNN; C6 và lambda0 có 3 U-Net (mỗi seed CNN một lần fine-tune). Độ lệch "
    "chuẩn seed vì thế không phản ánh biến thiên khởi tạo của U-Net thuần.",
    "C2 (CNN [16, 32, 64, 64] học trên nhịp nhiễu, 8 lần nhiễu) chạy ở phiên Kaggle khác; ghép cặp theo bản ghi với cùng nhịp/nhiễu "
    "test. Khác môi trường/phiên chỉ ảnh hưởng tất định số học GPU.",
    "Bootstrap theo 22 bản ghi DS2 (S tập trung ở ít bản ghi, nên kèm phân tích bỏ 232). Mỗi nhịp xuất hiện ở 20 tổ hợp: các mẫu "
    "không độc lập.",
    "C7 (mở băng CNN) chưa làm trong thí điểm này.",
]

NOTES_JOINT = [
    NOTES[0],
    "C7 (joint): U-Net khởi tạo từ checkpoint thuần (C4), CNN khởi tạo từ C0 cùng seed (huấn luyện lại trên nhịp sạch với đúng "
    "config/seed của C6; so khớp với C0 của C6 ở mục kiểm tra nhất quán). Gradient của MSE + lambda * CE vào CẢ U-Net và CNN.",
    "Khi huấn luyện, CNN ở train mode (BN cập nhật running mean/var, dropout bật); khi validate/test ở eval. BN của U-Net giữ "
    "thống kê cố định như C6. Adam, hai nhóm tham số (lr U-Net `finetune.lr`, lr CNN `finetune.lr_classifier`).",
    NOTES[3],
    NOTES[4],
    NOTES[5],
    NOTES[6],
    "Epoch 0 (U-Net thuần + C0, tức C4) là ứng viên chọn epoch: nếu fine-tune không cải thiện val thì C7 của seed đó trùng C4.",
    "Nhiễu train và thứ tự đoạn sinh như C6 (`default_rng([noise_seed, seed, epoch])`, cùng noise_seed), nên 30 epoch đầu C7 thấy "
    "đúng dữ liệu C6 đã thấy; C7 chạy 40 epoch. Không có đối chứng lambda = 0 riêng: dùng lambda0 của C6.",
    "C7 dùng CNN riêng của nó trên DS2, nên C7 - C6 gộp hai thay đổi (CNN học trên tín hiệu lọc + U-Net học tiếp) so với C6.",
    "C2, C4r (CNN học lại trên tín hiệu lọc U-Net thuần), C6, lambda0 nạp từ counts.npz của các lần chạy trước khi ghép cặp được "
    "(cùng bản ghi, lưới, số nhịp thật theo lớp; nhiễu test sinh tất định từ cùng denoise_config). C0, C1, C4, C7 tính trong lần này.",
    "Tỉ lệ biên độ QRS: peak-to-peak (mV) trong cửa sổ ±`eval.qrs.half_window_ms` quanh R (annotation) của tín hiệu lọc chia cho "
    "của tín hiệu sạch, trên nhịp N/S/V DS2 được phân loại; bỏ nhịp có QRS sạch < `min_clean_ptp_mv`. Trung vị và IQR tính từ "
    "histogram log2 (bin 0.02 log2), gộp 20 tổ hợp và các seed. 1 = đúng biên độ; > 1 phóng đại; < 1 làm phẳng.",
    NOTES[9].replace("C6 và lambda0", "C7"),
    NOTES[11],
]


NOTES_MP = [
    "Bộ khử nhiễu là MP-ECGNet Dataset IV (checkpoint thuần, chỉ thấy DS1). STFT/iSTFT là phép torch khả vi trong mô hình: "
    "đoạn nhiễu (thang noisy_ref) -> STFT -> (biên độ nén, pha) -> mạng -> iSTFT -> đoạn lọc (thang noisy_ref) -> mV bằng min/max của "
    "tín hiệu nhiễu (như `NoisyRefFilter`) -> cắt nhịp khả vi tại `rel + [-before, after)` -> z-score -> CNN "
    "(`tests/test_task_aware_mpecgnet.py` kiểm tra gradient qua STFT/iSTFT và khớp đường numpy/suy luận).",
    "Loss khử nhiễu = loss gốc của MP-ECGNet (magnitude, phase, complex, SI-SNR, trọng số 1/1/2/1 của `train.mp_loss`) qua balancer "
    "EnCodec trên (biên độ, pha); CE là thêm một thành phần của balancer với trọng số lambda x tổng trọng số khử nhiễu, nên CE chiếm "
    "tỉ lệ lambda / (1 + lambda) chuẩn gradient (lambda 0.1 -> 9 %, 1 -> 50 %). EMA của balancer khởi tạo từ checkpoint thuần. "
    "lambda = 0 là đúng loss huấn luyện gốc (đối chứng 'chỉ huấn luyện thêm'). CE có trọng số lớp nghịch tần suất (N/S/V DS1_train).",
    "MP-ECGNet không có BatchNorm (InstanceNorm2d không giữ running stats, LayerNorm) và dropout = 0, nên train/eval cho cùng đầu ra; "
    "`freeze_bn_stats` không có tác dụng. CNN C0 đóng băng (eval) ở C6.",
    "RR lấy từ annotation (không chịu ảnh hưởng nhiễu), chuẩn hóa bằng trung bình/độ lệch chuẩn DS1_train như C0 và C2.",
    "Nhịp có cửa sổ vượt biên đoạn 1024 mẫu bị bỏ theo quy tắc hiện có (khoảng 80 % số nhịp DS2 được đánh giá). F, Q không phân loại.",
    "Chọn epoch và lambda chỉ trên DS1_val (nhiễu cố định, vùng 70 % NSTDB, SNR U[-10, 10]). DS2 chỉ đánh giá một lần cuối.",
    "Giảm tính toán có chủ đích (MP-ECGNet chậm khoảng 40 lần U-Net mỗi bước): mỗi epoch là `finetune.steps_per_epoch` bước đầu của "
    "một hoán vị ngẫu nhiên DS1_train (tập con khác nhau mỗi epoch); val dùng mỗi đoạn DS1_val một loại nhiễu luân phiên (mọi nhịp val "
    "giữ một lần); suy luận val/DS2 bằng autocast `denoiser.infer_amp` (STFT/iSTFT fp32), huấn luyện `finetune.amp`.",
    "Epoch 0 (MP-ECGNet thuần) là ứng viên chọn epoch: nếu fine-tune không cải thiện val thì điều kiện fine-tune của seed đó trùng C4.",
    "Đối chứng lambda = 0 không phụ thuộc CNN khi huấn luyện; chạy với `finetune.control_seeds` (một seed thì bộ lọc dùng chung cho "
    "3 seed CNN như C4, chỉ việc chọn epoch dùng CNN của seed đó). Cùng nhiễu, thứ tự đoạn, số epoch và quy tắc chọn epoch với C6.",
    "C4 là MỘT MP-ECGNet (1 seed huấn luyện) dùng với 3 CNN; C6/C7 có 3 bộ lọc (mỗi seed CNN một lần fine-tune). Độ lệch chuẩn "
    "seed vì thế không phản ánh biến thiên khởi tạo của MP-ECGNet thuần.",
    "C2 (CNN [16, 32, 64, 64] học trên nhịp nhiễu, `results/ds1ds2_cnn_kaggle`) và C4r (CNN học lại trên tín hiệu lọc MP-ECGNet "
    "fp32, `results/ds1ds2_cnn_filtered`) chạy ở phiên Kaggle khác; ghép cặp vì cùng bản ghi, lưới 32 tổ hợp và số nhịp thật theo "
    "(nhiễu, SNR, bản ghi, lớp), nhiễu test sinh tất định từ cùng denoise_config.",
    "Bootstrap theo 22 bản ghi DS2 (S tập trung ở ít bản ghi, nên kèm phân tích bỏ 232). Mỗi nhịp xuất hiện ở 32 tổ hợp: các mẫu "
    "không độc lập.",
    "Tỉ lệ biên độ QRS: peak-to-peak (mV) trong cửa sổ ±`eval.qrs.half_window_ms` quanh R (annotation) của tín hiệu lọc chia cho "
    "của tín hiệu sạch, trên nhịp N/S/V DS2 được phân loại; bỏ nhịp có QRS sạch < `min_clean_ptp_mv`. Trung vị và IQR từ histogram "
    "log2, gộp mọi tổ hợp và seed. 1 = đúng biên độ; > 1 phóng đại; < 1 làm phẳng.",
]

NOTES_MP_JOINT = [
    *NOTES_MP[:2],
    "C7 (joint): MP-ECGNet khởi tạo từ checkpoint thuần (C4), CNN khởi tạo từ C0 cùng seed (huấn luyện lại với đúng config/seed "
    "của lần chạy C6; so khớp C0/C1 ở mục kiểm tra nhất quán). CNN nhận lambda x dCE/dθ (Adam, lr `finetune.lr_classifier`), ở train "
    "mode khi học (BN cập nhật, dropout bật), eval khi validate/test. MP-ECGNet không có BN/dropout.",
    *NOTES_MP[3:7],
    "Epoch 0 (MP-ECGNet thuần + C0, tức C4) là ứng viên chọn epoch: nếu fine-tune không cải thiện val thì C7 của seed đó trùng C4.",
    "Nhiễu train và thứ tự đoạn sinh như C6 (cùng noise_seed), nên các epoch đầu C7 thấy đúng dữ liệu C6 đã thấy. Không chạy đối "
    "chứng lambda = 0 riêng: nạp lambda0 của C6.",
    "C7 dùng CNN riêng của nó trên DS2, nên C7 - C6 gộp hai thay đổi (CNN học trên tín hiệu lọc + bộ khử nhiễu học tiếp).",
    "C2, C4r, C4, C6, lambda0 nạp từ counts.npz của các lần chạy trước khi ghép cặp được (cùng bản ghi, lưới, số nhịp thật theo lớp); "
    "chất lượng tín hiệu, tỉ lệ QRS và hình của C4/C6 nạp từ kết quả C6 (histogram C1 phải trùng). C0, C1, C7 tính trong lần này.",
    *NOTES_MP[9:],
]


def run_notes(cfg: dict[str, Any]) -> list[str]:
    """Ghi chú thiết kế cho summary: thí điểm U-Net (MSE) hoặc MP-ECGNet (loss gốc + balancer)."""
    joint = is_joint(cfg)
    if denoise_loss_kind(cfg) == "mp":
        return NOTES_MP_JOINT if joint else NOTES_MP
    return NOTES_JOINT if joint else NOTES


# --------------------------------------------------------------------------- chạy
def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Gộp đệ quy: dict lồng được gộp, giá trị khác (kể cả list) của `over` thay thế."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def read_config_tree(path: str | Path) -> dict[str, Any]:
    """Đọc YAML; nếu có `base_config` thì gộp lên config gốc (đệ quy), để config C7 chỉ ghi phần khác C6."""
    raw = load_config(path)
    base = raw.pop("base_config", None)
    return _deep_merge(read_config_tree(base), raw) if base else raw


def load_cfg(path: str, overrides: list[str], debug: bool) -> dict[str, Any]:
    """Đọc config (kế thừa `base_config`) + classify_config. Debug: CPU, ít seed/epoch/lambda, hậu tố thư mục."""
    cfg = read_config_tree(path)
    for ov in overrides:
        key, _, val = ov.partition("=")
        _set_nested(cfg, key.strip(), yaml.safe_load(val))
    cfg["_debug"] = bool(debug)
    cfg["_classify"] = load_experiment_config(cfg["classify_config"], [], debug=False)
    cfg["_seeds"] = [int(s) for s in cfg["c0"]["seeds"]]
    cfg["_lambdas"] = [float(v) for v in cfg["finetune"]["lambdas"]]
    if debug:
        d = cfg["debug"]
        cfg["_seeds"], cfg["_lambdas"] = [int(s) for s in d["seeds"]], [float(v) for v in d["lambdas"]]
        cfg["finetune"].update(max_epochs=int(d["max_epochs"]), device=d["device"])
        cfg["eval"].update(device=d["device"], bootstrap_samples=int(d["bootstrap_samples"]))
        cfg["_classify"]["train"]["device"] = d["device"]
        cfg["paths"] = {k: v + d["suffix"] for k, v in cfg["paths"].items()}
        for key, val in (d.get("set") or {}).items():  # ví dụ batch nhỏ cho máy ít RAM
            _set_nested(cfg, key, copy.deepcopy(val))
        own = {str(p).rstrip("/") for p in (d.get("debug_results_dirs") or [])}
        if own:  # kết quả các lần chạy trước của pipeline này: dùng bản debug tương ứng
            ev = cfg["eval"]
            fix = lambda p: p + d["suffix"] if isinstance(p, str) and p.rstrip("/") in own else p  # noqa: E731
            for ent in ev.get("paired_results") or []:
                ent["results"] = fix(ent["results"])
            for k in ("quality_from", "qrs_from"):
                if ev.get(k):
                    ev[k] = {c: fix(p) for c, p in ev[k].items()}
            if ev.get("consistency_results"):
                ev["consistency_results"]["results"] = fix(ev["consistency_results"]["results"])
            ev["example_from"] = fix(ev.get("example_from"))
    if int(cfg["finetune"]["select_seed"]) not in cfg["_seeds"]:
        raise ValueError("finetune.select_seed phải nằm trong c0.seeds.")
    return cfg


def _key(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def reference_filters(cfg: dict[str, Any], base: NoisyRefFilter, device: torch.device) -> tuple[str | None, list | None, str]:
    """U-Net fine-tune của một lần chạy trước (`eval.reference_finetune`, ví dụ C6), mỗi seed một bộ lọc, nếu có checkpoint.

    Dùng cho chất lượng tín hiệu, tỉ lệ biên độ QRS, hình ví dụ và kiểm tra nhất quán. Thiếu file hoặc không khớp U-Net cơ sở
    thì trả `None` kèm lý do (không dừng thí nghiệm).
    """
    rc = cfg["eval"].get("reference_finetune") or {}
    cond = rc.get("condition")
    if not cond or not rc.get("checkpoints_dir"):
        return None, None, ""
    d, lam = resolve_path(rc["checkpoints_dir"]), float(rc["lambda"])
    paths = [d / f"ft_lam{lam:g}_seed{s}.pt" for s in cfg["_seeds"]]
    miss = [p.name for p in paths if not p.exists()]
    if miss:
        return cond, None, (f"Không có checkpoint {cond} ({', '.join(miss)} trong `{rc['checkpoints_dir']}`): không tính được tỉ lệ "
                            f"biên độ QRS và hình ví dụ cho {cond}; chất lượng tín hiệu {cond} lấy từ kết quả cũ nếu ghép cặp được.")
    out = []
    for s, p in zip(cfg["_seeds"], paths):
        info = load_finetuned(p, base, device, int(den_cfg(cfg)["batch_size"]))
        bad = [why for ok, why in ((info.get("base_sha") == base.digest, f"U-Net cơ sở {info.get('base_sha')} khác {base.digest}"),
                                   (info.get("mode", "frozen") == "frozen", "không phải chế độ frozen"),
                                   (float(info["lambda"]) == lam and int(info["seed"]) == s, "lambda/seed khác tên file")) if not ok]
        if bad:
            return cond, None, f"Checkpoint {cond} `{p.name}` không dùng được ({'; '.join(bad)}): bỏ {cond} nạp lại."
        out.append(info["filter"])
    return cond, out, (f"{cond} nạp lại từ `{rc['checkpoints_dir']}` (lambda {lam:g}, seed {cfg['_seeds']}, U-Net cơ sở sha256 khớp): "
                       f"dùng cho chất lượng tín hiệu, tỉ lệ biên độ QRS, hình ví dụ và kiểm tra nhất quán với counts đã lưu.")


def qrs_markdown(qt: pd.DataFrame, classes: list[str], noises: list[str], cfg: dict[str, Any]) -> str:
    """Bảng tỉ lệ biên độ QRS lọc / sạch: trung vị [Q1, Q3] (số nhịp), gộp và theo loại nhiễu cho lớp V."""
    q = cfg["eval"]["qrs"]
    fmt = lambda r: f"{r.ratio_median:.2f} [{r.ratio_q25:.2f}, {r.ratio_q75:.2f}] (n={r.n_beats})"  # noqa: E731
    pick = lambda c, k, n: qt[(qt.condition == c) & (qt["class"] == k) & (qt.noise == n)].iloc[0]  # noqa: E731
    conds = list(dict.fromkeys(qt.condition))
    lab = cond_labels(cfg)
    out = [f"## Độ trung thành biên độ QRS (peak-to-peak trong ±{q['half_window_ms']} ms quanh R, lọc / sạch)\n",
           "Trung vị [Q1, Q3] (số nhịp), gộp mọi tổ hợp test và các seed; 1 = đúng biên độ, > 1 phóng đại, < 1 làm phẳng. C1 = tín hiệu "
           "nhiễu chưa lọc (tham chiếu).\n",
           _table(["điều kiện", *classes], [[lab.get(c, c), *[fmt(pick(c, k, ALL)) for k in classes]] for c in conds])]
    if "V" in classes:
        out += ["", "Lớp V theo loại nhiễu:\n",
                _table(["điều kiện", *noises], [[lab.get(c, c), *[fmt(pick(c, "V", n)) for n in noises]] for c in conds])]
    return "\n".join(out)


def load_qrs_hist(path: str, cond: str, edges: np.ndarray, classes: list[str], noises: list[str], snrs: list[float],
                  c1_now: np.ndarray | None = None) -> tuple[np.ndarray | None, str]:
    """Histogram log2 tỉ lệ biên độ QRS của `cond` từ `<path>/qrs_hist.npz` của lần chạy trước (ví dụ C4, C6 cho lần chạy C7).

    Chỉ nhận khi cùng bin, lớp, lưới nhiễu x SNR, và (nếu có `c1_now`) histogram C1 (tín hiệu nhiễu chưa lọc, không phụ thuộc mô
    hình) trùng hoàn toàn với lần này, tức cùng nhịp và cùng nhiễu test. Không được thì trả `None` và lý do.
    """
    p = resolve_path(path) / "qrs_hist.npz"
    shown = f"{path}/qrs_hist.npz"
    if not p.exists():
        return None, f"Không có {shown}: bỏ tỉ lệ biên độ QRS của {cond}."
    with np.load(p, allow_pickle=False) as z:
        if cond not in z.files:
            return None, f"{shown} không có {cond}: bỏ tỉ lệ biên độ QRS của {cond}."
        same = (np.allclose(z["edges"], edges) and list(z["classes"]) == list(classes) and list(z["noises"]) == list(noises)
                and [float(v) for v in z["snrs"]] == [float(v) for v in snrs])
        if not same:
            return None, f"{shown}: khác bin/lớp/lưới: bỏ tỉ lệ biên độ QRS của {cond}."
        if c1_now is not None and ("C1" not in z.files or not np.array_equal(z["C1"], c1_now)):
            return None, f"{shown}: histogram C1 khác lần này (khác nhịp/nhiễu test, thường do --debug): bỏ QRS của {cond}."
        h = z[cond]
    return h, f"Tỉ lệ biên độ QRS {cond} nạp từ `{shown}` (cùng bin, lớp, lưới; histogram C1 trùng lần này)."


def merge_example(example: dict[str, Any], path: str, order: list[str] | None) -> tuple[dict[str, Any], str]:
    """Thêm các điều kiện của hình nhịp V ví dụ của lần chạy trước (`<path>/example_beats.npz`) nếu cùng nhịp, cùng tổ hợp và cùng
    tín hiệu sạch/nhiễu; thứ tự hiển thị theo `order` (eval.example_conditions)."""
    p = resolve_path(path) / "example_beats.npz"
    shown = f"{path}/example_beats.npz"
    if not p.exists():
        return example, f"Không có {shown}: hình ví dụ chỉ có điều kiện của lần chạy này."
    with np.load(p, allow_pickle=False) as z:
        same = (np.array_equal(z["record"], example["record"]) and np.array_equal(z["sample"], example["sample"])
                and str(z["noise"]) == str(example["noise"]) and float(z["snr"]) == float(example["snr"])
                and np.allclose(z["clean"], example["clean"]) and np.allclose(z["noisy"], example["noisy"]))
        if not same:
            return example, f"{shown}: khác nhịp/tổ hợp/tín hiệu: không ghép hình ví dụ."
        old = {str(c): z[str(c)] for c in z["conditions"]}
    out = {**example, **{c: v for c, v in old.items() if c not in example}}
    have = [c for c in [*(order or []), *[str(c) for c in example["conditions"]], *old] if c in out]
    out["conditions"] = np.array(list(dict.fromkeys(have)))
    return out, f"Hình nhịp V: thêm {', '.join(c for c in old if c not in example)} từ `{shown}` (cùng nhịp, cùng tín hiệu)."


def consistency_markdown(cons: dict[str, dict]) -> str:
    """Bảng kiểm tra nhất quán: điều kiện tính lại trong lần này so với counts đã lưu của lần chạy trước."""
    rows = []
    for c, r in cons.items():
        if "identical" not in r:
            rows.append([c, "không so được", r.get("note", "")])
        else:
            rows.append([c, "trùng hoàn toàn" if r["identical"] else "KHÁC",
                         f"{r.get('beats_changed', 0)} / {r.get('beats_total', 0)} nhịp đổi dự đoán ({100 * r.get('frac_changed', 0):.3f} %)"
                         if "beats_total" in r else r.get("note", "")])
    return "\n".join(["## Kiểm tra nhất quán với lần chạy trước (confusion theo seed, nhiễu, SNR, bản ghi)\n",
                      "Khác nhau nhỏ có thể do GPU không tất định khi huấn luyện lại C0. Phân tích dùng C0/C1/C4 tính trong lần này "
                      "(cùng C0 khởi tạo C7) và C6/lambda0 đã lưu (số đã báo cáo).\n",
                      _table(["điều kiện", "kết quả", "chi tiết"], rows)])


def run(cfg: dict[str, Any]) -> None:
    """C0 -> lưới lambda (seed chọn) -> lambda chọn (+ đối chứng) cho mọi seed -> một lượt DS2 -> báo cáo.

    Chế độ frozen (C6) và joint (C7) dùng chung luồng; joint thêm CNN riêng cho C7 trên DS2, nạp điều kiện cũ để ghép cặp
    (`eval.paired_results`), kiểm tra nhất quán (`eval.consistency_results`) và tỉ lệ biên độ QRS (`eval.qrs`).
    """
    times: dict[str, float] = {}
    t0 = time.perf_counter()
    td = prepare(cfg)
    ccfg = cfg["_classify"]
    device = get_device(cfg["finetune"]["device"])
    base = load_base_unet(cfg, device)
    fc, joint, seeds, task = ft_condition(cfg), is_joint(cfg), list(cfg["_seeds"]), cfg["task"]
    ref_cond, ref_filters, ref_note = reference_filters(cfg, base, device)  # kiểm tra sớm, trước khi fine-tune
    if ref_note:
        print(ref_note, flush=True)
    times["dựng dữ liệu"] = time.perf_counter() - t0
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    data_key = [td.dcfg["dataset"], ccfg["beats"], ccfg["rr"], {p: len(td.data.split[p]) for p in PARTS}]
    c0_key = _key(["c0", data_key, ccfg["model"], {k: v for k, v in ccfg["train"].items() if k not in ("seeds", "device")},
                   cfg["task"], cfg["input"], cfg["_debug"]])
    ft_parts = ["ft", c0_key, base.digest, {k: v for k, v in cfg["finetune"].items() if k not in ("lambdas", "device")}]
    if den_cfg(cfg).get("infer_amp"):  # val chạy với độ chính xác này -> ảnh hưởng chọn epoch
        ft_parts.append({"infer_amp": den_cfg(cfg)["infer_amp"]})
    ft_key = _key(ft_parts)
    ckpt_root = resolve_path(cfg["paths"]["checkpoints_dir"])
    from src.denoising.train import _writer
    writer = _writer(resolve_path(cfg["paths"]["log_dir"]) / ft_key)
    print(f"Thiết bị {device}; chế độ {'joint (CNN mở băng)' if joint else 'frozen'} -> {fc}; bộ khử nhiễu thuần {den_cfg(cfg)['model']} sha256 {base.digest}; "
          f"C0 -> {ckpt_root / ('c0_' + c0_key)}, fine-tune -> {ckpt_root / ('ft_' + ft_key)}", flush=True)

    t0 = time.perf_counter()
    clfs, c0_frame = train_c0(cfg, td, ckpt_root / f"c0_{c0_key}", get_device(ccfg["train"]["device"]), writer)
    for c in clfs.values():
        c["model"].to(device)
    times["C0"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    chosen, runs, ft_frame = run_finetunes(cfg, td, base, clfs, ckpt_root / f"ft_{ft_key}", device, writer)
    times["fine-tune (lần chạy này)"] = time.perf_counter() - t0
    if writer is not None:
        writer.close()
    c0_frame.to_csv(out_dir / "c0_train_summary.csv", index=False)
    ft_frame.attrs["history"].to_csv(out_dir / "finetune_history.csv", index=False)
    selection = ft_frame.attrs["selection"]
    ft_frame.to_csv(out_dir / "finetune_summary.csv", index=False)

    # ---- DS2: chỉ sau khi mọi mô hình đã chọn xong
    t0 = time.perf_counter()
    keep = td.data.split["test"]
    td.data.segments, td.data.split = td.data.segments.subset(keep), {"test": np.arange(len(keep))}
    gc.collect()
    ctrl = cfg["finetune"].get("control_lambda")
    recompute_c4 = bool(cfg["eval"].get("recompute_c4", True))
    filters: dict[str, list] = {"C4": [base]} if recompute_c4 else {}
    if ctrl is not None:
        filters["L0"] = [runs[(float(ctrl), s)]["filter"] for s in control_seeds(cfg)]
    if ref_filters:
        filters[ref_cond] = ref_filters
    filters[fc] = [runs[(chosen, s)]["filter"] for s in seeds]
    cond_clfs = {fc: [runs[(chosen, s)]["clf"] for s in seeds]} if joint else None
    record_ids = np.unique(td.tables["test"]["record"])
    tag = "" if list(filters) == ["C4", "L0", "C6"] else "_" + "_".join(filters)
    counts, quality, example, hists = evaluate_ds2(cfg, td, clfs, filters, record_ids, device,
                                                   ckpt_root / f"ft_{ft_key}" / f"test_progress_lam{chosen:g}{tag}.npz", cond_clfs)
    times["đánh giá DS2"] = time.perf_counter() - t0

    # ---- điều kiện nạp từ lần chạy trước (ghép cặp) và kiểm tra nhất quán
    t0 = time.perf_counter()
    noises, snrs = list(td.data.noise_types), [float(v) for v in td.data.snr_eval]
    paired_cfg = cfg["eval"].get("paired_results")
    if paired_cfg is None:  # config C6: chỉ C2
        paired_cfg = [{"condition": "C2", "results": cfg["eval"]["c2_results"], "key": "{task}__" + cfg["eval"]["c2_input"]}]
    seed_map = {k: list(seeds) for k in counts}
    stored_seeds = [int(v) for v in ccfg["train"]["seeds"]]
    paired_notes, consistency, loaded = ([ref_note] if ref_note else []), {}, set()
    for ent in paired_cfg:
        c = ent["condition"]
        arr, note = load_paired(ent["results"], ent["key"].format(task=task), counts, task, record_ids, noises, snrs, c)
        print(note, flush=True)
        paired_notes.append(note)
        if arr is None:
            continue
        if (task, c) in counts:  # đã tính lại (ví dụ C6 từ checkpoint): dùng bản đã lưu, ghi độ lệch
            consistency[f"{c} (tính lại / đã lưu)"] = compare_counts(counts[(task, c)][:arr.shape[0]], arr)
        counts[(task, c)] = arr
        seed_map[(task, c)] = stored_seeds[:arr.shape[0]]
        loaded.add(c)
    cons_cfg = cfg["eval"].get("consistency_results")
    if cons_cfg:
        for c in cons_cfg["conditions"]:
            if (task, c) not in counts or c in loaded:
                continue
            arr, note = load_paired(cons_cfg["results"], f"{task}__{c}", counts, task, record_ids, noises, snrs, c)
            consistency[c] = compare_counts(counts[(task, c)], arr) if arr is not None else {"note": note}
    for c, path in (cfg["eval"].get("quality_from") or {}).items():
        if c in loaded and c not in set(quality.get("condition", pd.Series(dtype=str))):
            q = pd.read_csv(resolve_path(path) / "signal_quality.csv")
            q = q[q.condition == c].assign(snr=lambda f: f.snr.map(lambda v: f"{float(v):g}"))
            quality = pd.concat([quality, q], ignore_index=True)
            paired_notes.append(f"Chất lượng tín hiệu {c} (RMSE, Pearson r, SNR_imp) lấy từ `{path}/signal_quality.csv`.")
    if consistency:
        print("Nhất quán:", json.dumps(consistency, ensure_ascii=False), flush=True)

    tasks = {task: td.classes}
    metrics, conf = metric_rows(counts, seed_map, tasks, noises, snrs, cfg["experiment"])
    summary = summarize(metrics)
    ci, diff = paired_diffs(cfg, counts, record_ids, noises, snrs, tasks)
    warnings = too_good(summary[summary.input != BASELINE], float(cfg["eval"]["too_good_macro_f1"]), float(cfg["eval"]["too_good_f1_s"]))
    crit_lines, crit = criteria(cfg, diff, quality)

    ren = {"input": "condition"}
    metrics.rename(columns=ren).to_csv(out_dir / "metrics.csv", index=False)
    summary.rename(columns=ren).to_csv(out_dir / "metrics_summary.csv", index=False)
    conf.rename(columns=ren).to_csv(out_dir / "confusion.csv", index=False)
    ci.rename(columns=ren).to_csv(out_dir / "bootstrap_ci.csv", index=False)
    diff.to_csv(out_dir / "bootstrap_diff.csv", index=False)
    quality.to_csv(out_dir / "signal_quality.csv", index=False)
    np.savez_compressed(out_dir / "counts.npz", record_ids=record_ids, noises=np.array(noises), snrs=np.array(snrs),
                        **{f"{t}__{c}": v for (t, c), v in counts.items()})
    extra: list[str] = []
    if hists:
        edges = qrs_edges(cfg["eval"]["qrs"])
        for c, path in (cfg["eval"].get("qrs_from") or {}).items():
            h, note = load_qrs_hist(path, c, edges, td.classes, noises, snrs, hists.get("C1"))
            print(note, flush=True)
            paired_notes.append(note)
            if h is not None and c not in hists:
                hists = {**{k: v for k, v in hists.items() if k == "C1"}, c: h,
                         **{k: v for k, v in hists.items() if k != "C1"}}
        qt = qrs_table(hists, td.classes, noises, edges)
        qt.to_csv(out_dir / "qrs_amplitude.csv", index=False)
        np.savez_compressed(out_dir / "qrs_hist.npz", edges=edges, classes=np.array(td.classes), noises=np.array(noises),
                            snrs=np.array(snrs), **hists)
        extra.append(qrs_markdown(qt, td.classes, noises, cfg))
        crit["qrs_ratio_median"] = {c: {k: float(qt[(qt.condition == c) & (qt["class"] == k) & (qt.noise == ALL)].ratio_median.iloc[0])
                                        for k in td.classes} for c in hists}
    if consistency:
        extra.append(consistency_markdown(consistency))
        crit["consistency"] = consistency
    if example and cfg["eval"].get("example_from"):
        example, note = merge_example(example, cfg["eval"]["example_from"], cfg["eval"].get("example_conditions"))
        print(note, flush=True)
        paired_notes.append(note)
    if example:
        np.savez_compressed(out_dir / "example_beats.npz", **{k: np.asarray(v) for k, v in example.items()})
    _, _, fs = data_dirs(td.dcfg)
    plot_curves(summary, cfg, noises, out_dir / "figures")
    plot_example(example, fs, out_dir / "figures" / "example_V_beats.png", cond_labels(cfg))
    times["metric, bootstrap, hình"] = time.perf_counter() - t0
    ds = td.dcfg["dataset"]
    trained = "/".join(["C0", *(["lambda0"] if ctrl is not None else []), fc])
    dn = den_cfg(cfg)
    protocol = (f"Dữ liệu từ `{ccfg['denoise_config']}`: SNR train/val {ds['snr_train']} / {ds['snr_val']}, test {snrs} dB x "
                f"{noises}; nhiễu NSTDB tách 70/30 theo thời gian. Bộ khử nhiễu thuần `{dn['model']}` sha256 `{base.digest}`, suy luận "
                f"{dn.get('infer_amp') or 'fp32'}; loss khử nhiễu `{denoise_loss_kind(cfg)}`, huấn luyện "
                f"{cfg['finetune'].get('amp') or 'fp32'}. CNN, RR, cửa sổ nhịp từ "
                f"`{cfg['classify_config']}`. {trained} seed {seeds}; chế độ fine-tune "
                f"{'joint (bộ khử nhiễu + CNN cùng học)' if joint else 'frozen (CNN đóng băng)'}; lambda chọn {chosen:g}. "
                f"Đối chứng lambda = 0 seed {control_seeds(cfg) if ctrl is not None else 'không chạy'}. Thiết bị {device}.")
    (out_dir / "criteria.json").write_text(json.dumps({**crit, "condition": fc, "chosen_lambda": chosen, "warnings": warnings,
                                                       "paired_notes": paired_notes}, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    write_summary(out_dir, {"cfg": cfg, "summary": summary, "diff": diff, "noises": noises, "snrs": snrs, "classes": td.classes,
                            "protocol": protocol, "warnings": warnings, "criteria_lines": crit_lines, "paired_notes": paired_notes,
                            "quality": quality, "ft_frame": ft_frame, "c0_frame": c0_frame, "selection": selection,
                            "times": times, "notes": run_notes(cfg), "extra_sections": extra})
    if warnings:
        print("CẢNH BÁO kết quả quá đẹp, kiểm tra rò rỉ:\n" + "\n".join(warnings), flush=True)
    print("\n".join(crit_lines), flush=True)
    print(json.dumps({k: round(v, 1) for k, v in times.items()}, ensure_ascii=False), flush=True)
    print(f"-> {out_dir}", flush=True)


def benchmark(cfg: dict[str, Any], steps: int) -> None:
    """Đo tốc độ fine-tune (lambda = 0 và lambda > 0) trên dữ liệu thật, CNN chưa huấn luyện, KHÔNG ghi checkpoint/kết quả."""
    td = prepare(cfg)
    device = get_device(cfg["finetune"]["device"])
    base = load_base_unet(cfg, device)
    ccfg = cfg["_classify"]
    tr_mask, _ = td.masks["train"]
    rr_mean, rr_std = _standardizer(td.tables["train"]["rr"][tr_mask])
    clf = {"model": freeze_classifier(make_factory(cfg["input"], len(td.classes), ccfg["model"], ccfg["rr"])().to(device)),
           "rr_mean": rr_mean, "rr_std": rr_std}
    vp = make_val_pack(td, bool(cfg["finetune"].get("val_one_noise")))
    pack = make_train_pack(td, float(cfg["finetune"]["oversample_sv"]))
    cfg["finetune"]["max_steps_per_epoch"] = steps
    full = -(-len(pack.seg_weight) // int(cfg["finetune"]["batch_size"]))
    for lam in (0.0, max(cfg["_lambdas"])):
        info = fine_tune(cfg, td, base, clf, vp, pack, lam, 0, Path("unused.pt"), device, None, None, max_epochs=1, save=False)
        h = info["history"][-1]
        print(f"BENCHMARK {device} {'joint' if is_joint(cfg) else 'frozen'} lambda={lam:g}: "
              f"{h['step_time_s'] * 1000:.1f} ms/bước x {full} bước/epoch = "
              f"{h['step_time_s'] * full:.0f} s + val {h['val_time_s']:.1f} s ({len(vp.noisy)} mẫu val)", flush=True)


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="override dạng a.b=value")
    parser.add_argument("--time-limit-hours", type=float, default=None,
                        help="dừng an toàn trước mốc này (thoát mã 3); chạy lại để tiếp tục từ checkpoint")
    parser.add_argument("--benchmark", type=int, default=None, metavar="STEPS", help="chỉ đo tốc độ STEPS bước, không ghi gì")
    args = parser.parse_args()
    cfg = load_cfg(args.config, args.set, args.debug)
    if args.time_limit_hours is not None:
        cfg["_deadline"] = time.time() + 3600.0 * args.time_limit_hours
    if args.benchmark:
        benchmark(cfg, args.benchmark)
        return
    try:
        run(cfg)
    except TimeLimitReached as e:
        print(f"DỪNG THEO GIỚI HẠN THỜI GIAN: {e}", flush=True)
        raise SystemExit(3) from e


if __name__ == "__main__":
    main()
