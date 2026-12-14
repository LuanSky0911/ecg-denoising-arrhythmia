"""Loss huấn luyện MP-ECGNet và bộ cân bằng loss kiểu EnCodec.

Các loss lấy từ MP-SENet (Lu et al., Neural Networks 2025; `train.py` + `models/model.py`
của github.com/yxlu-0102/MP-SENet, MIT License, Copyright (c) 2023 Yexin Lu), viết lại:

- `magnitude`: MSE giữa biên độ nén sạch và dự đoán.
- `phase`: IP + GD + IAF, mỗi thành phần là trung bình của hàm anti-wrapping
  `|x - 2*pi*round(x / 2*pi)|`; GD = sai phân theo trục tần số, IAF = sai phân theo trục
  thời gian (tensor `(B, F, T)`).
- `complex`: 2 x MSE giữa phổ phức nén sạch và dự đoán (hệ số 2 như code gốc: MSE tính
  trên tensor `(..., 2)` nên chia đôi).
- `consistency`: 2 x MSE giữa phổ phức dự đoán và STFT của chính tín hiệu iSTFT từ nó
  (code gốc gọi là "STFT consistency loss").
- `time`: L1 giữa tín hiệu sạch và tín hiệu tái tạo.
- Bỏ loss metric discriminator (PESQ) — không áp dụng cho ECG.

Thêm `si_snr`: âm của SI-SNR (dB), Luo & Mesgarani, "Conv-TasNet", IEEE/ACM TASLP 2019
(mục IV.B bài MP-ECGNet). Trừ trung bình trước khi tính nên SI-SNR bỏ qua thành phần DC.

Trọng số mặc định của code MP-SENet: magnitude 0.9, phase 0.3, complex 0.1 (x2),
consistency 0.1 (x2), time 0.2 (metric 0.05 đã bỏ). Trọng số SI-SNR không có trong bài
-> **giả định** 0.2 (ngang loss thời gian), ghi trong YAML.

Lưu ý hệ số x2 của `complex`/`consistency`: khi **tắt** balancer nó có tác dụng thật (tổng có
trọng số); khi **bật** balancer nó bị triệt tiêu, vì mỗi gradient được chia cho chuẩn của chính
nó nên chỉ `weights` quyết định tỉ lệ đóng góp.

`Balancer`: viết lại theo `audiocraft/losses/balancer.py` (Défossez et al., "High Fidelity
Neural Audio Compression" — EnCodec, TMLR 2023; MIT License, Copyright (c) Meta Platforms,
Inc. and affiliates). Khác bản gốc: (1) cho phép **nhiều tensor đầu ra** làm điểm phụ thuộc
chung (ở đây `(mag, pha)` của hai decoder, vì mọi loss — kể cả loss trên tín hiệu iSTFT —
đều là hàm của hai tensor này), chuẩn gradient tính trên các tensor ghép lại; (2) EMA tự
cài (thay `flashy.averager`), không đồng bộ đa GPU.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import autograd
from torch.nn import functional as F

from src.denoising.stft import STFTConfig, mag_pha_stft

LOSS_NAMES: tuple[str, ...] = ("magnitude", "phase", "complex", "consistency", "time", "si_snr")
DEFAULT_WEIGHTS: dict[str, float] = {"magnitude": 0.9, "phase": 0.3, "complex": 0.1,
                                     "consistency": 0.1, "time": 0.2, "si_snr": 0.2}


# =========================================================================== loss thành phần
def anti_wrapping(x: torch.Tensor) -> torch.Tensor:
    """|x - 2*pi*round(x / (2*pi))| — khoảng cách góc nhỏ nhất, trong [0, pi]."""
    return torch.abs(x - torch.round(x / (2 * math.pi)) * 2 * math.pi)


def phase_losses(pha_ref: torch.Tensor, pha_est: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(IP, GD, IAF) cho pha `(B, F, T)`."""
    ip = anti_wrapping(pha_ref - pha_est).mean()
    gd = anti_wrapping(torch.diff(pha_ref, dim=1) - torch.diff(pha_est, dim=1)).mean()
    iaf = anti_wrapping(torch.diff(pha_ref, dim=2) - torch.diff(pha_est, dim=2)).mean()
    return ip, gd, iaf


def si_snr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """SI-SNR (dB) theo từng mẫu, tín hiệu `(B, L)` (Luo & Mesgarani 2019)."""
    ref = ref - ref.mean(dim=-1, keepdim=True)
    est = est - est.mean(dim=-1, keepdim=True)
    s_target = (est * ref).sum(-1, keepdim=True) * ref / (ref.pow(2).sum(-1, keepdim=True) + eps)
    e_noise = est - s_target
    return 10 * torch.log10(s_target.pow(2).sum(-1) / (e_noise.pow(2).sum(-1) + eps) + eps)


def si_snr_loss(ref: torch.Tensor, est: torch.Tensor) -> torch.Tensor:
    """-mean(SI-SNR)."""
    return -si_snr(ref, est).mean()


def mp_losses(out: dict[str, torch.Tensor], clean: torch.Tensor, stft_cfg: STFTConfig,
              enabled: tuple[str, ...] = LOSS_NAMES) -> dict[str, torch.Tensor]:
    """Tính các loss MP-SENet (+ SI-SNR) cho đầu ra `out` của `MPECGNet.enhance`.

    Args:
        out: dict `mag`, `pha`, `com`, `wav` (dự đoán).
        clean: tín hiệu sạch `(B, L)` (đã chuẩn hóa như đầu vào).
        enabled: các loss cần tính.
    """
    mag_c, pha_c, com_c = mag_pha_stft(clean, stft_cfg)
    losses: dict[str, torch.Tensor] = {}
    if "magnitude" in enabled:
        losses["magnitude"] = F.mse_loss(out["mag"], mag_c)
    if "phase" in enabled:
        losses["phase"] = sum(phase_losses(pha_c, out["pha"]))
    if "complex" in enabled:
        losses["complex"] = 2 * F.mse_loss(out["com"], com_c)
    if "consistency" in enabled:
        _, _, com_hat = mag_pha_stft(out["wav"], stft_cfg)
        losses["consistency"] = 2 * F.mse_loss(out["com"], com_hat)
    if "time" in enabled:
        losses["time"] = F.l1_loss(out["wav"], clean)
    if "si_snr" in enabled:
        losses["si_snr"] = si_snr_loss(clean, out["wav"])
    return losses


# =========================================================================== balancer
class Balancer:
    """Cân bằng loss theo chuẩn gradient lên đầu ra mô hình (EnCodec).

    Với `g_i = d l_i / d y` (y = các tensor đầu ra), gradient lan truyền vào mô hình là
        G = sum_i total_norm * w_i / sum(w) * g_i / EMA(||g_i||)
    nên `w_i / sum(w)` là tỉ lệ đóng góp mong muốn của loss i, không phụ thuộc thang đo của nó.
    `balance_grads=False` -> G = sum_i w_i g_i (tổng có trọng số thông thường).

    Args:
        weights: trọng số từng loss.
        balance_grads: bật chuẩn hóa theo chuẩn gradient.
        total_norm: chuẩn tham chiếu của gradient tổng.
        ema_decay: hệ số EMA cho chuẩn gradient (EnCodec: 0.999).
        per_batch_item: chuẩn gradient tính cho từng mẫu rồi lấy trung bình batch.
        epsilon: ổn định số.
    """

    def __init__(self, weights: dict[str, float], balance_grads: bool = True, total_norm: float = 1.0,
                 ema_decay: float = 0.999, per_batch_item: bool = True, epsilon: float = 1e-12):
        self.weights = dict(weights)
        self.balance_grads = balance_grads
        self.total_norm = total_norm or 1.0
        self.ema_decay = ema_decay or 1.0
        self.per_batch_item = per_batch_item
        self.epsilon = epsilon
        self._ema_total: dict[str, float] = {}
        self._ema_count: dict[str, float] = {}
        self.metrics: dict[str, float] = {}

    def _average(self, norms: dict[str, float]) -> dict[str, float]:
        """EMA có hiệu chỉnh độ lệch (như `flashy.averager`)."""
        out = {}
        for k, v in norms.items():
            self._ema_total[k] = self._ema_total.get(k, 0.0) * self.ema_decay + v
            self._ema_count[k] = self._ema_count.get(k, 0.0) * self.ema_decay + 1.0
            out[k] = self._ema_total[k] / self._ema_count[k]
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"ema_total": dict(self._ema_total), "ema_count": dict(self._ema_count)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._ema_total = dict(state["ema_total"])
        self._ema_count = dict(state["ema_count"])

    def backward(self, losses: dict[str, torch.Tensor], outputs: list[torch.Tensor],
                 backprop_scale: float = 1.0) -> torch.Tensor:
        """Tính gradient cân bằng lên `outputs` rồi lan truyền vào mô hình.

        Args:
            backprop_scale: nhân thêm vào gradient trước khi lan truyền vào mô hình (hệ số
                của `GradScaler` khi dùng AMP fp16); không ảnh hưởng việc cân bằng.

        Returns:
            "effective loss" = sum(scale_i * loss_i) (chỉ để log, không có gradient).
        """
        grads: dict[str, list[torch.Tensor]] = {}
        norms: dict[str, float] = {}
        for name, loss in losses.items():
            g = autograd.grad(loss, outputs, retain_graph=True, allow_unused=True)
            g = [torch.zeros_like(o) if gi is None else gi for gi, o in zip(g, outputs)]
            if self.per_batch_item:
                sq = sum(gi.flatten(1).pow(2).sum(1) for gi in g)
                norm = sq.sqrt().mean()
            else:
                norm = torch.sqrt(sum(gi.pow(2).sum() for gi in g))
            grads[name], norms[name] = g, float(norm)
        avg = self._average(norms)
        total = sum(avg.values()) + self.epsilon
        self.metrics = {f"ratio_{k}": v / total for k, v in avg.items()}
        wsum = sum(self.weights[k] for k in losses)
        if wsum <= 0:
            raise ValueError("Tổng trọng số loss phải > 0.")
        out_grads = [torch.zeros_like(o) for o in outputs]
        effective = 0.0
        for name in losses:
            if self.balance_grads:
                scale = self.weights[name] / wsum * self.total_norm / (self.epsilon + avg[name])
            else:
                scale = self.weights[name]
            for og, gi in zip(out_grads, grads[name]):
                og.add_(gi, alpha=scale)
            effective += scale * float(losses[name].detach())
        if backprop_scale != 1.0:
            out_grads = [og * backprop_scale for og in out_grads]
        torch.autograd.backward(outputs, out_grads)
        return torch.tensor(effective)


# =========================================================================== tiêu chí huấn luyện
class SimpleCriterion:
    """Loss miền thời gian một thành phần (MSE / L1) cho baseline FCN-DAE, U-Net."""

    def __init__(self, name: str = "mse"):
        self.fn = {"mse": F.mse_loss, "l1": F.l1_loss}[name]

    def step(self, model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, loss_scale: float = 1.0,
             grad_scaler: torch.amp.GradScaler | None = None) -> dict[str, float]:
        """Forward + backward một (micro-)batch `(B, 1, L)`; trả về giá trị loss để log.

        `loss_scale` = kích thước micro-batch / kích thước batch khi tích lũy gradient.
        """
        loss = self.fn(model(x), y)
        scaled = loss * loss_scale
        (grad_scaler.scale(scaled) if grad_scaler else scaled).backward()
        return {"loss": float(loss.detach())}

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        pass


class MPCriterion:
    """Tiêu chí MP-ECGNet: các loss MP-SENet + SI-SNR, kết hợp bằng `Balancer` hoặc tổng có trọng số.

    Args:
        cfg: mục `train.mp_loss` của YAML, gồm `weights` (dict), `balancer` (dict hoặc
            `{enabled: false}`).
    """

    def __init__(self, cfg: dict[str, Any] | None):
        cfg = cfg or {}
        raw = cfg.get("weights") or DEFAULT_WEIGHTS
        unknown = set(raw) - set(LOSS_NAMES)
        if unknown:
            raise ValueError(f"Loss không hợp lệ: {unknown} (có {LOSS_NAMES})")
        # Loss trọng số 0 không được tính (tiết kiệm, ví dụ consistency cần thêm một lần STFT).
        self.weights = {k: float(v) for k, v in raw.items() if float(v) > 0}
        if not self.weights:
            raise ValueError("train.mp_loss.weights: cần ít nhất một loss có trọng số > 0.")
        bcfg = dict(cfg.get("balancer") or {})
        self.use_balancer = bool(bcfg.pop("enabled", True))
        self.balancer = Balancer(self.weights, **bcfg) if self.use_balancer else None

    def step(self, model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, loss_scale: float = 1.0,
             grad_scaler: torch.amp.GradScaler | None = None) -> dict[str, float]:
        """Forward + backward một (micro-)batch `(B, 1, L)`; trả về các loss thành phần + `loss` để log.

        `loss` = tổng có trọng số (theo `weights`) của các loss thành phần — để theo dõi; khi
        bật balancer, gradient thực tế khác tổng này.

        Tích lũy gradient (`loss_scale` < 1): với balancer, gradient cân bằng lên đầu ra của
        **mỗi mẫu** có chuẩn ~ `total_norm`, không phụ thuộc kích thước batch, nên tổng qua
        các micro-batch đã bằng gradient của cả batch -> bỏ qua `loss_scale` (mạng không có
        BatchNorm nên tích lũy tương đương chính xác, trừ việc EMA của balancer cập nhật
        theo micro-batch). Không dùng balancer: nhân loss với `loss_scale` như thường lệ.
        """
        out = model.enhance(x[:, 0])
        losses = mp_losses(out, y[:, 0], model.stft_cfg, tuple(self.weights))
        log = {k: float(v.detach()) for k, v in losses.items()}
        log["loss"] = sum(self.weights[k] * log[k] for k in losses)
        gs = grad_scaler.get_scale() if grad_scaler else 1.0
        if self.balancer is not None:
            self.balancer.backward(losses, [out["mag"], out["pha"]], backprop_scale=gs)
            log.update(self.balancer.metrics)
        else:
            (sum(self.weights[k] * v for k, v in losses.items()) * (loss_scale * gs)).backward()
        return log

    def state_dict(self) -> dict[str, Any]:
        return {"balancer": self.balancer.state_dict()} if self.balancer else {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self.balancer is not None and state.get("balancer"):
            self.balancer.load_state_dict(state["balancer"])


def build_criterion(model_name: str, tcfg: dict[str, Any]) -> SimpleCriterion | MPCriterion:
    """Chọn tiêu chí theo mô hình: `mp_ecgnet` -> MPCriterion (mục `train.mp_loss`), còn lại SimpleCriterion."""
    if model_name == "mp_ecgnet":
        return MPCriterion(tcfg.get("mp_loss"))
    return SimpleCriterion(tcfg.get("loss", "mse"))
