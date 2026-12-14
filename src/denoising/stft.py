"""STFT / iSTFT cho MP-ECGNet: biên độ nén và pha.

Tham số mặc định theo Bảng II của bài báo MP-ECGNet (Huynh): fs 360 Hz, `n_fft` 256,
hop 16, cửa sổ Hann dài 64 (zero-pad đối xứng lên 256 bởi `torch.stft`). Với đoạn
1024 mẫu và `center=True` (pad phản xạ) -> 129 bin tần số x 65 khung.
(Bảng II ghi "Window length 64 — Same as n_fft in most cases": giá trị dùng là 64.)

Biên độ nén `|Y|^c` với c = 0.3 và cách tính pha (có epsilon) theo MP-SENet
(Lu et al., Interspeech 2023 / Neural Networks 2025), `dataset.py` trong
github.com/yxlu-0102/MP-SENet (MIT License, Copyright (c) 2023 Yexin Lu). Đây là
bản viết lại, không import code gốc.

Mọi hàm nhận/trả tensor PyTorch và khả vi.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

MAG_EPS = 1e-9          # trong sqrt(re^2 + im^2 + eps) — như MP-SENet
PHA_EPS_IM = 1e-10      # atan2(im + 1e-10, re + 1e-5) — như MP-SENet
PHA_EPS_RE = 1e-5


@dataclass(frozen=True)
class STFTConfig:
    """Tham số STFT (đọc từ mục `models.mp_ecgnet.stft` của YAML)."""

    n_fft: int = 256
    hop_length: int = 16
    win_length: int = 64
    window: str = "hann"
    center: bool = True
    compress_factor: float = 0.3

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "STFTConfig":
        return cls(**(d or {}))

    @property
    def n_freq(self) -> int:
        """Số bin tần số = n_fft // 2 + 1 (129 với n_fft = 256)."""
        return self.n_fft // 2 + 1

    def n_frames(self, length: int) -> int:
        """Số khung STFT cho tín hiệu dài `length` (65 với 1024 mẫu, hop 16, center)."""
        return 1 + length // self.hop_length if self.center else 1 + (length - self.n_fft) // self.hop_length


def _window(cfg: STFTConfig, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if cfg.window != "hann":
        raise ValueError(f"Chỉ hỗ trợ cửa sổ hann (nhận {cfg.window}).")
    # periodic Hann (mặc định của torch.hann_window) thỏa NOLA với hop 16 / win 64
    return torch.hann_window(cfg.win_length, device=device, dtype=dtype)


def stft(x: torch.Tensor, cfg: STFTConfig) -> torch.Tensor:
    """Phổ phức `(B, F, T)` của tín hiệu `(B, L)`."""
    return torch.stft(x, cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length,
                      window=_window(cfg, x.device, x.dtype), center=cfg.center, pad_mode="reflect",
                      normalized=False, onesided=True, return_complex=True)


def istft(spec: torch.Tensor, cfg: STFTConfig, length: int) -> torch.Tensor:
    """Tín hiệu `(B, length)` từ phổ phức `(B, F, T)` (overlap-add, chuẩn hóa cửa sổ)."""
    real_dtype = spec.real.dtype
    return torch.istft(spec, cfg.n_fft, hop_length=cfg.hop_length, win_length=cfg.win_length,
                       window=_window(cfg, spec.device, real_dtype), center=cfg.center,
                       normalized=False, onesided=True, length=length)


def mag_pha_stft(x: torch.Tensor, cfg: STFTConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(mag_c, pha, com)` từ tín hiệu `(B, L)`.

    - `mag_c = (sqrt(re^2 + im^2 + 1e-9))^c` — biên độ nén, `(B, F, T)`.
    - `pha = atan2(im + 1e-10, re + 1e-5)` — pha trong (-pi, pi], `(B, F, T)`.
    - `com = stack(mag_c cos(pha), mag_c sin(pha))` — phổ phức **nén**, `(B, F, T, 2)`.
    """
    s = torch.view_as_real(stft(x, cfg))
    mag = torch.sqrt(s.pow(2).sum(-1) + MAG_EPS)
    pha = torch.atan2(s[..., 1] + PHA_EPS_IM, s[..., 0] + PHA_EPS_RE)
    mag_c = mag.pow(cfg.compress_factor)
    return mag_c, pha, mag_pha_to_com(mag_c, pha)


def mag_pha_to_com(mag: torch.Tensor, pha: torch.Tensor) -> torch.Tensor:
    """Ghép biên độ và pha thành phổ phức dạng thực `(..., 2)`."""
    return torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)


def mag_pha_istft(mag_c: torch.Tensor, pha: torch.Tensor, cfg: STFTConfig, length: int) -> torch.Tensor:
    """Giải nén biên độ (`^(1/c)`), ghép với pha, rồi iSTFT -> `(B, length)`."""
    mag = mag_c.pow(1.0 / cfg.compress_factor)
    return istft(torch.complex(mag * torch.cos(pha), mag * torch.sin(pha)), cfg, length)
