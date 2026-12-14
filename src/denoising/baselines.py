"""Baseline khử nhiễu: bộ lọc cổ điển (bandpass, wavelet) và mạng học sâu (FCN-DAE, U-Net 1D).

Bộ lọc cổ điển nhận mảng `(..., L)` (lọc theo trục cuối, xử lý từng đoạn độc lập).
Vì cả hai bộ lọc đều tuyến tính / đồng biến theo thang đo (bandpass tuyến tính; ngưỡng
wavelet tỉ lệ với sigma ước lượng bằng MAD), lọc trên thang mV hay trên thang min-max
cho kết quả giống nhau sau khi min-max lại. Pipeline đánh giá lọc trên **thang mV**.

Tài liệu:
- Butterworth zero-phase: lọc thuận-nghịch (Gustafsson 1996), `scipy.signal.sosfiltfilt`
  (dạng SOS của `filtfilt`, ổn định số hơn với cạnh cắt 0.5 Hz ở fs = 360 Hz).
- Wavelet soft-threshold: Donoho (1995) "De-noising by soft-thresholding"; ngưỡng
  universal lambda = sigma * sqrt(2 ln N) (Donoho & Johnstone 1994); sigma = MAD/0.6745.
  Tùy chọn sigma riêng từng mức (Johnstone & Silverman 1997) có sẵn nhưng KHÔNG dùng mặc
  định: với đoạn 1024 mẫu, ở các mức thô năng lượng QRS chiếm ưu thế nên MAD ước lượng
  "nhiễu" quá lớn và xóa mất QRS (val Dataset I: RMSE 0.131 so với 0.093 khi dùng sigma
  mức mịn nhất).
- FCN-DAE: Chiang et al., "Noise Reduction in ECG Signals Using Fully Convolutional
  Denoising Autoencoders", IEEE Access 7 (2019) 60806-60813.
- U-Net: Ronneberger et al. (2015), bản 1D gọn; dùng lại cho thí nghiệm C4.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pywt
import torch
from scipy.signal import butter, sosfiltfilt
from torch import nn


# =========================================================================== cổ điển
def bandpass_filter(x: np.ndarray, fs: float, low: float = 0.5, high: float = 40.0, order: int = 4) -> np.ndarray:
    """Butterworth băng thông `[low, high]` Hz, zero-phase (thuận-nghịch, bậc hiệu dụng 2*order)."""
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def highpass_filter(x: np.ndarray, fs: float, cutoff: float = 0.5, order: int = 4) -> np.ndarray:
    """Butterworth thông cao zero-phase (loại baseline wander)."""
    sos = butter(order, cutoff, btype="highpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def _mad_sigma(d: np.ndarray) -> np.ndarray:
    """sigma = median(|d|) / 0.6745 theo trục cuối (giữ chiều)."""
    return np.median(np.abs(d), axis=-1, keepdims=True) / 0.6745


def wavelet_denoise(
    x: np.ndarray,
    fs: float,
    wavelet: str = "sym8",
    level: int | None = None,
    sigma: str = "finest",
    baseline: str = "approx_zero",
    baseline_cutoff: float = 0.7,
    mode: str = "symmetric",
) -> np.ndarray:
    """Khử nhiễu bằng ngưỡng mềm wavelet (DWT), xử lý từng đoạn theo trục cuối.

    Args:
        level: số mức phân rã. `None` -> mức nhỏ nhất sao cho dải xấp xỉ
            [0, fs / 2^(level+1)] <= `baseline_cutoff` Hz (360 Hz, 0.7 Hz -> level 8).
        sigma: "level" = sigma ước lượng riêng mỗi mức chi tiết (hợp với nhiễu màu);
            "finest" = một sigma từ mức chi tiết mịn nhất (Donoho 1995).
        baseline: "approx_zero" = đặt hệ số xấp xỉ mức sâu nhất bằng 0 (loại baseline
            wander dưới `baseline_cutoff`); "none" = giữ nguyên.

    Ngưỡng universal lambda = sigma * sqrt(2 ln N), N = độ dài đoạn.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[-1]
    if level is None:
        level = int(np.ceil(np.log2(fs / (2.0 * baseline_cutoff))))
    import warnings

    with warnings.catch_warnings():  # level vượt mức "an toàn" của pywt với đoạn 1024 mẫu
        warnings.simplefilter("ignore", UserWarning)
        coeffs = pywt.wavedec(x, wavelet, level=level, mode=mode, axis=-1)
    lam_factor = np.sqrt(2.0 * np.log(n))
    sigma_fine = _mad_sigma(coeffs[-1])
    out = [np.zeros_like(coeffs[0]) if baseline == "approx_zero" else coeffs[0]]
    for d in coeffs[1:]:
        s = _mad_sigma(d) if sigma == "level" else sigma_fine
        out.append(np.sign(d) * np.maximum(np.abs(d) - s * lam_factor, 0.0))  # soft threshold
    rec = pywt.waverec(out, wavelet, mode=mode, axis=-1)
    return rec[..., :n]


def bandpass_wavelet(x: np.ndarray, fs: float, bandpass: dict[str, Any], wavelet: dict[str, Any]) -> np.ndarray:
    """Wavelet soft-threshold rồi bandpass — cấu hình C3.

    Thứ tự wavelet -> bandpass là có chủ ý: sigma được ước lượng từ hệ số chi tiết mức mịn
    nhất (~90-180 Hz ở 360 Hz) của tín hiệu **thô**. Nếu bandpass 40 Hz trước thì dải đó
    gần như bằng 0, ngưỡng ~0 và wavelet không còn tác dụng (val Dataset I: 0.1010 = bandpass;
    thứ tự này: 0.0998). Baseline wander do bandpass loại nên wavelet giữ hệ số xấp xỉ.
    """
    y = wavelet_denoise(x, fs, **{**wavelet, "baseline": "none"})
    return bandpass_filter(y, fs, **bandpass)


def classical_denoise(name: str, x: np.ndarray, fs: float, cfg: dict[str, Any]) -> np.ndarray:
    """Gọi bộ lọc cổ điển theo tên với tham số từ mục `classical` của config."""
    if name == "bandpass":
        return bandpass_filter(x, fs, **cfg["bandpass"])
    if name == "wavelet":
        return wavelet_denoise(x, fs, **cfg["wavelet"])
    if name == "bandpass_wavelet":
        return bandpass_wavelet(x, fs, cfg["bandpass"], cfg["wavelet"])
    raise ValueError(f"Bộ lọc cổ điển không hợp lệ: {name}")


# =========================================================================== FCN-DAE
class FCNDAE(nn.Module):
    """FCN-based denoising autoencoder (Chiang et al., 2019).

    Encoder: 5 lớp Conv1d (kernel 16, stride 2) số kênh 40-20-20-20-40, rồi Conv1d 1 kênh
    stride 1 (biểu diễn nén L/32 x 1). Decoder đối xứng bằng ConvTranspose1d (stride 2),
    lớp cuối tuyến tính 1 kênh. Mỗi lớp ẩn: conv -> ELU -> BatchNorm. Lớp stride 1 dùng
    Conv1d `padding="same"` (tương đương Conv1DTranspose stride 1 của bản Keras gốc).
    """

    def __init__(self, channels: tuple[int, ...] = (40, 20, 20, 20, 40), kernel: int = 16, latent_channels: int = 1):
        super().__init__()
        pad = kernel // 2 - 1  # stride 2, kernel chẵn -> L/2 (Conv) và 2L (ConvTranspose)

        def act(c: int) -> list[nn.Module]:
            return [nn.ELU(), nn.BatchNorm1d(c)]

        enc: list[nn.Module] = []
        c_in = 1
        for c in channels:
            enc += [nn.Conv1d(c_in, c, kernel, stride=2, padding=pad), *act(c)]
            c_in = c
        enc += [nn.Conv1d(c_in, latent_channels, kernel, padding="same"), *act(latent_channels)]
        dec: list[nn.Module] = [nn.Conv1d(latent_channels, latent_channels, kernel, padding="same"), *act(latent_channels)]
        c_in = latent_channels
        for c in reversed(channels):
            dec += [nn.ConvTranspose1d(c_in, c, kernel, stride=2, padding=pad), *act(c)]
            c_in = c
        dec += [nn.Conv1d(c_in, 1, kernel, padding="same")]
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)
        self.downsample = 2 ** len(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, L), L chia hết cho 2^len(channels)."""
        return self.decoder(self.encoder(x))


# =========================================================================== U-Net 1D
class _ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, kernel: int):
        super().__init__(
            nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.1),
            nn.Conv1d(c_out, c_out, kernel, padding=kernel // 2, bias=False), nn.BatchNorm1d(c_out), nn.LeakyReLU(0.1),
        )


class UNet1D(nn.Module):
    """U-Net 1D gọn: `len(channels) - 1` tầng hạ mẫu (MaxPool 2), skip connection nối kênh,
    tăng mẫu bằng ConvTranspose1d (k=2, s=2), đầu ra Conv1d 1x1 tuyến tính.

    Args:
        in_channels / out_channels: số kênh vào / ra (1 cho đơn kênh MLII).
        channels: số kênh mỗi tầng, phần tử cuối là bottleneck.
        kernel: kích thước kernel (lẻ).
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 channels: tuple[int, ...] = (16, 32, 64, 128, 256), kernel: int = 9):
        super().__init__()
        self.downs = nn.ModuleList([_ConvBlock(in_channels, channels[0], kernel)])
        for a, b in zip(channels[:-1], channels[1:]):
            self.downs.append(_ConvBlock(a, b, kernel))
        self.pool = nn.MaxPool1d(2)
        self.ups = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for a, b in zip(reversed(channels[1:]), reversed(channels[:-1])):
            self.ups.append(nn.ConvTranspose1d(a, b, 2, stride=2))
            self.up_blocks.append(_ConvBlock(2 * b, b, kernel))
        self.head = nn.Conv1d(channels[0], out_channels, 1)
        self.downsample = 2 ** (len(channels) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, L), L chia hết cho 2^(len(channels)-1)."""
        skips = []
        for i, block in enumerate(self.downs):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()
        for up, block in zip(self.ups, self.up_blocks):
            x = block(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


# =========================================================================== registry
DEEP_MODELS = {"fcn_dae": FCNDAE, "unet1d": UNet1D}
# Mọi mô hình học sâu dùng được với train/evaluate; mp_ecgnet nạp lười (src/denoising/mp_ecgnet.py).
DEEP_MODEL_NAMES: tuple[str, ...] = (*DEEP_MODELS, "mp_ecgnet")


def build_model(name: str, cfg: dict[str, Any]) -> nn.Module:
    """Tạo mạng theo tên với tham số trong mục `models.<name>` của config."""
    if name == "mp_ecgnet":
        from src.denoising.mp_ecgnet import MPECGNet

        return MPECGNet(**(cfg or {}))
    if name not in DEEP_MODELS:
        raise ValueError(f"Mô hình không hợp lệ: {name} (có {list(DEEP_MODEL_NAMES)})")
    kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in (cfg or {}).items()}
    return DEEP_MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    """Số tham số huấn luyện được."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
