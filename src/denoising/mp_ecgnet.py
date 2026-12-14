"""MP-ECGNet (Huynh, bài báo GVHD) = MP-SENet áp dụng cho ECG.

Kiến trúc bám MP-SENet bản Transformer (Lu, Ai, Ling, "Explicit Estimation of Magnitude
and Phase Spectra in Parallel for High-Quality Speech Enhancement", Neural Networks 2025;
bản hội nghị: Interspeech 2023). Viết lại theo `models/model.py` + `models/transformer.py`
của github.com/yxlu-0102/MP-SENet (commit 89932cf, MIT License, Copyright (c) 2023 Yexin Lu);
không import code gốc. Thay đổi so với MP-SENet:

1. Tham số STFT theo Bảng II của bài MP-ECGNet (n_fft 256, hop 16, win 64 Hann) ->
   129 bin tần số x 65 khung cho đoạn 1024 mẫu (`src/denoising/stft.py`).
2. Bỏ metric discriminator dựa trên PESQ (không áp dụng cho ECG); loss xem `losses.py`.
3. **Trục attention:** code gốc truyền tensor `(b*f, t, c)` vào `nn.MultiheadAttention` và
   `nn.GRU` với `batch_first=False` mặc định, nên attention/GRU thực ra chạy dọc trục `b*f`
   (trộn cả các mẫu trong batch), không phải dọc trục thời gian như mô tả trong bài báo.
   Ở đây dùng `batch_first=True`: khối "time" chú ý dọc trục thời gian, khối "freq" dọc
   trục tần số, đúng mô tả của cả hai bài báo, và đầu ra **không phụ thuộc vào các mẫu
   khác trong batch** (cần cho `denoise()` và cho fine-tune task-aware). Số tham số không đổi.
   Tùy chọn `batch_first=False` tái hiện đúng code gốc (GVHD trả lời "dùng code gốc", xem
   `docs/paper_details.md` A6): đầu ra khi đó **phụ thuộc các mẫu khác trong batch**, nên phải
   huấn luyện và suy luận với batch cố định (`common.check_batch_config`, `common.predict`).

Luồng dữ liệu (Fig. 4 bài MP-ECGNet):
    x (B,1,L) -> STFT -> [|Y|^c, angle(Y)] (B,2,T,F)
    -> DenseEncoder: Conv 1x1 -> IN -> PReLU -> Dilated DenseNet -> Conv(1,3) stride (1,2) -> IN -> PReLU
       (F: 129 -> 65)
    -> N x TF-Transformer (time rồi freq)
    -> MaskDecoder: Dilated DenseNet -> sub-pixel Conv -> IN -> PReLU -> Conv(1,2) -> learnable sigmoid (beta)
       (F: 65 -> 130 -> 129), mặt nạ nhân với |Y|^c
    -> PhaseDecoder: Dilated DenseNet -> sub-pixel Conv -> IN -> PReLU -> 2 Conv(1,2) song song (r, i) -> atan2
    -> giải nén biên độ, ghép pha -> iSTFT -> (B,1,L)
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from src.denoising.stft import STFTConfig, mag_pha_istft, mag_pha_stft, mag_pha_to_com


# =========================================================================== khối cơ bản
class LearnableSigmoid2d(nn.Module):
    """`beta * sigmoid(slope * x)`, `slope` học được riêng cho từng bin tần số (MP-SENet)."""

    def __init__(self, n_freq: int, beta: float = 2.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(n_freq, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, F, T)."""
        return self.beta * torch.sigmoid(self.slope * x)


class SPConvTranspose2d(nn.Module):
    """Sub-pixel convolution: Conv2d ra `out*r` kênh rồi xếp lại để phóng trục tần số `r` lần."""

    def __init__(self, c_in: int, c_out: int, kernel_size: tuple[int, int], r: int = 2):
        super().__init__()
        self.pad = nn.ConstantPad2d((1, 1, 0, 0), 0.0)
        self.conv = nn.Conv2d(c_in, c_out * r, kernel_size)
        self.r = r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(self.pad(x))                       # (B, c*r, T, F)
        b, c, t, f = out.shape
        out = out.view(b, self.r, c // self.r, t, f).permute(0, 2, 3, 4, 1)
        return out.contiguous().view(b, c // self.r, t, f * self.r)


def _conv_in_prelu(conv: nn.Module, c: int) -> list[nn.Module]:
    return [conv, nn.InstanceNorm2d(c, affine=True), nn.PReLU(c)]


class DilatedDenseBlock(nn.Module):
    """Dilated DenseNet: `depth` lớp Conv2d (kernel (2,3)), dilation 2^i theo trục thời gian
    (pad nhân quả theo thời gian, đối xứng theo tần số), đầu vào mỗi lớp là nối kênh của mọi
    đầu ra trước đó."""

    def __init__(self, channels: int, depth: int = 4, kernel_size: tuple[int, int] = (2, 3)):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(depth):
            d = 2 ** i
            self.layers.append(nn.Sequential(
                nn.ConstantPad2d((1, 1, d, 0), 0.0),
                *_conv_in_prelu(nn.Conv2d(channels * (i + 1), channels, kernel_size, dilation=(d, 1)), channels),
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip = x
        for layer in self.layers:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    """Encoder chung: (B, 2, T, F) -> (B, C, T, ceil(F/2))."""

    def __init__(self, in_channels: int, channels: int, depth: int):
        super().__init__()
        self.conv_in = nn.Sequential(*_conv_in_prelu(nn.Conv2d(in_channels, channels, (1, 1)), channels))
        self.dense = DilatedDenseBlock(channels, depth)
        self.conv_out = nn.Sequential(*_conv_in_prelu(nn.Conv2d(channels, channels, (1, 3), (1, 2), padding=(0, 1)), channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.dense(self.conv_in(x)))


class MaskDecoder(nn.Module):
    """Magnitude mask decoder -> mặt nạ `(B, F, T)` trong (0, beta)."""

    def __init__(self, channels: int, depth: int, n_freq: int, beta: float):
        super().__init__()
        self.dense = DilatedDenseBlock(channels, depth)
        self.up = nn.Sequential(*_conv_in_prelu(SPConvTranspose2d(channels, channels, (1, 3), 2), channels),
                                nn.Conv2d(channels, 1, (1, 2)))
        self.lsigmoid = LearnableSigmoid2d(n_freq, beta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(self.dense(x))                    # (B, 1, T, F)
        return self.lsigmoid(x[:, 0].transpose(1, 2))  # (B, F, T)


class PhaseDecoder(nn.Module):
    """Phase decoder với ước lượng song song: hai Conv2d cho phần "thực" và "ảo" giả, pha = atan2."""

    def __init__(self, channels: int, depth: int):
        super().__init__()
        self.dense = DilatedDenseBlock(channels, depth)
        self.up = nn.Sequential(*_conv_in_prelu(SPConvTranspose2d(channels, channels, (1, 3), 2), channels))
        self.conv_r = nn.Conv2d(channels, 1, (1, 2))
        self.conv_i = nn.Conv2d(channels, 1, (1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up(self.dense(x))
        pha = torch.atan2(self.conv_i(x), self.conv_r(x))  # (B, 1, T, F)
        return pha[:, 0].transpose(1, 2)                    # (B, F, T)


# =========================================================================== TF-Transformer
class GRUFFN(nn.Module):
    """FFN của MP-SENet: GRU hai chiều (ẩn 2*d) -> LeakyReLU -> Linear về d."""

    def __init__(self, d_model: int, dropout: float = 0.0, batch_first: bool = True):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model * 2, 1, bidirectional=True, batch_first=batch_first)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model * 4, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gru(x)
        return self.linear(self.dropout(F.leaky_relu(x)))


class TransformerBlock(nn.Module):
    """Pre-norm: x + MHA(LN(x)); x + GRUFFN(LN(x)); LN cuối (như MP-SENet). x: (N, S, C)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, batch_first: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=batch_first)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = GRUFFN(d_model, dropout, batch_first)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop1(self.attn(h, h, h, need_weights=False)[0])
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return self.norm3(x)


class TFTransformerBlock(nn.Module):
    """Attention dọc trục thời gian rồi dọc trục tần số, mỗi bước có residual. x: (B, C, T, F)."""

    def __init__(self, channels: int, n_heads: int, dropout: float = 0.0, batch_first: bool = True):
        super().__init__()
        self.time = TransformerBlock(channels, n_heads, dropout, batch_first)
        self.freq = TransformerBlock(channels, n_heads, dropout, batch_first)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, f = x.shape
        x = x.permute(0, 3, 2, 1).reshape(b * f, t, c)      # chuỗi theo thời gian
        x = self.time(x) + x
        x = x.view(b, f, t, c).transpose(1, 2).reshape(b * t, f, c)  # chuỗi theo tần số
        x = self.freq(x) + x
        return x.view(b, t, f, c).permute(0, 3, 1, 2).contiguous()


# =========================================================================== mô hình
class MPECGNet(nn.Module):
    """MP-ECGNet: đầu vào/ra miền thời gian `(B, 1, L)` để dùng chung pipeline với baseline.

    Args:
        stft: tham số STFT (`STFTConfig`), mặc định theo Bảng II.
        channels: số kênh dense (MP-SENet: 64).
        num_tf_blocks: số khối TF-Transformer (MP-SENet: 4).
        n_heads: số head attention (MP-SENet: 4).
        dense_depth: số lớp trong Dilated DenseNet (MP-SENet: 4).
        beta: hệ số learnable sigmoid (MP-SENet: 2.0).
        dropout: dropout trong Transformer (MP-SENet: 0).
        batch_first: True (mặc định) = attention/GRU dọc đúng trục thời gian/tần số, đầu ra độc
            lập giữa các mẫu; False = đúng code MP-SENet gốc, dọc trục `b*f` / `b*t` (đầu ra phụ
            thuộc batch, `self.batch_dependent = True`). Số tham số như nhau.
    """

    def __init__(self, stft: dict[str, Any] | None = None, channels: int = 64, num_tf_blocks: int = 4,
                 n_heads: int = 4, dense_depth: int = 4, beta: float = 2.0, dropout: float = 0.0,
                 batch_first: bool = True):
        super().__init__()
        self.stft_cfg = STFTConfig.from_dict(stft)
        self.batch_dependent = not batch_first
        n_freq = self.stft_cfg.n_freq
        self.encoder = DenseEncoder(2, channels, dense_depth)
        self.tf_blocks = nn.ModuleList([TFTransformerBlock(channels, n_heads, dropout, batch_first) for _ in range(num_tf_blocks)])
        self.mask_decoder = MaskDecoder(channels, dense_depth, n_freq, beta)
        self.phase_decoder = PhaseDecoder(channels, dense_depth)
        # Mixed precision tùy chọn (train.amp): chỉ phần mạng chạy trong autocast; STFT/iSTFT,
        # nén/giải nén biên độ và mọi loss luôn ở fp32. None = fp32 hoàn toàn (mặc định).
        self.amp_dtype: torch.dtype | None = None

    def forward_spec(self, mag_c: torch.Tensor, pha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Từ phổ nhiễu `(B, F, T)` (biên độ nén, pha) -> (biên độ nén, pha) đã khử nhiễu."""
        x = torch.stack((mag_c, pha), dim=1).transpose(2, 3)  # (B, 2, T, F)
        x = self.encoder(x)
        for blk in self.tf_blocks:
            x = blk(x)
        return mag_c * self.mask_decoder(x), self.phase_decoder(x)

    def enhance(self, wav: torch.Tensor) -> dict[str, torch.Tensor]:
        """Chạy đầy đủ trên tín hiệu `(B, L)`; trả về dict `mag`, `pha`, `com` (B,F,T[,2]) và `wav` (B, L).

        Dùng cho huấn luyện: các loss phổ dùng `mag`/`pha`/`com`, loss thời gian dùng `wav`.
        """
        length = wav.shape[-1]
        mag_n, pha_n, _ = mag_pha_stft(wav, self.stft_cfg)
        if self.amp_dtype is not None:
            with torch.autocast(device_type=wav.device.type, dtype=self.amp_dtype):
                mag_g, pha_g = self.forward_spec(mag_n, pha_n)
            mag_g, pha_g = mag_g.float(), pha_g.float()
        else:
            mag_g, pha_g = self.forward_spec(mag_n, pha_n)
        return {"mag": mag_g, "pha": pha_g, "com": mag_pha_to_com(mag_g, pha_g),
                "wav": mag_pha_istft(mag_g, pha_g, self.stft_cfg, length)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, L) -> (B, 1, L)."""
        return self.enhance(x[:, 0])["wav"][:, None]
