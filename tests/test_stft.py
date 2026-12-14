import numpy as np
import pytest
import torch

from src.denoising.stft import STFTConfig, istft, mag_pha_istft, mag_pha_stft, stft


def _ecg_like(n: int = 4, length: int = 1024, dtype=torch.float32) -> torch.Tensor:
    """Tín hiệu giả ECG trong [0, 1]: xung hẹp lặp lại + sóng chậm + nhiễu."""
    g = torch.Generator().manual_seed(0)
    t = torch.arange(length, dtype=torch.float64) / 360
    beats = sum(torch.exp(-((t - c) ** 2) / (2 * 0.01 ** 2)) for c in np.arange(0.3, 2.9, 0.8))
    x = 0.4 + 0.5 * beats + 0.05 * torch.sin(2 * np.pi * 0.3 * t)
    x = x[None].repeat(n, 1) + 0.02 * torch.randn(n, length, generator=g, dtype=torch.float64)
    return x.to(dtype)


def test_paper_table2_shapes():
    cfg = STFTConfig()
    assert (cfg.n_fft, cfg.hop_length, cfg.win_length, cfg.window) == (256, 16, 64, "hann")
    spec = stft(_ecg_like(), cfg)
    assert spec.shape == (4, 129, 65)
    assert cfg.n_freq == 129 and cfg.n_frames(1024) == 65


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stft_istft_perfect_reconstruction(dtype):
    x = _ecg_like(dtype=dtype)
    cfg = STFTConfig()
    err = (istft(stft(x, cfg), cfg, 1024) - x).abs().max().item()
    assert err < 1e-5


def test_mag_pha_roundtrip_with_compression():
    x = _ecg_like(dtype=torch.float32)
    cfg = STFTConfig()
    mag_c, pha, com = mag_pha_stft(x, cfg)
    assert mag_c.shape == pha.shape == (4, 129, 65) and com.shape == (4, 129, 65, 2)
    assert pha.abs().max() <= np.pi + 1e-6
    # biên độ nén đúng bằng |Y|^0.3 (ngoài epsilon)
    np.testing.assert_allclose(mag_c.numpy(), (stft(x, cfg).abs() ** 0.3).numpy(), rtol=1e-3, atol=1e-3)
    assert (mag_pha_istft(mag_c, pha, cfg, 1024) - x).abs().max().item() < 1e-5


def test_stft_differentiable():
    x = _ecg_like(n=2).requires_grad_(True)
    cfg = STFTConfig()
    mag_c, pha, _ = mag_pha_stft(x, cfg)
    y = mag_pha_istft(mag_c, pha, cfg, 1024)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
