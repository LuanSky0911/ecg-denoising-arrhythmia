import numpy as np
import pytest
import torch

from src.denoising.baselines import (
    FCNDAE, UNet1D, bandpass_filter, build_model, classical_denoise, count_parameters, wavelet_denoise,
)

FS = 360


@pytest.mark.parametrize("model", [FCNDAE(), UNet1D(), UNet1D(channels=(8, 16, 32))])
def test_deep_output_shape_equals_input(model):
    x = torch.randn(3, 1, 1024)
    assert model(x).shape == x.shape


def test_build_model_from_config():
    m = build_model("unet1d", {"channels": [8, 16, 32, 64], "kernel": 5})
    assert m(torch.randn(2, 1, 512)).shape == (2, 1, 512)
    assert 50_000 < count_parameters(FCNDAE()) < 120_000  # cấu hình Chiang 2019: ~80k


def test_bandpass_removes_baseline_and_keeps_band():
    t = np.arange(4096) / FS
    ecg_like = np.sin(2 * np.pi * 10 * t)
    drift = 2 * np.sin(2 * np.pi * 0.1 * t) + 1.0
    out = bandpass_filter(ecg_like + drift, FS)
    mid = slice(500, -500)
    assert np.sqrt(np.mean((out[mid] - ecg_like[mid]) ** 2)) < 0.05


def test_classical_shapes_batched():
    x = np.random.default_rng(0).normal(size=(4, 1024))
    cfg = {"bandpass": {"low": 0.5, "high": 40.0, "order": 4},
           "wavelet": {"wavelet": "sym8", "level": None, "sigma": "finest", "baseline": "approx_zero"}}
    for name in ("bandpass", "wavelet", "bandpass_wavelet"):
        assert classical_denoise(name, x, FS, cfg).shape == x.shape


def test_wavelet_reduces_white_noise():
    rng = np.random.default_rng(0)
    t = np.arange(1024) / FS
    clean = np.sin(2 * np.pi * 5 * t)
    noisy = clean + 0.3 * rng.normal(size=1024)
    out = wavelet_denoise(noisy, FS, baseline="none", level=5)
    assert np.mean((out - clean) ** 2) < 0.5 * np.mean((noisy - clean) ** 2)
