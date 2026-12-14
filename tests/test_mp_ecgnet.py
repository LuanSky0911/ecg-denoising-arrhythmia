import torch

from src.denoising.baselines import build_model, count_parameters
from src.denoising.mp_ecgnet import MPECGNet
from src.utils.config import load_config


def test_end_to_end_shapes():
    torch.manual_seed(0)
    m = MPECGNet().eval()
    x = torch.rand(2, 1, 1024)
    out = m.enhance(x[:, 0])
    assert out["mag"].shape == out["pha"].shape == (2, 129, 65)
    assert out["com"].shape == (2, 129, 65, 2)
    assert out["wav"].shape == (2, 1024)
    y = m(x)
    assert y.shape == (2, 1, 1024) and torch.isfinite(y).all()


def test_mask_range_and_phase_range():
    m = MPECGNet().eval()
    x = torch.rand(1, 1, 1024)
    from src.denoising.stft import mag_pha_stft
    mag_n, pha_n, _ = mag_pha_stft(x[:, 0], m.stft_cfg)
    mag_g, pha_g = m.forward_spec(mag_n, pha_n)
    ratio = mag_g / mag_n
    assert ratio.min() >= 0 and ratio.max() <= 2.0 + 1e-5  # learnable sigmoid, beta = 2
    assert pha_g.abs().max() <= torch.pi + 1e-5


def test_parameter_count_close_to_paper():
    n = count_parameters(MPECGNet())
    assert n == 2_263_300  # MP-SENet bản Transformer, 64 kênh; bài MP-ECGNet ghi "2.0M"
    assert 1.9e6 < count_parameters(MPECGNet(channels=60)) < 2.1e6


def test_batch_independence():
    """Đầu ra một mẫu không phụ thuộc các mẫu khác trong batch (khác code gốc MP-SENet)."""
    torch.manual_seed(1)
    m = MPECGNet().eval()
    x = torch.rand(3, 1, 1024)
    with torch.no_grad():
        a = m(x)[0]
        b = m(x[:1])[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_build_from_yaml_config():
    cfg = load_config("configs/denoise_mpecgnet_dataset1.yaml")
    m = build_model("mp_ecgnet", cfg["models"]["mp_ecgnet"])
    assert isinstance(m, MPECGNet)
    assert m.stft_cfg.n_fft == 256 and m.stft_cfg.hop_length == 16 and m.stft_cfg.win_length == 64


def test_gradient_flows_to_input():
    """Cần cho fine-tune task-aware: gradient lan về tín hiệu đầu vào."""
    m = MPECGNet(channels=16, num_tf_blocks=1)
    x = torch.rand(2, 1, 1024, requires_grad=True)
    m(x).pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
