import math

import pytest
import torch

from src.denoising.losses import (
    Balancer, MPCriterion, anti_wrapping, mp_losses, phase_losses, si_snr,
)
from src.denoising.mp_ecgnet import MPECGNet
from src.denoising.stft import STFTConfig, mag_pha_istft, mag_pha_stft


def _clean(n: int = 2) -> torch.Tensor:
    t = torch.arange(1024) / 360
    x = 0.5 + 0.4 * torch.sin(2 * math.pi * 1.2 * t) ** 15 + 0.05 * torch.sin(2 * math.pi * 7 * t)
    return x[None].repeat(n, 1) + 0.01 * torch.randn(n, 1024, generator=torch.Generator().manual_seed(0))


def test_anti_wrapping():
    x = torch.tensor([0.0, 2 * math.pi, -2 * math.pi, math.pi / 2, 2 * math.pi + 0.1])
    torch.testing.assert_close(anti_wrapping(x), torch.tensor([0.0, 0.0, 0.0, math.pi / 2, 0.1]), atol=1e-5, rtol=0)


def test_losses_zero_when_prediction_equals_target():
    cfg = STFTConfig()
    clean = _clean()
    mag, pha, com = mag_pha_stft(clean, cfg)
    out = {"mag": mag, "pha": pha, "com": com, "wav": mag_pha_istft(mag, pha, cfg, 1024)}
    losses = mp_losses(out, clean, cfg)
    for k in ("magnitude", "phase", "complex", "consistency", "time"):
        assert losses[k].item() < 1e-4, (k, losses[k].item())
    assert losses["si_snr"].item() < -60  # SI-SNR rất cao khi trùng khớp
    ip, gd, iaf = phase_losses(pha, pha + 2 * math.pi)  # lệch đúng 2*pi -> không phạt
    assert max(ip.item(), gd.item(), iaf.item()) < 1e-5


def test_si_snr_scale_invariant():
    clean = _clean()
    est = clean + 0.05 * torch.randn_like(clean)
    torch.testing.assert_close(si_snr(clean, est), si_snr(clean, 3.0 * est), atol=1e-3, rtol=0)


def test_balancer_ratios_and_gradient():
    """Hai loss có thang khác nhau 1000 lần: balancer chuẩn hóa gradient theo tỉ lệ trọng số."""
    y = torch.randn(4, 10, requires_grad=True)
    target = torch.zeros(4, 10)
    losses = {"a": 1000 * (y - target).pow(2).mean(), "b": (y - target).abs().mean()}
    bal = Balancer({"a": 1.0, "b": 1.0}, ema_decay=0.0)
    bal.backward(losses, [y])
    assert y.grad is not None and torch.isfinite(y.grad).all()
    # mỗi loss đóng góp chuẩn gradient (trung bình theo mẫu) ~ total_norm * 0.5
    assert pytest.approx(y.grad.norm(dim=1).mean().item(), rel=0.6) == 1.0


def test_balancer_disabled_is_weighted_sum():
    y = torch.randn(3, 5, requires_grad=True)
    y2 = y.detach().clone().requires_grad_(True)
    Balancer({"a": 0.5, "b": 2.0}, balance_grads=False).backward(
        {"a": y.pow(2).mean(), "b": y.abs().mean()}, [y])
    (0.5 * y2.pow(2).mean() + 2.0 * y2.abs().mean()).backward()
    torch.testing.assert_close(y.grad, y2.grad)


@pytest.mark.parametrize("use_balancer", [True, False])
def test_mp_criterion_step_backprop(use_balancer):
    torch.manual_seed(0)
    model = MPECGNet(channels=16, num_tf_blocks=1)
    crit = MPCriterion({"balancer": {"enabled": use_balancer}})
    x = (_clean() + 0.1 * torch.randn(2, 1024)).clamp(0, 1)[:, None]
    y = _clean()[:, None]
    log = crit.step(model, x, y)
    assert set(log) >= {"magnitude", "phase", "complex", "consistency", "time", "si_snr", "loss"}
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
