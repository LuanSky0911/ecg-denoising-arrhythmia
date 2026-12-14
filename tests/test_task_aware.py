"""Fine-tune task-aware (C6): gradient chỉ vào U-Net, BN cố định, không DS2 trong train/val, lambda = 0, cắt nhịp torch."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from src.classification.quick_two_class import SimpleCNN1D, cut_beats
from src.data.datasets_paper import apply_minmax, invert_minmax, minmax_params
from src.denoising.baselines import UNet1D
from src.pipeline.task_aware import (
    BeatIndex, cut_beats_torch, freeze_classifier, load_cfg, set_denoiser_train_mode, task_aware_loss,
)
from src.utils.config import load_config

CONFIG = "configs/task_aware_unet_heavy.yaml"
BEFORE, AFTER, L = 20, 30, 128


def _setup(seed: int = 0):
    """U-Net và CNN nhỏ (cùng lớp với thí nghiệm thật), một batch đoạn có nhịp."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    unet = UNet1D(channels=(4, 8), kernel=3)
    # thống kê BN khác mặc định để thấy rõ nếu bị cập nhật
    for m in unet.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    clf = freeze_classifier(SimpleCNN1D([4, 8], 5, 0.2, n_classes=3, rr_dim=8))
    clean = rng.normal(size=(4, L))
    noisy = clean + rng.normal(scale=2.0, size=(4, L))
    lo, hi = minmax_params(noisy)
    x, y = apply_minmax(noisy, lo, hi), apply_minmax(clean, lo, hi)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    beat_seg = torch.tensor([0, 0, 1, 2, 3, 3])
    beat_rel = torch.tensor([25, 70, 40, 90, 30, 60])
    rr = torch.randn(6, 8)
    labels = torch.tensor([0, 1, 2, 0, 2, 1])
    ce = nn.CrossEntropyLoss(weight=torch.tensor([0.5, 2.0, 1.5]))
    return unet, clf, (t(x), t(y), t(lo), t(hi), beat_seg, beat_rel, rr, labels), ce


def _bn_stats(model: nn.Module) -> list[torch.Tensor]:
    return [b.clone() for n, b in model.named_buffers() if "running" in n or "num_batches" in n]


def test_gradient_only_into_unet_and_cnn_unchanged():
    unet, clf, batch, ce = _setup()
    clf_before = [p.clone() for p in clf.parameters()]
    unet_before = [p.clone() for p in unet.parameters()]
    opt = torch.optim.Adam(unet.parameters(), lr=1e-3)
    set_denoiser_train_mode(unet, freeze_bn_stats=True)
    loss, _, ce_v = task_aware_loss(unet, clf, *batch, lam=1.0, ce=ce, before=BEFORE, after=AFTER)
    loss.backward()
    assert np.isfinite(ce_v)
    assert all(p.grad is None for p in clf.parameters())
    assert all(not p.requires_grad for p in clf.parameters())
    assert all(p.grad is not None for p in unet.parameters())
    opt.step()
    assert all(torch.equal(a, b) for a, b in zip(clf_before, clf.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(unet_before, unet.parameters()))
    assert not clf.training  # dropout tắt, BN của CNN dùng thống kê đã học


def test_ce_gradient_reaches_unet():
    """Phần CE thực sự đổi gradient của U-Net (cắt nhịp khả vi), không chỉ phần MSE."""
    unet, clf, batch, ce = _setup()
    set_denoiser_train_mode(unet, True)
    g = {}
    for lam in (0.0, 1.0):
        unet.zero_grad()
        loss, _, _ = task_aware_loss(unet, clf, *batch, lam=lam, ce=ce, before=BEFORE, after=AFTER)
        loss.backward()
        g[lam] = torch.cat([p.grad.flatten() for p in unet.parameters()])
    assert not torch.allclose(g[0.0], g[1.0])


def test_bn_statistics_frozen_in_unet_and_cnn():
    unet, clf, batch, ce = _setup()
    before_u, before_c = _bn_stats(unet), _bn_stats(clf)
    opt = torch.optim.Adam(unet.parameters(), lr=1e-3)
    for _ in range(3):
        set_denoiser_train_mode(unet, freeze_bn_stats=True)
        opt.zero_grad()
        loss, _, _ = task_aware_loss(unet, clf, *batch, lam=0.5, ce=ce, before=BEFORE, after=AFTER)
        loss.backward()
        opt.step()
    assert all(torch.equal(a, b) for a, b in zip(before_u, _bn_stats(unet)))
    assert all(torch.equal(a, b) for a, b in zip(before_c, _bn_stats(clf)))
    assert unet.training and all(not m.training for m in unet.modules() if isinstance(m, nn.BatchNorm1d))
    # đối chứng: không đóng băng thì thống kê có đổi (test trên không vô nghĩa)
    set_denoiser_train_mode(unet, freeze_bn_stats=False)
    task_aware_loss(unet, clf, *batch, lam=0.5, ce=ce, before=BEFORE, after=AFTER)
    assert any(not torch.equal(a, b) for a, b in zip(before_u, _bn_stats(unet)))


def test_lambda_zero_loss_equals_mse():
    unet, clf, batch, ce = _setup()
    set_denoiser_train_mode(unet, True)
    x, y = batch[0], batch[1]
    loss, mse, ce_v = task_aware_loss(unet, clf, *batch, lam=0.0, ce=ce, before=BEFORE, after=AFTER)
    ref = torch.mean((unet(x[:, None])[:, 0] - y) ** 2)
    assert torch.allclose(loss, ref) and abs(mse - float(ref)) < 1e-6
    assert np.isfinite(ce_v)  # CE vẫn ghi log
    loss1, mse1, ce1 = task_aware_loss(unet, clf, *batch, lam=0.3, ce=ce, before=BEFORE, after=AFTER)
    assert abs(float(loss1) - (mse1 + 0.3 * ce1)) < 1e-5


def test_torch_cut_matches_numpy_cut():
    """Cắt + z-score bản torch khớp `cut_beats` numpy trên đầu ra đã đưa về mV như `NoisyRefFilter`."""
    rng = np.random.default_rng(3)
    noisy = rng.normal(scale=3.0, size=(5, 1024)) + 1.0
    out_n = rng.uniform(size=(5, 1024))  # đầu ra U-Net ở thang noisy_ref
    lo, hi = minmax_params(noisy)
    seg = np.array([0, 0, 1, 3, 4, 4, 4])
    rel = np.array([90, 500, 913, 300, 90, 600, 914])
    ref = cut_beats(invert_minmax(out_n, lo, hi), seg, rel, 90, 110)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    out_mv = t(out_n) * (t(hi) - t(lo)).clamp_min(1e-8) + t(lo)
    got = cut_beats_torch(out_mv, torch.as_tensor(seg), torch.as_tensor(rel), 90, 110).numpy()
    assert got.shape == ref.shape == (7, 200)
    np.testing.assert_allclose(got, ref, atol=1e-4)


def test_torch_cut_flat_beat_no_nan_grad():
    sig = torch.zeros(1, 300, requires_grad=True)
    out = cut_beats_torch(sig, torch.tensor([0]), torch.tensor([100]), 90, 110)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(sig.grad).all()


def test_beat_index_gather():
    seg = np.array([2, 0, 2, 1, 0, 2])
    idx = BeatIndex(seg, 4)
    beats, local = idx.gather(np.array([2, 3, 0]))
    assert beats.tolist() == [0, 2, 5, 1, 4] and local.tolist() == [0, 0, 0, 2, 2]


def test_config_and_debug():
    cfg = load_cfg(CONFIG, [], debug=False)
    assert cfg["finetune"]["lr"] == 1e-4 and cfg["_lambdas"] == [0.01, 0.1, 1.0]
    assert cfg["finetune"]["control_lambda"] == 0.0 and cfg["finetune"]["freeze_bn_stats"] is True
    assert cfg["_classify"]["denoise_config"] == "configs/denoise_unet_dataset4_heavy.yaml"
    assert cfg["task"] == "NSV" and cfg["_classify"]["tasks"]["NSV"] == ["N", "S", "V"]
    assert cfg["eval"]["c2_results"] == load_config(cfg["classify_config"])["paths"]["results_dir"]
    dbg = load_cfg(CONFIG, [], debug=True)
    assert all(v.endswith("_debug") for v in dbg["paths"].values())
    assert dbg["finetune"]["device"] == "cpu"


def test_no_ds2_in_train_val(raw_dirs):
    """(c) Dữ liệu train/val của fine-tune (đoạn và nhịp) không chứa bản ghi DS2 nào; test chỉ có DS2."""
    from src.data.splits import load_splits
    from src.pipeline.task_aware import check_no_ds2, make_train_pack, make_val_pack, prepare

    cfg = load_cfg(CONFIG, ["debug.max_segments=12"], debug=True)
    td = prepare(cfg)
    sp = load_splits("configs/splits.yaml")
    ds2 = set(sp.ds2)
    for part in ("train", "val"):
        assert not set(td.data.records(part).tolist()) & ds2
        assert not set(td.tables[part]["record"].tolist()) & ds2
    assert set(td.data.records("test").tolist()) <= ds2
    vp = make_val_pack(td)
    assert len(vp.noisy) == len(td.data.split["val"]) * len(td.data.noise_types)
    pack = make_train_pack(td, 1.0)
    assert len(pack.seg_weight) == len(td.data.split["train"])
    td.tables["train"]["record"][0] = sp.ds2[0]
    with pytest.raises(ValueError):
        check_no_ds2(td)
