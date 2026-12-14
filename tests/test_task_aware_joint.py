"""C7 (fine-tune chung U-Net + CNN): gradient vào cả hai, BN U-Net cố định / BN CNN cập nhật, C0 gốc không đổi, config kế thừa,
không DS2 trong train/val, tỉ lệ biên độ QRS đúng trên ví dụ tổng hợp, nạp điều kiện cũ để ghép cặp."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from torch import nn

from src.classification.quick_two_class import SimpleCNN1D
from src.data.datasets_paper import apply_minmax, minmax_params
from src.denoising.baselines import UNet1D
from src.pipeline.task_aware import (
    compare_counts, criteria, freeze_classifier, hist_quantiles, is_joint, load_cfg, load_paired, qrs_edges, qrs_hist,
    qrs_log2_ratio, qrs_ptp, qrs_table, setup_models, set_train_modes, task_aware_loss,
)

CONFIG = "configs/task_aware_joint_unet_heavy.yaml"
C6_CONFIG = "configs/task_aware_unet_heavy.yaml"
BEFORE, AFTER, L = 20, 30, 128
FCFG = {"lr": 1e-3, "weight_decay": 0.0, "lr_classifier": 1e-3, "weight_decay_classifier": None}


def _setup(seed: int = 0):
    """U-Net và CNN nhỏ cùng lớp với thí nghiệm thật (CNN có BN + dropout), một batch đoạn có nhịp."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    unet = UNet1D(channels=(4, 8), kernel=3)
    for m in unet.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    clf = freeze_classifier(SimpleCNN1D([4, 8], 5, 0.5, n_classes=3, rr_dim=8))
    clean = rng.normal(size=(4, L))
    noisy = clean + rng.normal(scale=2.0, size=(4, L))
    lo, hi = minmax_params(noisy)
    x, y = apply_minmax(noisy, lo, hi), apply_minmax(clean, lo, hi)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    batch = (t(x), t(y), t(lo), t(hi), torch.tensor([0, 0, 1, 2, 3, 3]), torch.tensor([25, 70, 40, 90, 30, 60]),
             torch.randn(6, 8), torch.tensor([0, 1, 2, 0, 2, 1]))
    ce = nn.CrossEntropyLoss(weight=torch.tensor([0.5, 2.0, 1.5]))
    return unet, clf, batch, ce


def _bn(model: nn.Module) -> list[torch.Tensor]:
    return [b.clone() for n, b in model.named_buffers() if "running" in n]


def test_joint_gradient_into_unet_and_cnn():
    base, c0, batch, ce = _setup()
    c0_before = copy.deepcopy(c0.state_dict())
    unet, clf, opt = setup_models(base, c0, FCFG, joint=True, device=torch.device("cpu"))
    assert clf is not c0 and unet is not base
    u0 = [p.clone() for p in unet.parameters()]
    k0 = [p.clone() for p in clf.parameters()]
    set_train_modes(unet, clf, freeze_bn_stats=True, joint=True)
    loss, _, ce_v = task_aware_loss(unet, clf, *batch, lam=1.0, ce=ce, before=BEFORE, after=AFTER)
    loss.backward()
    assert np.isfinite(ce_v)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in unet.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in clf.parameters())
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(u0, unet.parameters()))
    assert all(not torch.equal(a, b) for a, b in zip(k0, clf.parameters()))
    # C0 gốc (dùng cho C0/C1/C4) không bị đổi, vẫn đóng băng
    assert all(torch.equal(v, c0.state_dict()[k]) for k, v in c0_before.items())
    assert all(not p.requires_grad for p in c0.parameters()) and not c0.training
    # hai nhóm tham số, lr CNN riêng
    assert len(opt.param_groups) == 2 and opt.param_groups[1]["lr"] == FCFG["lr_classifier"]


def test_joint_cnn_lr_separate():
    base, c0, _, _ = _setup()
    _, _, opt = setup_models(base, c0, {**FCFG, "lr_classifier": 3e-5, "weight_decay_classifier": 1e-4}, True,
                             torch.device("cpu"))
    assert opt.param_groups[0]["lr"] == 1e-3 and opt.param_groups[1]["lr"] == 3e-5
    assert opt.param_groups[0]["weight_decay"] == 0.0 and opt.param_groups[1]["weight_decay"] == 1e-4
    _, _, opt = setup_models(base, c0, {**FCFG, "lr_classifier": None}, True, torch.device("cpu"))
    assert opt.param_groups[1]["lr"] == 1e-3


def test_joint_bn_unet_frozen_cnn_updates():
    base, c0, batch, ce = _setup()
    unet, clf, opt = setup_models(base, c0, FCFG, joint=True, device=torch.device("cpu"))
    bu, bc = _bn(unet), _bn(clf)
    for _ in range(3):
        set_train_modes(unet, clf, freeze_bn_stats=True, joint=True)
        opt.zero_grad()
        loss, _, _ = task_aware_loss(unet, clf, *batch, lam=0.5, ce=ce, before=BEFORE, after=AFTER)
        loss.backward()
        opt.step()
    assert all(torch.equal(a, b) for a, b in zip(bu, _bn(unet)))
    assert any(not torch.equal(a, b) for a, b in zip(bc, _bn(clf)))
    assert clf.training and all(m.training for m in clf.modules() if isinstance(m, (nn.BatchNorm1d, nn.Dropout)))
    assert all(not m.training for m in unet.modules() if isinstance(m, nn.BatchNorm1d))


def test_joint_dropout_active_in_train_mode():
    """CNN joint ở train mode: dropout bật nên hai lần forward khác nhau; eval thì giống nhau."""
    base, c0, batch, _ = _setup()
    _, clf, _ = setup_models(base, c0, FCFG, joint=True, device=torch.device("cpu"))
    x, rr = torch.randn(8, 1, BEFORE + AFTER), torch.randn(8, 8)
    clf.train()
    with torch.no_grad():
        assert not torch.allclose(clf(x, rr), clf(x, rr))
    clf.eval()
    with torch.no_grad():
        assert torch.allclose(clf(x, rr), clf(x, rr))


def test_frozen_mode_unchanged_by_refactor():
    """Chế độ frozen (C6): CNN là chính C0, eval, không vào optimizer; chỉ U-Net học."""
    base, c0, batch, ce = _setup()
    unet, clf, opt = setup_models(base, c0, FCFG, joint=False, device=torch.device("cpu"))
    assert clf is c0 and len(opt.param_groups) == 1
    set_train_modes(unet, clf, True, joint=False)
    assert not clf.training
    loss, _, _ = task_aware_loss(unet, clf, *batch, lam=1.0, ce=ce, before=BEFORE, after=AFTER)
    loss.backward()
    assert all(p.grad is None for p in clf.parameters())


# --------------------------------------------------------------------------- config
def test_joint_config_inherits_c6():
    cfg, c6 = load_cfg(CONFIG, [], debug=False), load_cfg(C6_CONFIG, [], debug=False)
    assert is_joint(cfg) and not is_joint(c6)
    assert cfg["finetune"]["condition"] == "C7" and cfg["_lambdas"] == [0.1, 1.0]
    assert cfg["finetune"]["max_epochs"] == 40 and cfg["finetune"]["control_lambda"] is None
    for k in ("noise_seed", "batch_size", "select_seed", "select_include_init", "freeze_bn_stats", "oversample_sv", "weight_decay"):
        assert cfg["finetune"][k] == c6["finetune"][k], k
    for k in ("classify_config", "task", "input", "unet", "c0"):
        assert cfg[k] == c6[k], k
    assert cfg["_classify"] == c6["_classify"]
    assert cfg["paths"]["results_dir"] == "results/task_aware_joint_unet_heavy"
    assert cfg["eval"]["criteria"]["minimum"] == ["C6", "C7"]
    dbg = load_cfg(CONFIG, ["finetune.lr_classifier=3.0e-5"], debug=True)
    assert all(v.endswith("_debug") for v in dbg["paths"].values()) and dbg["finetune"]["device"] == "cpu"
    assert dbg["finetune"]["lr_classifier"] == 3e-5


def test_c6_ft_key_inputs_unchanged():
    """Config C6 không có khóa mới trong finetune (khóa checkpoint C6 cũ không đổi)."""
    c6 = load_cfg(C6_CONFIG, [], debug=False)
    assert "mode" not in c6["finetune"] and "condition" not in c6["finetune"]


# --------------------------------------------------------------------------- biên độ QRS
def _synthetic(fs: int = 360, n_seg: int = 3, length: int = 1024):
    """Tín hiệu sạch đường nền 0 có QRS tam giác biên độ 1 mV tại các vị trí R."""
    clean = np.zeros((n_seg, length))
    seg, rel = [], []
    for s in range(n_seg):
        for r in (150, 450, 800):
            clean[s, r - 10:r + 11] += 1.0 - np.abs(np.arange(-10, 11)) / 10
            seg.append(s)
            rel.append(r)
    return clean, np.array(seg), np.array(rel), fs


def test_qrs_ratio_synthetic():
    clean, seg, rel, fs = _synthetic()
    half = round(0.05 * fs)
    ptp = qrs_ptp(clean, seg, rel, half)
    np.testing.assert_allclose(ptp, 1.0)
    # đầu ra: QRS phóng đại 2 lần quanh R (giống C6), phần còn lại giữ nguyên
    out = clean.copy()
    for s, r in zip(seg, rel):
        out[s, r - 15:r + 16] = 2 * clean[s, r - 15:r + 16]
    lr = qrs_log2_ratio(clean, out, seg, rel, half, 0.1)
    np.testing.assert_allclose(2 ** lr, 2.0, rtol=1e-9)
    np.testing.assert_allclose(2 ** qrs_log2_ratio(clean, clean + 0.3, seg, rel, half, 0.1), 1.0)  # dịch mức không đổi ptp
    np.testing.assert_allclose(2 ** qrs_log2_ratio(clean, 0.5 * clean, seg, rel, half, 0.1), 0.5)
    flat = clean.copy()
    flat[0] = 0.0
    r = qrs_log2_ratio(flat, clean, seg, rel, half, 0.1)
    assert np.isnan(r[seg == 0]).all() and np.isfinite(r[seg != 0]).all()  # QRS sạch quá nhỏ: bỏ


def test_qrs_hist_quantiles_and_table():
    rng = np.random.default_rng(0)
    edges = qrs_edges({"log2_range": 4.0, "bins": 400})
    v = rng.normal(0.5, 0.3, size=20000)
    y = np.repeat([0, 1], 10000)
    v[y == 1] -= 1.0
    v[:3] = [10.0, -10.0, np.nan]  # ngoài dải và NaN
    h = qrs_hist(v, y, 2, edges)
    assert h.shape == (2, 400) and h.sum() == 19999
    q = hist_quantiles(h[1], edges)
    np.testing.assert_allclose(q, np.percentile(v[y == 1], [25, 50, 75]), atol=0.03)
    assert np.isnan(hist_quantiles(np.zeros(400), edges)).all()
    hists = {"C7": np.stack([h, h])[:, None, None]}  # (slot 2, noise 1, snr 1, K, bins)
    qt = qrs_table(hists, ["N", "S"], ["bw"], edges)
    r = qt[(qt.condition == "C7") & (qt["class"] == "N") & (qt.noise == "all")].iloc[0]
    assert r.n_beats == 2 * h[0].sum() and abs(np.log2(r.ratio_median) - 0.5) < 0.03


# --------------------------------------------------------------------------- ghép cặp, tiêu chí
def _write_counts(tmp_path, arr, record_ids, noises, snrs, key="NSV__C6"):
    d = tmp_path / "old"
    d.mkdir(exist_ok=True)
    np.savez(d / "counts.npz", record_ids=record_ids, noises=np.array(noises), snrs=np.array(snrs), **{key: arr})
    return str(d)


def test_load_paired_and_compare(tmp_path):
    rng = np.random.default_rng(1)
    rec, noises, snrs = np.array([100, 103, 105]), ["bw", "ma"], [-20.0, -10.0]
    c1 = rng.integers(0, 50, size=(3, 2, 2, 3, 3, 3))
    c1[1:] = c1[0]
    counts = {("NSV", "C1"): c1}
    other = np.roll(c1, 1, axis=-1)  # cùng số nhịp thật theo lớp, dự đoán khác
    d = _write_counts(tmp_path, other, rec, noises, snrs)
    arr, note = load_paired(d, "NSV__C6", counts, "NSV", rec, noises, snrs, "C6")
    assert arr is not None and "C6 nạp" in note
    assert load_paired(d, "NSV__XX", counts, "NSV", rec, noises, snrs, "C6")[0] is None
    assert load_paired(d, "NSV__C6", counts, "NSV", rec[:2], noises, snrs, "C6")[0] is None
    bad = other.copy()
    bad[0, 0, 0, 0, 0, 0] += 1  # số nhịp thật khác -> không cùng tập nhịp
    d2 = _write_counts(tmp_path, bad, rec, noises, snrs)
    assert load_paired(d2, "NSV__C6", counts, "NSV", rec, noises, snrs, "C6")[0] is None
    assert compare_counts(c1, c1.copy())["identical"]
    moved = c1.copy()
    moved[0, 0, 0, 0, 0, 0] -= 1
    moved[0, 0, 0, 0, 0, 1] += 1
    r = compare_counts(moved, c1)
    assert not r["identical"] and r["beats_changed"] == 1


def test_criteria_c7():
    import pandas as pd

    cfg = load_cfg(CONFIG, [], debug=False)
    rows = []
    for a, b, lo, hi in (("C6", "C7", 0.05, 0.2), ("C2", "C7", -0.03, 0.02)):
        for metric, cls in (("f1", "V"), ("macro_f1", "all")):
            rows.append({"a": a, "b": b, "metric": metric, "class": cls, "subset": "all", "noise": "all", "snr": "all",
                         "mean": (lo + hi) / 2, "lo": lo, "hi": hi})
    q = pd.DataFrame({"condition": ["C4", "C7"], "pearson": [0.30, 0.27]})
    lines, res = criteria(cfg, pd.DataFrame(rows), q)
    assert res["min_f1v_c7_gt_c6"] is True
    assert res["c7_vs_c2_f1"] == "tương đương (CI chứa 0)" and res["pearson_ok"] is True
    q = pd.DataFrame({"condition": ["C4", "C7"], "pearson": [0.30, 0.20]})
    assert criteria(cfg, pd.DataFrame(rows), q)[1]["pearson_ok"] is False


# --------------------------------------------------------------------------- dữ liệu thật (debug nhỏ)
def test_joint_no_ds2_and_finetune_smoke(raw_dirs, tmp_path):
    """Không bản ghi DS2 trong train/val; một epoch joint (vài bước) chạy được, trả về CNN riêng khác C0."""
    from src.classification.ds1ds2_cnn import _standardizer, make_factory
    from src.data.splits import load_splits
    from src.pipeline.task_aware import fine_tune, load_base_unet, make_train_pack, make_val_pack, prepare

    cfg = load_cfg(CONFIG, ["debug.max_segments=12", "finetune.max_steps_per_epoch=2"], debug=True)
    td = prepare(cfg)
    ds2 = set(load_splits("configs/splits.yaml").ds2)
    for part in ("train", "val"):
        assert not set(td.data.records(part).tolist()) & ds2
        assert not set(td.tables[part]["record"].tolist()) & ds2
    try:
        base = load_base_unet(cfg, torch.device("cpu"))
    except FileNotFoundError:
        pytest.skip("Không có checkpoint U-Net thuần")
    ccfg = cfg["_classify"]
    tr_mask, _ = td.masks["train"]
    rr_mean, rr_std = _standardizer(td.tables["train"]["rr"][tr_mask])
    torch.manual_seed(0)
    c0 = {"model": freeze_classifier(make_factory(cfg["input"], len(td.classes), ccfg["model"], ccfg["rr"])()),
          "rr_mean": rr_mean, "rr_std": rr_std}
    before = copy.deepcopy(c0["model"].state_dict())
    info = fine_tune(cfg, td, base, c0, make_val_pack(td), make_train_pack(td, 1.0), 1.0, 0, tmp_path / "ft.pt",
                     torch.device("cpu"), None, None, max_epochs=1, save=True)
    assert info["mode"] == "joint" and "clf" in info and info["clf"]["model"] is not c0["model"]
    assert all(torch.equal(v, c0["model"].state_dict()[k]) for k, v in before.items())
    ck = torch.load(tmp_path / "ft.pt", map_location="cpu", weights_only=False)
    assert ck["classifier_state_dict"] is not None and ck["normalization"] == "noisy_ref"
    last = torch.load(tmp_path / "ft_last.pt", map_location="cpu", weights_only=False)
    assert "classifier" in last
