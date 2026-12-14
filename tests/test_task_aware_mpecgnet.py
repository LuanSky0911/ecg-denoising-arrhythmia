"""C6/C7 với MP-ECGNet (RQ3): gradient CE qua STFT/iSTFT, lambda = 0 đúng loss gốc, joint, khớp đường suy luận numpy,
val một loại nhiễu, config (không DS2 trong train/val), amp_mode, control_seeds, nạp QRS/hình của lần chạy trước."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from torch import nn

from src.classification.quick_two_class import SimpleCNN1D, cut_beats
from src.data.datasets_paper import apply_minmax, minmax_params
from src.denoising.baselines import UNet1D
from src.denoising.losses import MPCriterion
from src.denoising.mp_ecgnet import MPECGNet
from src.pipeline.task_aware import (
    LoadedFilter, TaskObjective, amp_mode, control_seeds, cut_beats_torch, den_cfg, denoise_loss_kind, freeze_classifier,
    infer_amp, is_joint, load_cfg, load_qrs_hist, merge_example, run_notes, setup_models, set_train_modes,
)

C6_CONFIG = "configs/task_aware_mpecgnet_ds4.yaml"
C7_CONFIG = "configs/task_aware_joint_mpecgnet_ds4.yaml"
BEFORE, AFTER, L = 20, 30, 128
MP_CFG = {"weights": {"magnitude": 1.0, "phase": 1.0, "complex": 2.0, "si_snr": 1.0, "consistency": 0.0, "time": 0.0},
          "balancer": {"enabled": True, "balance_grads": True, "total_norm": 1.0, "ema_decay": 0.999, "per_batch_item": True}}
FCFG = {"lr": 1e-3, "weight_decay": 0.0, "lr_classifier": 1e-3, "weight_decay_classifier": None}


def _small_mp(seed: int = 0) -> MPECGNet:
    torch.manual_seed(seed)
    return MPECGNet(stft={"n_fft": 32, "hop_length": 8, "win_length": 16}, channels=4, num_tf_blocks=1, n_heads=2,
                    dense_depth=2)


def _setup(seed: int = 0):
    """MP-ECGNet nhỏ, CNN nhỏ (BN + dropout) đóng băng, một batch đoạn (thang noisy_ref) có nhịp."""
    net = _small_mp(seed)
    clf = freeze_classifier(SimpleCNN1D([4, 8], 5, 0.5, n_classes=3, rr_dim=8))
    rng = np.random.default_rng(seed)
    clean = rng.normal(size=(4, L))
    noisy = clean + rng.normal(scale=2.0, size=(4, L))
    lo, hi = minmax_params(noisy)
    x, y = apply_minmax(noisy, lo, hi), apply_minmax(clean, lo, hi)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    batch = (t(x), t(y), t(lo), t(hi), torch.tensor([0, 0, 1, 2, 3, 3]), torch.tensor([25, 70, 40, 90, 30, 60]),
             torch.randn(6, 8), torch.tensor([0, 1, 2, 0, 2, 1]))
    ce = nn.CrossEntropyLoss(weight=torch.tensor([0.5, 2.0, 1.5]))
    return net, clf, batch, ce, (noisy, clean)


def _grads(model: nn.Module) -> list[torch.Tensor | None]:
    return [None if p.grad is None else p.grad.clone() for p in model.parameters()]


# --------------------------------------------------------------------------- gradient
def test_ce_gradient_through_stft_istft_into_all_parts():
    """Gradient của riêng CE (đường iSTFT -> mV -> cắt nhịp -> CNN) đi vào encoder, khối TF, cả hai decoder."""
    net, clf, (x, _, lo, hi, seg, rel, rr, lab), ce, _ = _setup()
    out = net.enhance(x)
    beats = cut_beats_torch(out["wav"] * (hi - lo) + lo, seg, rel, BEFORE, AFTER)
    loss = ce(clf(beats[:, None], rr), lab)
    loss.backward()
    for name in ("encoder", "tf_blocks", "mask_decoder", "phase_decoder"):
        g = [p.grad for p in getattr(net, name).parameters()]
        assert all(gi is not None and torch.isfinite(gi).all() for gi in g), name
        assert any(gi.abs().sum() > 0 for gi in g), name
    assert all(p.grad is None for p in clf.parameters())


def test_mp_objective_lambda_positive_changes_gradient():
    """mp, lambda > 0: mọi tham số có gradient hữu hạn, khác gradient của lambda = 0; CNN đóng băng không có gradient."""
    net, clf, batch, ce, _ = _setup()
    net2 = copy.deepcopy(net)
    obj1 = TaskObjective("mp", 1.0, ce, BEFORE, AFTER, MP_CFG)
    loss, den, ce_v = obj1.backward(net, clf, False, *batch)
    assert np.isfinite([loss, den, ce_v]).all() and loss == pytest.approx(den + ce_v)
    assert "ce" in obj1.balancer.weights and obj1.balancer.weights["ce"] == pytest.approx(5.0)
    obj0 = TaskObjective("mp", 0.0, ce, BEFORE, AFTER, MP_CFG)
    obj0.backward(net2, clf, False, *batch)
    g1, g0 = _grads(net), _grads(net2)
    assert all(g is not None and torch.isfinite(g).all() for g in g1)
    assert any(not torch.allclose(a, b) for a, b in zip(g1, g0))
    assert all(p.grad is None for p in clf.parameters())


def test_mp_lambda_zero_equals_original_criterion():
    """lambda = 0: gradient đúng bằng `MPCriterion` (loss huấn luyện gốc), kể cả khi EMA balancer nạp từ trạng thái lưu."""
    net, clf, batch, ce, _ = _setup()
    net2 = copy.deepcopy(net)
    x, y = batch[0], batch[1]
    ref = MPCriterion(MP_CFG)
    state = {"ema_total": {"magnitude": 3.0, "phase": 5.0, "complex": 2.0, "si_snr": 7.0, "ce": 99.0},
             "ema_count": {"magnitude": 4.0, "phase": 4.0, "complex": 4.0, "si_snr": 4.0, "ce": 4.0}}
    ref.balancer.load_state_dict({k: {n: v for n, v in d.items() if n != "ce"} for k, d in state.items()})
    ref.step(net, x[:, None], y[:, None])
    obj = TaskObjective("mp", 0.0, ce, BEFORE, AFTER, MP_CFG, balancer_state=state)
    assert "ce" not in obj.balancer.state_dict()["ema_total"]
    _, _, ce_v = obj.backward(net2, clf, False, *batch)
    assert np.isfinite(ce_v)  # CE vẫn được tính để ghi log
    for a, b in zip(_grads(net), _grads(net2)):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-5)
    assert ref.balancer.state_dict() == obj.balancer.state_dict()


def test_mp_joint_cnn_gets_gradient_c0_unchanged():
    net, c0, batch, ce, _ = _setup()
    c0_before = copy.deepcopy(c0.state_dict())
    den, clf, opt = setup_models(net, c0, FCFG, joint=True, device=torch.device("cpu"))
    assert clf is not c0 and len(opt.param_groups) == 2
    set_train_modes(den, clf, freeze_bn_stats=True, joint=True)
    assert clf.training
    obj = TaskObjective("mp", 0.5, ce, BEFORE, AFTER, MP_CFG)
    obj.backward(den, clf, True, *batch)
    assert all(p.grad is not None for p in den.parameters())
    assert all(p.grad is not None for p in clf.parameters()) and any(p.grad.abs().sum() > 0 for p in clf.parameters())
    opt.step()
    assert all(torch.equal(v, c0.state_dict()[k]) for k, v in c0_before.items())
    assert all(p.grad is None for p in c0.parameters())


def test_mp_joint_lambda_zero_no_cnn_gradient():
    net, c0, batch, ce, _ = _setup()
    den, clf, _ = setup_models(net, c0, FCFG, joint=True, device=torch.device("cpu"))
    TaskObjective("mp", 0.0, ce, BEFORE, AFTER, MP_CFG).backward(den, clf, True, *batch)
    assert all(p.grad is None for p in clf.parameters())


# --------------------------------------------------------------------------- khớp đường suy luận
def test_torch_path_matches_inference_filter_and_numpy_cut():
    """enhance()["wav"] -> mV (min/max tín hiệu nhiễu) -> cut_beats_torch khớp LoadedFilter (NoisyRefFilter) + cut_beats."""
    net, _, (x, _, lo, hi, seg, rel, _, _), _, (noisy, _) = _setup()
    net.eval()
    with torch.no_grad():
        t_beats = cut_beats_torch(net.enhance(x)["wav"] * (hi - lo).clamp_min(1e-8) + lo, seg, rel, BEFORE, AFTER).numpy()
    out_mv = LoadedFilter(net, torch.device("cpu"), 3, "t")(noisy)
    n_beats = cut_beats(out_mv, seg.numpy(), rel.numpy(), BEFORE, AFTER)
    np.testing.assert_allclose(t_beats, n_beats, atol=1e-4)


def test_mpecgnet_train_eval_same_output():
    """Không BN/dropout: train() và eval() cho cùng đầu ra (freeze_bn_stats không cần); chỉ khác sai số làm tròn do
    attention dùng kernel khác ở eval."""
    net, _, (x, *_), _, _ = _setup()
    with torch.no_grad():
        a = net.train()(x[:, None])
        b = net.eval()(x[:, None])
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------- tiện ích
def test_amp_mode_restores():
    net = _small_mp()
    net.amp_dtype = None
    with amp_mode(net, torch.float16):
        assert net.amp_dtype is torch.float16
    assert net.amp_dtype is None
    with pytest.raises(RuntimeError):
        with amp_mode(net, torch.bfloat16):
            raise RuntimeError("x")
    assert net.amp_dtype is None
    unet = UNet1D(channels=(4, 8), kernel=3)
    with amp_mode(unet, None):
        pass
    with pytest.raises(ValueError):
        with amp_mode(unet, torch.float16):
            pass


def test_control_seeds():
    cfg = {"_seeds": [0, 1, 2], "finetune": {"control_seeds": [0]}}
    assert control_seeds(cfg) == [0]
    cfg["finetune"]["control_seeds"] = None
    assert control_seeds(cfg) == [0, 1, 2]
    for bad in ([5], [0, 1]):
        cfg["finetune"]["control_seeds"] = bad
        with pytest.raises(ValueError):
            control_seeds(cfg)


def _qrs_npz(path, c1, c4, edges, snrs=(-1.0, 3.0)):
    np.savez_compressed(path / "qrs_hist.npz", edges=edges, classes=np.array(["N", "S", "V"]), noises=np.array(["bw", "mix"]),
                        snrs=np.array(list(snrs)), C1=c1, C4=c4)


def test_load_qrs_hist(tmp_path):
    edges = np.linspace(-4, 4, 11)
    rng = np.random.default_rng(0)
    c1, c4 = rng.integers(0, 5, (1, 2, 2, 3, 10)), rng.integers(0, 5, (1, 2, 2, 3, 10))
    _qrs_npz(tmp_path, c1, c4, edges)
    args = (edges, ["N", "S", "V"], ["bw", "mix"], [-1.0, 3.0])
    h, _ = load_qrs_hist(str(tmp_path), "C4", *args, c1)
    assert np.array_equal(h, c4)
    assert load_qrs_hist(str(tmp_path), "C6", *args, c1)[0] is None            # không có điều kiện
    assert load_qrs_hist(str(tmp_path), "C4", *args, c1 + 1)[0] is None        # C1 khác: khác nhịp/nhiễu
    assert load_qrs_hist(str(tmp_path), "C4", edges, ["N", "S", "V"], ["bw", "mix"], [-1.0, 5.0], c1)[0] is None
    assert load_qrs_hist(str(tmp_path / "x"), "C4", *args)[0] is None          # không có file


def test_merge_example(tmp_path):
    rng = np.random.default_rng(0)
    base = {"clean": rng.normal(size=(2, 5)), "noisy": rng.normal(size=(2, 5)), "record": np.array([200, 213]),
            "sample": np.array([10, 20]), "noise": "mix", "snr": -5.0, "seed": 0}
    old = {**base, "C4": rng.normal(size=(2, 5)), "C6": rng.normal(size=(2, 5)), "conditions": np.array(["C4", "C6"])}
    np.savez_compressed(tmp_path / "example_beats.npz", **{k: np.asarray(v) for k, v in old.items()})
    new = {**base, "C7": rng.normal(size=(2, 5)), "conditions": np.array(["C7"])}
    out, _ = merge_example(new, str(tmp_path), ["C4", "C6", "C7"])
    assert list(out["conditions"]) == ["C4", "C6", "C7"]
    assert np.array_equal(out["C4"], old["C4"]) and np.array_equal(out["C7"], new["C7"])
    other = {**new, "sample": np.array([10, 21])}
    out2, _ = merge_example(other, str(tmp_path), ["C4", "C6", "C7"])
    assert list(out2["conditions"]) == ["C7"] and "C4" not in out2


# --------------------------------------------------------------------------- config
def test_configs_mpecgnet():
    c6, c7 = load_cfg(C6_CONFIG, [], debug=False), load_cfg(C7_CONFIG, [], debug=False)
    assert not is_joint(c6) and is_joint(c7)
    assert denoise_loss_kind(c6) == denoise_loss_kind(c7) == "mp"
    assert den_cfg(c6)["model"] == "mp_ecgnet" and den_cfg(c7) == den_cfg(c6)
    assert infer_amp(c6) is torch.float16
    assert c6["_classify"]["denoise_config"] == "configs/denoise_mpecgnet_dataset4.yaml"
    assert c6["task"] == "NSV" and c6["input"] == "waveform_rr"
    assert c6["finetune"]["control_lambda"] == 0.0 and control_seeds(c6) == [0]
    assert c7["finetune"]["control_lambda"] is None and c7["eval"]["recompute_c4"] is False
    for k in ("noise_seed", "batch_size", "steps_per_epoch", "val_one_noise", "amp", "denoise_loss", "balancer_init", "lr"):
        assert c7["finetune"][k] == c6["finetune"][k], k
    assert c7["_classify"] == c6["_classify"] and c7["c0"] == c6["c0"]
    assert run_notes(c6) is not run_notes(c7) and any("balancer" in n for n in run_notes(c6))
    paired = {e["condition"]: e["results"] for e in c7["eval"]["paired_results"]}
    assert paired["C6"] == c6["paths"]["results_dir"] == c7["eval"]["example_from"]
    # debug: batch nhỏ, bản debug của kết quả C6, C2 giữ nguyên (không ghép được với debug -> bị bỏ khi chạy)
    d7 = load_cfg(C7_CONFIG, [], debug=True)
    assert d7["finetune"]["batch_size"] == 2 and d7["denoiser"]["batch_size"] == 4
    p = {e["condition"]: e["results"] for e in d7["eval"]["paired_results"]}
    assert p["C6"] == "results/task_aware_mpecgnet_ds4_debug" and p["C2"] == "results/ds1ds2_cnn_kaggle"
    assert d7["eval"]["example_from"].endswith("_debug") and all(v.endswith("_debug") for v in d7["eval"]["qrs_from"].values())
    assert d7["eval"]["consistency_results"]["results"].endswith("_debug")
    assert all(v.endswith("_debug") for v in d7["paths"].values())


def test_mp_no_ds2_val_one_noise_and_finetune_smoke(raw_dirs, tmp_path):
    """DS1_val = [101, 205, 207, 223], không DS2 trong train/val; val một loại nhiễu giữ mọi nhịp đúng một lần;
    một epoch C6 MP-ECGNet (2 bước, CPU) chạy được với balancer khởi tạo từ checkpoint."""
    from src.classification.ds1ds2_cnn import _standardizer, make_factory
    from src.data.splits import load_splits
    from src.pipeline.task_aware import fine_tune, load_base_unet, make_train_pack, make_val_pack, prepare

    cfg = load_cfg(C6_CONFIG, ["debug.max_segments=8", "finetune.max_steps_per_epoch=2"], debug=True)
    td = prepare(cfg)
    sp = load_splits("configs/splits.yaml")
    assert sorted(sp.ds1_val) == [101, 205, 207, 223]
    ds2 = set(sp.ds2) | set(sp.paced)
    for part in ("train", "val"):
        assert not set(td.data.records(part).tolist()) & ds2
        assert not set(td.tables[part]["record"].tolist()) & ds2
    assert set(td.data.records("val").tolist()) <= set(sp.ds1_val)
    n_noise = len(td.data.noise_types)
    full, one = make_val_pack(td, False), make_val_pack(td, True)
    assert len(full.noisy) == len(td.data.split["val"]) * n_noise and len(one.noisy) == len(td.data.split["val"])
    assert len(full.y) == n_noise * len(one.y)
    assert np.array_equal(np.bincount(full.y, minlength=3), n_noise * np.bincount(one.y, minlength=3))
    assert sorted(map(tuple, one.clean.round(6))) == sorted(map(tuple, np.unique(full.clean.round(6), axis=0)))
    try:
        base = load_base_unet(cfg, torch.device("cpu"))
    except FileNotFoundError:
        pytest.skip("Không có checkpoint MP-ECGNet Dataset IV")
    ccfg = cfg["_classify"]
    tr_mask, _ = td.masks["train"]
    rr_mean, rr_std = _standardizer(td.tables["train"]["rr"][tr_mask])
    torch.manual_seed(0)
    c0 = {"model": freeze_classifier(make_factory(cfg["input"], len(td.classes), ccfg["model"], ccfg["rr"])()),
          "rr_mean": rr_mean, "rr_std": rr_std}
    cfg["denoiser"]["infer_amp"] = None  # CPU: suy luận fp32
    info = fine_tune(cfg, td, base, c0, one, make_train_pack(td, 1.0), 1.0, 0, tmp_path / "ft.pt", torch.device("cpu"),
                     None, None, max_epochs=1, save=True)
    assert info["denoise_loss"] == "mp" and info["mode"] == "frozen" and info["epochs_run"] == 1
    assert info["history"][-1]["steps"] == 2 and "bal_ratio_ce" in info["history"][-1]
    last = torch.load(tmp_path / "ft_last.pt", map_location="cpu", weights_only=False)
    assert last["objective"]["balancer"]["ema_count"]["magnitude"] > 2  # EMA nạp từ checkpoint, không khởi tạo mới
    ck = torch.load(tmp_path / "ft.pt", map_location="cpu", weights_only=False)
    assert ck["normalization"] == "noisy_ref" and ck["config"]["dataset"]["kind"] == "dataset4"


def test_mp_objective_grad_scaler_step():
    """finetune.amp = fp16: balancer tự lan truyền ngược nên GradScaler phải được khởi tạo trong `backward`; scaler.step chạy
    được ở bước đầu và gradient sau unscale khớp bản không scaler."""
    net, clf, batch, ce, _ = _setup()
    net2 = copy.deepcopy(net)
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    obj = TaskObjective("mp", 1.0, ce, BEFORE, AFTER, MP_CFG, scaler=scaler)
    obj.backward(net, clf, False, *batch)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    scaler.unscale_(opt)
    TaskObjective("mp", 1.0, ce, BEFORE, AFTER, MP_CFG).backward(net2, clf, False, *batch)
    for a, b in zip(_grads(net), _grads(net2)):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-4)
    before = [p.clone() for p in net.parameters()]
    scaler.step(opt)
    scaler.update()
    assert any(not torch.equal(p, q) for p, q in zip(net.parameters(), before))
