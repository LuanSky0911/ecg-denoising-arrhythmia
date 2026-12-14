"""Tùy chọn theo câu trả lời GVHD: split sample, batch_first=False, scheduler, monitor, trọng số loss."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data.datasets_paper import SampleSplitData, build_sample_split
from src.denoising.baselines import count_parameters
from src.denoising.common import check_batch_config, eval_batches, predict
from src.denoising.evaluate import pick_examples
from src.denoising.losses import Balancer, MPCriterion
from src.denoising.mp_ecgnet import MPECGNet
from src.denoising.train import train_one
from src.utils.config import load_config

TINY = {"channels": 4, "num_tf_blocks": 1, "n_heads": 2, "dense_depth": 1}
ADVISOR = ["bal", "nobal", "segment"]


def _pools(n: int = 4000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {t: rng.normal(size=n) for t in ("bw", "ma", "em")}


def _splits(n_seg: int, counts: dict[str, int], length: int = 16) -> dict:
    clean = np.random.default_rng(1).normal(size=(n_seg, length))
    return build_sample_split(clean, _pools(), ["bw", "ma", "em"], [-1.0, 3.0, 7.0], counts, 2026, 42)


# ------------------------------------------------------------------ split sample
def test_sample_split_exact_counts_and_no_shared_sample():
    s = _splits(9510, {"train": 24000, "val": 2700, "test": 1400})
    assert (len(s["train"]), len(s["val"]), len(s["test"])) == (24000, 2700, 1400)
    keys = [set(zip(v.seg.tolist(), v.snr.tolist())) for v in s.values()]
    assert [len(k) for k in keys] == [24000, 2700, 1400]  # không trùng trong một tập
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])  # không trùng giữa các tập
    assert len(keys[0] | keys[1] | keys[2]) == 28530 - 430


def test_sample_split_deterministic_and_noise_fixed():
    c = {"train": 30, "val": 10, "test": 10}
    a, b = _splits(20, c), _splits(20, c)
    for part in c:
        np.testing.assert_array_equal(a[part].noisy, b[part].noisy)
        np.testing.assert_array_equal(a[part].seg, b[part].seg)
    data = SampleSplitData(segments=None, split={k: v.seg for k, v in a.items()}, pools={}, noise_types=[],
                           snr_train={}, snr_eval=[], eval_seed=0, samples=a)
    e1, e2 = data.train_epoch(np.random.default_rng(0)), data.train_epoch(np.random.default_rng(1))
    np.testing.assert_array_equal(e1[1], e2[1])  # không sinh nhiễu mới mỗi epoch


def test_sample_split_too_many_requested():
    with pytest.raises(ValueError, match="sample_split"):
        _splits(10, {"train": 31, "val": 0, "test": 0})


def test_leakage_report_counts_shared_segments():
    data = SampleSplitData(
        segments=None, pools={}, noise_types=[], snr_train={}, snr_eval=[], eval_seed=0,
        split={"train": np.array([0, 1, 1]), "val": np.array([1, 5]), "test": np.array([0, 0, 2, 3])},
    )
    r = data.leakage_report()
    assert r["test_samples"] == 4 and r["test_unique_segments"] == 3
    assert r["test_segments_in_train"] == 1 and r["test_samples_in_train"] == 2
    assert r["val_segments_in_train"] == 1 and r["val_samples_in_train"] == 1


def test_real_dataset1_sample_protocol(raw_dirs):
    """Dữ liệu thật: đúng số mẫu của config advisor, SNR đúng, không ghi đè giao thức cũ."""
    from src.denoising.common import build_data, load_experiment_config

    data = build_data(load_experiment_config("configs/denoise_mpecgnet_ds1_advisor_bal.yaml"))
    assert isinstance(data, SampleSplitData) and len(data.segments.clean) == 9510
    assert {k: len(v) for k, v in data.split.items()} == {"train": 24000, "val": 2700, "test": 1400}
    leak = data.leakage_report()
    assert 0 < leak["test_segments_in_train"] <= leak["test_unique_segments"]
    t = data.fixed_set("test")
    assert set(t.snr) == {-1.0, 3.0, 7.0} and set(t.noise_type) == {"bw", "ma", "em"}
    err = 10 * np.log10((t.clean ** 2).mean(-1) / ((t.noisy - t.clean) ** 2).mean(-1)) - t.snr
    assert np.abs(err).max() < 0.1


def test_pick_examples_falls_back_when_segment_lacks_noise_type():
    types = np.array(["bw", "ma", "ma"])
    idx = pick_examples(types, np.array([0, 1, 2]), np.array([3.0, 7.0, -1.0]), ["bw", "ma", "em"], ex_seg=0)
    assert idx == {"bw": 0, "ma": 2}


# ------------------------------------------------------------------ batch_first=False
def test_original_attention_shape_params_and_batch_dependence():
    torch.manual_seed(0)
    assert count_parameters(MPECGNet(batch_first=False)) == 2_263_300
    m = MPECGNet(batch_first=False, **TINY).eval()
    assert m.batch_dependent
    x = torch.rand(3, 1, 1024)
    x2 = x.clone()
    x2[1:] = torch.rand(2, 1, 1024)
    with torch.no_grad():
        y, y2 = m(x), m(x2)
    assert y.shape == (3, 1, 1024)
    assert (y[0] - y2[0]).abs().max() > 1e-5  # đổi mẫu khác -> đầu ra mẫu 0 đổi


def test_default_attention_stays_batch_independent():
    torch.manual_seed(0)
    m = MPECGNet(**TINY).eval()
    assert not m.batch_dependent
    x = torch.rand(3, 1, 1024)
    x2 = x.clone()
    x2[1:] = torch.rand(2, 1, 1024)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0], m(x2)[0], atol=1e-5, rtol=0)


def test_batch_config_errors():
    orig = {"batch_first": False}
    with pytest.raises(ValueError, match="micro_batch"):
        check_batch_config(orig, {"batch_size": 16, "micro_batch": 4, "eval_batch_size": 16})
    with pytest.raises(ValueError, match="eval_batch_size"):
        check_batch_config(orig, {"batch_size": 16, "micro_batch": None, "eval_batch_size": 64})
    with pytest.raises(ValueError, match="eval_batch_size"):
        check_batch_config(orig, {"batch_size": 16})
    check_batch_config(orig, {"batch_size": 16, "micro_batch": None, "eval_batch_size": 16})
    check_batch_config(orig, {"batch_size": 16, "micro_batch": 16, "eval_batch_size": 16})
    check_batch_config({}, {"batch_size": 16, "micro_batch": 4, "eval_batch_size": 64})  # hành vi cũ không đổi
    check_batch_config(None, {"batch_size": 16, "micro_batch": 4})


@pytest.mark.parametrize("n,bs,order", [(1400, 16, None), (2700, 16, None), (5, 16, None), (37, 16, 7)])
def test_eval_batches_fixed_size_covers_each_sample_once(n, bs, order):
    kept = []
    for sel, keep in eval_batches(n, bs, True, order):
        assert len(sel) == bs
        kept.extend(sel[:keep].tolist())
    assert sorted(kept) == list(range(n))


def test_predict_short_last_batch_matches_full_batch_context():
    """Mẫu cuối (batch thiếu) được dự đoán trong batch đủ, đúng ngữ cảnh đã bù, trả về đúng thứ tự."""
    torch.manual_seed(0)
    m = MPECGNet(batch_first=False, **TINY).eval()
    x = np.random.default_rng(0).random((6, 1024))
    out = predict(m, x, torch.device("cpu"), batch_size=4)
    assert out.shape == x.shape
    with torch.no_grad():
        ctx = torch.as_tensor(x[[4, 5, 0, 1], None, :], dtype=torch.float32)
        last = m(ctx)[:2, 0].numpy()
    np.testing.assert_allclose(out[4:], last, atol=1e-6)
    np.testing.assert_array_equal(out, predict(m, x, torch.device("cpu"), batch_size=4))  # tất định
    shuffled = predict(m, x, torch.device("cpu"), batch_size=4, order_seed=3)
    assert np.abs(shuffled - out).max() > 1e-6  # thứ tự batch là một phần của kết quả


def test_predict_batch_independent_ignores_order_seed():
    torch.manual_seed(0)
    m = MPECGNet(**TINY).eval()
    x = np.random.default_rng(0).random((6, 1024))
    a = predict(m, x, torch.device("cpu"), batch_size=4)
    np.testing.assert_array_equal(a, predict(m, x, torch.device("cpu"), batch_size=4, order_seed=3))


# ------------------------------------------------------------------ loss
def _xy(n: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    t = torch.arange(1024) / 360
    y = (0.5 + 0.4 * torch.sin(2 * math.pi * 1.2 * t))[None].repeat(n, 1)
    return (y + 0.05 * torch.randn(n, 1024)).clamp(0, 1)[:, None], y[:, None]


@pytest.mark.parametrize("bal", [True, False])
def test_zero_weight_losses_not_computed_and_backward_runs(bal):
    m = MPECGNet(**TINY)
    c = MPCriterion({"weights": {"magnitude": 1, "phase": 1, "complex": 1, "si_snr": 1, "consistency": 0, "time": 0},
                     "balancer": {"enabled": bal}})
    assert (c.balancer is not None) == bal
    log = c.step(m, *_xy())
    assert set(c.weights) == {"magnitude", "phase", "complex", "si_snr"}
    assert "consistency" not in log and "time" not in log
    grads = [p.grad for p in m.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0


def test_invalid_weights_rejected():
    with pytest.raises(ValueError, match="trọng số"):
        MPCriterion({"weights": {"magnitude": 0, "phase": 0}})
    with pytest.raises(ValueError, match="không hợp lệ"):
        MPCriterion({"weights": {"magnitude": 1, "khong_co": 0}})


def test_balancer_cancels_constant_factor_of_a_loss():
    """Hệ số 2 trong định nghĩa loss không có tác dụng khi bật balancer (lý do ghi chú ở config bal)."""
    y0 = torch.randn(3, 5)
    grads = []
    for factor in (1.0, 2.0):
        y = y0.clone().requires_grad_(True)
        Balancer({"a": 1.0, "b": 1.0}, ema_decay=0.0).backward(
            {"a": factor * y.pow(2).mean(), "b": y.abs().mean()}, [y])
        grads.append(y.grad)
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-5, atol=1e-7)


# ------------------------------------------------------------------ train_one: scheduler, resume, monitor
def _cfg(tmp: Path, **train) -> dict:
    return {
        "experiment": "t", "dataset": {"name": "x", "normalization": "independent"},
        "models": {"mp_ecgnet": {**TINY, "batch_first": False}},
        "train": {
            "models": ["mp_ecgnet"], "seed": 0, "device": "cpu", "batch_size": 4, "micro_batch": None, "eval_batch_size": 4,
            "lr": 1e-3, "weight_decay": 0.0, "lr_scheduler": {"type": "exponential", "gamma": 0.5}, "max_epochs": 3,
            "patience": 8, "monitor": "complex", "save_best_rmse": True, "drop_last": True, "chunk_size": None,
            "mp_loss": {"weights": {"magnitude": 1, "phase": 1, "complex": 1, "si_snr": 1, "consistency": 0, "time": 0},
                        "balancer": {"enabled": True}}, **train},
        "paths": {"checkpoints_dir": str(tmp / "ck"), "results_dir": str(tmp / "res"), "log_dir": str(tmp / "log")},
    }


@pytest.fixture(scope="module")
def tiny_data() -> SampleSplitData:
    rng = np.random.default_rng(0)
    t = np.arange(1024) / 360
    clean = np.stack([np.sin(2 * np.pi * (1 + 0.1 * i) * t) for i in range(10)])
    pools = {k: rng.normal(size=5000) for k in ("bw", "ma", "em")}
    s = build_sample_split(clean, pools, list(pools), [-1.0, 3.0, 7.0], {"train": 9, "val": 6, "test": 3}, 1, 2)
    return SampleSplitData(segments=None, split={k: v.seg for k, v in s.items()}, pools=pools, noise_types=list(pools),
                           snr_train={}, snr_eval=[-1.0, 3.0, 7.0], eval_seed=0, samples=s)


def _load(tmp: Path, suffix: str = "_last") -> dict:
    return torch.load(tmp / "ck" / f"mp_ecgnet_independent_seed0{suffix}.pt", map_location="cpu", weights_only=False)


def test_scheduler_monitor_resume(tmp_path, tiny_data):
    """lr giảm đúng mỗi epoch; --resume khôi phục scheduler và cho kết quả trùng lần chạy liên tục."""
    train_one("mp_ecgnet", _cfg(tmp_path / "full"), tiny_data)
    full = _load(tmp_path / "full")
    assert [h["lr"] for h in full["history"]] == pytest.approx([1e-3, 5e-4, 2.5e-4])
    assert full["optimizer"]["param_groups"][0]["lr"] == pytest.approx(1.25e-4)
    assert full["scheduler"]["last_epoch"] == 3
    assert all(h["steps"] == 2 for h in full["history"])  # 9 mẫu, batch 4, drop_last
    assert "val_complex" in full["history"][0]
    assert full["best"]["val_loss"] == pytest.approx(min(h["val_complex"] for h in full["history"]))
    assert _load(tmp_path / "full", "")["best_val_mse"] == pytest.approx(full["best"]["val_mse"])

    # checkpoint theo RMSE tồn tại và đúng epoch có val RMSE nhỏ nhất
    r = _load(tmp_path / "full", "_best_rmse")
    assert r["selected_by"] == "val_rmse"
    assert r["best_val_mse"] == pytest.approx(min(h["val_mse"] for h in full["history"]))

    part = tmp_path / "part"
    train_one("mp_ecgnet", _cfg(part, max_epochs=2), tiny_data)
    assert _load(part)["scheduler"]["last_epoch"] == 2
    train_one("mp_ecgnet", _cfg(part), tiny_data, resume=True)
    res = _load(part)
    assert [h["lr"] for h in res["history"]] == pytest.approx([1e-3, 5e-4, 2.5e-4])
    assert res["scheduler"]["last_epoch"] == 3
    for k, v in full["model"].items():
        torch.testing.assert_close(res["model"][k], v, rtol=0, atol=0)


def test_resume_without_scheduler_state_fails_clearly(tmp_path, tiny_data):
    cfg = _cfg(tmp_path, lr_scheduler=None, max_epochs=1)
    train_one("mp_ecgnet", cfg, tiny_data)
    cfg2 = copy.deepcopy(cfg)
    cfg2["train"].update(lr_scheduler={"type": "exponential", "gamma": 0.5}, max_epochs=2)
    with pytest.raises(RuntimeError, match="scheduler"):
        train_one("mp_ecgnet", cfg2, tiny_data, resume=True)


def test_no_scheduler_keeps_constant_lr_and_default_monitor(tmp_path, tiny_data):
    cfg = _cfg(tmp_path, lr_scheduler=None, max_epochs=2)
    del cfg["train"]["monitor"]
    cfg["models"]["mp_ecgnet"]["batch_first"] = True
    info = train_one("mp_ecgnet", cfg, tiny_data)
    st = _load(tmp_path)
    assert [h["lr"] for h in st["history"]] == pytest.approx([1e-3, 1e-3])
    assert "monitor" not in info and "val_complex" not in st["history"][0]
    assert st["best"]["val_loss"] == pytest.approx(min(h["val_mse"] for h in st["history"]))
    assert not (tmp_path / "ck" / "mp_ecgnet_independent_seed0_best_rmse.pt").exists()


def test_train_rejects_micro_batch_with_original_attention(tmp_path, tiny_data):
    with pytest.raises(ValueError, match="micro_batch"):
        train_one("mp_ecgnet", _cfg(tmp_path, micro_batch=2), tiny_data)


def test_monitor_mean_losses_and_invalid(tmp_path, tiny_data):
    train_one("mp_ecgnet", _cfg(tmp_path / "a", monitor="mean_losses", max_epochs=1), tiny_data)
    h = _load(tmp_path / "a")["history"][0]
    expected = np.mean([h[f"val_{k}"] for k in ("magnitude", "phase", "complex", "si_snr")])
    assert _load(tmp_path / "a")["best"]["val_loss"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="monitor"):
        train_one("mp_ecgnet", _cfg(tmp_path / "b", monitor="khong_co"), tiny_data)


# ------------------------------------------------------------------ config
@pytest.mark.parametrize("name", ADVISOR)
def test_advisor_configs_valid_and_isolated(name):
    cfg = load_config(f"configs/denoise_mpecgnet_ds1_advisor_{name}.yaml")
    m, t = cfg["models"]["mp_ecgnet"], cfg["train"]
    check_batch_config(m, t)
    assert m["batch_first"] is False and t["batch_size"] == t["eval_batch_size"] == 16 and t["micro_batch"] is None
    assert t["lr"] == 1e-4 and t["lr_scheduler"] == {"type": "exponential", "gamma": 0.99}
    assert t["monitor"] == "complex" and t["patience"] == 8 and t["max_epochs"] == 100
    w = t["mp_loss"]["weights"]
    assert (w["magnitude"], w["phase"], w["si_snr"], w["consistency"], w["time"]) == (1, 1, 1, 0, 0)
    assert w["complex"] == (1 if name == "nobal" else 2)  # balancer triệt tiêu hệ số 2 trong định nghĩa loss
    assert t["mp_loss"]["balancer"]["enabled"] is (name != "nobal")
    assert cfg["dataset"]["split_level"] == ("segment" if name == "segment" else "sample")
    assert cfg["experiment"] == f"dataset1_advisor_{name}"
    old = load_config("configs/denoise_mpecgnet_dataset1.yaml")["paths"]
    assert not set(cfg["paths"].values()) & set(old.values())


def test_legacy_config_keeps_old_semantics():
    cfg = load_config("configs/denoise_mpecgnet_dataset1.yaml")
    t, d = cfg["train"], cfg["dataset"]
    assert "batch_first" not in cfg["models"]["mp_ecgnet"]
    assert "split_level" not in d and "monitor" not in t and "lr_scheduler" not in t
    assert t["patience"] == 15 and t["mp_loss"]["weights"]["si_snr"] == 0.2
