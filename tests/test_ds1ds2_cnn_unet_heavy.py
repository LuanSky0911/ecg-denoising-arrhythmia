"""CNN DS1/DS2 với U-Net 1D, nhiễu cực nặng [-20, -10] dB: config, nguồn SNR, tên nhánh bộ lọc."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.classification.ds1ds2_cnn import (
    ALL, NoFilter, NoisyRefFilter, _fmt_snr, compare_with_nofilter, filter_label, load_cfg, plot_comparison,
    preliminary_comparison,
)
from src.denoising.baselines import build_model
from src.denoising.common import build_data, load_experiment_config
from src.utils.config import load_config

CONFIG = "configs/classify_ds1ds2_cnn_unet_heavy.yaml"
BASE = "configs/classify_ds1ds2_cnn.yaml"
HEAVY_DENOISE = "configs/denoise_unet_dataset4_heavy.yaml"
HEAVY_SNRS = [-20.0, -17.0, -15.0, -13.0, -10.0]
TINY_UNET = {"channels": [4, 8], "kernel": 3}


def test_config_points_to_heavy_unet():
    cfg = load_config(CONFIG)
    assert cfg["denoise_config"] == HEAVY_DENOISE
    f = cfg["filter"]
    assert f["enabled"] is False and f["model"] == "unet1d" and filter_label(f) == "unet1d"
    assert f["checkpoint"] == "checkpoints/dataset4_unet_heavy/unet1d_noisy_ref_seed0.pt"


def test_config_identical_to_base_except_data_filter_paths():
    """CNN, RR, seed, bài toán, bootstrap, chọn epoch, bỏ 232: giữ nguyên như classify_ds1ds2_cnn.yaml."""
    heavy, base = load_config(CONFIG), load_config(BASE)
    for k in set(heavy) | set(base):
        if k not in ("experiment", "denoise_config", "filter", "paths", "eval"):
            assert heavy.get(k) == base.get(k), k
    for k in set(heavy["eval"]) | set(base["eval"]):
        if k != "preliminary_summary":
            assert heavy["eval"][k] == base["eval"][k], k
    assert heavy["eval"]["sensitivity_exclude_records"] == [232]
    assert heavy["filter"]["device"] == base["filter"]["device"]


def test_paths_do_not_overwrite_other_experiments():
    heavy = load_config(CONFIG)["paths"]
    for other in (BASE, "configs/classify_quick_ns_ds2_unet.yaml"):
        theirs = load_config(other).get("paths", {})
        mine = {v + s for v in heavy.values() for s in ("", "_filtered", "_debug", "_debug_filtered")}
        assert not mine & {v + s for v in theirs.values() for s in ("", "_filtered")}
    assert all("unet_heavy" in v for v in heavy.values())


def test_snr_of_classifier_data_comes_from_heavy_denoise_config():
    """Nhịp train/val/test của CNN (cả hai nhánh) sinh từ Dataset4Data của denoise_config: U[-20, -10] và 5 x 4 tổ hợp."""
    cfg = load_cfg(CONFIG, [], debug=False)
    d = load_experiment_config(cfg["denoise_config"])["dataset"]
    assert d["snr_train"] == {"uniform": [-20, -10]} and d["snr_val"] == {"uniform": [-20, -10]}
    assert [float(s) for s in d["snr_eval"]] == HEAVY_SNRS and d["noise_types"] == ["bw", "ma", "em", "mix"]
    assert d["normalization"] == "noisy_ref" and d["kind"] == "dataset4"
    assert _fmt_snr(d["snr_train"]) == "U[-20, -10]"


@pytest.mark.data
def test_classifier_dataset_snr_real(raw_dirs):
    from src.utils.metrics import snr_db

    cfg = load_cfg(CONFIG, [], debug=True)
    dcfg = load_experiment_config(cfg["denoise_config"], [], debug=False)
    dcfg["_debug"] = True
    dcfg.setdefault("debug", {})["max_segments"] = 8
    data = build_data(dcfg)
    clean, noisy = data.train_epoch(np.random.default_rng([cfg["noise_train"]["seed"], 0]))
    s = snr_db(clean, noisy)
    assert np.all(s > -20.2) and np.all(s < -9.8)
    val = data.fixed_set("val")
    assert np.all((val.snr >= -20) & (val.snr <= -10))
    combos = [(str(c.noise_type[0]), float(c.snr[0])) for c in data.test_chunks()]
    assert len(combos) == 20 and sorted({v for _, v in combos}) == HEAVY_SNRS


def test_filter_label_default_keeps_old_name():
    assert filter_label(load_cfg(BASE, [], debug=False)["filter"]) == "mp_ecgnet"
    assert filter_label({"model": "unet1d"}) == "unet1d"
    assert filter_label({"model": "unet1d", "label": "unet_heavy"}) == "unet_heavy"
    with pytest.raises(ValueError):
        filter_label({"model": "unet1d", "label": NoFilter.name})


def _unet_ckpt(tmp_path):
    torch.manual_seed(0)
    model = build_model("unet1d", TINY_UNET)
    p = tmp_path / "u.pt"
    torch.save({"normalization": "noisy_ref", "config": {"dataset": {"kind": "dataset4", "snr_train": {"uniform": [-20, -10]}}},
                "model_cfg": TINY_UNET, "state_dict": model.state_dict(), "completed": True}, p)
    return p


def test_noisy_ref_filter_name_and_eval_mode(tmp_path):
    p = _unet_ckpt(tmp_path)
    f = NoisyRefFilter(p, "unet1d", torch.device("cpu"), 3)
    assert f.name == "unet1d" and not f.model.training and f.completed is True
    assert f.trained_dataset["snr_train"] == {"uniform": [-20, -10]}
    assert NoisyRefFilter(p, "unet1d", torch.device("cpu"), 3, name="x").name == "x"
    noisy = np.random.default_rng(0).normal(0, 1, (5, 1024))
    np.testing.assert_allclose(f(noisy), NoisyRefFilter(p, "unet1d", torch.device("cpu"), 2)(noisy), atol=1e-5)


def _cmp_cfg():
    return {"tasks": {"NS": ["N", "S"]}, "eval": {"sensitivity_exclude_records": [3], "bootstrap_samples": 20,
                                                  "bootstrap_seed": 0}}


def _counts(seed: int, n_rec: int, snrs: list[float]):
    rng = np.random.default_rng(seed)
    return {("NS", "waveform"): rng.integers(0, 20, (2, 1, len(snrs), n_rec, 2, 2))}


def test_compare_with_nofilter_labels_filter_and_checks_grid(tmp_path):
    rec = np.array([1, 2, 3, 4])
    snrs = [-20.0, -10.0]
    base = tmp_path / "base"
    base.mkdir()
    np.savez(base / "counts.npz", record_ids=rec, noises=np.array(["bw"]), snrs=np.array(snrs),
             **{"NS__waveform": _counts(0, 4, snrs)[("NS", "waveform")]})
    out = tmp_path / "out"
    out.mkdir()
    frame = compare_with_nofilter(_cmp_cfg(), _counts(1, 4, snrs), base, out, ["bw"], snrs, rec, "unet1d")
    csv = pd.read_csv(out / "filter_minus_nofilter.csv")
    assert set(csv["filter"]) == {"unet1d"} and "filter" not in frame.columns
    with pytest.raises(RuntimeError, match="lưới"):
        compare_with_nofilter(_cmp_cfg(), _counts(1, 4, [-15.0, -10.0]), base, out, ["bw"], [-15.0, -10.0], rec, "unet1d")


def test_preliminary_comparison_skipped_without_overlap():
    cfg = load_cfg(CONFIG, [], debug=False)
    counts = _counts(0, 4, HEAVY_SNRS)
    assert "null" in preliminary_comparison(cfg, counts, ["bw"], HEAVY_SNRS)
    cfg["eval"]["preliminary_summary"] = "results/quick_ns_ds1_full/metrics_summary.csv"
    assert "không giao" in preliminary_comparison(cfg, counts, ["bw"], HEAVY_SNRS)


def test_plot_comparison_uses_branch_name(tmp_path, monkeypatch):
    rows = []
    for br in ("khong_loc", "unet1d"):
        for snr in ("-20", "-10", ALL):
            for metric, cls in (("macro_f1", ALL), ("f1", "S")):
                rows.append({"branch": br, "task": "NS", "input": "waveform", "noise": "bw", "snr": snr, "metric": metric,
                             "class": cls, "mean": 0.5, "std": 0.0, "n_seeds": 3})
    df = pd.DataFrame(rows)
    df[df.branch == "khong_loc"].to_csv(tmp_path / "base.csv", index=False)
    labels = []
    import matplotlib.axes
    orig = matplotlib.axes.Axes.errorbar

    def spy(self, *a, **k):
        labels.append(k.get("label"))
        return orig(self, *a, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "errorbar", spy)
    plot_comparison(tmp_path / "base.csv", df[df.branch == "unet1d"], {"tasks": {"NS": ["N", "S"]}}, ["bw"], tmp_path / "fig",
                    "unet1d")
    assert "unet1d/waveform" in labels and "khong_loc/waveform" in labels
    assert (tmp_path / "fig" / "compare_NS_macro_f1_all_vs_snr.png").exists()
