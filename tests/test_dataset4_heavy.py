"""Config U-Net 1D Dataset IV nhiễu cực nặng ([-20, -10] dB): dải SNR, noisy_ref, không trùng bản ghi,
dữ liệu giữ y hệt Dataset IV (chia, eval_seed, tách nhiễu 70/30), checkpoint đọc được ở bước phân loại."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataset4 import Dataset4Data
from src.data.datasets_paper import make_noisy
from src.denoising.baselines import build_model, count_parameters
from src.denoising.common import build_data, checkpoint_path, load_experiment_config
from src.denoising.train import train_one
from src.utils.config import load_config
from src.utils.metrics import snr_db
from tests.test_dataset4 import _synthetic

CONFIG = "configs/denoise_unet_dataset4_heavy.yaml"
BASE = "configs/denoise_mpecgnet_dataset4.yaml"
UNET_D2 = "configs/denoise_dataset2.yaml"
TYPES = ["bw", "ma", "em", "mix"]
HEAVY_SNRS = [-20.0, -17.0, -15.0, -13.0, -10.0]
PACED = {102, 104, 107, 217}


@pytest.fixture(scope="module")
def heavy_debug(raw_dirs):
    return build_data(load_experiment_config(CONFIG, debug=True))


def test_config_snr_range_and_protocol():
    cfg = load_config(CONFIG)
    d = cfg["dataset"]
    assert d["snr_train"] == {"uniform": [-20, -10]} and d["snr_val"] == {"uniform": [-20, -10]}
    assert [float(s) for s in d["snr_eval"]] == HEAVY_SNRS
    assert all(-20 <= s <= -10 for s in d["snr_eval"])
    assert d["noise_types"] == TYPES
    assert d["normalization"] == "noisy_ref" and cfg["eval"]["protocols"] == ["noisy_ref"]
    assert cfg["train"]["models"] == ["unet1d"] and cfg["eval"]["methods"][-1] == "unet1d"
    assert 0 < cfg["train"]["time_limit_hours"] < 12


def test_config_data_identical_to_dataset4_except_snr():
    """Chia DS1/DS2/val, eval_seed, tách nhiễu 70/30, MLII, đoạn 1024: giữ nguyên như Dataset IV."""
    heavy, base = load_config(CONFIG), load_config(BASE)
    diff = {"name", "snr_train", "snr_val", "snr_eval"}
    for k in set(heavy["dataset"]) | set(base["dataset"]):
        if k not in diff:
            assert heavy["dataset"].get(k) == base["dataset"].get(k), k
    assert heavy["splits_config"] == base["splits_config"] and heavy["data_config"] == base["data_config"]
    assert heavy["classical"] == base["classical"]


def test_config_unet_same_as_dataset1_2():
    heavy, d2 = load_config(CONFIG), load_config(UNET_D2)
    assert heavy["models"]["unet1d"] == d2["models"]["unet1d"]
    for k in ("batch_size", "lr", "weight_decay", "patience", "loss"):
        assert heavy["train"][k] == d2["train"][k], k
    assert heavy["train"]["max_epochs"] >= d2["train"]["max_epochs"]
    assert count_parameters(build_model("unet1d", heavy["models"]["unet1d"])) == 1_855_249


def test_config_paths_do_not_overwrite_other_experiments():
    heavy = load_config(CONFIG)
    mine = set(heavy["paths"].values())
    for other in (BASE, UNET_D2):
        assert not mine & set(load_config(other)["paths"].values())
    cfg = load_experiment_config(CONFIG)
    assert checkpoint_path(cfg, "unet1d", "noisy_ref", 0).as_posix().endswith(
        "checkpoints/dataset4_unet_heavy/unet1d_noisy_ref_seed0.pt")


@pytest.mark.data
def test_real_records_disjoint_and_snr_in_range(heavy_debug):
    d = heavy_debug
    recs = {p: set(d.records(p).tolist()) for p in ("train", "val", "test")}
    assert not recs["train"] & recs["val"] and not recs["train"] & recs["test"] and not recs["val"] & recs["test"]
    assert not PACED & set().union(*recs.values())
    seen = set()
    for chunk in d.test_chunks():
        seen.add((str(chunk.noise_type[0]), float(chunk.snr[0])))
        assert np.abs(snr_db(chunk.clean, chunk.noisy) - chunk.snr).max() < 0.1
    assert seen == {(t, s) for t in TYPES for s in HEAVY_SNRS}
    val = d.fixed_set("val")
    assert val.snr.min() >= -20 and val.snr.max() <= -10
    assert np.abs(snr_db(val.clean, val.noisy) - val.snr).max() < 0.1
    clean = d.clean("train").astype(np.float64)
    noisy, _, snrs = make_noisy(clean, d.pools, d.noise_types, d.snr_train, np.random.default_rng(0))
    assert snrs.min() >= -20 and snrs.max() <= -10
    assert np.abs(snr_db(clean, noisy) - snrs).max() < 0.1


def test_unet_noisy_ref_checkpoint_usable_by_classifier(tmp_path):
    """Train U-Net 1 epoch trên dữ liệu giả với config này; checkpoint đọc được bằng weights_only và
    qua được kiểm tra của bước phân loại (noisy_ref, dataset4)."""
    from src.classification.ds1ds2_cnn import NoisyRefFilter, check_denoiser_checkpoint

    cfg = load_experiment_config(CONFIG)
    cfg["models"]["unet1d"] = {"channels": [4, 8], "kernel": 9}
    cfg["train"].update(device="cpu", batch_size=4, eval_batch_size=4, max_epochs=1)
    cfg["paths"] = {k: str(tmp_path / k) for k in cfg["paths"]}
    d = _synthetic()
    d.snr_train, d.snr_val = dict(cfg["dataset"]["snr_train"]), dict(cfg["dataset"]["snr_val"])
    assert isinstance(d, Dataset4Data)
    info = train_one("unet1d", cfg, d)
    assert info["normalization"] == "noisy_ref" and info["best_epoch"] == 1
    path = checkpoint_path(cfg, "unet1d", "noisy_ref", 0)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check_denoiser_checkpoint(ck, path)
    filt = NoisyRefFilter(path, "unet1d", torch.device("cpu"), 4)
    noisy = d.fixed_set("val").noisy[:3]
    out = filt(noisy)
    assert out.shape == noisy.shape and np.isfinite(out).all()
