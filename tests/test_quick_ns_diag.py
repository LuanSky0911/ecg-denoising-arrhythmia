"""Test tối thiểu cho thí nghiệm chẩn đoán N/S (dữ liệu giả)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.classification.quick_ns_diag import (
    decide, load_fold_splits, ms_window, pick_examples, window_metrics, zscore_beats,
)
from src.classification.quick_two_class import SimpleCNN1D, fit_model


def test_ms_window_at_360hz():
    assert ms_window([-250, -100], 360, 90) == (0, 54)
    assert ms_window([-50, 50], 360, 90) == (72, 108)
    with pytest.raises(ValueError):
        ms_window([-300, -100], 360, 90)


def test_window_metrics_known_values():
    ref = np.array([[0.0, 1.0, 2.0, 3.0, 9.0]])
    same = window_metrics(ref, ref, 0, 4)
    assert same["rmse"][0] == 0 and same["pearson"][0] == pytest.approx(1)
    scaled = window_metrics(ref, ref * 2, 0, 4)
    assert scaled["pearson"][0] == pytest.approx(1)
    assert scaled["amplitude"][0] == pytest.approx(6)
    assert scaled["energy"][0] == pytest.approx(4 * same["energy"][0])
    assert window_metrics(ref, -ref, 0, 4)["pearson"][0] == pytest.approx(-1)
    assert np.isnan(window_metrics(ref, np.ones((1, 5)), 0, 4)["pearson"][0])


def test_zscore_beats():
    z = zscore_beats(np.random.default_rng(0).normal(size=(3, 50)))
    assert np.allclose(z.mean(axis=1), 0, atol=1e-9) and np.allclose(z.std(axis=1), 1)


def test_pick_examples_only_s_fixed_by_seed():
    y = np.array([0, 1, 1, 1, 1, 0, 1, 1])
    rec = np.array([1, 1, 1, 1, 1, 2, 2, 2])
    a = pick_examples(y, rec, 3, 2, 7)
    assert np.array_equal(a, pick_examples(y, rec, 3, 2, 7))
    assert len(set(a.tolist())) == 3 and (y[a] == 1).all()
    assert set(rec[a].tolist()) == {1, 2}


@pytest.mark.parametrize("row,expected", [
    (dict(d_macro_f1_mean=-0.08, d_macro_f1_lo=-0.15, d_macro_f1_hi=-0.01, d_f1_s_lo=-0.2, d_f1_s_hi=-0.01), "kem_ro"),
    (dict(d_macro_f1_mean=-0.01, d_macro_f1_lo=-0.05, d_macro_f1_hi=0.03, d_f1_s_lo=-0.1, d_f1_s_hi=0.1), "bien_mat"),
    (dict(d_macro_f1_mean=-0.07, d_macro_f1_lo=-0.15, d_macro_f1_hi=0.01, d_f1_s_lo=-0.2, d_f1_s_hi=0.1), "khong_ro"),
    (dict(d_macro_f1_mean=-0.08, d_macro_f1_lo=-0.15, d_macro_f1_hi=-0.01, d_f1_s_lo=-0.2, d_f1_s_hi=0.01), "khong_ro"),
])
def test_decide_criteria(row, expected):
    assert decide(row, -0.079, 0.5) == expected


def test_load_fold_splits(tmp_path):
    p = tmp_path / "f.csv"
    pd.DataFrame({"fold": [0], "test_records": ["100 101"], "val_records": ["102"]}).to_csv(p, index=False)
    s = load_fold_splits(p, [100, 101, 102, 103, 104])
    assert s[0] == {"train": [103, 104], "val": [102], "test": [100, 101]}


def test_fit_model_fixed_epochs_runs_exactly_and_ignores_val():
    x = np.random.default_rng(0).normal(size=(32, 40)).astype(np.float32)
    y = np.array([0, 1] * 16)
    cfg = {"lr": 1e-3, "weight_decay": 0.0, "batch_size": 8, "max_epochs": 3, "patience": 1, "early_stopping": False}
    model, info = fit_model(lambda: SimpleCNN1D([4], 3, 0.0), (x, None), y, (None, None), y[:0], cfg, 0, torch.device("cpu"))
    assert info["epochs_run"] == 3 and info["best_epoch"] == 3 and info["best_val_macro_f1"] is None
