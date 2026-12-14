"""CNN trên DS1/DS2: chia bản ghi, vùng nhiễu, ánh xạ AAMI, vị trí cắt nhịp, RR nhân quả, metric, bộ lọc."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import precision_recall_fscore_support

from src.classification.ds1ds2_cnn import (
    RR_NAMES, BeatStore, NoFilter, NoisyRefFilter, _group_counts, beat_accounting, boot_scores, bootstrap_weights, build_table,
    causal_rr_features, check_denoiser_checkpoint, check_tables, confusion_by_record, evaluate_test, fit_classifier,
    group_slices, load_all_annotations, load_cfg, make_factory, prepare_train_val, save_npy, scores_from_confusion, task_mask,
    too_good, train_all,
)
from src.data.aami import AAMI_CLASSES, map_annotations
from src.data.datasets_paper import CleanSegments, apply_minmax, invert_minmax, minmax_params
from src.data.dataset4 import Dataset4Data
from src.data.splits import load_splits
from src.denoising.baselines import build_model
from src.denoising.common import build_data, load_experiment_config

CONFIG = "configs/classify_ds1ds2_cnn.yaml"
L = 1024
BEFORE, AFTER = 90, 110
TINY_CFG = {"tasks": {"NS": ["N", "S"], "NSV": ["N", "S", "V"]}, "inputs": ["waveform", "waveform_rr", "rr_only"],
            "rr": {"mlp_hidden": 4, "local_window": 10}, "model": {"channels": [4, 4], "kernel_size": 3, "dropout": 0.0},
            "noise_train": {"realizations": 2, "seed": 3},
            "train": {"seeds": [0], "batch_size": 8, "eval_batch_size": 16, "lr": 1e-3, "weight_decay": 0.0, "max_epochs": 1,
                      "patience": 1}}


def _spike_data() -> tuple[Dataset4Data, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Ba bản ghi giả: nhiễu train toàn dương, nhiễu test toàn âm; mỗi đoạn có R ở vị trí 300 và 700."""
    records = np.repeat([106, 101, 100], 4)
    starts = np.tile(np.arange(4) * L, 3)
    clean = np.zeros((12, L))
    clean[:, [300, 700]] = 1.0
    seg = CleanSegments(clean, records, starts)
    rng = np.random.default_rng(0)
    pools = {k: rng.uniform(0.5, 1.5, 5000) for k in ("bw", "ma", "em")}
    test_pools = {k: -rng.uniform(0.5, 1.5, 3000) for k in ("bw", "ma", "em")}
    idx = np.arange(12)
    data = Dataset4Data(segments=seg, split={"train": idx[:4], "val": idx[4:8], "test": idx[8:]}, pools=pools, test_pools=test_pools,
                        noise_types=["bw", "mix"], snr_train={"uniform": [-10, 10]}, snr_eval=[-5.0, 5.0], eval_seed=7,
                        snr_val={"uniform": [-10, 10]})
    pos = np.sort(np.concatenate([np.arange(4) * L + 300, np.arange(4) * L + 700]))
    labels = np.array([0, 1, 2, 3, 0, 1, 2, 4])
    return data, {r: (pos, labels) for r in (100, 101, 106)}


def _tables(data: Dataset4Data, ann: dict) -> dict:
    return {p: build_table(data.segments.record[data.split[p]], data.segments.start[data.split[p]], ann, L, BEFORE, AFTER, 360, 10)
            for p in ("train", "val", "test")}


# ------------------------------------------------------------------ chia bản ghi
def test_real_tables_disjoint_no_paced_and_guard(raw_dirs):
    cfg = load_cfg(CONFIG, [], debug=False)
    dcfg = load_experiment_config(cfg["denoise_config"])
    data = build_data(dcfg)
    s = load_splits()
    ann = load_all_annotations(raw_dirs["mitdb"], sorted({int(r) for r in data.segments.record}))
    assert not {102, 104, 107, 217} & set(ann)
    t = {p: build_table(data.segments.record[data.split[p]], data.segments.start[data.split[p]], ann, L, BEFORE, AFTER, 360, 10)
         for p in ("train", "val", "test")}
    check_tables(t, s.ds1_train, s.ds1_val, s.ds2, s.paced)
    recs = {p: set(np.unique(v["record"]).tolist()) for p, v in t.items()}
    assert recs["val"] == {101, 205, 207, 223} and recs["test"] == set(s.ds2)
    assert not (recs["train"] & recs["val"]) and not ((recs["train"] | recs["val"]) & recs["test"])
    # Bộ nhịp giữ lại không phụ thuộc lớp: số đếm cộng với số bị bỏ bằng số annotation.
    acc = beat_accounting("test", data.segments.record[data.split["test"]], data.segments.start[data.split["test"]], t["test"], ann, L)
    assert (acc.annotated == acc.outside_segments + acc.edge_dropped + acc.kept).all()
    assert acc[acc["class"] == "S"].annotated.sum() == 1837  # de Chazal


def test_check_tables_rejects_leak_and_paced():
    tab = lambda *r: {"record": np.array(r)}  # noqa: E731
    with pytest.raises(ValueError, match="trùng"):
        check_tables({"train": tab(1), "val": tab(2), "test": tab(1)}, [1], [2], [1], [])
    with pytest.raises(ValueError, match="không được phép"):
        check_tables({"train": tab(3), "val": tab(2), "test": tab(1)}, [1], [2], [1], [])
    with pytest.raises(ValueError, match="máy tạo nhịp"):
        check_tables({"train": tab(102), "val": tab(2), "test": tab(1)}, [102], [2], [1], [102])


# ------------------------------------------------------------------ vùng nhiễu
def test_train_val_use_only_train_noise_and_test_only_test_noise(tmp_path):
    data, ann = _spike_data()
    tables = _tables(data, ann)
    seen = []

    def spy(noisy: np.ndarray) -> np.ndarray:
        seen.append(noisy.copy())
        return noisy

    data.test_pools = None  # huấn luyện/val mà đụng đến nhiễu test sẽ lỗi
    store = BeatStore(tmp_path / "c", spy, BEFORE, AFTER, tmp_path, 1.0)
    prepare_train_val(data, tables, store, 2, 3)
    assert len(seen) == 3
    clean_t = data.clean("train")
    for got, clean in ((seen[0], clean_t), (seen[1], clean_t), (seen[2], np.repeat(data.clean("val"), 2, axis=0))):
        bw_or_mix = got - clean
        # "mix" có trọng số dương trên các đoạn dương nên phần dư luôn dương
        assert (bw_or_mix > 0).all()
    data, ann = _spike_data()
    chunk = next(data.test_chunks())
    assert ((chunk.noisy - chunk.clean) < 0).all()


# ------------------------------------------------------------------ AAMI
def test_aami_mapping_task_mask():
    syms = ["N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E", "F", "/", "f", "Q", "+", "~"]
    pos, y = map_annotations(syms, range(len(syms)))
    assert [AAMI_CLASSES[i] for i in y] == list("NNNNNSSSSVVFQQQ")
    assert len(pos) == 15
    mask, ns = task_mask(y, ["N", "S"])
    assert mask.sum() == 9 and ns.tolist() == [0] * 5 + [1] * 4
    mask, nsv = task_mask(y, ["N", "S", "V"])
    assert mask.sum() == 11 and nsv.tolist() == [0] * 5 + [1] * 4 + [2] * 2  # F, Q bị loại, không gộp


# ------------------------------------------------------------------ cắt nhịp
def test_beats_cut_at_annotated_position(tmp_path):
    data, ann = _spike_data()
    t = _tables(data, ann)["test"]
    store = BeatStore(tmp_path, NoFilter(), BEFORE, AFTER, tmp_path, 1.0)
    beats = store.cut(data.clean("test"), t["seg"], t["rel"])
    assert beats.shape == (8, BEFORE + AFTER)
    assert (beats.argmax(axis=1) == BEFORE).all()
    assert t["y"].tolist() == ann[100][1].tolist()
    np.testing.assert_allclose(beats.mean(axis=1), 0, atol=1e-5)
    np.testing.assert_allclose(beats.std(axis=1), 1, atol=1e-5)


def test_real_beat_peak_near_annotation(raw_dirs):
    """Trên dữ liệu thật: nhịp sạch N của bản ghi 100 có đỉnh |x| rất gần tâm cửa sổ."""
    cfg = load_cfg(CONFIG, [], debug=False)
    dcfg = load_experiment_config(cfg["denoise_config"])
    dcfg["_debug"] = True
    dcfg["debug"]["max_segments"] = 200
    data = build_data(dcfg)
    ann = load_all_annotations(raw_dirs["mitdb"], sorted({int(r) for r in data.segments.record}))
    p = "test"
    t = build_table(data.segments.record[data.split[p]], data.segments.start[data.split[p]], ann, L, BEFORE, AFTER, 360, 10)
    n = t["y"] == 0
    beats = BeatStore(raw_dirs["mitdb"], NoFilter(), BEFORE, AFTER, raw_dirs["mitdb"], 1.0).cut(data.clean(p), t["seg"][n], t["rel"][n])
    assert np.median(np.abs(np.abs(beats).argmax(axis=1) - BEFORE)) <= 5


def test_filter_applied_same_beat_set_and_scale_invariant(tmp_path):
    data, ann = _spike_data()
    t = _tables(data, ann)["test"]
    noisy = next(data.test_chunks()).noisy
    a = BeatStore(tmp_path, NoFilter(), BEFORE, AFTER, tmp_path, 1.0).cut(noisy, t["seg"], t["rel"])
    b = BeatStore(tmp_path, lambda x: 3.0 * x + 7.0, BEFORE, AFTER, tmp_path, 1.0).cut(noisy, t["seg"], t["rel"])
    np.testing.assert_allclose(a, b, atol=1e-3)


# ------------------------------------------------------------------ RR
def test_rr_causal_no_future_dependence():
    pos = np.cumsum(np.random.default_rng(0).integers(200, 400, 50))
    a = causal_rr_features(pos, 360, 10)
    assert a.shape == (50, len(RR_NAMES))
    for cut in (1, 5, 30):
        future = pos.copy()
        future[cut + 1:] += 123  # đổi các nhịp sau nhịp `cut`
        b = causal_rr_features(future, 360, 10)
        i_pre, i_local, i_avg = RR_NAMES.index("pre_rr_s"), RR_NAMES.index("local_rr_s"), RR_NAMES.index("avg_rr_s")
        for col in (i_pre, i_local, i_avg, RR_NAMES.index("pre_over_avg"), RR_NAMES.index("local_over_avg"), RR_NAMES.index("pre_over_local")):
            np.testing.assert_array_equal(a[:cut + 1, col], b[:cut + 1, col])
        i_post = RR_NAMES.index("post_rr_s")
        np.testing.assert_array_equal(a[:cut, i_post], b[:cut, i_post])  # post-RR chỉ nhìn trước đúng một nhịp
    # Kiểm tra giá trị tay
    f = causal_rr_features(np.array([0, 360, 1080, 1440]), 360, 2)
    np.testing.assert_allclose(f[2, :4], [2.0, 1.0, 1.5, 1.5])
    np.testing.assert_allclose(f[3, 2:4], [1.5, 4 / 3], atol=1e-6)
    np.testing.assert_allclose(f[0, :4], [1.0, 1.0, 1.0, 1.0])


def test_rr_labels_not_used(raw_dirs):
    ann = load_all_annotations(raw_dirs["mitdb"], [100])
    pos, y = ann[100]
    alt = {100: (pos, np.zeros_like(y))}
    start = np.arange(5) * L
    rec = np.full(5, 100)
    a = build_table(rec, start, ann, L, BEFORE, AFTER, 360, 10)["rr"]
    b = build_table(rec, start, alt, L, BEFORE, AFTER, 360, 10)["rr"]
    np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------------ metric
def test_scores_match_sklearn_and_groups():
    rng = np.random.default_rng(0)
    y, pred, rec = rng.integers(0, 3, 500), rng.integers(0, 3, 500), rng.integers(0, 4, 500)
    c = confusion_by_record(y, pred, rec, 4, 3)
    assert c.sum() == 500 and c[2].sum() == (rec == 2).sum()
    p, r, f = scores_from_confusion(c.sum(axis=0))
    ps, rs, fs, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    np.testing.assert_allclose(p, ps)
    np.testing.assert_allclose(r, rs)
    np.testing.assert_allclose(f, fs)
    assert len(group_slices(["a", "b"], [1.0, 2.0, 3.0])) == 1 + 3 + 2 + 6
    arr = rng.integers(0, 5, (2, 2, 3, 4, 3, 3))
    np.testing.assert_array_equal(_group_counts(arr, ([1], [2])), arr[:, 1, 2])
    np.testing.assert_array_equal(_group_counts(arr, (slice(None), slice(None))), arr.sum(axis=(1, 2)))
    np.testing.assert_array_equal(_group_counts(arr, ([0, 1], [0, 2])), arr[:, :, [0, 2]].sum(axis=(1, 2)))


def test_bootstrap_identity_weights_reproduce_point():
    rng = np.random.default_rng(0)
    group = rng.integers(0, 50, (2, 5, 3, 3))
    macro, f1 = boot_scores(group, np.ones((1, 5), dtype=np.int64))
    _, _, f = scores_from_confusion(group.sum(axis=1))
    np.testing.assert_allclose(macro[0], f.mean())
    np.testing.assert_allclose(f1[0], f.mean(axis=0))
    w = bootstrap_weights(5, 100, 0)
    assert (w.sum(axis=1) == 5).all()


def test_too_good_flags_only_real_branches():
    import pandas as pd

    s = pd.DataFrame([{"task": "NS", "input": "waveform", "noise": "all", "snr": "all", "metric": "f1", "class": "S", "mean": 0.95},
                      {"task": "NS", "input": "all_N", "noise": "all", "snr": "all", "metric": "macro_f1", "class": "all", "mean": 0.99},
                      {"task": "NS", "input": "rr_only", "noise": "all", "snr": "all", "metric": "macro_f1", "class": "all", "mean": 0.5}])
    w = too_good(s, 0.95, 0.9)
    assert len(w) == 1 and "F1 S" in w[0]


# ------------------------------------------------------------------ huấn luyện và đánh giá
def test_fit_early_stopping_on_val_and_models():
    rng = np.random.default_rng(0)
    y = np.tile([0, 0, 1, 2], 16)
    wave = rng.normal(size=(len(y), 200)).astype(np.float32)
    rr = rng.normal(size=(len(y), len(RR_NAMES))).astype(np.float32)
    rr[:, 0] += y
    device = torch.device("cpu")
    for kind, tr_in in (("waveform", (wave, None)), ("waveform_rr", (wave, rr)), ("rr_only", (None, rr))):
        factory = make_factory(kind, 3, TINY_CFG["model"], TINY_CFG["rr"])
        epochs = []
        model, info = fit_classifier(factory, lambda e: tr_in[0], tr_in[1], y, tr_in, y, 3,
                                     {**TINY_CFG["train"], "max_epochs": 2}, 0, device, lambda e, _l, _f: epochs.append(e))
        assert info["epochs_run"] == 2 and epochs == [1, 2] and 1 <= info["best_epoch"] <= 2
        assert 0 <= info["best_val_macro_f1"] <= 1


def test_pipeline_train_never_touches_test_then_eval_shapes(tmp_path):
    data, ann = _spike_data()
    tables = _tables(data, ann)
    pools = data.test_pools
    data.test_pools = None
    store = BeatStore(tmp_path / "c", NoFilter(), BEFORE, AFTER, tmp_path, 1.0)
    val_table = prepare_train_val(data, tables, store, 2, 3)
    models, frame = train_all(TINY_CFG, tables, val_table, store, tmp_path / "ck", torch.device("cpu"), None)
    assert len(frame) == 2 * 3
    data.test_pools = pools
    rec = np.unique(tables["test"]["record"])
    counts = evaluate_test(data, tables["test"], store, models, TINY_CFG, torch.device("cpu"), rec, use_cache=False)
    for (task, inp), c in counts.items():
        k = len(TINY_CFG["tasks"][task])
        assert c.shape[1:] == (2, 2, 1, k, k) and c.shape[0] == 1
        # mỗi tổ hợp đánh giá đúng số nhịp của bài toán
        assert (c.sum(axis=(3, 4, 5)) == {"NS": 4, "NSV": 6}[task]).all()
    # Hai lần đánh giá trùng nhau, và mô hình đã lưu được nạp lại
    models2, _ = train_all(TINY_CFG, tables, val_table, store, tmp_path / "ck", torch.device("cpu"), None)
    counts2 = evaluate_test(data, tables["test"], store, models2, TINY_CFG, torch.device("cpu"), rec, use_cache=False)
    for key in counts:
        np.testing.assert_array_equal(counts[key], counts2[key])


def test_test_eval_resume_matches_full_run(tmp_path):
    data, ann = _spike_data()
    tables = _tables(data, ann)
    store = BeatStore(tmp_path / "c", NoFilter(), BEFORE, AFTER, tmp_path, 1.0)
    val_table = prepare_train_val(data, tables, store, 2, 3)
    models, _ = train_all(TINY_CFG, tables, val_table, store, tmp_path / "ck", torch.device("cpu"), None)
    rec = np.unique(tables["test"]["record"])
    args = (data, tables["test"], store, models, TINY_CFG, torch.device("cpu"), rec, False)
    full = evaluate_test(*args)
    prog = tmp_path / "progress.npz"
    evaluate_test(*args, progress=prog)
    with np.load(prog) as z:  # giả lập bị ngắt: tổ hợp cuối chưa xong
        saved = {k: z[k].copy() for k in z.files}
    saved["finished"][-1, -1] = False
    for k in saved:
        if "__" in k and "waveform" in k:
            saved[k][:, -1, -1] = 0
    np.savez(prog, **saved)
    resumed = evaluate_test(*args, progress=prog)
    for key in full:
        np.testing.assert_array_equal(full[key], resumed[key])


def test_deadline_stops_before_new_cache_but_reuses_existing(tmp_path):
    from src.classification.ds1ds2_cnn import TimeLimitReached

    store = BeatStore(tmp_path / "c", NoFilter(), BEFORE, AFTER, tmp_path, 1.0)
    store.cached("a", 3, lambda: np.zeros((3, 200), dtype=np.float32))
    store.deadline = 0.0  # đã quá hạn
    store.cached("a", 3, lambda: pytest.fail("không được tạo lại cache đã có"))
    with pytest.raises(TimeLimitReached):
        store.cached("b", 3, lambda: np.zeros((3, 200), dtype=np.float32))
    assert not store.path("b").exists()


def test_cache_budget_guard(tmp_path):
    (tmp_path / "x.bin").write_bytes(b"0" * 1024)
    with pytest.raises(RuntimeError, match="vượt"):
        save_npy(tmp_path / "a.npy", np.zeros(1024, dtype=np.float32), tmp_path, 1024 / 1024 ** 3)


# ------------------------------------------------------------------ bộ lọc
TINY_DENOISER = {"stft": {"n_fft": 64, "hop_length": 16, "win_length": 64, "window": "hann", "center": True, "compress_factor": 0.3},
                 "channels": 4, "num_tf_blocks": 1, "n_heads": 2, "dense_depth": 1, "beta": 2.0, "dropout": 0.0, "batch_first": True}


def _ck(**over):
    base = {"normalization": "noisy_ref", "config": {"dataset": {"kind": "dataset4"}}, "model_cfg": {"batch_first": True}}
    return {**base, **over}


def test_checkpoint_guard_rejects_wrong_protocol(tmp_path):
    p = tmp_path / "x.pt"
    check_denoiser_checkpoint(_ck(), p)
    with pytest.raises(ValueError, match="noisy_ref"):
        check_denoiser_checkpoint(_ck(normalization="independent"), p)  # r2
    with pytest.raises(ValueError, match="dataset4"):
        check_denoiser_checkpoint(_ck(config={"dataset": {"kind": "paper"}}), p)
    with pytest.raises(ValueError, match="batch_first"):
        check_denoiser_checkpoint(_ck(model_cfg={"batch_first": False}), p)


def test_noisy_ref_filter_recovers_mv(tmp_path):
    torch.manual_seed(0)
    model = build_model("mp_ecgnet", TINY_DENOISER)
    p = tmp_path / "d.pt"
    torch.save({**_ck(model_cfg=TINY_DENOISER), "state_dict": model.state_dict()}, p)
    f = NoisyRefFilter(p, "mp_ecgnet", torch.device("cpu"), 2)
    noisy = np.random.default_rng(0).normal(0.1, 0.5, (3, L))
    out = f(noisy)
    lo, hi = minmax_params(noisy)
    with torch.no_grad():
        model.eval()
        raw = model(torch.as_tensor(apply_minmax(noisy, lo, hi)[:, None], dtype=torch.float32))[:, 0].numpy()
    np.testing.assert_allclose(out, invert_minmax(raw, lo, hi), atol=1e-5)
    assert len(f.digest) == 12


def test_config_and_debug():
    cfg = load_cfg(CONFIG, [], debug=False)
    assert cfg["filter"]["enabled"] is False and cfg["train"]["seeds"] == [0, 1, 2]
    assert set(cfg["tasks"]) == {"NS", "NSV"} and set(cfg["inputs"]) == {"waveform", "waveform_rr", "rr_only"}
    dbg = load_cfg(CONFIG, ["filter.batch_size=4"], debug=True)
    assert dbg["paths"]["results_dir"].endswith("_debug") and dbg["filter"]["batch_size"] == 4
