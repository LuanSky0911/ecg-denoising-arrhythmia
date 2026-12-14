"""Test cho src/pipeline/task_aware_auto.py: tọa độ nhịp trong đoạn, làm mới đỉnh theo khối, không có DS2 trong train/val."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.classification import autobeat as ab
from src.pipeline import task_aware_auto as taa


def _bs(pos: list[int], label: list[int], record: list[int], n_rec: int = 2) -> ab.BeatSet:
    n = len(pos)
    return ab.BeatSet(np.arange(n_rec), np.array(record), np.array(pos), np.array(label), np.ones((n, 8), np.float32),
                      np.zeros((n_rec, 3), np.int64), np.zeros((n_rec, ab.N_DET), np.int64), 0)


def test_segment_pack_converts_to_segment_coordinates_and_drops_edge_beats() -> None:
    seg_len, before, after = 100, 10, 20
    # 2 bản ghi x 3 đoạn; chỉ số đoạn trong phần không theo thứ tự bản ghi (như layout thật có thể)
    idx = np.array([[3, 4, 5], [0, 1, 2]])
    actx = SimpleNamespace(layout={"train": (np.array([7, 9]), idx)}, seg_len=seg_len)
    #        rec0: giữa đoạn 0 | sát đầu đoạn 1 | đỉnh giả | F/Q bỏ qua | rec1: giữa đoạn 2 | sát cuối đoạn 0
    bs = _bs([50, 105, 150, 250, 250, 90], [0, 1, ab.UNMATCHED, ab.IGNORED, 2, 1], [0, 0, 0, 0, 1, 1])
    pack, st = taa.segment_pack(actx, bs, before, after, k=3)
    assert pack.y.tolist() == [0, 2]                 # 105 (rel 5 < 10) và 90 (rel 90 + 20 > 100) bị bỏ
    assert pack.rel.tolist() == [50, 50]
    beats, local = pack.index.gather(np.array([3, 2]))  # đoạn 3 = rec0 đoạn 0; đoạn 2 = rec1 đoạn 2
    assert sorted(pack.y[beats].tolist()) == [0, 2] and local.tolist() == [0, 1]
    assert st == {"peaks": 6, "labeled": 4, "kept": 2, "false_peaks": 1, "missed": 0}
    assert np.isclose(pack.seg_weight.sum(), 1.0) and len(pack.seg_weight) == 6


def test_auto_train_refresh_blocks(monkeypatch) -> None:
    calls: list[tuple[int, int, str]] = []

    def fake_block(self, seed: int, block: int, filt: str):
        calls.append((seed, block, filt))
        return (None, None, object())

    monkeypatch.setattr(taa.AutoTrain, "_block", fake_block)
    a = taa.AutoTrain(SimpleNamespace(), noise_seed=1, refresh_every=5, amp=None, before=1, after=1, k=3)
    p0 = a.initial_pack(0, "base")
    for e in range(1, 6):                              # khối 0: dùng dữ liệu của bộ khử nhiễu thuần
        assert a.epoch_data(0, e, f"m{e}")[2] is p0
    p6 = a.epoch_data(0, 6, "m6")[2]                    # khối 1: lọc bằng mô hình hiện tại
    assert a.epoch_data(0, 10, "m10")[2] is p6
    a.epoch_data(0, 11, "m11")
    assert calls == [(0, 0, "base"), (0, 1, "m6"), (0, 2, "m11")]
    # lần fine-tune mới cùng seed (lambda khác): khối 0 giữ nguyên, khối >= 1 phải tính lại bằng mô hình mới
    assert a.initial_pack(0, "base") is p0
    a.epoch_data(0, 6, "other")
    assert calls[-1] == (0, 1, "other")
    a.initial_pack(1, "base")
    assert calls[-1] == (1, 0, "base")


def test_auto_train_block_noise_is_deterministic_per_seed_and_block(monkeypatch) -> None:
    data = SimpleNamespace(train_epoch=lambda rng: (rng.random(4), rng.random(4)))
    actx = SimpleNamespace(data=data, layout={"train": (np.array([1]), np.zeros((1, 1), int))}, ann={}, params={})
    monkeypatch.setattr(taa.ab, "filter_chunked", lambda f, x, amp: x)
    monkeypatch.setattr(taa.ab, "build_beat_set", lambda *a, **k: None)
    monkeypatch.setattr(taa, "segment_pack", lambda *a, **k: (SimpleNamespace(y=np.zeros(1, int)), {}))
    a = taa.AutoTrain(actx, noise_seed=20265, refresh_every=5, amp=None, before=1, after=1, k=3)
    n00, n01, n10 = (a._block(s, b, None)[1] for s, b in ((0, 0), (0, 1), (1, 0)))
    assert np.array_equal(n00, a._block(0, 0, None)[1])
    assert not np.array_equal(n00, n01) and not np.array_equal(n00, n10)


def test_no_ds2_in_train_val(raw_dirs) -> None:
    from src.data.splits import load_splits

    for path in ("configs/task_aware_mpecgnet_ds4_auto.yaml", "configs/task_aware_joint_mpecgnet_ds4_auto.yaml"):
        cfg = taa.load_cfg(path, [], debug=True)
        actx = ab.build_ctx(cfg["_auto"])
        s = load_splits("configs/splits.yaml")
        bad = set(s.ds2) | set(s.paced)
        for part in ("train", "val"):
            assert not set(actx.layout[part][0].tolist()) & bad
            assert not set(actx.data.segments.record[actx.data.split[part]].tolist()) & bad
        assert set(actx.layout["test"][0].tolist()) <= set(s.ds2)
        assert cfg["finetune"]["val_one_noise"] and float(cfg["finetune"]["oversample_sv"]) == 1.0
