"""Dataset IV cho khử nhiễu (RQ2/RQ3): chia inter-patient DS1/DS2 theo de Chazal et al. (2004).

Theo ghi chú nội bộ của nhóm (mục Dataset IV) và `configs/splits.yaml`:
- MLII chọn **theo tên** kênh, đoạn 1024 mẫu không chồng lấp, bỏ phần dư cuối bản ghi.
- Train = DS1 trừ DS1_val, val = DS1_val, test = DS2. Không có bản ghi máy tạo nhịp 102/104/107/217.
  `check_inter_patient` kiểm tra lại mỗi lần dựng dữ liệu và ném lỗi nếu vi phạm.
- Nhiễu NSTDB kênh 0 **tách theo thời gian**: train/val lấy trong 70 % đầu, test lấy trong 30 % cuối.
- Train on-the-fly: mỗi epoch rút lại loại nhiễu (bw, ma, em, mix), SNR ~ U[-10, 10] và vị trí nhiễu.
- Test: mọi đoạn DS2 x mọi loại nhiễu x mọi SNR rời rạc (32 tổ hợp), tạo cố định từ `eval_seed`.

Giả định (chưa hỏi GVHD, xem `docs/paper_details.md` B2):
- Val: mỗi đoạn x mỗi loại nhiễu x `val_repeats`, SNR cố định rút từ `snr_val` (mặc định cùng phân
  bố U[-10, 10] với train), không dùng lưới SNR của test để val/early stopping không phụ thuộc lưới đó.
- Val dùng cùng vùng nhiễu 70 % với train theo ghi chú nội bộ của nhóm, nên đo tổng quát hóa sang **bệnh nhân** mới,
  không đo tổng quát hóa sang đoạn nhiễu mới. Test đo cả hai.
- Chuẩn hóa `noisy_ref` (config): cả đầu vào và mục tiêu dùng min/max của tín hiệu nhiễu, nên
  `invert_minmax(out, lo_noisy, hi_noisy)` về đúng thang mV. Với `independent` (Q2, dùng cho RQ1), mục
  tiêu dùng min/max của tín hiệu sạch nên đầu ra **không tự khôi phục được thang mV**, và các cửa sổ
  khác nhau có thang đầu ra khác nhau khi ghép overlap-add.

Bộ nhớ: test đầy đủ có 13 948 x 32 = 446 336 mẫu (khoảng 7.3 GB cho clean + noisy float64), nên
`evaluate` duyệt từng tổ hợp bằng `test_chunks()` thay vì `fixed_set("test")`.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.data.datasets_paper import (
    FixedNoisySet, PaperDenoiseData, _snr_eval, build_fixed_set, load_clean_segments, load_noise_pools,
)
from src.data.noise import NOISE_TYPES, add_noise, sample_noise
from src.data.splits import Splits


def check_inter_patient(records: np.ndarray, split: dict[str, np.ndarray], splits: Splits) -> None:
    """Ném `ValueError` nếu phép chia theo đoạn vi phạm quy tắc inter-patient của Dataset IV.

    Args:
        records: số hiệu bản ghi của từng đoạn.
        split: chỉ số đoạn của "train", "val", "test".
        splits: danh sách bản ghi đọc từ `configs/splits.yaml`.
    """
    recs = {k: set(records[v].tolist()) for k, v in split.items()}
    allowed = {"train": set(splits.ds1_train), "val": set(splits.ds1_val or []), "test": set(splits.ds2)}
    for part, have in recs.items():
        extra = have - allowed[part]
        if extra:
            raise ValueError(f"Dataset IV: phần {part} chứa bản ghi không được phép: {sorted(extra)}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = recs[a] & recs[b]
        if shared:
            raise ValueError(f"Dataset IV: {a} và {b} trùng bản ghi: {sorted(shared)}")


@dataclass
class Dataset4Data(PaperDenoiseData):
    """Dữ liệu Dataset IV. `pools` là 70 % đầu của nhiễu (train/val), `test_pools` là 30 % cuối."""

    snr_val: dict[str, Any] = field(default_factory=dict)
    val_repeats: int = 1

    def records(self, part: str) -> np.ndarray:
        """Số hiệu bản ghi của từng đoạn thuộc `part`."""
        return self.segments.record[self.split[part]]

    @property
    def n_test_samples(self) -> int:
        """Số mẫu test đầy đủ: đoạn x loại nhiễu x SNR."""
        return len(self.split["test"]) * len(self.noise_types) * len(self.snr_eval)

    def test_chunks(self) -> Iterator[FixedNoisySet]:
        """Sinh tập test theo từng tổ hợp (loại nhiễu, SNR) để giới hạn RAM.

        Mỗi tổ hợp có RNG riêng sinh từ `eval_seed` và chỉ số tổ hợp (như `build_fixed_set`), nên nối
        các khối cho đúng kết quả `build_fixed_set` và không phụ thuộc thứ tự duyệt.
        """
        if self.test_pools is None:
            raise ValueError("Dataset IV cần test_pools (30 % cuối của nhiễu).")
        clean = self.clean("test").astype(np.float64)
        n, length = clean.shape
        for ti, t in enumerate(self.noise_types):
            for si, snr in enumerate(self.snr_eval):
                rng = np.random.default_rng([self.eval_seed * 10 + 2, ti, si])
                noisy = np.empty(clean.shape, dtype=np.float64)
                for i in range(n):
                    noisy[i] = add_noise(clean[i], sample_noise(self.test_pools, t, length, rng), float(snr))
                yield FixedNoisySet(clean, noisy, np.full(n, t), np.full(n, float(snr)), np.arange(n))

    def fixed_set(self, part: str) -> FixedNoisySet:
        """Tập cố định của "val" hoặc "test". Test đầy đủ tốn nhiều RAM, xem `test_chunks`."""
        if part == "val":
            return build_fixed_set(self.clean("val"), self.pools, self.noise_types, self.snr_val,
                                   self.eval_seed * 10 + 1, repeats=self.val_repeats)
        if part == "test":
            chunks = list(self.test_chunks())
            return FixedNoisySet(*(np.concatenate([getattr(c, k) for c in chunks])
                                   for k in ("clean", "noisy", "noise_type", "snr", "seg")))
        raise ValueError(f"Phần không hợp lệ: {part} (chọn val | test)")


def build_dataset4(
    ds_cfg: dict[str, Any],
    mitdb_dir: str | Path,
    nstdb_dir: str | Path,
    splits: Splits,
    max_segments: int | None = None,
) -> Dataset4Data:
    """Dựng Dataset IV từ mục `dataset` trong config.

    Args:
        ds_cfg: mục `dataset` của config (`configs/denoise_mpecgnet_dataset4.yaml`).
        splits: danh sách bản ghi đọc bằng `src.data.splits.load_splits`.
        max_segments: chỉ cho debug, giữ ngẫu nhiên tối đa chừng này đoạn **mỗi phần**.
    """
    parts = {"train": splits.ds1_train, "val": splits.ds1_val, "test": splits.ds2}
    records = [r for recs in parts.values() for r in recs]
    seg = load_clean_segments(mitdb_dir, records, ds_cfg["lead"], ds_cfg["seg_len"], ds_cfg.get("hop"))
    rng = np.random.default_rng(ds_cfg["split_seed"])
    split: dict[str, np.ndarray] = {}
    for part, recs in parts.items():
        idx = np.flatnonzero(np.isin(seg.record, recs))
        if max_segments is not None and max_segments < len(idx):
            idx = np.sort(rng.choice(idx, max_segments, replace=False))
        split[part] = idx
    check_inter_patient(seg.record, split, splits)

    frac = ds_cfg.get("noise_train_frac", 0.7)
    channel = ds_cfg["noise_channel"]
    return Dataset4Data(
        segments=seg, split=split,
        pools=load_noise_pools(nstdb_dir, list(NOISE_TYPES), channel, "train", frac),
        test_pools=load_noise_pools(nstdb_dir, list(NOISE_TYPES), channel, "test", frac),
        noise_types=list(ds_cfg["noise_types"]), snr_train=dict(ds_cfg["snr_train"]),
        snr_eval=_snr_eval(ds_cfg["snr_eval"]), eval_seed=int(ds_cfg["eval_seed"]),
        snr_val=dict(ds_cfg["snr_val"]), val_repeats=int(ds_cfg.get("val_repeats", 1)),
    )
