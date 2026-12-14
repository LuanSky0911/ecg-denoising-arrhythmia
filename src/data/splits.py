"""Danh sách bản ghi cho Dataset I–IV và chọn tập validation theo bệnh nhân.

Chạy:
    python -m src.data.splits --stats         # thống kê nhịp AAMI -> results/data_stats.csv
    python -m src.data.splits --select-val    # chọn 4 bản ghi validation từ DS1, ghi vào splits.yaml
"""
from __future__ import annotations

import argparse
import itertools
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.aami import AAMI_CLASSES, map_annotations
from src.utils.config import load_config, resolve_path, setup_console

SPLITS_CONFIG = "configs/splits.yaml"
ALL_MITDB_RECORDS: tuple[int, ...] = (
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 111, 112, 113, 114, 115, 116,
    117, 118, 119, 121, 122, 123, 124, 200, 201, 202, 203, 205, 207, 208, 209, 210,
    212, 213, 214, 215, 217, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234,
)


@dataclass(frozen=True)
class Splits:
    """Các danh sách bản ghi cố định đọc từ `configs/splits.yaml`."""

    paper_records: list[int]
    dataset3_test: list[int]
    paced: list[int]
    ds1: list[int]
    ds2: list[int]
    ds1_val: list[int] | None

    @property
    def dataset3_train(self) -> list[int]:
        """44 bản ghi còn lại của MIT-BIH sau khi bỏ 4 bản ghi test Dataset III."""
        return [r for r in ALL_MITDB_RECORDS if r not in self.dataset3_test]

    @property
    def ds1_train(self) -> list[int]:
        """DS1 trừ các bản ghi validation."""
        if self.ds1_val is None:
            raise ValueError("DS1_val chưa được chọn; chạy `python -m src.data.splits --select-val`.")
        return [r for r in self.ds1 if r not in self.ds1_val]


def load_splits(path: str | Path = SPLITS_CONFIG) -> Splits:
    """Đọc và kiểm tra tính nhất quán của file splits."""
    cfg = load_config(path)
    s = Splits(
        paper_records=list(cfg["paper_records"]),
        dataset3_test=list(cfg["dataset3_test"]),
        paced=list(cfg["paced"]),
        ds1=list(cfg["DS1"]),
        ds2=list(cfg["DS2"]),
        ds1_val=list(cfg["DS1_val"]) if cfg.get("DS1_val") else None,
    )
    validate_splits(s)
    return s


def validate_splits(s: Splits) -> None:
    """Ném `ValueError` nếu các tập vi phạm quy tắc chia inter-patient."""
    if set(s.ds1) & set(s.ds2):
        raise ValueError(f"DS1 và DS2 trùng bản ghi: {sorted(set(s.ds1) & set(s.ds2))}")
    if set(s.paced) & (set(s.ds1) | set(s.ds2)):
        raise ValueError("Bản ghi máy tạo nhịp không được nằm trong DS1/DS2.")
    if set(s.ds1) | set(s.ds2) | set(s.paced) != set(ALL_MITDB_RECORDS):
        raise ValueError("DS1 ∪ DS2 ∪ paced phải bằng đúng 48 bản ghi MIT-BIH.")
    if s.ds1_val is not None and not set(s.ds1_val) <= set(s.ds1):
        raise ValueError("DS1_val phải là tập con của DS1.")
    if len(s.dataset3_test) != 4 or not set(s.dataset3_test) <= set(ALL_MITDB_RECORDS):
        raise ValueError("Dataset III cần đúng 4 bản ghi test hợp lệ.")


def count_beats(records: list[int], mitdb_dir: Path) -> pd.DataFrame:
    """Đếm số nhịp mỗi lớp AAMI cho từng bản ghi (đọc annotation `atr`)."""
    import wfdb

    rows = []
    for rec in records:
        ann = wfdb.rdann(str(mitdb_dir / str(rec)), "atr")
        _, y = map_annotations(ann.symbol, ann.sample)
        counts = np.bincount(y, minlength=len(AAMI_CLASSES))
        rows.append({"record": rec, **dict(zip(AAMI_CLASSES, counts.tolist()))})
    return pd.DataFrame(rows).set_index("record")


def select_validation_records(
    counts: pd.DataFrame,
    n_val: int = 4,
    target_frac: float = 0.2,
    max_frac: float = 0.35,
    max_beat_frac: float = 0.25,
) -> list[int]:
    """Chọn `n_val` bản ghi validation từ DS1 bằng duyệt toàn bộ tổ hợp.

    Ràng buộc: phần nhịp S và V của val nằm trong [0.1, `max_frac`] so với DS1, tổng
    số nhịp val không quá `max_beat_frac`. Trong các tổ hợp hợp lệ, chọn tổ hợp có
    |fS - target| + |fV - target| nhỏ nhất (hòa thì theo thứ tự bản ghi), nên kết
    quả tất định và không lấy mất bản ghi chứa phần lớn nhịp S/V khỏi tập train.
    """
    tot = counts.sum()
    best: tuple[float, tuple[int, ...]] | None = None
    for combo in itertools.combinations(sorted(counts.index), n_val):
        sub = counts.loc[list(combo)].sum()
        f_s, f_v = sub["S"] / tot["S"], sub["V"] / tot["V"]
        f_all = sub.sum() / tot.sum()
        if not (0.1 <= f_s <= max_frac and 0.1 <= f_v <= max_frac and f_all <= max_beat_frac):
            continue
        score = abs(f_s - target_frac) + abs(f_v - target_frac)
        if best is None or score < best[0]:
            best = (score, combo)
    if best is None:
        raise RuntimeError("Không có tổ hợp validation nào thỏa ràng buộc.")
    return list(best[1])


def _write_val_to_yaml(val: list[int], path: str | Path = SPLITS_CONFIG) -> None:
    """Ghi DS1_val vào file YAML, giữ nguyên các dòng chú thích khác."""
    p = resolve_path(path)
    text = p.read_text(encoding="utf-8")
    new_text, n = re.subn(r"(?m)^DS1_val:.*$", f"DS1_val: {sorted(val)}", text)
    if n != 1:
        raise RuntimeError("Không tìm thấy dòng `DS1_val:` trong splits.yaml.")
    p.write_text(new_text, encoding="utf-8")


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.yaml")
    parser.add_argument("--stats", action="store_true", help="ghi results/data_stats.csv")
    parser.add_argument("--select-val", action="store_true", help="chọn DS1_val và ghi vào splits.yaml")
    args = parser.parse_args()

    dcfg = load_config(args.data_config)
    mitdb_dir = resolve_path(dcfg["paths"]["raw_dir"]) / dcfg["databases"]["mitdb"]
    splits = load_splits()

    if args.select_val:
        if splits.ds1_val is not None:
            raise SystemExit(f"DS1_val đã cố định = {splits.ds1_val}; không chọn lại.")
        counts = count_beats(splits.ds1, mitdb_dir)
        val = select_validation_records(counts)
        _write_val_to_yaml(val)
        print(f"DS1_val = {sorted(val)}")
        print(counts.loc[sorted(val)])
        splits = load_splits()

    if args.stats:
        sets = {"DS1_train": splits.ds1_train, "DS1_val": splits.ds1_val, "DS2": splits.ds2}
        frames = []
        for name, recs in sets.items():
            c = count_beats(recs, mitdb_dir).sum()
            frames.append({"set": name, "n_records": len(recs), **c.to_dict(), "total": int(c.sum())})
        stats = pd.DataFrame(frames)
        out = resolve_path(dcfg["paths"]["results_dir"]) / "data_stats.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        stats.to_csv(out, index=False)
        print(stats.to_string(index=False))
        print(f"-> {out}")


if __name__ == "__main__":
    main()
