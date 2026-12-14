"""Ánh xạ nhãn nhịp MIT-BIH sang 5 lớp AAMI EC57 (N, S, V, F, Q).

Các annotation không phải nhịp (ví dụ `+`, `~`, `|`, `!`, `[`, `]`, `x`, `"`)
không có trong bảng và bị bỏ qua khi cắt nhịp.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

AAMI_CLASSES: tuple[str, ...] = ("N", "S", "V", "F", "Q")
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(AAMI_CLASSES)}

MITBIH_TO_AAMI: dict[str, str] = {
    # N: nhịp bình thường, block nhánh trái/phải, thoát nhĩ, thoát bộ nối
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # S: ngoại tâm thu trên thất
    "A": "S", "a": "S", "J": "S", "S": "S",
    # V: ngoại tâm thu thất, thoát thất
    "V": "V", "E": "V",
    # F: nhịp hỗn hợp thất + bình thường
    "F": "F",
    # Q: nhịp máy tạo nhịp, hỗn hợp máy tạo nhịp + bình thường, không phân loại được
    "/": "Q", "f": "Q", "Q": "Q",
}


def is_beat(symbol: str) -> bool:
    """True nếu ký hiệu annotation là một nhịp được ánh xạ AAMI."""
    return symbol in MITBIH_TO_AAMI


def to_aami(symbol: str) -> str:
    """Ánh xạ một ký hiệu MIT-BIH sang lớp AAMI. Ném `KeyError` nếu không phải nhịp."""
    return MITBIH_TO_AAMI[symbol]


def map_annotations(
    symbols: Iterable[str], samples: Iterable[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Lọc các annotation là nhịp và trả về (vị trí mẫu, chỉ số lớp AAMI).

    Args:
        symbols: ký hiệu annotation (ví dụ `ann.symbol` của `wfdb`).
        samples: vị trí mẫu tương ứng (`ann.sample`).

    Returns:
        `(sample_idx, y)`: hai mảng int64 cùng độ dài, `y` là chỉ số trong `AAMI_CLASSES`.
    """
    idx, labels = [], []
    for s, pos in zip(symbols, samples):
        if s in MITBIH_TO_AAMI:
            idx.append(int(pos))
            labels.append(CLASS_TO_INDEX[MITBIH_TO_AAMI[s]])
    return np.asarray(idx, dtype=np.int64), np.asarray(labels, dtype=np.int64)
