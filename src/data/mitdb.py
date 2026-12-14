"""Đọc bản ghi MIT-BIH Arrhythmia, chọn kênh **theo tên** trong header."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_lead(mitdb_dir: str | Path, record: int, lead: str = "MLII") -> tuple[np.ndarray, int]:
    """Đọc một kênh (mV) của bản ghi theo tên kênh.

    Returns:
        `(signal, fs)`. Ném `KeyError` nếu bản ghi không có kênh `lead`
        (ví dụ 102 và 104 không có MLII).
    """
    import wfdb

    rec = wfdb.rdrecord(str(Path(mitdb_dir) / str(record)))
    if lead not in rec.sig_name:
        raise KeyError(f"Bản ghi {record} không có kênh {lead} (có {rec.sig_name}).")
    return rec.p_signal[:, rec.sig_name.index(lead)].astype(np.float64), int(rec.fs)


def lead_names(mitdb_dir: str | Path, record: int) -> list[str]:
    """Tên các kênh của bản ghi (chỉ đọc header)."""
    import wfdb

    return list(wfdb.rdheader(str(Path(mitdb_dir) / str(record))).sig_name)
