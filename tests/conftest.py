"""Fixture dùng chung: đường dẫn dữ liệu thô, bỏ qua test cần dữ liệu nếu chưa tải."""
from pathlib import Path

import pytest

from src.utils.config import load_config, resolve_path


@pytest.fixture(scope="session")
def raw_dirs() -> dict[str, Path]:
    cfg = load_config("configs/data.yaml")
    raw = resolve_path(cfg["paths"]["raw_dir"])
    dirs = {k: raw / v for k, v in cfg["databases"].items()}
    missing = [k for k, d in dirs.items() if not (d / "RECORDS").exists()]
    if missing:
        pytest.skip(f"Chưa tải dữ liệu {missing}; chạy `python -m src.data.download`.")
    return dirs
