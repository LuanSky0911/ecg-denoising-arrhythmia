"""Đọc file cấu hình YAML và phân giải đường dẫn tương đối theo gốc project."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Đọc một file YAML. Đường dẫn tương đối được hiểu theo gốc project."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path: str | Path) -> Path:
    """Trả về đường dẫn tuyệt đối; đường dẫn tương đối tính từ gốc project."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def setup_console() -> None:
    """Cho phép in tiếng Việt trên console Windows (mặc định cp125x)."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
