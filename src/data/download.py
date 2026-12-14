"""Tải MIT-BIH Arrhythmia (mitdb) và Noise Stress Test (nstdb) từ PhysioNet.

Mỗi file được thử lần lượt qua các mirror trong `configs/data.yaml` (mặc định: mirror
chính thức của PhysioNet trên AWS Open Data — nhanh hơn nhiều physionet.org khi tải từ
Việt Nam — rồi đến physionet.org). nstdb không có trên AWS nên sẽ lấy từ physionet.org;
chỉ tải các bản ghi nhiễu cần dùng (bw, ma, em).

Chạy:
    python -m src.data.download --config configs/data.yaml
"""
from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.utils.config import load_config, resolve_path, setup_console

DEFAULT_MIRRORS = ("https://physionet-open.s3.amazonaws.com", "https://physionet.org/files")
DB_VERSIONS = {"mitdb": "1.0.0", "nstdb": "1.0.0"}
EXTENSIONS = (".hea", ".dat", ".atr")  # bản ghi nhiễu bw/ma/em không có .atr


def _fetch(path: str, dest: Path, mirrors: tuple[str, ...], retries: int = 3) -> bool:
    """Tải `path` (vd. "mitdb/1.0.0/100.dat") qua lần lượt các mirror, thử lại khi lỗi mạng.

    Returns:
        False nếu có mirror trả 404 và không mirror nào có file (ví dụ .atr của bản ghi nhiễu).
    """
    last_err: Exception | None = None
    not_found = False
    for mirror in mirrors:
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(f"{mirror}/{path}", timeout=300) as r:
                    data = r.read()
                tmp = dest.with_suffix(dest.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(dest)
                return True
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (403, 404):  # S3 trả 403 cho key không có trên mirror
                    not_found |= e.code == 404
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last_err = e
            time.sleep(2 ** attempt)
    if not_found:  # physionet.org trả 404: file thật sự không tồn tại
        return False
    raise RuntimeError(f"Không tải được {path}: {last_err}")


def download_database(
    db: str,
    out_dir: Path,
    records: list[str] | None = None,
    mirrors: tuple[str, ...] = DEFAULT_MIRRORS,
    overwrite: bool = False,
    workers: int = 8,
) -> Path:
    """Tải các bản ghi của `db` vào `out_dir/db`.

    Args:
        records: danh sách bản ghi; `None` = toàn bộ theo file RECORDS của PhysioNet.

    File `RECORDS` cục bộ chỉ được ghi khi tải xong, nên dùng làm dấu hiệu hoàn tất.
    """
    target = out_dir / db
    if (target / "RECORDS").exists() and not overwrite:
        print(f"[skip] {db} đã có tại {target}")
        return target
    target.mkdir(parents=True, exist_ok=True)
    prefix = f"{db}/{DB_VERSIONS[db]}"
    if records is None:
        tmp = target / "RECORDS.remote"
        if not _fetch(f"{prefix}/RECORDS", tmp, mirrors):
            raise RuntimeError(f"Không tìm thấy RECORDS của {db}")
        records = tmp.read_text().split()
        tmp.unlink()

    jobs = [(rec, ext) for rec in records for ext in EXTENSIONS
            if overwrite or not (target / f"{rec}{ext}").exists()]
    print(f"[download] {db}: {len(records)} bản ghi, {len(jobs)} file -> {target}")
    with ThreadPoolExecutor(workers) as ex:
        found = list(ex.map(lambda j: _fetch(f"{prefix}/{j[0]}{j[1]}", target / f"{j[0]}{j[1]}", mirrors), jobs))
    missing = [f"{r}{e}" for (r, e), ok in zip(jobs, found) if not ok and e != ".atr"]
    if missing:
        raise RuntimeError(f"Thiếu file bắt buộc: {missing}")
    (target / "RECORDS").write_text("\n".join(records) + "\n", encoding="utf-8")
    return target


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    mirrors = tuple(cfg.get("download", {}).get("mirrors", DEFAULT_MIRRORS))
    download_database(cfg["databases"]["mitdb"], raw_dir, None, mirrors, args.overwrite)
    download_database(cfg["databases"]["nstdb"], raw_dir, list(cfg["noise"]["types"]), mirrors, args.overwrite)


if __name__ == "__main__":
    main()
