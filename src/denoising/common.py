"""Phần dùng chung cho train/evaluate khử nhiễu: đọc config (+ override), dựng dữ liệu, chọn thiết bị."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from src.data.dataset4 import build_dataset4
from src.data.datasets_paper import PaperDenoiseData, build_dataset3, build_paper_dataset
from src.data.splits import load_splits
from src.utils.config import load_config, resolve_path


def _set_nested(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_experiment_config(path: str | Path, overrides: list[str] | None = None, debug: bool = False) -> dict[str, Any]:
    """Đọc config thí nghiệm, áp các override dạng `a.b=value` (value parse bằng YAML).

    Chế độ debug: giới hạn số đoạn, số epoch, thiết bị và thêm hậu tố vào các thư mục
    đầu ra để không ghi đè kết quả thật.
    """
    cfg = copy.deepcopy(load_config(path))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        _set_nested(cfg, key.strip(), yaml.safe_load(val))
    cfg["_debug"] = bool(debug)
    if debug:
        dbg = cfg.get("debug", {})
        cfg["train"]["max_epochs"] = dbg.get("max_epochs", 2)
        cfg["train"]["device"] = dbg.get("device", "cpu")
        cfg["train"].update(dbg.get("train_overrides") or {})
        cfg["dataset"].update(dbg.get("dataset_overrides") or {})
        suffix = dbg.get("suffix", "_debug")
        cfg["paths"] = {k: v + suffix for k, v in cfg["paths"].items()}
    return cfg


def check_batch_config(model_cfg: dict[str, Any] | None, tcfg: dict[str, Any]) -> None:
    """Kiểm tra cấu hình batch khi `batch_first=False` (đầu ra phụ thuộc các mẫu trong batch).

    Khi đó micro-batch **không** tương đương batch đầy đủ, và suy luận phải dùng đúng batch
    huấn luyện, nên báo lỗi thay vì chạy ra kết quả sai âm thầm.
    """
    if (model_cfg or {}).get("batch_first", True):
        return
    bs, mbs, ebs = int(tcfg["batch_size"]), tcfg.get("micro_batch"), tcfg.get("eval_batch_size")
    if mbs is not None and int(mbs) < bs:
        raise ValueError(f"batch_first=False: đầu ra phụ thuộc batch nên không dùng được train.micro_batch={mbs} "
                         f"< train.batch_size={bs}. Đặt micro_batch: null hoặc giảm batch_size.")
    if ebs is None or int(ebs) != bs:
        raise ValueError(f"batch_first=False: train.eval_batch_size phải ghi rõ và bằng train.batch_size={bs} "
                         f"(đang là {ebs}).")


def get_device(name: str) -> torch.device:
    """`auto` -> cuda nếu có, ngược lại cpu."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def data_dirs(cfg: dict[str, Any]) -> tuple[Path, Path, int]:
    """(mitdb_dir, nstdb_dir, fs) từ `data_config`."""
    dcfg = load_config(cfg["data_config"])
    raw = resolve_path(dcfg["paths"]["raw_dir"])
    return raw / dcfg["databases"]["mitdb"], raw / dcfg["databases"]["nstdb"], int(dcfg["fs"])


def mitdb_records(mitdb_dir: Path) -> list[int]:
    """Mọi bản ghi MIT-BIH theo file RECORDS (48 bản ghi)."""
    return [int(r) for r in (mitdb_dir / "RECORDS").read_text().split()]


def build_data(cfg: dict[str, Any]) -> PaperDenoiseData:
    """Dựng dữ liệu theo mục `dataset` của config.

    `dataset.kind`: `paper` (mặc định, Dataset I/II: một kênh, chia theo đoạn), `dataset3` (2 kênh,
    chia theo bản ghi, nhiễu tách theo thời gian) hoặc `dataset4` (MLII, DS1/DS2 inter-patient).
    """
    mitdb_dir, nstdb_dir, _ = data_dirs(cfg)
    ds = cfg["dataset"]
    splits = load_config(cfg["splits_config"])
    max_seg = cfg.get("debug", {}).get("max_segments") if cfg.get("_debug") else None
    kind = ds.get("kind", "paper")
    if kind == "paper":
        return build_paper_dataset(ds, mitdb_dir, nstdb_dir, list(splits[ds["records_key"]]), max_segments=max_seg)
    if kind == "dataset3":
        return build_dataset3(ds, mitdb_dir, nstdb_dir, mitdb_records(mitdb_dir), list(splits[ds["test_records_key"]]),
                              max_segments=max_seg)
    if kind == "dataset4":
        return build_dataset4(ds, mitdb_dir, nstdb_dir, load_splits(cfg["splits_config"]), max_segments=max_seg)
    raise ValueError(f"dataset.kind không hợp lệ: {kind}")


def checkpoint_path(cfg: dict[str, Any], model: str, normalization: str, seed: int, for_eval: bool = False) -> Path:
    """Đường dẫn checkpoint chuẩn: `<checkpoints_dir>/<model>_<norm>_seed<seed>.pt`.

    `eval.checkpoint_dirs.<model>` (tùy chọn) cho phép đọc checkpoint của mô hình đã huấn
    luyện ở thí nghiệm khác (ví dụ baseline Giai đoạn 1) để so sánh trên cùng tập test.
    Chỉ áp dụng khi `for_eval=True` (đọc), nên huấn luyện không bao giờ ghi đè checkpoint đó.
    `eval.checkpoint_suffix` (tùy chọn, ví dụ `_best_rmse`) chọn checkpoint phụ của chính thí nghiệm.
    """
    override = (cfg.get("eval", {}).get("checkpoint_dirs") or {}).get(model) if for_eval else None
    base = override if override else cfg["paths"]["checkpoints_dir"]
    suffix = (cfg.get("eval", {}).get("checkpoint_suffix") or "") if for_eval and not override else ""
    return resolve_path(base) / f"{model}_{normalization}_seed{seed}{suffix}.pt"


def eval_batches(n: int, batch_size: int, fixed_batch: bool = False, order_seed: int | None = None):
    """Sinh `(chỉ số trong batch, số mẫu thật)` để duyệt `n` mẫu khi suy luận.

    Args:
        fixed_batch: mọi batch đúng `batch_size` mẫu (mô hình phụ thuộc batch). Batch cuối thiếu
            được bù bằng các mẫu đầu thứ tự duyệt (lặp vòng nếu `n < batch_size`); mẫu bù chỉ làm
            ngữ cảnh, đầu ra của chúng bị bỏ, nên mỗi mẫu được dự đoán đúng một lần.
        order_seed: chỉ dùng khi `fixed_batch`; hoán vị thứ tự duyệt bằng seed cố định, để batch
            suy luận không đồng nhất nếu tập được xếp theo (loại nhiễu, SNR). None = giữ thứ tự.
    """
    order = np.arange(n)
    if fixed_batch and order_seed is not None:
        order = np.random.default_rng(int(order_seed)).permutation(n)
    for i in range(0, n, batch_size):
        sel = order[i:i + batch_size]
        keep = len(sel)
        if fixed_batch and keep < batch_size:
            sel = np.concatenate([sel, np.resize(order, batch_size - keep)])
        yield sel, keep


@torch.no_grad()
def predict(model: torch.nn.Module, x: np.ndarray, device: torch.device, batch_size: int = 512,
            order_seed: int | None = None) -> np.ndarray:
    """Chạy mô hình trên mảng `(N, L)` (thang chuẩn hóa), trả về `(N, L)` float64, đúng thứ tự `x`.

    Mô hình phụ thuộc batch (`model.batch_dependent`) luôn chạy với batch đúng `batch_size`, xem
    `eval_batches`. Mô hình còn lại: `order_seed` không có tác dụng, đầu ra không phụ thuộc cách chia batch.
    """
    model.eval()
    out = np.empty(x.shape, dtype=np.float64)
    for sel, keep in eval_batches(len(x), batch_size, getattr(model, "batch_dependent", False), order_seed):
        xb = torch.as_tensor(x[sel, None, :], dtype=torch.float32, device=device)
        out[sel[:keep]] = model(xb)[:keep, 0].cpu().numpy()
    return out
