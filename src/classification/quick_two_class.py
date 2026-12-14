"""Thí nghiệm SƠ BỘ: CNN-1D phân loại N/S, không lọc so với lọc bằng MP-ECGNet (tín hiệu đều có nhiễu).

Không phải C2/C5 và không phải kết quả RQ2: dữ liệu là tập test Dataset I (không inter-patient),
cùng bệnh nhân có mặt ở cả train và test của CNN.

Luồng:
1. Dựng tập test Dataset I cố định, min-max tín hiệu nhiễu, khử nhiễu (đầu ra được cache), kiểm tra
   RMSE so với giá trị đã lưu của checkpoint; lệch thì dừng.
2. Cắt nhịp theo annotation trong từng đoạn (bỏ nhịp bị cắt ở biên), z-score từng nhịp. Tập nhịp chỉ
   phụ thuộc annotation, nên hai nhánh có đúng cùng nhịp và nhãn.
3. Chia train/val/test của CNN theo đoạn sạch gốc, phân tầng theo số nhịp S.
4. Huấn luyện cùng kiến trúc cho hai nhánh, nhiều seed; đánh giá theo tổng, SNR, loại nhiễu.

Chế độ `mode: records` (config `classify_quick_ns_ds1_full.yaml`, vẫn là sơ bộ): toàn bộ đoạn Dataset I,
mỗi đoạn x mỗi SNR một loại nhiễu ngẫu nhiên, khử nhiễu ghi cache theo khối, đánh giá k-fold theo bản ghi,
4 nhánh (có/không lọc, có/không RR) và 2 baseline (toàn N, chỉ RR). Không có `mode` thì chạy như bản đầu.

Chạy:
    python -m src.classification.quick_two_class --config configs/classify_quick_ns_ds1.yaml [--debug]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn

from src.data.aami import AAMI_CLASSES, map_annotations
from src.utils.config import load_config, resolve_path, setup_console
from src.utils.seed import set_seed

SPLITS = ("train", "val", "test")
BRANCHES = ("khong_loc", "mp_ecgnet")
BASELINE = "toan_N"
ALL = "all"
_EPS = 1e-8


# --------------------------------------------------------------------------- nhịp
def build_beat_table(
    seg_record: np.ndarray,
    seg_start: np.ndarray,
    annotations: dict[int, tuple[np.ndarray, np.ndarray]],
    seg_len: int,
    before: int,
    after: int,
) -> dict[str, np.ndarray]:
    """Liệt kê các nhịp nằm trọn trong từng đoạn.

    Args:
        seg_record, seg_start: bản ghi và mẫu bắt đầu của từng đoạn.
        annotations: `{bản ghi: (vị trí mẫu, nhãn 0..K-1)}`, chỉ chứa các lớp được giữ.
        seg_len: độ dài đoạn.
        before, after: số mẫu trước và sau R-peak; cửa sổ là `[r - before, r + after)`.

    Returns:
        Các mảng cùng độ dài `seg`, `rel` (vị trí trong đoạn), `y`, `record`, `sample`.
    """
    out: dict[str, list[np.ndarray]] = {k: [] for k in ("seg", "rel", "y", "record", "sample")}
    for k, (rec, start) in enumerate(zip(seg_record, seg_start)):
        pos, labels = annotations[int(rec)]
        rel = pos - int(start)
        keep = (rel >= before) & (rel + after <= seg_len)
        n = int(keep.sum())
        out["seg"].append(np.full(n, k, dtype=np.int64))
        out["rel"].append(rel[keep].astype(np.int64))
        out["y"].append(labels[keep].astype(np.int64))
        out["record"].append(np.full(n, int(rec), dtype=np.int64))
        out["sample"].append(pos[keep].astype(np.int64))
    return {k: np.concatenate(v) if v else np.empty(0, dtype=np.int64) for k, v in out.items()}


def expand_samples(sample_seg: np.ndarray, beat_seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ghép mỗi mẫu nhiễu với các nhịp của đoạn sạch của nó. Trả về `(chỉ số mẫu, chỉ số nhịp)`."""
    by_seg: dict[int, np.ndarray] = {int(s): np.flatnonzero(beat_seg == s) for s in np.unique(beat_seg)}
    samples, beats = [], []
    for i, s in enumerate(sample_seg):
        b = by_seg.get(int(s))
        if b is not None:
            samples.append(np.full(len(b), i, dtype=np.int64))
            beats.append(b)
    if not samples:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(samples), np.concatenate(beats)


def cut_beats(signals: np.ndarray, sample_idx: np.ndarray, rel: np.ndarray, before: int, after: int) -> np.ndarray:
    """Cắt `(n, before + after)` từ `signals (M, L)` tại `(sample_idx, rel)` rồi z-score từng nhịp."""
    window = np.arange(-before, after)[None, :] + rel[:, None]
    x = signals[sample_idx[:, None], window].astype(np.float32)
    return (x - x.mean(axis=1, keepdims=True)) / np.maximum(x.std(axis=1, keepdims=True), _EPS)


def split_segments(
    seg_ids: np.ndarray, seg_s_count: np.ndarray, fractions: dict[str, float], seed: int,
) -> dict[str, np.ndarray]:
    """Chia đoạn thành train/val/test, phân tầng theo số nhịp S.

    Đoạn có S xếp lần lượt từ nhiều S đến ít S vào tập đang thiếu S nhất so với tỉ lệ; đoạn không có S
    được chia ngẫu nhiên để lấp đủ số đoạn mục tiêu của mỗi tập.
    """
    rng = np.random.default_rng(seed)
    frac = np.array([float(fractions[k]) for k in SPLITS])
    frac = frac / frac.sum()
    perm = rng.permutation(len(seg_ids))
    ids, counts = seg_ids[perm], seg_s_count[perm]
    order = np.argsort(-counts, kind="stable")
    with_s = order[counts[order] > 0]
    without = order[counts[order] == 0]
    total_s = max(int(counts.sum()), 1)
    got_s = np.zeros(3)
    parts: list[list[int]] = [[], [], []]
    for j in with_s:
        i = int(np.argmax(frac * total_s - got_s))
        parts[i].append(int(ids[j]))
        got_s[i] += counts[j]
    deficit = frac * len(seg_ids) - np.array([len(p) for p in parts])
    n_rest = np.maximum(np.round(deficit), 0).astype(int)
    pos = 0
    for i in range(2):
        take = min(int(n_rest[i]), len(without) - pos)
        parts[i].extend(int(v) for v in ids[without[pos:pos + take]])
        pos += take
    parts[2].extend(int(v) for v in ids[without[pos:]])
    return {k: np.sort(np.asarray(p, dtype=np.int64)) for k, p in zip(SPLITS, parts)}


# --------------------------------------------------------------------------- mô hình
class SimpleCNN1D(nn.Module):
    """CNN-1D đơn giản: các khối Conv-BN-ReLU-MaxPool, global average pooling, một lớp tuyến tính."""

    def __init__(self, channels: list[int], kernel_size: int, dropout: float, n_classes: int = 2, rr_dim: int = 0):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 1
        for c in channels:
            layers += [nn.Conv1d(c_in, c, kernel_size, padding=kernel_size // 2, bias=False),
                       nn.BatchNorm1d(c), nn.ReLU(inplace=True), nn.MaxPool1d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in + rr_dim, n_classes))

    def forward(self, x: torch.Tensor, rr: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, 1, L), rr: (B, rr_dim) nếu có -> logit (B, n_classes)."""
        if rr is None:
            return self.head(self.features(x))
        return self.head[-1](torch.cat([self.head[:-1](self.features(x)), rr], dim=1))


class RRMLP(nn.Module):
    """Baseline chỉ dùng đặc trưng RR, không dùng dạng sóng."""

    def __init__(self, rr_dim: int, hidden: int, dropout: float, n_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(rr_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_classes))

    def forward(self, rr: torch.Tensor) -> torch.Tensor:
        """rr: (B, rr_dim) -> logit (B, n_classes)."""
        return self.net(rr)


def _batch_args(inputs: tuple[np.ndarray | None, np.ndarray | None], sel: Any, device: torch.device) -> list[torch.Tensor]:
    """Tham số gọi mô hình từ `inputs = (dạng sóng, RR)`; thành phần None bị bỏ."""
    wave, rr = inputs
    args = [] if wave is None else [torch.as_tensor(wave[sel, None], device=device)]
    return args if rr is None else [*args, torch.as_tensor(rr[sel], device=device)]


def class_weights(y: np.ndarray, n_classes: int = 2) -> np.ndarray:
    """Trọng số nghịch tần suất, chuẩn hóa để trung bình theo mẫu bằng 1."""
    counts = np.maximum(np.bincount(y, minlength=n_classes), 1).astype(np.float64)
    return len(y) / (n_classes * counts)


@torch.no_grad()
def predict_labels(model: nn.Module, x: Any, device: torch.device, batch_size: int) -> np.ndarray:
    """Dự đoán nhãn cho `x (n, L)` hoặc `(dạng sóng | None, RR | None)`."""
    model.eval()
    inputs = x if isinstance(x, tuple) else (x, None)
    n = len(inputs[0] if inputs[0] is not None else inputs[1])
    out = [model(*_batch_args(inputs, slice(i, i + batch_size), device)).argmax(1).cpu().numpy()
           for i in range(0, n, batch_size)]
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int = 2) -> float:
    """Macro-F1 trên mọi lớp, lớp không có mẫu tính F1 = 0."""
    _, _, f1, _ = precision_recall_fscore_support(y, pred, labels=range(n_classes), zero_division=0)
    return float(f1.mean())


def train_cnn(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
    model_cfg: dict[str, Any], train_cfg: dict[str, Any], seed: int, device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Huấn luyện CNN với class-weighted CE và AdamW, early stopping theo macro-F1 val.

    Seed được đặt lại ở đầu nên hai nhánh có cùng khởi tạo và cùng thứ tự batch ở mỗi seed.
    """
    factory = lambda: SimpleCNN1D(list(model_cfg["channels"]), int(model_cfg["kernel_size"]), float(model_cfg["dropout"]))  # noqa: E731
    return fit_model(factory, (x_train, None), y_train, (x_val, None), y_val, train_cfg, seed, device)


def fit_model(
    factory: Any, train_inputs: tuple[np.ndarray | None, np.ndarray | None], y_train: np.ndarray,
    val_inputs: tuple[np.ndarray | None, np.ndarray | None], y_val: np.ndarray,
    train_cfg: dict[str, Any], seed: int, device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Vòng huấn luyện chung: class-weighted CE, AdamW, early stopping theo macro-F1 val.

    `train_cfg["early_stopping"] = False`: chạy đúng `max_epochs`, không đánh giá val, trả về mô hình ở epoch cuối.
    """
    set_seed(seed)
    model = factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    weight = torch.as_tensor(class_weights(y_train), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    rng = np.random.default_rng(seed)
    bs = int(train_cfg["batch_size"])
    best: dict[str, Any] = {"best_epoch": 0, "best_val_macro_f1": -1.0}
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()
    epoch = 0
    early_stopping = bool(train_cfg.get("early_stopping", True))
    for epoch in range(1, int(train_cfg["max_epochs"]) + 1):
        model.train()
        perm = rng.permutation(len(y_train))
        for i in range(0, len(perm), bs):
            sel = perm[i:i + bs]
            if len(sel) < 2:  # BatchNorm cần ít nhất 2 mẫu
                continue
            yb = torch.as_tensor(y_train[sel], device=device)
            opt.zero_grad(set_to_none=True)
            loss_fn(model(*_batch_args(train_inputs, sel, device)), yb).backward()
            opt.step()
        if not early_stopping:
            continue
        val_f1 = macro_f1(y_val, predict_labels(model, val_inputs, device, bs))
        if val_f1 > best["best_val_macro_f1"]:
            best.update(best_epoch=epoch, best_val_macro_f1=val_f1)
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best["best_epoch"] >= int(train_cfg["patience"]):
            break
    if early_stopping:
        model.load_state_dict(best_state)
    else:
        best.update(best_epoch=epoch, best_val_macro_f1=None)  # không dùng val, lấy mô hình ở epoch cuối
    best.update(epochs_run=epoch, train_time_s=time.perf_counter() - t0,
                n_params=sum(p.numel() for p in model.parameters()))
    return model, best


# --------------------------------------------------------------------------- metric
def group_rows(y: np.ndarray, pred: np.ndarray, classes: list[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Metric một nhóm mẫu. Trả về `(dòng metric dạng dài, confusion tn/fp/fn/tp với S là lớp dương)`."""
    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    rows = [{"metric": "macro_f1", "class": ALL, "value": float(f.mean())}]
    for i, c in enumerate(classes):
        rows += [{"metric": "precision", "class": c, "value": float(p[i])},
                 {"metric": "recall", "class": c, "value": float(r[i])},
                 {"metric": "f1", "class": c, "value": float(f[i])},
                 {"metric": "support", "class": c, "value": float(s[i])}]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=labels).ravel()
    return rows, {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def evaluate_groups(
    y: np.ndarray, pred: np.ndarray, noise: np.ndarray, snr: np.ndarray, classes: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Metric theo tổng, từng SNR, từng loại nhiễu và từng tổ hợp. Cột `noise`/`snr` = "all" khi gộp."""
    masks: list[tuple[str, str, np.ndarray]] = [(ALL, ALL, np.ones(len(y), dtype=bool))]
    masks += [(ALL, f"{s:g}", snr == s) for s in np.unique(snr)]
    masks += [(str(t), ALL, noise == t) for t in np.unique(noise)]
    masks += [(str(t), f"{s:g}", (noise == t) & (snr == s)) for t in np.unique(noise) for s in np.unique(snr)]
    metrics, conf = [], []
    for t, s, m in masks:
        rows, c = group_rows(y[m], pred[m], classes)
        metrics += [{"noise": t, "snr": s, **r} for r in rows]
        conf.append({"noise": t, "snr": s, **c})
    return metrics, conf


def _f1_from_counts(tn: np.ndarray, fp: np.ndarray, fn: np.ndarray, tp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(F1 lớp N, F1 lớp S) từ số đếm confusion; mẫu số 0 -> F1 = 0."""
    f1_s = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12)
    f1_n = 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12)
    return f1_n, f1_s


def segment_counts(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Bảng `(số nhóm, 4)` số đếm tn/fp/fn/tp theo nhóm, với S (nhãn 1) là lớp dương."""
    index = np.searchsorted(group_ids, groups)
    out = np.zeros((len(group_ids), 4))
    for col, (yt, yp) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        np.add.at(out[:, col], index[(y == yt) & (pred == yp)], 1)
    return out


def paired_bootstrap(a_counts: np.ndarray, b_counts: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    """Bootstrap theo đoạn sạch cho hiệu `b - a` của macro-F1 và F1 lớp S.

    Args:
        a_counts, b_counts: `(số seed, số đoạn, 4)` số đếm tn/fp/fn/tp, cùng thứ tự đoạn.

    Returns:
        Trung bình hiệu và khoảng 2.5-97.5 % (hiệu tính trung bình trên các seed).
    """
    n_seg = a_counts.shape[1]
    weights = np.random.default_rng(seed).multinomial(n_seg, np.full(n_seg, 1.0 / n_seg), size=n_boot)

    def scores(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        tot = np.einsum("bg,sgk->bsk", weights, counts)  # (boot, seed, 4)
        f_n, f_s = _f1_from_counts(tot[..., 0], tot[..., 1], tot[..., 2], tot[..., 3])
        return ((f_n + f_s) / 2).mean(axis=1), f_s.mean(axis=1)

    a_m, a_s = scores(a_counts)
    b_m, b_s = scores(b_counts)
    d_m, d_s = b_m - a_m, b_s - a_s
    return {"d_macro_f1_mean": float(d_m.mean()), "d_macro_f1_lo": float(np.percentile(d_m, 2.5)),
            "d_macro_f1_hi": float(np.percentile(d_m, 97.5)), "d_f1_s_mean": float(d_s.mean()),
            "d_f1_s_lo": float(np.percentile(d_s, 2.5)), "d_f1_s_hi": float(np.percentile(d_s, 97.5))}


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn (ddof=1) giữa các seed theo (branch, noise, snr, metric, class)."""
    keys = [c for c in ("branch", "fold", "noise", "snr", "metric", "class") if c in metrics.columns]
    g = metrics.groupby(keys, sort=False)["value"]
    return g.agg(mean="mean", std="std", n_seeds="count").reset_index().fillna({"std": 0.0})


def too_good(summary: pd.DataFrame, macro_limit: float, f1s_limit: float, classes: list[str],
             branches: tuple[str, ...] = BRANCHES) -> list[str]:
    """Danh sách cảnh báo "kết quả quá đẹp" trên nhóm tổng của mỗi nhánh."""
    s = summary[(summary.noise == ALL) & (summary.snr == ALL)]
    warnings = []
    for b in branches:
        m = s[(s.branch == b) & (s.metric == "macro_f1")]["mean"]
        f = s[(s.branch == b) & (s.metric == "f1") & (s["class"] == classes[1])]["mean"]
        if len(m) and float(m.iloc[0]) > macro_limit:
            warnings.append(f"{b}: macro-F1 {float(m.iloc[0]):.4f} > {macro_limit}")
        if len(f) and float(f.iloc[0]) > f1s_limit:
            warnings.append(f"{b}: F1 lớp S {float(f.iloc[0]):.4f} > {f1s_limit}")
    return warnings


# --------------------------------------------------------------------------- dữ liệu thật
def load_config_with_debug(path: str | Path, debug: bool, overrides: list[str] | None = None) -> dict[str, Any]:
    """Đọc config, áp override `a.b=value` (value parse bằng YAML); debug thu nhỏ số seed/epoch và đổi
    thư mục đầu ra."""
    cfg = copy.deepcopy(load_config(path))
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        node = cfg
        *parents, leaf = key.strip().split(".")
        for k in parents:
            node = node[k]
        node[leaf] = yaml.safe_load(val)
    cfg["_debug"] = bool(debug)
    if debug:
        dbg = cfg["debug"]
        cfg["train"].update(max_epochs=dbg["max_epochs"], device=dbg["device"], seeds=dbg["seeds"])
        cfg["denoiser"].update(device=dbg["device"])
        cfg["eval"]["bootstrap_samples"] = dbg["bootstrap_samples"]
        cfg["paths"] = {k: v + dbg["suffix"] for k, v in cfg["paths"].items()}
    return cfg


def load_annotations(mitdb_dir: Path, records: list[int], classes: list[str]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Đọc annotation `atr`, giữ nhịp thuộc `classes`, nhãn là chỉ số trong `classes`."""
    import wfdb

    keep = np.array([AAMI_CLASSES.index(c) for c in classes])
    remap = {int(a): i for i, a in enumerate(keep)}
    out = {}
    for r in records:
        ann = wfdb.rdann(str(mitdb_dir / str(r)), "atr")
        pos, y = map_annotations(ann.symbol, ann.sample)
        mask = np.isin(y, keep)
        out[int(r)] = (pos[mask], np.array([remap[int(v)] for v in y[mask]], dtype=np.int64))
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_denoiser(path: Path, model_name: str, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    """Nạp checkpoint (chỉ tensor và kiểu cơ bản). Trả về `(mô hình, thông tin checkpoint)`."""
    from src.denoising.baselines import build_model

    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(model_name, ck["model_cfg"]).to(device)
    model.load_state_dict(ck["state_dict"])
    if getattr(model, "batch_dependent", False):
        raise ValueError(f"{path.name}: checkpoint mong đợi batch_first=True (đầu ra không phụ thuộc batch).")
    info = {k: ck[k] for k in ("best_epoch", "epoch") if k in ck}
    info["batch_first"] = bool(ck["model_cfg"].get("batch_first", True))
    return model, info


def denoised_outputs(cfg: dict[str, Any], x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Đầu ra MP-ECGNet cho `x` (nhiễu đã min-max), lấy từ cache nếu có và khớp đầu vào.

    Tên cache chứa băm của checkpoint nên đổi checkpoint sẽ tự sinh cache mới. Đầu vào được so khớp
    từng mẫu với cache, phát hiện trường hợp code dựng dữ liệu đã đổi. `y` (sạch đã min-max) chỉ dùng
    để tính RMSE kiểm tra, không đi vào mô hình.
    """
    from src.denoising.common import get_device, predict
    from src.utils.metrics import rmse

    dcfg = cfg["denoiser"]
    ck_path = resolve_path(dcfg["checkpoint"])
    digest = _sha256(ck_path)
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    cache = cache_dir / f"denoised_{digest[:12]}.npz"
    x32 = x.astype(np.float32)
    if cache.exists():
        z = np.load(cache)
        if not np.array_equal(z["x"], x32):
            raise RuntimeError(f"Đầu vào khác với cache {cache}: code dựng dữ liệu đã đổi hoặc config khác. Dừng.")
        out = z["denoised"].astype(np.float64)
        info = {"best_epoch": int(z["best_epoch"]), "batch_first": bool(z["batch_first"])}
        print(f"Dùng cache khử nhiễu: {cache}", flush=True)
    else:
        device = get_device(dcfg["device"])
        model, info = load_denoiser(ck_path, dcfg["model"], device)
        t0 = time.perf_counter()
        out = predict(model, x, device, int(dcfg["batch_size"]))
        print(f"Khử nhiễu {len(x)} mẫu trong {time.perf_counter() - t0:.0f} s trên {device}", flush=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npz")  # ghi xong mới đổi tên, tránh cache dở khi máy tắt
        np.savez_compressed(tmp, x=x32, denoised=out.astype(np.float32),
                            best_epoch=int(info.get("best_epoch", -1)), batch_first=info["batch_first"])
        tmp.replace(cache)
        del model
        torch.cuda.empty_cache()
    value = float(rmse(y, out).mean())
    return {"denoised": out, "rmse": value, "sha256": digest, "cache": cache, **info}


def check_denoiser(cfg: dict[str, Any], res: dict[str, Any]) -> None:
    """Dừng nếu checkpoint hoặc RMSE test lệch so với giá trị mong đợi trong config."""
    d = cfg["denoiser"]
    expected_epoch = d.get("expected_best_epoch")
    if expected_epoch is not None and res.get("best_epoch") != expected_epoch:
        raise RuntimeError(f"best_epoch = {res.get('best_epoch')}, mong đợi {expected_epoch}. Dừng.")
    expected = d.get("expected_test_rmse")
    if expected is not None and abs(res["rmse"] - float(expected)) > float(d["rmse_tolerance"]):
        raise RuntimeError(f"RMSE test {res['rmse']:.6f} lệch {expected} quá {d['rmse_tolerance']}. Dừng.")


def data_statistics(beats: dict[str, np.ndarray], splits: dict[str, np.ndarray], n_variants: int) -> pd.DataFrame:
    """Thống kê mỗi tập: số đoạn, bản ghi, số nhịp gốc và số mẫu sau khi nhân tổ hợp nhiễu."""
    rows = []
    for name, segs in splits.items():
        m = np.isin(beats["seg"], segs)
        y, seg, rec = beats["y"][m], beats["seg"][m], beats["record"][m]
        rows.append({
            "split": name, "n_segments": len(segs), "n_segments_with_S": len(np.unique(seg[y == 1])),
            "n_records": len(np.unique(rec)), "n_records_with_S": len(np.unique(rec[y == 1])),
            "records_with_S": " ".join(str(r) for r in np.unique(rec[y == 1])),
            "beats_N": int((y == 0).sum()), "beats_S": int((y == 1).sum()),
            "samples_N": int((y == 0).sum()) * n_variants, "samples_S": int((y == 1).sum()) * n_variants,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- báo cáo
LIMITATIONS = [
    "Đây là thí nghiệm sơ bộ, không phải C2/C5 và không phải kết quả RQ2.",
    "Không inter-patient: cùng bản ghi/bệnh nhân có mặt ở cả train và test của CNN (chỉ tách theo đoạn sạch).",
    "MP-ECGNet đã học từ chính các bệnh nhân này (đoạn khác), nên nhánh lọc có lợi thế không tổng quát hóa được.",
    "Chỉ dùng tập test Dataset I (15 bản ghi, 476 đoạn sạch): kích thước nhỏ, S tập trung ở rất ít bản ghi.",
    "Nhiễu NSTDB không tách theo thời gian: đoạn nhiễu có thể trùng giữa train và test của CNN.",
    "Một mẫu sạch được nhân thành 9 tổ hợp nhiễu nên các mẫu không độc lập: số nhịp gốc mới là cỡ mẫu thực.",
    "Một phép chia cố định: độ lệch chuẩn chỉ phản ánh seed của CNN, không phản ánh biến thiên do phép chia.",
    "Giả định 2 lớp N/S và dữ liệu test Dataset I chưa được bạn của user xác nhận. Checkpoint MP-ECGNet là r2 (best epoch 85).",
]


def _ms(s: pd.DataFrame, branch: str, noise: str, snr: str, metric: str, cls: str) -> str:
    r = s[(s.branch == branch) & (s.noise == noise) & (s.snr == snr) & (s.metric == metric) & (s["class"] == cls)]
    return f"{r['mean'].iloc[0]:.3f} ± {r['std'].iloc[0]:.3f}" if len(r) else "n/a"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_summary(
    path: Path, summary: pd.DataFrame, stats: pd.DataFrame, conf: pd.DataFrame, boot: dict[str, float],
    info: dict[str, Any], warnings: list[str], classes: list[str], min_s: int,
) -> None:
    """Ghi summary.md."""
    s_name, n_name = classes[1], classes[0]
    names = [*BRANCHES, BASELINE]
    test = stats[stats.split == "test"].iloc[0]
    lines = ["# Thí nghiệm sơ bộ N/S: không lọc so với lọc MP-ECGNet\n", "**SƠ BỘ, không phải kết quả RQ2.**\n"]
    if warnings:
        lines += ["## CẢNH BÁO: kết quả quá đẹp, phải kiểm tra rò rỉ\n", *[f"- {w}" for w in warnings], ""]
    if test.beats_S < min_s:
        lines += [f"**KHÔNG ĐÁNG TIN:** test CNN chỉ có {test.beats_S} nhịp S gốc (< {min_s}), "
                  f"từ {test.n_segments_with_S} đoạn; {test.samples_S} mẫu S là các bản nhiễu của chúng.\n"]
    lines += ["## Bộ khử nhiễu\n", f"- Checkpoint: `{info['checkpoint']}`, best_epoch {info['best_epoch']}, "
              f"`batch_first={info['batch_first']}`, sha256 `{info['sha256'][:12]}`.",
              f"- RMSE test {info['rmse']:.6f} (mong đợi {info['expected']}).\n", "## Dữ liệu CNN\n",
              _table(list(stats.columns), [[str(v) for v in r] for r in stats.itertuples(index=False)])]
    metrics = [("macro_f1", ALL, "macro-F1"), ("f1", s_name, "F1 S"), ("precision", s_name, "Prec S"),
               ("recall", s_name, "Recall S"), ("f1", n_name, "F1 N"), ("precision", n_name, "Prec N"),
               ("recall", n_name, "Recall N")]
    lines += ["## Kết quả tổng (trung bình ± độ lệch chuẩn giữa các seed)\n",
              _table(["nhánh", *[m[2] for m in metrics]],
                     [[b, *[_ms(summary, b, ALL, ALL, m, c) for m, c, _ in metrics]] for b in names])]
    for title, key, values in (
        ("SNR", "snr", sorted({v for v in summary.snr if v != ALL}, key=float)),
        ("loại nhiễu", "noise", sorted({v for v in summary.noise if v != ALL})),
    ):
        rows = []
        for v in values:
            n, t = (ALL, v) if key == "snr" else (v, ALL)
            rows.append([v, *[_ms(summary, b, n, t, "macro_f1", ALL) for b in names],
                         *[_ms(summary, b, n, t, "f1", s_name) for b in BRANCHES]])
        lines += [f"## Theo {title}\n", _table(
            [title, *[f"macro-F1 {b}" for b in names], *[f"F1 S {b}" for b in BRANCHES]], rows)]
    tot = conf[(conf.noise == ALL) & (conf.snr == ALL)]
    lines += ["## Confusion matrix tổng theo từng seed (S là lớp dương)\n",
              _table(["nhánh", "seed", "TN", "FP", "FN", "TP"],
                     [[r.branch, str(r.seed), str(r.tn), str(r.fp), str(r.fn), str(r.tp)] for r in tot.itertuples()])]
    lines += ["## Hiệu mp_ecgnet - khong_loc (bootstrap theo đoạn sạch, 95 %)\n",
              f"- Macro-F1: {boot['d_macro_f1_mean']:+.3f} [{boot['d_macro_f1_lo']:+.3f}, {boot['d_macro_f1_hi']:+.3f}]",
              f"- F1 lớp S: {boot['d_f1_s_mean']:+.3f} [{boot['d_f1_s_lo']:+.3f}, {boot['d_f1_s_hi']:+.3f}]\n",
              "## Hạn chế\n", *[f"- {x}" for x in LIMITATIONS], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_results(summary: pd.DataFrame, conf: pd.DataFrame, out_dir: Path, classes: list[str],
                 style: dict[str, tuple[str, str]] | None = None) -> None:
    """Vẽ metric theo SNR (mỗi loại nhiễu một panel) và confusion matrix tổng, PNG 300 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    noises = [ALL, *sorted({v for v in summary.noise if v != ALL})]
    style = style or {"khong_loc": ("o-", "tab:red"), "mp_ecgnet": ("s-", "tab:blue"), BASELINE: ("--", "gray")}
    for metric, cls, fname, label in (("macro_f1", ALL, "macro_f1_vs_snr.png", "macro-F1"),
                                      ("f1", classes[1], "f1_s_vs_snr.png", "F1 lớp S")):
        fig, axes = plt.subplots(1, len(noises), figsize=(3.2 * len(noises), 3), sharey=True, squeeze=False)
        for ax, n in zip(axes[0], noises):
            for b, (fmt, color) in style.items():
                r = summary[(summary.branch == b) & (summary.noise == n) & (summary.metric == metric)
                            & (summary["class"] == cls) & (summary.snr != ALL)].copy()
                if r.empty:
                    continue
                r["x"] = r.snr.astype(float)
                r = r.sort_values("x")
                ax.errorbar(r.x, r["mean"], yerr=r["std"], fmt=fmt, color=color, capsize=3, label=b)
            ax.set_title("gộp" if n == ALL else n)
            ax.set_xlabel("SNR (dB)")
            ax.grid(alpha=0.3)
        axes[0][0].set_ylabel(label)
        axes[0][0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=300)
        plt.close(fig)
    tot = conf[(conf.noise == ALL) & (conf.snr == ALL)].groupby("branch")[["tn", "fp", "fn", "tp"]].mean()
    fig, axes = plt.subplots(1, len(tot), figsize=(3 * len(tot), 3), squeeze=False)
    for ax, (b, r) in zip(axes[0], tot.iterrows()):
        mat = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        ax.imshow(mat / np.maximum(mat.sum(axis=1, keepdims=True), 1), vmin=0, vmax=1, cmap="Blues")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:.0f}", ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=classes, yticklabels=classes, title=b,
               xlabel="Dự đoán", ylabel="Thật")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_mean.png", dpi=300)
    plt.close(fig)


# --------------------------------------------------------------------------- chế độ `records`
RR_NAMES = ("pre_rr_s", "post_rr_s", "local_rr_s", "avg_rr_s", "pre_over_avg", "post_over_avg", "local_over_avg")
FULL_BRANCHES = ("khong_loc", "mp_ecgnet", "khong_loc_rr", "mp_ecgnet_rr", "chi_rr")
FULL_STYLE = {"khong_loc": ("o-", "tab:red"), "mp_ecgnet": ("s-", "tab:blue"), "khong_loc_rr": ("o--", "tab:orange"),
              "mp_ecgnet_rr": ("s--", "tab:cyan"), "chi_rr": (":", "black"), BASELINE: ("--", "gray")}
COMPARISONS = (("khong_loc", "mp_ecgnet"), ("khong_loc_rr", "mp_ecgnet_rr"), ("khong_loc", "khong_loc_rr"),
               ("mp_ecgnet", "mp_ecgnet_rr"), ("chi_rr", "khong_loc_rr"), ("chi_rr", "mp_ecgnet_rr"))
FULL_LIMITATIONS = [
    "Đây là thí nghiệm sơ bộ, không phải C2/C5 và không phải kết quả RQ2.",
    "MP-ECGNet đã học từ khoảng 95 % số đoạn này (90.25 % train, 4.75 % val cho early stopping), kể cả khi các đoạn "
    "đó nằm ở test của CNN, nên đầu ra lọc thuận lợi hơn thực tế.",
    "Chỉ dùng 15 bản ghi Dataset I; không phải inter-patient DS1/DS2.",
    "S tập trung ở rất ít bản ghi, nên kết quả gộp phụ thuộc mạnh vào các bản ghi đó.",
    "RR tính từ annotation nên không chịu ảnh hưởng của nhiễu, và vị trí nhịp được giả định biết đúng.",
    "Average RR tính trên toàn bản ghi, gồm cả các nhịp sau nhịp đang xét (không dùng nhãn).",
    "Nhiễu NSTDB không tách theo thời gian: đoạn nhiễu có thể trùng giữa train và test của CNN.",
    "Ba bản nhiễu của một nhịp không độc lập: số nhịp gốc mới là cỡ mẫu thực.",
    "Bản ghi val do quy tắc trung vị số S chọn, có fold val rất khó (202 ở fold 0, 1, 2: S gần như không tách được bằng RR), "
    "nên early stopping ở các fold đó kém tin cậy.",
    "Baseline chỉ RR không phụ thuộc nhiễu: chênh lệch của nó theo loại nhiễu chỉ do tập nhịp được gán ngẫu nhiên cho mỗi loại.",
    "Độ lệch chuẩn giữa các seed chỉ phản ánh khởi tạo CNN với phép chia cố định.",
    "Giả định 2 lớp N/S chưa được bạn của user xác nhận. Checkpoint MP-ECGNet là r2 (best epoch 85).",
]


FILTER_DEFAULT = "mp_ecgnet"


def branch_names(label: str = FILTER_DEFAULT) -> dict[str, Any]:
    """Tên nhánh, cặp so sánh và kiểu vẽ khi nhánh lọc mang tên `label` (`denoiser.label` trong config).

    Mặc định `mp_ecgnet` cho đúng `FULL_BRANCHES`, `COMPARISONS`, `FULL_STYLE` như bản cũ.
    """
    rename = lambda b: b.replace(FILTER_DEFAULT, label)  # noqa: E731
    return {"branches": tuple(rename(b) for b in FULL_BRANCHES),
            "comparisons": tuple((rename(a), rename(b)) for a, b in COMPARISONS),
            "style": {rename(k): v for k, v in FULL_STYLE.items()},
            "filtered": (label, f"{label}_rr")}


def rr_features(positions: np.ndarray, fs: int, local_window: int) -> np.ndarray:
    """Đặc trưng RR `(n, 7)` theo `RR_NAMES`, chỉ từ vị trí nhịp của một bản ghi (không dùng nhãn).

    Local RR là trung bình tối đa `local_window` khoảng RR ngay trước nhịp. Nhịp đầu không có pre-RR thì
    dùng post-RR, nhịp cuối không có post-RR thì dùng pre-RR. Average RR tính trên toàn bản ghi.
    """
    if len(positions) < 2:
        raise ValueError("Cần ít nhất 2 nhịp để tính RR.")
    rr = np.diff(positions.astype(np.float64)) / fs
    pre = np.concatenate([rr[:1], rr])
    post = np.concatenate([rr, rr[-1:]])
    cum = np.concatenate([[0.0], np.cumsum(pre)])
    idx = np.arange(1, len(pre) + 1)
    lo = np.maximum(idx - local_window, 0)
    local = (cum[idx] - cum[lo]) / (idx - lo)
    avg = np.full(len(pre), rr.mean())
    return np.stack([pre, post, local, avg, pre / avg, post / avg, local / avg], axis=1).astype(np.float32)


def rr_table_for_beats(mitdb_dir: Path, records: list[int], beats: dict[str, np.ndarray], fs: int, local_window: int) -> np.ndarray:
    """Đặc trưng RR cho từng nhịp trong `beats`, tính từ vị trí mọi nhịp của bản ghi (kể cả nhịp V/F/Q bị
    loại khỏi phân loại), không dùng nhãn."""
    import wfdb

    table = np.empty((len(beats["y"]), len(RR_NAMES)), dtype=np.float32)
    for r in records:
        a = wfdb.rdann(str(mitdb_dir / str(r)), "atr")
        pos, _ = map_annotations(a.symbol, a.sample)
        feats = rr_features(pos, fs, local_window)
        m = beats["record"] == r
        idx = np.searchsorted(pos, beats["sample"][m])
        if not np.array_equal(pos[idx], beats["sample"][m]):
            raise RuntimeError(f"Bản ghi {r}: vị trí nhịp không khớp bảng RR.")
        table[m] = feats[idx]
    return table


def standardize(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    """Z-score theo trung bình và độ lệch chuẩn của `train`."""
    mean, std = train.mean(axis=0, keepdims=True), np.maximum(train.std(axis=0, keepdims=True), _EPS)
    return [(a - mean) / std for a in (train, *others)]


def assign_record_folds(records: np.ndarray, s_counts: np.ndarray, n_beats: np.ndarray, n_folds: int) -> dict[int, int]:
    """Gán mỗi bản ghi vào một fold: bản ghi có S xếp từ nhiều đến ít vào fold đang ít S nhất, bản ghi
    không có S xếp vào fold đang ít nhịp nhất. Tất định, không dùng tín hiệu."""
    order = sorted(range(len(records)), key=lambda i: (-int(s_counts[i]), -int(n_beats[i]), int(records[i])))
    fold_s, fold_beats, fold_n = np.zeros(n_folds), np.zeros(n_folds), np.zeros(n_folds)
    out: dict[int, int] = {}
    for i in order:
        if s_counts[i] > 0:
            f = min(range(n_folds), key=lambda k: (fold_s[k], fold_n[k], k))
        else:
            f = min(range(n_folds), key=lambda k: (fold_beats[k], k))
        out[int(records[i])] = f
        fold_s[f] += s_counts[i]
        fold_beats[f] += n_beats[i]
        fold_n[f] += 1
    return out


def choose_val_records(
    train_records: list[int], s_by_record: dict[int, int], n_val: int, min_s: int, rng: np.random.Generator,
) -> list[int]:
    """Chọn bản ghi val từ bản ghi train: một bản ghi có S ở mức trung vị trong các bản ghi đủ `min_s` nhịp S
    (không có thì lấy bản ghi nhiều S nhất), phần còn lại ngẫu nhiên trong các bản ghi ít S hơn nó."""
    by_s = sorted(train_records, key=lambda r: (-s_by_record.get(r, 0), r))
    enough = [r for r in by_s if s_by_record.get(r, 0) >= min_s]
    first = enough[len(enough) // 2] if enough else by_s[0]
    rest = [r for r in by_s if r != first and s_by_record.get(r, 0) <= s_by_record.get(first, 0)]
    extra = rng.permutation(rest)[:max(n_val - 1, 0)]
    return sorted([first, *(int(r) for r in extra)])


def noisy_chunk(
    clean: np.ndarray, seg_ids: np.ndarray, pools: dict, noise_types: list[str], snrs: list[float], seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mỗi đoạn x mỗi SNR một loại nhiễu và vị trí ngẫu nhiên. RNG riêng theo (seed, đoạn, chỉ số SNR) nên
    kết quả không phụ thuộc cách chia khối. Trả về `(noisy, seg, noise, snr)`."""
    from src.data.noise import add_noise, sample_noise

    n, m, length = len(seg_ids), len(snrs), clean.shape[-1]
    noisy = np.empty((n * m, length), dtype=np.float64)
    names = np.asarray(noise_types)
    noise = np.empty(n * m, dtype=names.dtype)
    for i, s in enumerate(seg_ids):
        c = clean[i].astype(np.float64)
        for j, snr in enumerate(snrs):
            rng = np.random.default_rng([seed, int(s), j])
            t = str(rng.choice(names))
            noisy[i * m + j] = add_noise(c, sample_noise(pools, t, length, rng), float(snr))
            noise[i * m + j] = t
    return noisy, np.repeat(seg_ids, m), noise, np.tile(np.asarray(snrs, dtype=np.float64), n)


def prepare_chunks(cfg: dict[str, Any], data: Any, digest: str, allow_denoise: bool = True) -> dict[str, Any]:
    """Khử nhiễu theo khối, ghi từng khối ra đĩa để nối lại được. Khối đã có được so khớp đầu vào.

    Trả về đường dẫn khối và RMSE từng mẫu (tín hiệu sạch chỉ dùng để tính RMSE, không vào mô hình).
    `allow_denoise=False`: thiếu khối thì báo lỗi thay vì chạy MP-ECGNet.
    """
    from src.data.datasets_paper import minmax
    from src.denoising.common import get_device, predict
    from src.utils.metrics import rmse

    full, dc = cfg["full"], cfg["denoiser"]
    snrs = [float(v) for v in full["snr"]]
    key = hashlib.sha256(json.dumps([digest, snrs, full["noise_types"], full["noise_seed"], len(data.segments.clean)],
                                    sort_keys=True).encode()).hexdigest()[:12]
    out_dir = resolve_path(cfg["paths"]["cache_dir"]) / f"denoised_{digest[:12]}_{key}"
    if allow_denoise:
        out_dir.mkdir(parents=True, exist_ok=True)
    size = int(full["chunk_segments"])
    n_seg = len(data.segments.clean)
    model, info, device = None, None, get_device(dc["device"])
    rmse_all, seg_all, paths = [], [], []
    t0 = time.perf_counter()
    for k, start in enumerate(range(0, n_seg, size)):
        ids = np.arange(start, min(start + size, n_seg))
        clean = data.segments.clean[ids]
        noisy, seg, noise, snr = noisy_chunk(clean, ids, data.pools, list(full["noise_types"]), snrs, int(full["noise_seed"]))
        x = minmax(noisy)
        path = out_dir / f"chunk_{k:05d}.npz"
        if path.exists():
            with np.load(path) as z:
                if not np.array_equal(z["x"], x.astype(np.float32)):
                    raise RuntimeError(f"Đầu vào khác với cache {path}: code dựng dữ liệu đã đổi. Dừng.")
                value = z["rmse"]
        else:
            if not allow_denoise:
                raise RuntimeError(f"Thiếu khối cache {path}; thí nghiệm này không chạy lại khử nhiễu. Dừng.")
            if model is None:
                model, info = load_denoiser(resolve_path(dc["checkpoint"]), dc["model"], device)
                check_epoch = dc.get("expected_best_epoch")
                if check_epoch is not None and info.get("best_epoch") != check_epoch:
                    raise RuntimeError(f"best_epoch = {info.get('best_epoch')}, mong đợi {check_epoch}. Dừng.")
            out = predict(model, x, device, int(dc["batch_size"]))
            value = rmse(minmax(np.repeat(clean, len(snrs), axis=0)), out)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, x=x.astype(np.float32), denoised=out.astype(np.float32), rmse=value,
                                seg=seg, noise=noise, snr=snr)
            tmp.replace(path)
            print(f"Khối {k + 1}: {ids[-1] + 1}/{n_seg} đoạn, {time.perf_counter() - t0:.0f} s", flush=True)
        rmse_all.append(value)
        seg_all.append(seg)
        paths.append(path)
    if model is not None:
        del model
        torch.cuda.empty_cache()
    return {"paths": paths, "rmse": np.concatenate(rmse_all), "seg": np.concatenate(seg_all), "dir": out_dir}


def load_beat_arrays(paths: list[Path], beats: dict[str, np.ndarray], before: int, after: int,
                     filtered_key: str = FILTER_DEFAULT) -> dict[str, np.ndarray]:
    """Đọc từng khối, cắt nhịp và z-score ở cả hai nhánh, không giữ tín hiệu đầy đủ trong RAM.

    Nhánh lọc nằm ở khóa `filtered_key`, nhánh không lọc ở `khong_loc`.
    """
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("khong_loc", filtered_key, "beat", "noise", "snr")}
    for path in paths:
        with np.load(path) as z:
            s, b = expand_samples(z["seg"], beats["seg"])
            rel = beats["rel"][b]
            parts["khong_loc"].append(cut_beats(z["x"], s, rel, before, after))
            parts[filtered_key].append(cut_beats(z["denoised"], s, rel, before, after))
            parts["beat"].append(b)
            parts["noise"].append(z["noise"][s])
            parts["snr"].append(z["snr"][s])
    return {k: np.concatenate(v) for k, v in parts.items()}


def counts_scores(counts: np.ndarray) -> tuple[float, float]:
    """(macro-F1, F1 S) từ tổng số đếm tn/fp/fn/tp."""
    f_n, f_s = _f1_from_counts(*[np.asarray(counts[..., i]) for i in range(4)])
    return float((f_n + f_s) / 2), float(f_s)


def write_full_summary(path: Path, ctx: dict[str, Any]) -> None:
    """Ghi summary.md của chế độ `records`."""
    s, stats, classes = ctx["summary"], ctx["stats"], ctx["classes"]
    branches = tuple(ctx.get("branches", FULL_BRANCHES))
    names = [*branches, BASELINE]
    n_name, s_name = classes
    pooled = s[s.fold == ALL]
    lines = [f"# {ctx.get('title', 'Thí nghiệm sơ bộ N/S trên toàn bộ đoạn Dataset I, k-fold theo bản ghi')}\n",
             "**SƠ BỘ, không phải C2/C5/RQ2.**\n"]
    if ctx["warnings"]:
        lines += ["## CẢNH BÁO: kết quả quá đẹp, phải kiểm tra rò rỉ\n", *[f"- {w}" for w in ctx["warnings"]], ""]
    if ctx["fold_notes"]:
        lines += ["## Lưu ý về phép chia\n", *[f"- {w}" for w in ctx["fold_notes"]], ""]
    lines += ["## Bộ khử nhiễu\n", f"- Checkpoint: `{ctx['checkpoint']}`{ctx.get('checkpoint_note', ' (r2)')}, "
              f"sha256 `{ctx['digest'][:12]}`.",
              f"- RMSE [0,1]: {ctx['rmse_unseen']:.4f} trên đoạn denoiser chưa thấy, {ctx['rmse_seen']:.4f} trên đoạn đã thấy.\n",
              "## Số nhịp theo bản ghi\n",
              _table(list(stats.columns), [[str(v) for v in r] for r in stats.itertuples(index=False)])]
    lines += ["## Phép chia theo fold\n",
              _table(list(ctx["folds"].columns), [[str(v) for v in r] for r in ctx["folds"].itertuples(index=False)])]
    metrics = [("macro_f1", ALL, "macro-F1"), ("f1", s_name, "F1 S"), ("precision", s_name, "Prec S"),
               ("recall", s_name, "Recall S"), ("f1", n_name, "F1 N"), ("precision", n_name, "Prec N"),
               ("recall", n_name, "Recall N")]
    lines += ["## Kết quả gộp các fold (trung bình ± độ lệch chuẩn giữa các seed)\n",
              _table(["nhánh", *[m[2] for m in metrics]],
                     [[b, *[_ms(pooled, b, ALL, ALL, m, c) for m, c, _ in metrics]] for b in names])]
    fold_ids = sorted(int(f) for f in s.fold.unique() if f != ALL)
    rows = []
    for b in names:
        r = s[(s.branch == b) & (s.noise == ALL) & (s.snr == ALL)]
        rows.append([b, *[f"{r[(r.fold == str(f)) & (r.metric == 'macro_f1')]['mean'].iloc[0]:.3f} / "
                          f"{r[(r.fold == str(f)) & (r.metric == 'f1') & (r['class'] == s_name)]['mean'].iloc[0]:.3f}"
                          for f in fold_ids]])
    lines += ["## Theo fold (macro-F1 / F1 S, trung bình seed)\n", _table(["nhánh", *[f"fold {f}" for f in fold_ids]], rows)]
    for title, key, values in (("SNR", "snr", sorted({v for v in pooled.snr if v != ALL}, key=float)),
                               ("loại nhiễu", "noise", sorted({v for v in pooled.noise if v != ALL}))):
        rows = []
        for v in values:
            n, t = (ALL, v) if key == "snr" else (v, ALL)
            rows.append([v, *[_ms(pooled, b, n, t, "macro_f1", ALL) for b in names]])
        lines += [f"## Macro-F1 theo {title}\n", _table([title, *names], rows)]
        rows = []
        for v in values:
            n, t = (ALL, v) if key == "snr" else (v, ALL)
            rows.append([v, *[_ms(pooled, b, n, t, "f1", s_name) for b in branches]])
        lines += [f"## F1 S theo {title}\n", _table([title, *branches], rows)]
    tot = ctx["conf"][(ctx["conf"].fold == ALL) & (ctx["conf"].noise == ALL) & (ctx["conf"].snr == ALL)]
    lines += ["## Confusion matrix gộp theo từng seed (S là lớp dương)\n",
              _table(["nhánh", "seed", "TN", "FP", "FN", "TP"],
                     [[r.branch, str(r.seed), str(r.tn), str(r.fp), str(r.fn), str(r.tp)] for r in tot.itertuples()])]
    lines += [f"## Hiệu giữa các nhánh (bootstrap {ctx['n_boot']} lần theo bản ghi, 95 %)\n",
              f"Chỉ có {ctx['n_records']} bản ghi, trong đó {ctx['n_records_s']} có S và {ctx['n_records_s30']} có từ 30 nhịp S "
              "gốc trở lên: khoảng này chỉ mang tính tham khảo, không phải khoảng tin cậy chặt.\n",
              _table(["B - A", "hiệu macro-F1", "hiệu F1 S"],
                     [[f"{r['b']} - {r['a']}", f"{r['d_macro_f1_mean']:+.3f} [{r['d_macro_f1_lo']:+.3f}, {r['d_macro_f1_hi']:+.3f}]",
                       f"{r['d_f1_s_mean']:+.3f} [{r['d_f1_s_lo']:+.3f}, {r['d_f1_s_hi']:+.3f}]"] for r in ctx["boot"]])]
    if ctx.get("boot_snr"):
        lines += ["## Hiệu theo SNR (bootstrap theo bản ghi, 95 %)\n",
                  _table(["SNR", "B - A", "hiệu macro-F1", "hiệu F1 S"],
                         [[r["snr"], f"{r['b']} - {r['a']}",
                           f"{r['d_macro_f1_mean']:+.3f} [{r['d_macro_f1_lo']:+.3f}, {r['d_macro_f1_hi']:+.3f}]",
                           f"{r['d_f1_s_mean']:+.3f} [{r['d_f1_s_lo']:+.3f}, {r['d_f1_s_hi']:+.3f}]"]
                          for r in ctx["boot_snr"]])]
    lines += ["## Theo bản ghi có S (F1 S từ số đếm trung bình giữa các seed)\n",
              _table(list(ctx["by_record"].columns), [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]
                                                       for r in ctx["by_record"].itertuples(index=False)])]
    lines += [f"## Bỏ bản ghi {ctx['exclude']} khỏi phần gộp (trung bình ± độ lệch chuẩn seed)\n",
              _table(["nhánh", "macro-F1", "F1 S"], ctx["excl_rows"])]
    lines += [f"## Riêng các nhịp thuộc {ctx.get('n_unseen_segments', 476)} đoạn denoiser chưa thấy\n",
              ctx["unseen_text"], "", "## Hạn chế\n", *[f"- {x}" for x in ctx.get("limitations", FULL_LIMITATIONS)], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_records(cfg: dict[str, Any], stage: str) -> None:
    """Chế độ `records`: toàn bộ đoạn, k-fold theo bản ghi, 4 nhánh và 2 baseline."""
    from src.denoising.common import build_data, data_dirs, get_device, load_experiment_config

    dcfg = load_experiment_config(cfg["denoise_config"], [], debug=False)
    if cfg["_debug"]:
        dcfg["_debug"] = True
        dcfg.setdefault("debug", {})["max_segments"] = int(cfg["debug"]["max_segments"])
    protocol = cfg["denoiser"].get("protocol")
    if protocol is not None and dcfg["dataset"]["normalization"] != protocol:
        raise ValueError(f"Config nguồn dùng {dcfg['dataset']['normalization']}, thí nghiệm cần {protocol}.")
    if protocol not in (None, "independent"):
        raise ValueError("Chế độ records chỉ hỗ trợ protocol independent (đầu vào min-max theo chính tín hiệu nhiễu).")
    names = branch_names(str(cfg["denoiser"].get("label", FILTER_DEFAULT)))
    branches, filt = names["branches"], names["filtered"]
    report = cfg.get("report") or {}
    mitdb_dir, _, fs = data_dirs(dcfg)
    data = build_data(dcfg)
    digest = _sha256(resolve_path(cfg["denoiser"]["checkpoint"]))
    chunks = prepare_chunks(cfg, data, digest)
    unseen_ids = data.split["test"]
    unseen_sample = np.isin(chunks["seg"], unseen_ids)
    rmse_unseen, rmse_seen = float(chunks["rmse"][unseen_sample].mean()), float(chunks["rmse"][~unseen_sample].mean())
    print(f"{len(chunks['rmse'])} mẫu. RMSE đoạn chưa thấy {rmse_unseen:.4f}, đoạn đã thấy {rmse_seen:.4f}", flush=True)
    dc = cfg["denoiser"]
    if not cfg["_debug"] and abs(rmse_unseen - float(dc["expected_unseen_rmse"])) > float(dc["unseen_rmse_tolerance"]):
        raise RuntimeError(f"RMSE đoạn chưa thấy {rmse_unseen:.4f} lệch {dc['expected_unseen_rmse']} quá mức. Dừng.")
    if stage == "denoise":
        return

    classes = list(cfg["beats"]["classes"])
    before, after = int(cfg["beats"]["before"]), int(cfg["beats"]["after"])
    records = sorted(set(int(r) for r in data.segments.record))
    ann = load_annotations(mitdb_dir, records, classes)
    beats = build_beat_table(data.segments.record, data.segments.start, ann, data.segments.clean.shape[-1], before, after)

    rr_table = rr_table_for_beats(mitdb_dir, records, beats, fs, int(cfg["rr"]["local_window"]))

    s_by_rec = {r: int(((beats["record"] == r) & (beats["y"] == 1)).sum()) for r in records}
    n_by_rec = {r: int(((beats["record"] == r) & (beats["y"] == 0)).sum()) for r in records}
    rec_arr = np.array(records)
    n_folds = int(cfg["folds"]["n"])
    fold_of = assign_record_folds(rec_arr, np.array([s_by_rec[r] for r in records]),
                                  np.array([s_by_rec[r] + n_by_rec[r] for r in records]), n_folds)
    stats = pd.DataFrame([{
        "record": r, "fold_test": fold_of[r], "ann_N": int((ann[r][1] == 0).sum()), "ann_S": int((ann[r][1] == 1).sum()),
        "beats_N": n_by_rec[r], "beats_S": s_by_rec[r], "samples_N": n_by_rec[r] * len(cfg["full"]["snr"]),
        "samples_S": s_by_rec[r] * len(cfg["full"]["snr"])} for r in records])
    print(stats.to_string(index=False), flush=True)
    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_dir / "record_stats.csv", index=False)

    rng = np.random.default_rng(int(cfg["folds"]["seed"]))
    split_rows, fold_notes, splits = [], [], {}
    for k in range(n_folds):
        test_r = [r for r in records if fold_of[r] == k]
        rest = [r for r in records if fold_of[r] != k]
        val_r = choose_val_records(rest, s_by_rec, int(cfg["folds"]["val_records"]), int(cfg["folds"]["min_val_s"]), rng)
        train_r = [r for r in rest if r not in val_r]
        if set(test_r) & set(rest) or set(train_r) & set(val_r):
            raise RuntimeError("Một bản ghi nằm ở hai tập của cùng fold.")
        splits[k] = {"train": train_r, "val": val_r, "test": test_r}
        counts = {p: (sum(n_by_rec[r] for r in v), sum(s_by_rec[r] for r in v)) for p, v in splits[k].items()}
        split_rows.append({"fold": k, "test_records": " ".join(map(str, test_r)), "val_records": " ".join(map(str, val_r)),
                           **{f"{p}_N": c[0] for p, c in counts.items()}, **{f"{p}_S": c[1] for p, c in counts.items()}})
        for p in ("test", "val", "train"):
            if counts[p][1] == 0:
                fold_notes.append(f"Fold {k}: tập {p} không có nhịp S.")
            elif counts[p][1] < int(cfg["eval"]["min_test_s_beats"]) and p == "test":
                fold_notes.append(f"Fold {k}: test chỉ có {counts[p][1]} nhịp S gốc.")
    folds_df = pd.DataFrame(split_rows)
    folds_df.to_csv(out_dir / "fold_assignment.csv", index=False)
    print(folds_df.to_string(index=False), flush=True)
    for note in fold_notes:
        print("LƯU Ý:", note, flush=True)

    arr = load_beat_arrays(chunks["paths"], beats, before, after, filt[0])
    b = arr["beat"]
    y, rec, seg, noise, snr = beats["y"][b], beats["record"][b], beats["seg"][b], arr["noise"], arr["snr"]
    rr = rr_table[b]
    print(f"{len(y)} mẫu nhịp, {int((y == 0).sum())} N và {int((y == 1).sum())} S.", flush=True)

    device = get_device(cfg["train"]["device"])
    run_key = hashlib.sha256(json.dumps([digest, chunks["dir"].name, cfg["beats"], cfg["rr"], cfg["folds"], cfg["model"],
                                         {k: v for k, v in cfg["train"].items() if k != "seeds"}, split_rows],
                                        sort_keys=True, default=str).encode()).hexdigest()[:12]
    run_dir = resolve_path(cfg["paths"]["cache_dir"]) / f"cnn_{run_key}"
    run_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(v) for v in cfg["train"]["seeds"]]
    mc = cfg["model"]
    bs = int(cfg["train"]["batch_size"])
    pred_all: dict[tuple[str, int], np.ndarray] = {}
    train_rows, fold_metric, fold_conf = [], [], []

    def fold_record(branch: str, seed: int, k: int, pred: np.ndarray, te: np.ndarray) -> None:
        rows, c = group_rows(y[te], pred, classes)
        fold_metric.extend({"branch": branch, "seed": seed, "fold": str(k), "noise": ALL, "snr": ALL, **r} for r in rows)
        fold_conf.append({"branch": branch, "seed": seed, "fold": str(k), "noise": ALL, "snr": ALL, **c})

    for branch in branches:
        wave = None if branch == "chi_rr" else arr[filt[0] if branch in filt else "khong_loc"]
        use_rr = branch.endswith("rr")
        for seed in seeds:
            full_pred = np.full(len(y), -1, dtype=np.int64)
            for k, sp in splits.items():
                masks = {p: np.isin(rec, v) for p, v in sp.items()}
                seed_file = run_dir / f"{branch}_fold{k}_seed{seed}.npz"
                if seed_file.exists():
                    with np.load(seed_file) as z:
                        pred, tr = z["pred"], json.loads(str(z["train_info"]))
                    if len(pred) != int(masks["test"].sum()):
                        raise RuntimeError(f"{seed_file}: số dự đoán không khớp tập test. Dừng.")
                else:
                    rr_tr, rr_va, rr_te = standardize(rr[masks["train"]], rr[masks["val"]], rr[masks["test"]]) if use_rr else (None, None, None)
                    pick = lambda m: None if wave is None else wave[m]  # noqa: E731
                    if branch == "chi_rr":
                        factory = lambda: RRMLP(len(RR_NAMES), int(cfg["rr"]["mlp_hidden"]), float(mc["dropout"]))  # noqa: E731
                    else:
                        factory = lambda: SimpleCNN1D(list(mc["channels"]), int(mc["kernel_size"]), float(mc["dropout"]),  # noqa: E731
                                                      rr_dim=len(RR_NAMES) if use_rr else 0)
                    model, tr = fit_model(factory, (pick(masks["train"]), rr_tr), y[masks["train"]],
                                          (pick(masks["val"]), rr_va), y[masks["val"]], cfg["train"], seed, device)
                    pred = predict_labels(model, (pick(masks["test"]), rr_te), device, bs)
                    del model
                    tmp = seed_file.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, pred=pred, train_info=json.dumps(tr))
                    tmp.replace(seed_file)
                full_pred[masks["test"]] = pred
                fold_record(branch, seed, k, pred, masks["test"])
                train_rows.append({"branch": branch, "seed": seed, "fold": k, **tr})
                print(f"{branch} seed {seed} fold {k}: epoch tốt nhất {tr['best_epoch']}/{tr['epochs_run']}, val macro-F1 "
                      f"{tr['best_val_macro_f1']:.4f}, test macro-F1 {macro_f1(y[masks['test']], pred):.4f}, "
                      f"{tr['train_time_s']:.0f} s", flush=True)
            if (full_pred < 0).any():
                raise RuntimeError("Có mẫu không thuộc test của fold nào.")
            pred_all[(branch, seed)] = full_pred
    pred_all[(BASELINE, 0)] = np.zeros(len(y), dtype=np.int64)
    for k, sp in splits.items():
        te = np.isin(rec, sp["test"])
        fold_record(BASELINE, 0, k, np.zeros(int(te.sum()), dtype=np.int64), te)

    metric_rows, conf_rows = list(fold_metric), list(fold_conf)
    for (branch, seed), pred in pred_all.items():
        m, c = evaluate_groups(y, pred, noise, snr, classes)
        metric_rows.extend({"branch": branch, "seed": seed, "fold": ALL, **r} for r in m)
        conf_rows.extend({"branch": branch, "seed": seed, "fold": ALL, **r} for r in c)
    metrics, conf = pd.DataFrame(metric_rows), pd.DataFrame(conf_rows)
    summary = summarize(metrics)
    pooled = summary[summary.fold == ALL]
    warnings = too_good(pooled, float(cfg["eval"]["too_good_macro_f1"]), float(cfg["eval"]["too_good_f1_s"]), classes,
                        branches)

    # So sánh theo bản ghi (số đếm theo bản ghi của từng seed).
    rec_ids = np.array(records)
    rec_counts = {b_: np.stack([segment_counts(y, pred_all[(b_, sd)], rec, rec_ids) for sd in seeds]) for b_ in branches}
    n_boot, boot_seed = int(cfg["eval"]["bootstrap_samples"]), int(cfg["eval"]["bootstrap_seed"])
    boot = [{"a": a, "b": b_, **paired_bootstrap(rec_counts[a], rec_counts[b_], n_boot, boot_seed)}
            for a, b_ in names["comparisons"]]
    pd.DataFrame(boot).to_csv(out_dir / "bootstrap_diff.csv", index=False)
    boot_snr = []
    if cfg["eval"].get("bootstrap_by_snr", False):  # hai so sánh lọc - không lọc, mỗi SNR một lần
        for sv in np.unique(snr):
            m_snr = snr == sv
            c_snr = {b_: np.stack([segment_counts(y[m_snr], pred_all[(b_, sd)][m_snr], rec[m_snr], rec_ids)
                                   for sd in seeds]) for b_ in ("khong_loc", "khong_loc_rr", *filt)}
            boot_snr += [{"snr": f"{sv:g}", "a": a, "b": b_, **paired_bootstrap(c_snr[a], c_snr[b_], n_boot, boot_seed)}
                         for a, b_ in (("khong_loc", filt[0]), ("khong_loc_rr", filt[1]))]
        pd.DataFrame(boot_snr).to_csv(out_dir / "bootstrap_diff_by_snr.csv", index=False)

    s_records = [r for r in records if s_by_rec[r] > 0]
    by_rows = []
    for r in s_records:
        i = records.index(r)
        row: dict[str, Any] = {"record": r, "beats_S": s_by_rec[r]}
        for b_ in branches:
            row[f"F1_S_{b_}"] = counts_scores(rec_counts[b_][:, i].mean(axis=0))[1]
        by_rows.append(row)
    by_record = pd.DataFrame(by_rows, columns=["record", "beats_S", *[f"F1_S_{b_}" for b_ in branches]]).sort_values("beats_S", ascending=False)
    by_record.to_csv(out_dir / "by_record.csv", index=False)

    exclude = [int(v) for v in cfg["eval"]["sensitivity_exclude_records"]]
    keep = ~np.isin(rec_ids, exclude)
    excl_rows = []
    for b_ in branches:
        vals = np.array([counts_scores(rec_counts[b_][j, keep].sum(axis=0)) for j in range(len(seeds))])
        std = vals.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(2)
        excl_rows.append([b_, f"{vals[:, 0].mean():.3f} ± {std[0]:.3f}", f"{vals[:, 1].mean():.3f} ± {std[1]:.3f}"])

    min_s = int(cfg["eval"]["min_test_s_beats"])
    unseen_beats = np.isin(beats["seg"], unseen_ids)
    n_s_unseen = int((beats["y"][unseen_beats] == 1).sum())
    if n_s_unseen >= min_s or report.get("unseen_always", False):
        mask = np.isin(seg, unseen_ids)
        n_n_unseen = int((beats["y"][unseen_beats] == 0).sum())
        rows, unseen_rows = [], []
        for b_ in branches:
            v = np.array([counts_scores(segment_counts(y[mask], pred_all[(b_, sd)][mask], rec[mask], rec_ids).sum(axis=0))
                          for sd in seeds])
            sd_ = v.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros(2)
            rows.append([b_, f"{v[:, 0].mean():.3f} ± {sd_[0]:.3f}", f"{v[:, 1].mean():.3f} ± {sd_[1]:.3f}"])
            unseen_rows.append({"branch": b_, "macro_f1": v[:, 0].mean(), "macro_f1_sd": sd_[0], "f1_s": v[:, 1].mean(),
                                "f1_s_sd": sd_[1], "beats_S": n_s_unseen, "beats_N": n_n_unseen, "samples": int(mask.sum())})
        unseen_text = f"{n_s_unseen} nhịp S gốc, {n_n_unseen} nhịp N gốc."
        if n_s_unseen < min_s:
            unseen_text += (f" **Dưới ngưỡng {min_s} nhịp S: chỉ nêu số, KHÔNG kết luận.** CNN của các nhịp này vẫn huấn "
                            "luyện trên tín hiệu lọc của các đoạn denoiser đã thấy.")
        unseen_text += "\n\n" + _table(["nhánh", "macro-F1", "F1 S"], rows)
        pd.DataFrame(unseen_rows).to_csv(out_dir / "unseen_segments.csv", index=False)
    else:
        unseen_text = (f"Không báo kết quả riêng: các đoạn này chỉ có {n_s_unseen} nhịp S gốc, dưới ngưỡng {min_s}, "
                       "nên con số không đáng tin.")

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    conf.to_csv(out_dir / "confusion.csv", index=False)
    pd.DataFrame(train_rows).to_csv(out_dir / "train_summary.csv", index=False)
    pd.DataFrame({"record": rec, "seg": seg, "noise": noise, "snr": snr, "y": y,
                  **{f"{b_}_s{sd}": pred_all[(b_, sd)].astype(np.int8) for b_ in branches for sd in seeds}}
                 ).to_csv(run_dir / "predictions.csv.gz", index=False)
    write_full_summary(out_dir / "summary.md", {
        "summary": summary, "stats": stats, "classes": classes, "warnings": warnings, "fold_notes": fold_notes,
        "checkpoint": dc["checkpoint"], "digest": digest, "rmse_unseen": rmse_unseen, "rmse_seen": rmse_seen,
        "folds": folds_df, "conf": conf, "boot": boot, "n_boot": n_boot, "n_records": len(records),
        "n_records_s": len(s_records), "n_records_s30": sum(s_by_rec[r] >= 30 for r in records),
        "by_record": by_record, "exclude": exclude, "excl_rows": excl_rows, "unseen_text": unseen_text,
        "branches": branches, "boot_snr": boot_snr, "n_unseen_segments": len(unseen_ids),
        **{k: report[k] for k in ("title", "checkpoint_note", "limitations") if k in report}})
    plot_results(pooled, conf[conf.fold == ALL], out_dir / "figures", classes, names["style"])
    if warnings:
        print("CẢNH BÁO kết quả quá đẹp, kiểm tra rò rỉ trước khi báo cáo: " + "; ".join(warnings), flush=True)
    print(f"-> {out_dir}", flush=True)


# --------------------------------------------------------------------------- chạy
def run(cfg: dict[str, Any], stage: str) -> None:
    """Chạy `stage`: `denoise` (chỉ khử nhiễu + kiểm tra RMSE) hoặc `all`."""
    if cfg.get("mode") == "records":
        run_records(cfg, stage)
        return
    from src.data.datasets_paper import minmax, normalize_pair
    from src.denoising.common import build_data, data_dirs, get_device, load_experiment_config

    dcfg = load_experiment_config(cfg["denoise_config"], [], debug=False)
    if cfg["_debug"]:
        dcfg["_debug"] = True
        dcfg.setdefault("debug", {})["max_segments"] = int(cfg["debug"]["max_segments"])
    protocol = cfg["denoiser"]["protocol"]
    if dcfg["dataset"]["normalization"] != protocol:
        raise ValueError(f"Config nguồn dùng {dcfg['dataset']['normalization']}, thí nghiệm cần {protocol}.")
    mitdb_dir, _, _ = data_dirs(dcfg)
    data = build_data(dcfg)
    test = data.fixed_set("test")
    x, y_clean, _, _ = normalize_pair(test.clean, test.noisy, protocol)
    print(f"Tập test: {len(data.split['test'])} đoạn sạch, {len(test)} mẫu.", flush=True)

    if cfg["_debug"]:
        cfg = copy.deepcopy(cfg)
        cfg["denoiser"].update(expected_best_epoch=None, expected_test_rmse=None)
    res = denoised_outputs(cfg, x, y_clean)
    print(f"Checkpoint best_epoch = {res.get('best_epoch')}, batch_first = {res['batch_first']}; "
          f"RMSE test = {res['rmse']:.6f} (mong đợi {cfg['denoiser'].get('expected_test_rmse')})", flush=True)
    check_denoiser(cfg, res)
    if stage == "denoise":
        return

    # Nhịp: chỉ phụ thuộc annotation và vị trí đoạn, nên hai nhánh chung một bảng.
    classes = list(cfg["beats"]["classes"])
    before, after = int(cfg["beats"]["before"]), int(cfg["beats"]["after"])
    test_ids = data.split["test"]
    seg_record, seg_start = data.segments.record[test_ids], data.segments.start[test_ids]
    ann = load_annotations(mitdb_dir, sorted(set(int(r) for r in seg_record)), classes)
    beats = build_beat_table(seg_record, seg_start, ann, x.shape[-1], before, after)
    sample_idx, beat_idx = expand_samples(test.seg, beats["seg"])
    rel = beats["rel"][beat_idx]
    y = beats["y"][beat_idx]
    groups = beats["seg"][beat_idx]
    noise, snr = test.noise_type[sample_idx], test.snr[sample_idx]
    signals = {"khong_loc": cut_beats(x, sample_idx, rel, before, after),
               "mp_ecgnet": cut_beats(res["denoised"], sample_idx, rel, before, after)}
    del x, y_clean

    # Chia theo đoạn sạch: mọi tổ hợp nhiễu của một đoạn nằm cùng một tập.
    seg_ids = np.unique(beats["seg"])
    s_count = np.array([int(((beats["seg"] == k) & (beats["y"] == 1)).sum()) for k in seg_ids])
    splits = split_segments(seg_ids, s_count, cfg["split"]["fractions"], int(cfg["split"]["seed"]))
    n_variants = len(np.unique(test.noise_type)) * len(np.unique(test.snr))
    stats = data_statistics(beats, splits, n_variants)
    masks = {k: np.isin(groups, v) for k, v in splits.items()}
    if sum(int(m.sum()) for m in masks.values()) != len(y) or (masks["train"] & masks["test"]).any():
        raise RuntimeError("Phép chia không phủ đúng hoặc có mẫu ở hai tập.")
    print(stats.drop(columns="records_with_S").to_string(index=False), flush=True)
    min_s = int(cfg["split"]["min_test_s_beats"])
    n_s_test = int(stats[stats.split == "test"].beats_S.iloc[0])
    if n_s_test < min_s:
        print(f"CẢNH BÁO: test chỉ có {n_s_test} nhịp S gốc (< {min_s}): KHÔNG ĐÁNG TIN.", flush=True)

    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out_dir / "data_stats.csv", index=False)

    device = get_device(cfg["train"]["device"])
    te = masks["test"]
    seeds = [int(s) for s in cfg["train"]["seeds"]]
    metric_rows, conf_rows, train_rows, pred_frames = [], [], [], []
    test_groups = np.unique(groups[te])
    counts: dict[str, list[np.ndarray]] = {b: [] for b in BRANCHES}
    run_key = hashlib.sha256(json.dumps(
        [res["sha256"], cfg["beats"], cfg["split"], cfg["model"],
         {k: v for k, v in cfg["train"].items() if k != "seeds"}, splits["test"].tolist()],
        sort_keys=True, default=str).encode()).hexdigest()[:12]
    run_dir = resolve_path(cfg["paths"]["cache_dir"]) / f"cnn_{run_key}"
    run_dir.mkdir(parents=True, exist_ok=True)

    def record(branch: str, seed: int, pred: np.ndarray) -> None:
        m, c = evaluate_groups(y[te], pred, noise[te], snr[te], classes)
        metric_rows.extend({"branch": branch, "seed": seed, **r} for r in m)
        conf_rows.extend({"branch": branch, "seed": seed, **r} for r in c)

    for branch in BRANCHES:
        x_b = signals[branch]
        for seed in seeds:
            seed_file = run_dir / f"{branch}_seed{seed}.npz"
            if seed_file.exists():  # kết quả seed đã xong ở lần chạy trước (cùng dữ liệu, checkpoint, config)
                z = np.load(seed_file)
                pred = z["pred"]
                if len(pred) != int(te.sum()):
                    raise RuntimeError(f"{seed_file}: số dự đoán không khớp tập test. Dừng.")
                tr = json.loads(str(z["train_info"]))
                print(f"Dùng kết quả đã lưu: {seed_file.name}", flush=True)
            else:
                model, tr = train_cnn(x_b[masks["train"]], y[masks["train"]], x_b[masks["val"]], y[masks["val"]],
                                      cfg["model"], cfg["train"], seed, device)
                pred = predict_labels(model, x_b[te], device, int(cfg["train"]["batch_size"]))
                del model
                tmp = seed_file.with_suffix(".tmp.npz")  # ghi xong mới đổi tên, tránh file dở khi máy tắt
                np.savez_compressed(tmp, pred=pred, train_info=json.dumps(tr))
                tmp.replace(seed_file)
            record(branch, seed, pred)
            counts[branch].append(segment_counts(y[te], pred, groups[te], test_groups))
            train_rows.append({"branch": branch, "seed": seed, **tr})
            pred_frames.append(pd.DataFrame({"branch": branch, "seed": seed, "seg": groups[te], "noise": noise[te],
                                             "snr": snr[te], "y": y[te], "pred": pred}))
            print(f"{branch} seed {seed}: epoch tốt nhất {tr['best_epoch']}/{tr['epochs_run']}, "
                  f"val macro-F1 {tr['best_val_macro_f1']:.4f}, test macro-F1 {macro_f1(y[te], pred):.4f}, "
                  f"{tr['train_time_s']:.0f} s", flush=True)
    record(BASELINE, 0, np.zeros(int(te.sum()), dtype=np.int64))

    metrics = pd.DataFrame(metric_rows)
    conf = pd.DataFrame(conf_rows)
    summary = summarize(metrics)
    boot = paired_bootstrap(np.stack(counts["khong_loc"]), np.stack(counts["mp_ecgnet"]),
                            int(cfg["eval"]["bootstrap_samples"]), int(cfg["eval"]["bootstrap_seed"]))
    warnings = too_good(summary, float(cfg["eval"]["too_good_macro_f1"]), float(cfg["eval"]["too_good_f1_s"]), classes)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    conf.to_csv(out_dir / "confusion.csv", index=False)
    pd.DataFrame(train_rows).to_csv(out_dir / "train_summary.csv", index=False)
    pd.DataFrame([boot]).to_csv(out_dir / "bootstrap_diff.csv", index=False)
    pd.concat(pred_frames).to_csv(out_dir / "predictions.csv.gz", index=False)
    info = {"checkpoint": cfg["denoiser"]["checkpoint"], "best_epoch": res.get("best_epoch"),
            "batch_first": res["batch_first"], "sha256": res["sha256"], "rmse": res["rmse"],
            "expected": cfg["denoiser"].get("expected_test_rmse")}
    write_summary(out_dir / "summary.md", summary, stats, conf, boot, info, warnings, classes, min_s)
    plot_results(summary, conf, out_dir / "figures", classes)
    if warnings:
        print("CẢNH BÁO kết quả quá đẹp, kiểm tra rò rỉ trước khi báo cáo: " + "; ".join(warnings), flush=True)
    print(f"-> {out_dir}", flush=True)


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=["denoise", "all"], default="all")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="override dạng a.b=value, ví dụ denoiser.checkpoint=...")
    args = parser.parse_args()
    run(load_config_with_debug(args.config, args.debug, args.set), args.stage)


if __name__ == "__main__":
    main()
