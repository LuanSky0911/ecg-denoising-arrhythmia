"""CNN-1D phân loại N/S và N/S/V trên inter-patient DS1/DS2, có tín hiệu nhiễu; nhánh lọc tùy chọn (MP-ECGNet hoặc U-Net 1D,
`filter.model`).

Train trên DS1_train, chọn mọi thứ theo DS1_val, chỉ đo trên DS2. Dữ liệu lấy từ `Dataset4Data` nên test
trùng từng mẫu với tín hiệu nhiễu của khử nhiễu (`test_chunks`, cùng `eval_seed`). Chưa phải C2 đầy đủ,
xem `LIMITATIONS`.

Chạy:
    python -m src.classification.ds1ds2_cnn --config configs/classify_ds1ds2_cnn.yaml [--debug] [--set a.b=value]
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.classification.quick_two_class import (
    RRMLP, SimpleCNN1D, _table, build_beat_table, class_weights, cut_beats, expand_samples, macro_f1, predict_labels,
)
from src.data.aami import AAMI_CLASSES, map_annotations
from src.data.dataset4 import Dataset4Data
from src.data.datasets_paper import apply_minmax, invert_minmax, minmax_params
from src.data.splits import load_splits
from src.denoising.baselines import build_model
from src.denoising.common import build_data, data_dirs, get_device, load_experiment_config, predict
from src.utils.config import resolve_path, setup_console
from src.utils.seed import set_seed

PARTS = ("train", "val", "test")
BASELINE = "all_N"
ALL = "all"
RR_NAMES = ("pre_rr_s", "post_rr_s", "local_rr_s", "avg_rr_s", "pre_over_avg", "post_over_avg", "local_over_avg",
            "pre_over_local")
INPUT_STYLE = {"waveform": ("o-", "tab:red"), "waveform_rr": ("s-", "tab:blue"), "rr_only": (":", "black"),
               BASELINE: ("--", "gray")}
_EPS = 1e-8
CKPT_FORMAT = 2  # đổi khi nội dung checkpoint CNN đổi, để không nạp nhầm bản cũ

LIMITATIONS = [
    "CHƯA phải C2 đầy đủ. Khác C2: CNN đơn giản thay vì ResNet-1D; không trộn 20 % nhịp sạch; nhiễu cộng theo đoạn 1024 "
    "mẫu với SNR tính theo đoạn, không theo toàn bản ghi; bài toán N/S và N/S/V thay vì 5 lớp; class-weighted CE, lr cố "
    "định, không augmentation, không focal loss.",
    "RR tính từ vị trí annotation của toàn bản ghi nên không chịu ảnh hưởng nhiễu, và giả định biết đúng vị trí nhịp. "
    "Vì vậy `rr_only` là hằng số theo SNR và không phản ánh lỗi phát hiện R-peak khi có nhiễu.",
    "Average RR là trung bình lũy tiến các khoảng RR đến nhịp đang xét, không dùng RR tương lai; các nhịp đầu bản ghi có "
    "ước lượng kém ổn định. Post-RR vẫn cần nhịp kế tiếp, và nhịp đầu dùng RR đầu tiên làm pre-RR: nhìn trước đúng một nhịp.",
    "Vị trí R do người gán nhãn đặt; cửa sổ luôn căn đúng R, thuận lợi hơn phát hiện R-peak tự động.",
    "Nhịp thiếu mẫu trong đoạn 1024 và phần dư cuối bản ghi bị bỏ theo cùng một quy tắc ở mọi nhánh, nên chỉ đánh giá "
    "khoảng 80 % số nhịp DS2.",
    "F và Q không được phân loại và không gộp vào lớp nào (số lượng ở bảng nhịp bị bỏ/loại). Bài toán N/S còn loại cả V, "
    "nên N/S không phải tình huống triển khai thực tế.",
    "Val dùng cùng vùng nhiễu với train nên đo tổng quát hóa sang bệnh nhân mới, không sang đoạn nhiễu mới; val có ít nhịp S.",
    "Độ lệch chuẩn seed chỉ phản ánh khởi tạo và thứ tự batch: nhiễu train/test cố định, không đổi theo seed.",
    "Một nhịp xuất hiện ở {n_combo} tổ hợp nên các mẫu test không độc lập; khoảng bootstrap theo 22 bản ghi mới phản ánh biến "
    "thiên giữa bệnh nhân, và chỉ mang tính tham khảo vì S tập trung ở ít bản ghi.",
]


# --------------------------------------------------------------------------- RR và nhịp
def causal_rr_features(positions: np.ndarray, fs: int, local_window: int) -> np.ndarray:
    """Đặc trưng RR `(n, 8)` theo `RR_NAMES` từ vị trí mọi nhịp của một bản ghi, không dùng nhãn.

    Với nhịp i >= 1: pre-RR, local và average chỉ dùng khoảng RR kết thúc tại nhịp i. Post-RR cần nhịp i + 1.
    Nhịp 0 lấy RR đầu tiên cho pre/local/average; nhịp cuối lấy pre-RR làm post-RR.
    """
    if len(positions) < 2:
        raise ValueError("Cần ít nhất 2 nhịp để tính RR.")
    if np.any(np.diff(positions) <= 0):
        raise ValueError("Vị trí nhịp phải tăng ngặt.")
    rr = np.diff(positions.astype(np.float64)) / fs
    pre = np.concatenate([rr[:1], rr])
    post = np.concatenate([rr, rr[-1:]])
    cum = np.concatenate([[0.0], np.cumsum(rr)])
    end = np.maximum(np.arange(len(positions)), 1)  # nhịp 0 dùng RR đầu tiên
    lo = np.maximum(end - local_window, 0)
    local = (cum[end] - cum[lo]) / (end - lo)
    avg = cum[end] / end
    return np.stack([pre, post, local, avg, pre / avg, post / avg, local / avg, pre / local], axis=1).astype(np.float32)


def load_all_annotations(mitdb_dir: Path, records: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """`{bản ghi: (vị trí, chỉ số AAMI)}` với mọi nhịp, đọc theo annotation `atr`."""
    import wfdb

    out = {}
    for r in records:
        ann = wfdb.rdann(str(mitdb_dir / str(r)), "atr")
        out[int(r)] = map_annotations(ann.symbol, ann.sample)
    return out


def build_table(record: np.ndarray, start: np.ndarray, ann: dict[int, tuple[np.ndarray, np.ndarray]], seg_len: int,
                before: int, after: int, fs: int, local_window: int) -> dict[str, np.ndarray]:
    """Bảng nhịp của một phần, thêm cột `rr`. RR tính trên mọi nhịp của bản ghi, kể cả nhịp bị bỏ khi cắt."""
    t = build_beat_table(record, start, ann, seg_len, before, after)
    rr = np.empty((len(t["y"]), len(RR_NAMES)), dtype=np.float32)
    for r in np.unique(t["record"]):
        pos = ann[int(r)][0]
        m = t["record"] == r
        idx = np.searchsorted(pos, t["sample"][m])
        if not np.array_equal(pos[idx], t["sample"][m]):
            raise RuntimeError(f"Bản ghi {r}: vị trí nhịp không khớp bảng RR.")
        rr[m] = causal_rr_features(pos, fs, local_window)[idx]
    t["rr"] = rr
    return t


def check_tables(tables: dict[str, dict[str, np.ndarray]], ds1_train: list[int], ds1_val: list[int], ds2: list[int],
                 paced: list[int]) -> None:
    """Ném lỗi nếu các phần giao bản ghi, chứa bản ghi máy tạo nhịp hoặc nằm ngoài danh sách cho phép."""
    recs = {p: set(np.unique(t["record"]).tolist()) for p, t in tables.items()}
    allowed = {"train": set(ds1_train), "val": set(ds1_val), "test": set(ds2)}
    for p, have in recs.items():
        if have - allowed[p]:
            raise ValueError(f"Phần {p} chứa bản ghi không được phép: {sorted(have - allowed[p])}")
        if have & set(paced):
            raise ValueError(f"Phần {p} chứa bản ghi máy tạo nhịp: {sorted(have & set(paced))}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if recs[a] & recs[b]:
            raise ValueError(f"{a} và {b} trùng bản ghi: {sorted(recs[a] & recs[b])}")


def beat_accounting(part: str, record: np.ndarray, start: np.ndarray, table: dict[str, np.ndarray],
                    ann: dict[int, tuple[np.ndarray, np.ndarray]], seg_len: int) -> pd.DataFrame:
    """Số nhịp theo bản ghi x lớp: tổng annotation, ngoài các đoạn được dùng, thiếu mẫu ở biên đoạn, được giữ."""
    rows = []
    for r in sorted(ann):
        if r not in set(record.tolist()):
            continue
        pos, y = ann[r]
        rel = pos[:, None] - start[record == r][None, :]
        covered = ((rel >= 0) & (rel < seg_len)).any(axis=1)
        kept = table["y"][table["record"] == r]
        for k, c in enumerate(AAMI_CLASSES):
            total, inside, n_kept = int((y == k).sum()), int((y[covered] == k).sum()), int((kept == k).sum())
            rows.append({"part": part, "record": r, "class": c, "annotated": total, "outside_segments": total - inside,
                         "edge_dropped": inside - n_kept, "kept": n_kept})
    return pd.DataFrame(rows)


def task_mask(y: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """`(mask nhịp thuộc bài toán, nhãn 0..K-1)`. Lớp khác bị loại, không gộp."""
    keep = np.array([AAMI_CLASSES.index(c) for c in classes])
    mask = np.isin(y, keep)
    return mask, np.searchsorted(keep, y[mask]).astype(np.int64)


# --------------------------------------------------------------------------- bộ lọc
class NoFilter:
    """Nhánh không lọc: giữ nguyên tín hiệu nhiễu."""

    name = "khong_loc"
    digest = "none"

    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        return noisy


FILTER_DISPLAY = {"mp_ecgnet": "MP-ECGNet", "unet1d": "U-Net 1D", NoFilter.name: "không lọc"}


def filter_label(fcfg: dict[str, Any]) -> str:
    """Tên nhánh có lọc (cột `branch`, chú thích hình): `filter.label` nếu có, nếu không thì `filter.model`.

    Config MP-ECGNet cũ không có `label` và `model: mp_ecgnet` nên tên nhánh vẫn là `mp_ecgnet` như trước.
    """
    label = str(fcfg.get("label") or fcfg["model"])
    if label == NoFilter.name:
        raise ValueError(f"Tên nhánh có lọc không được trùng nhánh không lọc ({NoFilter.name}).")
    return label


def _fmt_snr(spec: Any) -> str:
    """`{uniform: [lo, hi]}` -> `U[lo, hi]`; danh sách -> chính nó."""
    if isinstance(spec, dict) and "uniform" in spec:
        lo, hi = spec["uniform"]
        return f"U[{lo:g}, {hi:g}]"
    return str(spec)


class NoisyRefFilter:
    """Bộ khử nhiễu `noisy_ref`: min-max theo tín hiệu nhiễu, chạy mô hình, khôi phục mV.

    `name` (tên nhánh trong kết quả) mặc định là `model_name`; mô hình chạy ở chế độ eval (BatchNorm của U-Net).
    """

    def __init__(self, checkpoint: str | Path, model_name: str, device: torch.device, batch_size: int,
                 name: str | None = None):
        path = resolve_path(checkpoint)
        ck = torch.load(path, map_location=device, weights_only=True)
        check_denoiser_checkpoint(ck, path)
        self.model = build_model(model_name, ck["model_cfg"]).to(device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.name = name or model_name
        self.device, self.batch_size = device, batch_size
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        self.trained_dataset = dict(ck.get("config", {}).get("dataset", {}))
        self.completed = ck.get("completed")

    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        lo, hi = minmax_params(noisy)
        return invert_minmax(predict(self.model, apply_minmax(noisy, lo, hi), self.device, self.batch_size), lo, hi)


def check_denoiser_checkpoint(ck: dict[str, Any], path: Path) -> None:
    """Chỉ nhận checkpoint huấn luyện trên Dataset IV với `noisy_ref` và đầu ra không phụ thuộc batch."""
    if ck.get("normalization") != "noisy_ref":
        raise ValueError(f"{path.name}: normalization = {ck.get('normalization')}, cần noisy_ref (không dùng r2).")
    kind = ck.get("config", {}).get("dataset", {}).get("kind")
    if kind != "dataset4":
        raise ValueError(f"{path.name}: dataset.kind = {kind}, cần dataset4 (bộ khử nhiễu chỉ được thấy DS1).")
    if not ck["model_cfg"].get("batch_first", True):
        raise ValueError(f"{path.name}: cần batch_first=True để đầu ra không phụ thuộc batch.")


# --------------------------------------------------------------------------- cache nhịp
def _dir_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def save_npy(path: Path, arr: np.ndarray, budget_dir: Path, max_gb: float) -> None:
    """Ghi `.npy` (ghi xong mới đổi tên). Dừng nếu `budget_dir` sẽ vượt `max_gb`."""
    need = _dir_bytes(budget_dir) + arr.nbytes
    if need > max_gb * 1024 ** 3:
        raise RuntimeError(f"Ghi {path.name} sẽ làm {budget_dir} vượt {max_gb} GB. Dừng.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    tmp.replace(path)


class TimeLimitReached(RuntimeError):
    """Hết thời gian cho phép trước khi tạo thêm cache; cache và tiến độ đã ghi được giữ để chạy tiếp."""


class BeatStore:
    """Cắt nhịp từ đoạn nhiễu sau `transform`, lưu cache theo tên. Tập nhịp chỉ phụ thuộc annotation.

    `deadline` (giây theo `time.time()`, None = không giới hạn): kiểm tra trước khi tạo mỗi cache mới.
    """

    def __init__(self, directory: Path, transform: Callable[[np.ndarray], np.ndarray], before: int, after: int,
                 budget_dir: Path, max_gb: float, deadline: float | None = None):
        self.dir, self.transform, self.before, self.after = directory, transform, before, after
        self.budget_dir, self.max_gb, self.deadline = budget_dir, max_gb, deadline

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.npy"

    def cut(self, noisy: np.ndarray, sample_idx: np.ndarray, rel: np.ndarray) -> np.ndarray:
        """Lọc rồi cắt và z-score. Z-score không đổi theo thang nên mV và [0, 1] cho cùng kết quả."""
        return cut_beats(self.transform(noisy), sample_idx, rel, self.before, self.after)

    def cached(self, name: str, n_beats: int, make: Callable[[], np.ndarray]) -> None:
        """Bảo đảm cache `name` có đúng `n_beats` nhịp; thiếu thì gọi `make`."""
        path = self.path(name)
        if path.exists():
            if np.load(path, mmap_mode="r").shape[0] != n_beats:
                raise RuntimeError(f"{path}: số nhịp khác bảng nhịp. Dừng.")
            return
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeLimitReached(f"Hết giới hạn thời gian trước khi tạo {name}; chạy lại để tiếp tục từ cache.")
        t0 = time.perf_counter()
        arr = make()
        if arr.shape[0] != n_beats:
            raise RuntimeError(f"{name}: tạo {arr.shape[0]} nhịp, cần {n_beats}. Dừng.")
        save_npy(path, arr, self.budget_dir, self.max_gb)
        print(f"Cache {name}: {time.perf_counter() - t0:.0f} s", flush=True)


def prepare_train_val(data: Dataset4Data, tables: dict[str, dict[str, np.ndarray]], store: BeatStore, realizations: int,
                      seed: int) -> dict[str, np.ndarray]:
    """Tạo cache nhịp train (`realizations` lần nhiễu) và val. Chỉ dùng `data.pools` (70 % đầu), không đụng test.

    Returns:
        Bảng nhịp val đã nhân theo số lần nhiễu của val (`y`, `rr`, `record`).
    """
    train = tables["train"]
    for r in range(realizations):
        def make(r: int = r) -> np.ndarray:
            _, noisy = data.train_epoch(np.random.default_rng([seed, r]))
            return store.cut(noisy, train["seg"], train["rel"])
        store.cached(f"train_r{r}", len(train["y"]), make)
    val = data.fixed_set("val")
    table = tables["val"]
    samples, beats = expand_samples(val.seg, table["seg"])
    store.cached("val", len(beats), lambda: store.cut(val.noisy, samples, table["rel"][beats]))
    return {k: table[k][beats] for k in ("y", "rr", "record")}


# --------------------------------------------------------------------------- huấn luyện
def make_factory(input_kind: str, n_classes: int, model_cfg: dict[str, Any], rr_cfg: dict[str, Any]) -> Callable[[], nn.Module]:
    """Hàm dựng mô hình theo kiểu đầu vào."""
    if input_kind == "rr_only":
        return lambda: RRMLP(len(RR_NAMES), int(rr_cfg["mlp_hidden"]), float(model_cfg["dropout"]), n_classes)
    rr_dim = len(RR_NAMES) if input_kind == "waveform_rr" else 0
    return lambda: SimpleCNN1D(list(model_cfg["channels"]), int(model_cfg["kernel_size"]), float(model_cfg["dropout"]),
                               n_classes, rr_dim)


def fit_classifier(
    factory: Callable[[], nn.Module], wave_for_epoch: Callable[[int], np.ndarray | None], rr_train: np.ndarray | None,
    y_train: np.ndarray, val_inputs: tuple[np.ndarray | None, np.ndarray | None], y_val: np.ndarray, n_classes: int,
    tcfg: dict[str, Any], seed: int, device: torch.device, on_epoch: Callable[[int, float, float], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Class-weighted CE, AdamW, mỗi epoch một lần nhiễu; early stopping chỉ theo macro-F1 trên DS1_val."""
    set_seed(seed)
    model = factory().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(class_weights(y_train, n_classes), dtype=torch.float32, device=device))
    rng = np.random.default_rng(seed)
    bs, eval_bs = int(tcfg["batch_size"]), int(tcfg["eval_batch_size"])
    best: dict[str, Any] = {"best_epoch": 0, "best_val_macro_f1": -1.0}
    best_state = copy.deepcopy(model.state_dict())
    rr_t = None if rr_train is None else torch.as_tensor(rr_train)
    y_t = torch.as_tensor(y_train)
    t0 = time.perf_counter()
    epoch = 0
    for epoch in range(1, int(tcfg["max_epochs"]) + 1):
        wave = wave_for_epoch(epoch)
        wave_t = None if wave is None else torch.as_tensor(wave)
        perm = torch.as_tensor(rng.permutation(len(y_train)))
        model.train()
        total, seen = 0.0, 0
        for i in range(0, len(perm), bs):
            sel = perm[i:i + bs]
            if len(sel) < 2:  # BatchNorm cần ít nhất 2 mẫu
                continue
            args = [] if wave_t is None else [wave_t[sel, None].to(device)]
            if rr_t is not None:
                args.append(rr_t[sel].to(device))
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*args), y_t[sel].to(device))
            loss.backward()
            opt.step()
            total += float(loss) * len(sel)
            seen += len(sel)
        val_f1 = macro_f1(y_val, predict_labels(model, val_inputs, device, eval_bs), n_classes)
        if on_epoch is not None:
            on_epoch(epoch, total / max(seen, 1), val_f1)
        if val_f1 > best["best_val_macro_f1"]:
            best.update(best_epoch=epoch, best_val_macro_f1=val_f1)
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best["best_epoch"] >= int(tcfg["patience"]):
            break
    model.load_state_dict(best_state)
    best.update(epochs_run=epoch, train_time_s=time.perf_counter() - t0, n_params=sum(p.numel() for p in model.parameters()))
    return model, best


def _standardizer(rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return rr.mean(axis=0, keepdims=True), np.maximum(rr.std(axis=0, keepdims=True), _EPS)


def train_all(cfg: dict[str, Any], tables: dict[str, dict[str, np.ndarray]], val_table: dict[str, np.ndarray],
              store: BeatStore, ckpt_dir: Path, device: torch.device, writer: Any) -> tuple[dict[tuple, dict], pd.DataFrame]:
    """Huấn luyện (hoặc nạp) mọi mô hình. Không nhận dữ liệu DS2 ngoài cột bảng nhịp của train/val."""
    tcfg, realizations = cfg["train"], int(cfg["noise_train"]["realizations"])
    train = tables["train"]
    models: dict[tuple, dict] = {}
    rows, history = [], []
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    val_wave_all = np.load(store.path("val"), mmap_mode="r")
    for task, classes in cfg["tasks"].items():
        n_classes = len(classes)
        tr_mask, y_tr = task_mask(train["y"], classes)
        va_mask, y_va = task_mask(val_table["y"], classes)
        tr_idx = np.flatnonzero(tr_mask)
        val_wave = None
        rr_mean, rr_std = _standardizer(train["rr"][tr_mask])
        rr_tr, rr_va = (train["rr"][tr_mask] - rr_mean) / rr_std, (val_table["rr"][va_mask] - rr_mean) / rr_std
        for input_kind in cfg["inputs"]:
            uses_wave, uses_rr = input_kind != "rr_only", input_kind != "waveform"
            for seed in [int(s) for s in tcfg["seeds"]]:
                path = ckpt_dir / f"{task}_{input_kind}_seed{seed}.pt"
                factory = make_factory(input_kind, n_classes, cfg["model"], cfg["rr"])
                if path.exists():
                    ck = torch.load(path, map_location=device, weights_only=True)
                    model = factory().to(device)
                    model.load_state_dict(ck["state_dict"])
                    info = dict(ck["info"])
                    history.extend(ck["history"])
                    print(f"Dùng checkpoint đã có: {path.name}", flush=True)
                else:
                    if uses_wave and val_wave is None:
                        val_wave = np.array(val_wave_all[np.flatnonzero(va_mask)])

                    def wave_for_epoch(epoch: int) -> np.ndarray | None:
                        if not uses_wave:
                            return None
                        return np.array(np.load(store.path(f"train_r{(epoch - 1) % realizations}"), mmap_mode="r")[tr_idx])

                    tag = f"{task}/{input_kind}/seed{seed}"

                    def on_epoch(epoch: int, loss: float, val_f1: float, tag: str = tag) -> None:
                        history.append({"task": task, "input": input_kind, "seed": seed, "epoch": epoch, "train_loss": loss,
                                        "val_macro_f1": val_f1})
                        if writer is not None:
                            writer.add_scalar(f"{tag}/train_loss", loss, epoch)
                            writer.add_scalar(f"{tag}/val_macro_f1", val_f1, epoch)

                    start = len(history)
                    model, info = fit_classifier(
                        factory, wave_for_epoch, rr_tr if uses_rr else None, y_tr,
                        (val_wave if uses_wave else None, rr_va if uses_rr else None), y_va, n_classes, tcfg, seed, device,
                        on_epoch)
                    tmp = path.with_name(path.name + ".tmp")
                    torch.save({"state_dict": model.state_dict(), "info": info, "history": history[start:]}, tmp)
                    tmp.replace(path)
                    print(f"{tag}: epoch tốt nhất {info['best_epoch']}/{info['epochs_run']}, val macro-F1 "
                          f"{info['best_val_macro_f1']:.4f}, {info['train_time_s']:.0f} s", flush=True)
                model.eval()
                models[(task, input_kind, seed)] = {"model": model, "rr_mean": rr_mean, "rr_std": rr_std}
                rows.append({"task": task, "input": input_kind, "seed": seed, **info})
        val_wave = None
    frame = pd.DataFrame(rows)
    frame.attrs["history"] = pd.DataFrame(history)
    return models, frame


# --------------------------------------------------------------------------- metric
def confusion_by_record(y: np.ndarray, pred: np.ndarray, rec_index: np.ndarray, n_rec: int, n_classes: int) -> np.ndarray:
    """Confusion `(n_rec, K, K)`: hàng là nhãn thật, cột là dự đoán."""
    idx = (rec_index * n_classes + y) * n_classes + pred
    return np.bincount(idx, minlength=n_rec * n_classes * n_classes).reshape(n_rec, n_classes, n_classes)


def scores_from_confusion(c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(precision/+P, recall/Se, F1)` theo lớp trên trục cuối; mẫu số 0 cho giá trị 0."""
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(np.float64)
    pred_tot, true_tot = c.sum(axis=-2).astype(np.float64), c.sum(axis=-1).astype(np.float64)
    return tp / np.maximum(pred_tot, 1), tp / np.maximum(true_tot, 1), 2 * tp / np.maximum(pred_tot + true_tot, 1)


def group_slices(noises: list[str], snrs: list[float]) -> list[tuple[str, str, tuple]]:
    """Các nhóm gộp trên trục (noise, snr): tổng, từng SNR, từng loại nhiễu, từng tổ hợp."""
    out: list[tuple[str, str, tuple]] = [(ALL, ALL, (slice(None), slice(None)))]
    out += [(ALL, f"{s:g}", (slice(None), [j])) for j, s in enumerate(snrs)]
    out += [(n, ALL, ([i], slice(None))) for i, n in enumerate(noises)]
    out += [(n, f"{s:g}", ([i], [j])) for i, n in enumerate(noises) for j, s in enumerate(snrs)]
    return out


def _group_counts(c: np.ndarray, sel: tuple) -> np.ndarray:
    """Từ `(seed, noise, snr, rec, K, K)` gộp nhóm thành `(seed, rec, K, K)`."""
    return c[:, sel[0]][:, :, sel[1]].sum(axis=(1, 2))


def metric_rows(counts: dict[tuple[str, str], np.ndarray], seeds: dict[tuple[str, str], list[int]], tasks: dict[str, list[str]],
                noises: list[str], snrs: list[float], branch: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metric dạng dài và confusion gộp theo seed cho mọi nhóm."""
    rows, conf = [], []
    for (task, inp), c in counts.items():
        classes = tasks[task]
        for noise, snr, sel in group_slices(noises, snrs):
            tot = _group_counts(c, sel).sum(axis=1)  # (seed, K, K)
            p, r, f = scores_from_confusion(tot)
            for s, seed in enumerate(seeds[(task, inp)]):
                base = {"branch": branch, "task": task, "input": inp, "seed": seed, "noise": noise, "snr": snr}
                rows.append({**base, "metric": "macro_f1", "class": ALL, "value": float(f[s].mean())})
                for k, cl in enumerate(classes):
                    rows += [{**base, "metric": "precision", "class": cl, "value": float(p[s, k])},
                             {**base, "metric": "recall", "class": cl, "value": float(r[s, k])},
                             {**base, "metric": "f1", "class": cl, "value": float(f[s, k])},
                             {**base, "metric": "support", "class": cl, "value": float(tot[s, k].sum())}]
                    conf += [{**base, "true": cl, "pred": cl2, "count": int(tot[s, k, m])} for m, cl2 in enumerate(classes)]
    return pd.DataFrame(rows), pd.DataFrame(conf)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Trung bình và độ lệch chuẩn (ddof=1) giữa các seed."""
    keys = ["branch", "task", "input", "noise", "snr", "metric", "class"]
    g = metrics.groupby(keys, sort=False)["value"]
    return g.agg(mean="mean", std="std", n_seeds="count").reset_index().fillna({"std": 0.0})


def bootstrap_weights(n_rec: int, n_boot: int, seed: int) -> np.ndarray:
    """Trọng số `(n_boot, n_rec)`: số lần mỗi bản ghi được rút."""
    return np.random.default_rng(seed).multinomial(n_rec, np.full(n_rec, 1.0 / n_rec), size=n_boot)


def boot_scores(group: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`group (seed, rec, K, K)` -> `(macro-F1 (boot,), F1 (boot, K))`, tính cho từng seed rồi lấy trung bình."""
    tot = np.einsum("br,srij->bsij", weights, group, optimize=True)
    _, _, f = scores_from_confusion(tot)
    return f.mean(axis=(1, 2)), f.mean(axis=1)


def _ci(values: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def bootstrap_tables(counts: dict[tuple[str, str], np.ndarray], tasks: dict[str, list[str]], noises: list[str], snrs: list[float],
                     weights: np.ndarray, branch: str, pairs: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Khoảng 95 % theo bản ghi cho macro-F1, F1 từng lớp, và hiệu B - A cùng trọng số (ghép cặp)."""
    ci_rows, diff_rows = [], []
    for noise, snr, sel in group_slices(noises, snrs):
        for task, classes in tasks.items():
            res = {}
            for inp in {i for t, i in counts if t == task}:
                group = _group_counts(counts[(task, inp)], sel)
                res[inp] = boot_scores(group, weights)
                _, _, f = scores_from_confusion(group.sum(axis=1))
                base = {"branch": branch, "task": task, "input": inp, "noise": noise, "snr": snr}
                ci_rows.append({**base, "metric": "macro_f1", "class": ALL, "point": float(f.mean()),
                                **dict(zip(("lo", "hi"), _ci(res[inp][0])))})
                ci_rows += [{**base, "metric": "f1", "class": c, "point": float(f[:, k].mean()),
                             **dict(zip(("lo", "hi"), _ci(res[inp][1][:, k])))} for k, c in enumerate(classes)]
            for a, b in pairs:
                if a not in res or b not in res:
                    continue
                base = {"branch": branch, "task": task, "a": a, "b": b, "noise": noise, "snr": snr}
                d = res[b][0] - res[a][0]
                diff_rows.append({**base, "metric": "macro_f1", "class": ALL, "mean": float(d.mean()),
                                  **dict(zip(("lo", "hi"), _ci(d)))})
                for k, c in enumerate(classes):
                    d = res[b][1][:, k] - res[a][1][:, k]
                    diff_rows.append({**base, "metric": "f1", "class": c, "mean": float(d.mean()),
                                      **dict(zip(("lo", "hi"), _ci(d)))})
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)


def too_good(summary: pd.DataFrame, macro_limit: float, f1s_limit: float) -> list[str]:
    """Cảnh báo "quá đẹp" trên mọi nhóm (trừ baseline), dựa trên trung bình seed."""
    s = summary[summary.input != BASELINE]
    out = [f"{r.task}/{r.input}/{r.noise}/{r.snr}: macro-F1 {r.mean:.4f} > {macro_limit}"
           for r in s[(s.metric == "macro_f1") & (s["mean"] > macro_limit)].itertuples()]
    out += [f"{r.task}/{r.input}/{r.noise}/{r.snr}: F1 S {r.mean:.4f} > {f1s_limit}"
            for r in s[(s.metric == "f1") & (s["class"] == "S") & (s["mean"] > f1s_limit)].itertuples()]
    return out


# --------------------------------------------------------------------------- đánh giá DS2
def evaluate_test(data: Dataset4Data, table: dict[str, np.ndarray], store: BeatStore, models: dict[tuple, dict],
                  cfg: dict[str, Any], device: torch.device, record_ids: np.ndarray, use_cache: bool,
                  progress: Path | None = None) -> dict[tuple[str, str], np.ndarray]:
    """Duyệt mọi tổ hợp (loại nhiễu x SNR) của `test_chunks`, trả về confusion `(seed, noise, snr, rec, K, K)` theo (task, input).

    Chỉ gọi sau khi mọi mô hình đã huấn luyện xong. RR-only và baseline không phụ thuộc nhiễu nên chỉ dự đoán một lần.
    `progress`: file ghi số đếm sau mỗi tổ hợp; có sẵn thì bỏ qua các tổ hợp đã xong (nối tiếp khi bị ngắt).
    """
    noises, snrs = list(data.noise_types), [float(s) for s in data.snr_eval]
    seeds = [int(s) for s in cfg["train"]["seeds"]]
    rec_index = np.searchsorted(record_ids, table["record"])
    eval_bs = int(cfg["train"]["eval_batch_size"])
    n_rec = len(record_ids)
    task_info = {t: task_mask(table["y"], c) for t, c in cfg["tasks"].items()}
    counts: dict[tuple[str, str], np.ndarray] = {}
    for task, classes in cfg["tasks"].items():
        k = len(classes)
        mask, y = task_info[task]
        for inp in cfg["inputs"]:
            counts[(task, inp)] = np.zeros((len(seeds), len(noises), len(snrs), n_rec, k, k), dtype=np.int64)
            if inp == "rr_only":
                for s, seed in enumerate(seeds):
                    m = models[(task, inp, seed)]
                    rr = (table["rr"][mask] - m["rr_mean"]) / m["rr_std"]
                    pred = predict_labels(m["model"], (None, rr), device, eval_bs)
                    counts[(task, inp)][s, :, :] = confusion_by_record(y, pred, rec_index[mask], n_rec, k)
        base = np.zeros((1, len(noises), len(snrs), n_rec, k, k), dtype=np.int64)
        base[:] = confusion_by_record(y, np.zeros(len(y), dtype=np.int64), rec_index[mask], n_rec, k)
        counts[(task, BASELINE)] = base

    t0 = time.perf_counter()
    done = 0
    finished = np.zeros((len(noises), len(snrs)), dtype=bool)
    if progress is not None and progress.exists():
        with np.load(progress) as z:
            finished = z["finished"]
            for (task, inp), c in counts.items():
                c[:] = z[f"{task}__{inp}"]
    chunks = data.test_chunks()
    for ti, noise in enumerate(noises):
        for si, snr in enumerate(snrs):
            chunk = next(chunks)
            done += 1
            if finished[ti, si]:
                continue
            if str(chunk.noise_type[0]) != noise or float(chunk.snr[0]) != snr:
                raise RuntimeError("Thứ tự tổ hợp test không khớp.")
            if use_cache:
                name = f"test_{noise}_{snr:g}"
                store.cached(name, len(table["y"]), lambda: filtered_beats_with_quality(store, chunk, table, name))
                beats = np.load(store.path(name), mmap_mode="r")
            else:
                beats = store.cut(chunk.noisy, table["seg"], table["rel"])
            del chunk
            for task, (mask, y) in task_info.items():
                k = len(cfg["tasks"][task])
                wave = np.array(beats[np.flatnonzero(mask)])
                for inp in cfg["inputs"]:
                    if inp == "rr_only":
                        continue
                    for s, seed in enumerate(seeds):
                        m = models[(task, inp, seed)]
                        rr = (table["rr"][mask] - m["rr_mean"]) / m["rr_std"] if inp == "waveform_rr" else None
                        pred = predict_labels(m["model"], (wave, rr), device, eval_bs)
                        counts[(task, inp)][s, ti, si] = confusion_by_record(y, pred, rec_index[mask], n_rec, k)
            finished[ti, si] = True
            if progress is not None:
                tmp = progress.with_name(progress.name + ".tmp.npz")
                np.savez(tmp, finished=finished, **{f"{t}__{i}": c for (t, i), c in counts.items()})
                tmp.replace(progress)
            print(f"Test {done}/{len(noises) * len(snrs)} ({noise}, {snr:g} dB): {time.perf_counter() - t0:.0f} s", flush=True)
    return counts


def filtered_beats_with_quality(store: BeatStore, chunk: Any, table: dict[str, np.ndarray], name: str) -> np.ndarray:
    """Lọc một tổ hợp test, ghi chất lượng tín hiệu theo đoạn (RMSE mV, SNR vào/ra) rồi cắt nhịp.

    Tín hiệu sạch chỉ dùng để đo chất lượng, không đi vào bộ lọc hay bộ phân loại.
    """
    from src.utils.metrics import rmse, snr_db

    out = store.transform(chunk.noisy)
    store.dir.mkdir(parents=True, exist_ok=True)
    tmp = store.dir / f"{name}_quality.tmp.npz"
    np.savez(tmp, rmse_noisy=rmse(chunk.clean, chunk.noisy), rmse_out=rmse(chunk.clean, out),
             snr_in=snr_db(chunk.clean, chunk.noisy), snr_out=snr_db(chunk.clean, out))
    tmp.replace(store.dir / f"{name}_quality.npz")
    return cut_beats(out, table["seg"], table["rel"], store.before, store.after)


def signal_quality(store: BeatStore, noises: list[str], snrs: list[float]) -> pd.DataFrame:
    """Gộp chất lượng tín hiệu đã ghi theo tổ hợp (trung bình trên các đoạn test); thiếu file thì bỏ qua tổ hợp."""
    rows = []
    for n in noises:
        for v in snrs:
            path = store.dir / f"test_{n}_{v:g}_quality.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                imp = z["snr_out"] - z["snr_in"]
                rows.append({"noise": n, "snr": f"{v:g}", "n_segments": len(imp), "rmse_noisy_mv": float(z["rmse_noisy"].mean()),
                             "rmse_filtered_mv": float(z["rmse_out"].mean()), "snr_in_db": float(z["snr_in"].mean()),
                             "snr_out_db": float(z["snr_out"].mean()), "snr_imp_db_mean": float(imp.mean()),
                             "snr_imp_db_median": float(np.median(imp)), "frac_worse": float((imp < 0).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- báo cáo
def _ms(s: pd.DataFrame, task: str, inp: str, noise: str, snr: str, metric: str, cls: str) -> str:
    r = s[(s.task == task) & (s.input == inp) & (s.noise == noise) & (s.snr == snr) & (s.metric == metric) & (s["class"] == cls)]
    return f"{r['mean'].iloc[0]:.3f} ± {r['std'].iloc[0]:.3f}" if len(r) else "n/a"


def _metric_list(task_classes: list[str]) -> list[tuple[str, str, str]]:
    out = [("macro_f1", ALL, "macro-F1")]
    for c in task_classes:
        out.append(("f1", c, f"F1 {c}"))
    for c in task_classes:
        if c != "N":
            out += [("recall", c, f"Se {c}"), ("precision", c, f"+P {c}")]
    return out


def plot_all(summary: pd.DataFrame, conf: pd.DataFrame, cfg: dict[str, Any], noises: list[str], out_dir: Path) -> None:
    """Đường metric theo SNR (mỗi loại nhiễu một panel) và confusion gộp, PNG 300 dpi."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    panels = [*noises, ALL]
    for task, classes in cfg["tasks"].items():
        for metric, cls, label in _metric_list(classes):
            fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.1), sharey=True, squeeze=False)
            for ax, n in zip(axes[0], panels):
                for inp, (fmt, color) in INPUT_STYLE.items():
                    r = summary[(summary.task == task) & (summary.input == inp) & (summary.noise == n) & (summary.metric == metric)
                                & (summary["class"] == cls) & (summary.snr != ALL)].copy()
                    if r.empty:
                        continue
                    r["x"] = r.snr.astype(float)
                    r = r.sort_values("x")
                    ax.errorbar(r.x, r["mean"], yerr=r["std"], fmt=fmt, color=color, capsize=2, markersize=3, label=inp)
                ax.set_title("gộp" if n == ALL else n)
                ax.set_xlabel("SNR (dB)")
                ax.grid(alpha=0.3)
            axes[0][0].set_ylabel(label)
            axes[0][0].legend(fontsize=7)
            fig.suptitle(f"Bài toán {'/'.join(classes)}, test DS2", fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / f"{task}_{metric}_{cls}_vs_snr.png", dpi=300)
            plt.close(fig)
        sub = conf[(conf.task == task) & (conf.noise == ALL) & (conf.snr == ALL)]
        inputs = [i for i in INPUT_STYLE if i in set(sub.input)]
        fig, axes = plt.subplots(1, len(inputs), figsize=(3 * len(inputs), 3), squeeze=False)
        for ax, inp in zip(axes[0], inputs):
            m = sub[sub.input == inp].groupby(["true", "pred"])["count"].mean().unstack().reindex(index=classes, columns=classes)
            mat = m.to_numpy()
            ax.imshow(mat / np.maximum(mat.sum(axis=1, keepdims=True), 1), vmin=0, vmax=1, cmap="Blues")
            for (i, j), v in np.ndenumerate(mat):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
            ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes, yticklabels=classes, title=inp,
                   xlabel="Dự đoán", ylabel="Thật")
        fig.tight_layout()
        fig.savefig(out_dir / f"{task}_confusion_pooled.png", dpi=300)
        plt.close(fig)


def preliminary_comparison(cfg: dict[str, Any], counts: dict[tuple[str, str], np.ndarray], noises: list[str], snrs: list[float]) -> str:
    """Đối chiếu N/S với sơ bộ: DS2 trên tập con cùng SNR/loại nhiễu với sơ bộ, và toàn bộ lưới.

    `eval.preliminary_summary: null`, hoặc lưới SNR/loại nhiễu không giao với sơ bộ: không đối chiếu (tránh cột toàn 0).
    """
    n_combo = len(noises) * len(snrs)
    if not cfg["eval"].get("preliminary_summary"):
        return "Không đối chiếu với sơ bộ (`eval.preliminary_summary: null`).\n"
    path = resolve_path(cfg["eval"]["preliminary_summary"])
    if not path.exists() or "NS" not in cfg["tasks"]:
        return "Không có file sơ bộ để đối chiếu.\n"
    sn = [j for j, s in enumerate(snrs) if s in {float(v) for v in cfg["eval"]["preliminary_snr"]}]
    no = [i for i, n in enumerate(noises) if n in set(cfg["eval"]["preliminary_noise"])]
    if not sn or not no:
        return "Lưới SNR/loại nhiễu không giao với thí nghiệm sơ bộ, không đối chiếu.\n"
    old = pd.read_csv(path, dtype={"snr": str, "fold": str})
    old = old[(old.fold == ALL) & (old.noise == ALL) & (old.snr == ALL)]
    pick = {"waveform": "khong_loc", "waveform_rr": "khong_loc_rr", "rr_only": "chi_rr", BASELINE: "toan_N"}

    def old_val(branch: str, metric: str, cls: str) -> str:
        r = old[(old.branch == branch) & (old.metric == metric) & (old["class"] == cls)]
        return f"{r['mean'].iloc[0]:.3f} ± {r['std'].iloc[0]:.3f}" if len(r) else "n/a"

    def new_val(c: np.ndarray, sel: tuple, k: int | None) -> str:
        _, _, f = scores_from_confusion(_group_counts(c, sel).sum(axis=1))
        v = f.mean(axis=1) if k is None else f[:, k]
        return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"

    rows = []
    for inp, branch in pick.items():
        if ("NS", inp) not in counts:
            continue
        c = counts[("NS", inp)]
        rows.append([inp, old_val(branch, "macro_f1", ALL), new_val(c, (no, sn), None), new_val(c, (slice(None), slice(None)), None),
                     old_val(branch, "f1", "S"), new_val(c, (no, sn), 1), new_val(c, (slice(None), slice(None)), 1)])
    return _table(["đầu vào", "macro-F1 sơ bộ", "macro-F1 DS2 (cùng SNR, nhiễu)", f"macro-F1 DS2 ({n_combo} tổ hợp)",
                   "F1 S sơ bộ", "F1 S DS2 (cùng SNR, nhiễu)", f"F1 S DS2 ({n_combo} tổ hợp)"], rows)


def write_report(out_dir: Path, ctx: dict[str, Any]) -> None:
    """Ghi summary.md."""
    cfg, s, noises, snrs = ctx["cfg"], ctx["summary"], ctx["noises"], ctx["snrs"]
    n_combo = len(noises) * len(snrs)
    lines = [f"# CNN-1D trên inter-patient DS1/DS2, nhánh `{ctx['branch']}`\n",
             f"Test: DS2, tín hiệu từ `Dataset4Data.test_chunks()`, {len(snrs)} SNR x {len(noises)} loại nhiễu. Chưa phải C2 đầy đủ.\n"]
    if ctx.get("protocol"):
        lines += [ctx["protocol"], ""]
    if ctx["warnings"]:
        lines += ["## CẢNH BÁO: kết quả quá đẹp, phải kiểm tra rò rỉ trước khi báo cáo\n", *[f"- {w}" for w in ctx["warnings"]], ""]
    lines += ["## Số nhịp theo phần x lớp (ghi rõ phần bị bỏ)\n", _table(list(ctx["acc_part"].columns),
              [[str(v) for v in r] for r in ctx["acc_part"].itertuples(index=False)]),
              "`outside_segments`: phần dư cuối bản ghi. `edge_dropped`: trong đoạn nhưng cửa sổ thiếu mẫu. "
              "Lớp ngoài bài toán không được phân loại: N/S loại V, F, Q; N/S/V loại F, Q.\n"]
    lines += ["## Bản ghi DS2 thiếu lớp\n", _table(["lớp", "bản ghi không có nhịp giữ lại", "bản ghi có"], ctx["missing"])]
    for task, classes in cfg["tasks"].items():
        lines += [f"## Bài toán {'/'.join(classes)}: gộp {n_combo} tổ hợp (trung bình ± độ lệch chuẩn giữa seed)\n"]
        metrics = _metric_list(classes)
        lines.append(_table(["đầu vào", *[m[2] for m in metrics]],
                            [[i, *[_ms(s, task, i, ALL, ALL, m, c) for m, c, _ in metrics]] for i in INPUT_STYLE]))
        ci = ctx["ci"]
        rows = []
        for i in INPUT_STYLE:
            cell = []
            for m, c in [("macro_f1", ALL), *[("f1", k) for k in classes if k != "N"]]:
                r = ci[(ci.task == task) & (ci.input == i) & (ci.noise == ALL) & (ci.snr == ALL) & (ci.metric == m) & (ci["class"] == c)]
                cell.append(f"{r.point.iloc[0]:.3f} [{r.lo.iloc[0]:.3f}, {r.hi.iloc[0]:.3f}]" if len(r) else "n/a")
            rows.append([i, *cell])
        lines += [f"Bootstrap {ctx['n_boot']} lần theo bản ghi DS2, 95 %:\n",
                  _table(["đầu vào", "macro-F1", *[f"F1 {k}" for k in classes if k != "N"]], rows)]
        for inp in ("waveform", "waveform_rr"):
            for metric, cls, label in metrics:
                rows = [[f"{v:g}", *[_ms(s, task, inp, n, f"{v:g}", metric, cls) for n in noises], _ms(s, task, inp, ALL, f"{v:g}", metric, cls)]
                        for v in snrs]
                rows.append(["gộp", *[_ms(s, task, inp, n, ALL, metric, cls) for n in noises], _ms(s, task, inp, ALL, ALL, metric, cls)])
                lines += [f"### {'/'.join(classes)}, `{inp}`, {label} theo SNR x loại nhiễu\n", _table(["SNR", *noises, "gộp"], rows)]
        conf = ctx["conf"]
        sub = conf[(conf.task == task) & (conf.noise == ALL) & (conf.snr == ALL)]
        rows = [[r.input, str(r.seed), r.true, r.pred, str(r.count)] for r in sub.itertuples()]
        lines += [f"### Confusion gộp {n_combo} tổ hợp, {'/'.join(classes)}\n", _table(["đầu vào", "seed", "thật", "dự đoán", "số mẫu"], rows)]
    d = ctx["diff"]
    d0 = d[(d.noise == ALL) & (d.snr == ALL)]
    lines += [f"## Hiệu ghép cặp B - A, gộp {n_combo} tổ hợp (bootstrap theo bản ghi, 95 %)\n",
              _table(["bài toán", "B - A", "metric", "lớp", "hiệu"],
                     [[r.task, f"{r.b} - {r.a}", r.metric, r.cls, f"{r.mean:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"]
                      for r in d0.rename(columns={"class": "cls"}).itertuples()])]
    lines += [f"## Theo bản ghi DS2 (F1 từ số đếm trung bình giữa seed, gộp {n_combo} tổ hợp)\n",
              _table(list(ctx["by_record"].columns), [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]
                                                       for r in ctx["by_record"].itertuples(index=False)])]
    lines += [f"## Bỏ bản ghi {ctx['exclude']} khỏi phần gộp\n", _table(["bài toán", "đầu vào", "macro-F1", "F1 S"], ctx["excl_rows"])]
    if ctx.get("comparison"):
        lines += [ctx["comparison"], ""]
    lines += ["## Đối chiếu thí nghiệm sơ bộ (N/S, `results/quick_ns_ds1_full`)\n", ctx["prelim"],
              "Sơ bộ: 15 bản ghi Dataset I, k-fold theo bản ghi, nhiễu không tách theo thời gian, 7 đặc trưng RR với average RR "
              "toàn bản ghi. Ở đây: DS1/DS2, nhiễu tách theo thời gian, 8 đặc trưng RR (thêm pre/local), average RR lũy tiến, SNR "
              f"train {ctx['snr_train']}. Hai bên khác dữ liệu nên chỉ để đối chiếu xu hướng.\n"]
    lines += ["## Thời gian\n", *[f"- {k}: {v:.0f} s" for k, v in ctx["times"].items()], "", "## Hạn chế\n", *[f"- {x.format(n_combo=n_combo)}" for x in LIMITATIONS], ""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def by_record_table(counts: dict[tuple[str, str], np.ndarray], tasks: dict[str, list[str]], inputs: list[str],
                    record_ids: np.ndarray, kept: np.ndarray) -> pd.DataFrame:
    """Số nhịp giữ lại và F1 từng lớp dương theo bản ghi; `nan` khi bản ghi không có lớp đó."""
    rows = []
    for i, r in enumerate(record_ids):
        row: dict[str, Any] = {"record": int(r), **{c: int(kept[i, k]) for k, c in enumerate(AAMI_CLASSES)}}
        for task, classes in tasks.items():
            for inp in inputs:
                c = counts[(task, inp)].sum(axis=(1, 2))[:, i].mean(axis=0)
                _, _, f = scores_from_confusion(c)
                for k, cl in enumerate(classes):
                    if cl != "N":
                        row[f"{task}_{inp}_F1{cl}"] = float(f[k]) if c[k].sum() > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def compare_with_nofilter(cfg: dict[str, Any], counts: dict[tuple[str, str], np.ndarray], base_results: Path, out_dir: Path,
                          noises: list[str], snrs: list[float], record_ids: np.ndarray,
                          branch: str = "mp_ecgnet") -> pd.DataFrame | None:
    """Hiệu lọc - không lọc, ghép cặp theo bản ghi, trên mọi bản ghi và khi bỏ `sensitivity_exclude_records`.

    `point`: hiệu trung bình seed trên số đếm thật; `lo`/`hi`: khoảng bootstrap 95 % theo bản ghi (cùng trọng số cho
    hai nhánh). RR-only và baseline không phụ thuộc tín hiệu nên không so. Cột `filter` của CSV = `branch`.
    """
    path = base_results / "counts.npz"
    if not path.exists():
        print(f"Chưa có {path}, bỏ qua so sánh với nhánh không lọc.", flush=True)
        return None
    with np.load(path) as z:
        if not np.array_equal(z["record_ids"], record_ids):
            raise RuntimeError(f"{path}: danh sách bản ghi khác nhánh lọc, không ghép cặp được. Dừng.")
        if "noises" in z.files and (list(z["noises"]) != list(noises) or [float(v) for v in z["snrs"]] != list(snrs)):
            raise RuntimeError(f"{path}: lưới loại nhiễu x SNR khác nhánh lọc, không ghép cặp được. Dừng.")
        base = {tuple(k.split("__")): z[k] for k in z.files if "__" in k}
    exclude = [int(v) for v in cfg["eval"]["sensitivity_exclude_records"]]
    subsets = {"all": np.ones(len(record_ids), dtype=bool),
               "excl_" + "_".join(map(str, exclude)): ~np.isin(record_ids, exclude)}
    n_boot, seed = int(cfg["eval"]["bootstrap_samples"]), int(cfg["eval"]["bootstrap_seed"])
    rows = []
    for subset, keep in subsets.items():
        weights = bootstrap_weights(int(keep.sum()), n_boot, seed)
        for noise, snr, sel in group_slices(noises, snrs):
            for (task, inp), c in counts.items():
                if inp in (BASELINE, "rr_only") or (task, inp) not in base:
                    continue
                ga, gb = _group_counts(base[(task, inp)][:, :, :, keep], sel), _group_counts(c[:, :, :, keep], sel)
                fa_m, fa = boot_scores(ga, weights)
                fb_m, fb = boot_scores(gb, weights)
                _, _, pa = scores_from_confusion(ga.sum(axis=1))
                _, _, pb = scores_from_confusion(gb.sum(axis=1))
                row = {"subset": subset, "task": task, "input": inp, "noise": noise, "snr": snr}
                d = fb_m - fa_m
                rows.append({**row, "metric": "macro_f1", "class": ALL, "nofilter": float(pa.mean()), "filtered": float(pb.mean()),
                             "point": float(pb.mean() - pa.mean()), **dict(zip(("lo", "hi"), _ci(d)))})
                for k, cl in enumerate(cfg["tasks"][task]):
                    d = fb[:, k] - fa[:, k]
                    rows.append({**row, "metric": "f1", "class": cl, "nofilter": float(pa[:, k].mean()),
                                 "filtered": float(pb[:, k].mean()), "point": float(pb[:, k].mean() - pa[:, k].mean()),
                                 **dict(zip(("lo", "hi"), _ci(d)))})
    frame = pd.DataFrame(rows)
    frame.assign(filter=branch).to_csv(out_dir / "filter_minus_nofilter.csv", index=False)
    return frame


def comparison_markdown(cmp: pd.DataFrame, cfg: dict[str, Any], noises: list[str], snrs: list[float], quality: pd.DataFrame) -> str:
    """Bảng hiệu lọc - không lọc theo SNR x loại nhiễu và chất lượng tín hiệu, cho summary.md."""
    lines = ["## So sánh lọc - không lọc (cùng nhịp, cùng nhiễu; bootstrap ghép cặp theo bản ghi, 95 %)\n",
             "Ô: hiệu điểm [khoảng bootstrap]. Dương = lọc tốt hơn. RR-only không so vì không dùng tín hiệu.\n"]
    for subset in cmp.subset.unique():
        c = cmp[cmp.subset == subset]
        pooled = c[(c.noise == ALL) & (c.snr == ALL)]
        lines.append(f"### Tập bản ghi `{subset}`, gộp {len(noises) * len(snrs)} tổ hợp\n")
        rows = [[r["task"], r["input"], "macro-F1" if r["metric"] == "macro_f1" else f"F1 {r['class']}", f"{r['nofilter']:.3f}",
                 f"{r['filtered']:.3f}", f"{r['point']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"] for _, r in pooled.iterrows()]
        lines.append(_table(["bài toán", "đầu vào", "metric", "không lọc", "có lọc", "hiệu"], rows))
        if subset != "all":
            continue
        for task, classes in cfg["tasks"].items():
            for inp in ("waveform", "waveform_rr"):
                for metric, cls in [("macro_f1", ALL), *[("f1", k) for k in classes if k != "N"]]:
                    def cell(n: str, v: str) -> str:
                        r = c[(c.task == task) & (c.input == inp) & (c.noise == n) & (c.snr == v) & (c.metric == metric)
                              & (c["class"] == cls)]
                        return f"{r.point.iloc[0]:+.3f} [{r.lo.iloc[0]:+.3f}, {r.hi.iloc[0]:+.3f}]" if len(r) else "n/a"
                    rows = [[f"{v:g}", *[cell(n, f"{v:g}") for n in noises], cell(ALL, f"{v:g}")] for v in snrs]
                    label = "macro-F1" if metric == "macro_f1" else f"F1 {cls}"
                    lines += [f"#### {'/'.join(classes)}, `{inp}`, hiệu {label}\n", _table(["SNR", *noises, "gộp"], rows)]
    if len(quality):
        lines += ["## Chất lượng tín hiệu trên chính các đoạn test đã lọc (trung bình theo đoạn)\n",
                  _table(list(quality.columns), [[f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]
                                                 for r in quality.itertuples(index=False)])]
    return "\n".join(lines)


def plot_comparison(base_summary: Path, summary: pd.DataFrame, cfg: dict[str, Any], noises: list[str], out_dir: Path,
                    branch: str = "mp_ecgnet") -> None:
    """Đường metric theo SNR: không lọc (nét đứt) và có lọc (nét liền) cho hai đầu vào có dạng sóng, cộng RR-only.

    `branch`: tên nhánh có lọc trong cột `branch` của `summary` (xem `filter_label`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = pd.read_csv(base_summary, dtype={"snr": str})
    both = pd.concat([base, summary.astype({"snr": str})], ignore_index=True)
    panels = [*noises, ALL]
    style = {("khong_loc", "waveform"): ("o--", "tab:red"), (branch, "waveform"): ("o-", "tab:red"),
             ("khong_loc", "waveform_rr"): ("s--", "tab:blue"), (branch, "waveform_rr"): ("s-", "tab:blue"),
             ("khong_loc", "rr_only"): (":", "black")}
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, classes in cfg["tasks"].items():
        for metric, cls in [("macro_f1", ALL), *[("f1", k) for k in classes if k != "N"]]:
            fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.1), sharey=True, squeeze=False)
            for ax, n in zip(axes[0], panels):
                for (br, inp), (fmt, color) in style.items():
                    r = both[(both.branch == br) & (both.task == task) & (both.input == inp) & (both.noise == n)
                             & (both.metric == metric) & (both["class"] == cls) & (both.snr != ALL)].copy()
                    if r.empty:
                        continue
                    r["x"] = r.snr.astype(float)
                    r = r.sort_values("x")
                    ax.errorbar(r.x, r["mean"], yerr=r["std"], fmt=fmt, color=color, capsize=2, markersize=3, label=f"{br}/{inp}")
                ax.set_title("gộp" if n == ALL else n)
                ax.set_xlabel("SNR (dB)")
                ax.grid(alpha=0.3)
            axes[0][0].set_ylabel("macro-F1" if metric == "macro_f1" else f"F1 {cls}")
            axes[0][0].legend(fontsize=6)
            fig.suptitle(f"Bài toán {'/'.join(classes)}, DS2: nét liền = lọc {FILTER_DISPLAY.get(branch, branch)}, nét đứt = không lọc", fontsize=10)
            fig.tight_layout()
            fig.savefig(out_dir / f"compare_{task}_{metric}_{cls}_vs_snr.png", dpi=300)
            plt.close(fig)


# --------------------------------------------------------------------------- chạy
def load_cfg(path: str, overrides: list[str], debug: bool) -> dict[str, Any]:
    """Đọc config. Debug thu nhỏ seed, epoch, số lần nhiễu và thêm hậu tố vào mọi thư mục đầu ra."""
    cfg = load_experiment_config(path, overrides, debug=False)
    cfg["_debug"] = bool(debug)
    if debug:
        d = cfg["debug"]
        cfg["train"].update(max_epochs=d["max_epochs"], device=d["device"], seeds=d["seeds"])
        cfg["filter"]["device"] = d["device"]
        cfg["noise_train"]["realizations"] = d["realizations"]
        cfg["eval"]["bootstrap_samples"] = d["bootstrap_samples"]
        cfg["paths"] = {k: v + d["suffix"] for k, v in cfg["paths"].items()}
    return cfg


def run(cfg: dict[str, Any]) -> None:
    """Dữ liệu -> huấn luyện theo DS1_val -> một lượt đánh giá DS2 -> báo cáo."""
    times: dict[str, float] = {}
    t0 = time.perf_counter()
    dcfg = load_experiment_config(cfg["denoise_config"], [], debug=False)
    if dcfg["dataset"]["normalization"] != "noisy_ref":
        raise ValueError("Thí nghiệm cần config khử nhiễu noisy_ref.")
    if cfg["_debug"]:
        dcfg["_debug"] = True
        dcfg.setdefault("debug", {})["max_segments"] = int(cfg["debug"]["max_segments"])
    mitdb_dir, _, fs = data_dirs(dcfg)
    data = build_data(dcfg)
    if not isinstance(data, Dataset4Data):
        raise TypeError("Thí nghiệm này chỉ chạy trên Dataset IV.")
    splits = load_splits(dcfg["splits_config"])
    all_records = sorted({int(r) for r in data.segments.record})
    ann = load_all_annotations(mitdb_dir, all_records)
    before, after = int(cfg["beats"]["before"]), int(cfg["beats"]["after"])
    seg_len = data.segments.clean.shape[-1]
    tables, acc = {}, []
    for part in PARTS:
        rec, start = data.segments.record[data.split[part]], data.segments.start[data.split[part]]
        tables[part] = build_table(rec, start, ann, seg_len, before, after, fs, int(cfg["rr"]["local_window"]))
        acc.append(beat_accounting(part, rec, start, tables[part], ann, seg_len))
    check_tables(tables, splits.ds1_train, splits.ds1_val, splits.ds2, splits.paced)
    acc_df = pd.concat(acc, ignore_index=True)
    acc_part = acc_df.groupby(["part", "class"], sort=False)[["annotated", "outside_segments", "edge_dropped", "kept"]].sum().reset_index()
    print(acc_part.to_string(index=False), flush=True)

    fcfg = cfg["filter"]
    device = get_device(cfg["train"]["device"])
    if fcfg["enabled"]:
        if not fcfg["checkpoint"]:
            raise ValueError("filter.enabled = true cần filter.checkpoint.")
        transform: Any = NoisyRefFilter(fcfg["checkpoint"], fcfg["model"], get_device(fcfg["device"]), int(fcfg["batch_size"]),
                                        name=filter_label(fcfg))
        for k in ("snr_train", "noise_types", "noise_train_frac", "eval_seed"):
            if k in transform.trained_dataset and transform.trained_dataset[k] != dcfg["dataset"].get(k):
                print(f"CẢNH BÁO: bộ lọc huấn luyện với dataset.{k} = {transform.trained_dataset[k]}, "
                      f"thí nghiệm này dùng {dcfg['dataset'].get(k)}.", flush=True)
        if transform.completed is False:
            print("CẢNH BÁO: checkpoint bộ lọc ghi completed = False (huấn luyện bị dừng theo giới hạn thời gian).", flush=True)
    else:
        transform = NoFilter()
    ds = dcfg["dataset"]
    protocol = (f"Nhiễu (từ `{cfg['denoise_config']}`): SNR train {_fmt_snr(ds['snr_train'])}, val "
                f"{_fmt_snr(ds.get('snr_val', ds['snr_train']))}, test {[float(v) for v in data.snr_eval]} dB; loại nhiễu "
                f"{list(data.noise_types)}. Nhánh `{transform.name}`, digest bộ lọc `{transform.digest}`.")
    print(protocol, flush=True)
    suffix = "_filtered" if fcfg["enabled"] else ""
    out_dir = resolve_path(cfg["paths"]["results_dir"] + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([dcfg["dataset"], cfg["beats"], cfg["noise_train"], len(data.split["train"]), len(data.split["val"]),
                                     len(data.split["test"]), transform.digest], sort_keys=True, default=str).encode()).hexdigest()[:12]
    store = BeatStore(resolve_path(cfg["paths"]["cache_dir"]) / f"{transform.digest}_{key}", transform, before, after,
                      resolve_path(cfg["cache"]["budget_dir"]), float(cfg["cache"]["max_gb"]),
                      cfg.get("_deadline"))
    run_key = hashlib.sha256(json.dumps([CKPT_FORMAT, key, cfg["tasks"], cfg["rr"], cfg["model"],
                                         {k: v for k, v in cfg["train"].items() if k not in ("seeds", "device")}],
                                        sort_keys=True, default=str).encode()).hexdigest()[:12]
    times["dựng dữ liệu, bảng nhịp"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    val_table = prepare_train_val(data, tables, store, int(cfg["noise_train"]["realizations"]), int(cfg["noise_train"]["seed"]))
    times["sinh nhịp train/val"] = time.perf_counter() - t0
    print(f"Cache {store.dir}: {_dir_bytes(store.dir) / 1024 ** 2:.0f} MB", flush=True)

    t0 = time.perf_counter()
    from src.denoising.train import _writer
    writer = _writer(resolve_path(cfg["paths"]["log_dir"] + suffix) / run_key)
    models, train_frame = train_all(cfg, tables, val_table, store, resolve_path(cfg["paths"]["checkpoints_dir"] + suffix) / run_key,
                                    device, writer)
    if writer is not None:
        writer.close()
    times["huấn luyện (tổng train_time_s của mọi mô hình, kể cả mô hình nạp lại)"] = float(train_frame["train_time_s"].sum())
    history = train_frame.attrs.pop("history")
    train_frame.to_csv(out_dir / "train_summary.csv", index=False)
    if len(history):
        history.to_csv(out_dir / "train_history.csv", index=False)

    t0 = time.perf_counter()
    test = tables["test"]
    ckpt_root = resolve_path(cfg["paths"]["checkpoints_dir"] + suffix) / run_key
    keep = data.split["test"]  # train/val đã nằm trong cache, giải phóng RAM trước khi duyệt test
    data.segments, data.split = data.segments.subset(keep), {"test": np.arange(len(keep))}
    gc.collect()
    torch.cuda.empty_cache()
    record_ids = np.unique(test["record"])
    counts = evaluate_test(data, test, store, models, cfg, device, record_ids, use_cache=bool(fcfg["enabled"]),
                           progress=ckpt_root / "test_progress.npz")
    times[f"đánh giá {len(data.noise_types) * len(data.snr_eval)} tổ hợp DS2"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    noises, snrs = list(data.noise_types), [float(s) for s in data.snr_eval]
    seeds_all = [int(s) for s in cfg["train"]["seeds"]]
    seed_map = {k: ([0] if k[1] == BASELINE else seeds_all) for k in counts}
    metrics, conf = metric_rows(counts, seed_map, cfg["tasks"], noises, snrs, transform.name)
    summary = summarize(metrics)
    weights = bootstrap_weights(len(record_ids), int(cfg["eval"]["bootstrap_samples"]), int(cfg["eval"]["bootstrap_seed"]))
    pairs = [("rr_only", "waveform_rr"), ("rr_only", "waveform"), ("waveform", "waveform_rr"), (BASELINE, "rr_only")]
    ci, diff = bootstrap_tables(counts, cfg["tasks"], noises, snrs, weights, transform.name, pairs)
    warnings = too_good(summary, float(cfg["eval"]["too_good_macro_f1"]), float(cfg["eval"]["too_good_f1_s"]))

    kept = np.zeros((len(record_ids), len(AAMI_CLASSES)), dtype=np.int64)
    np.add.at(kept, (np.searchsorted(record_ids, test["record"]), test["y"]), 1)
    by_record = by_record_table(counts, cfg["tasks"], list(cfg["inputs"]), record_ids, kept)
    missing = [[c, " ".join(str(int(r)) for r in record_ids[kept[:, k] == 0]) or "(không)", str(int((kept[:, k] > 0).sum()))]
               for k, c in enumerate(AAMI_CLASSES)]
    exclude = [int(v) for v in cfg["eval"]["sensitivity_exclude_records"]]
    keep_rec = ~np.isin(record_ids, exclude)
    excl_rows = []
    for (task, inp), c in counts.items():
        tot = c.sum(axis=(1, 2))[:, keep_rec].sum(axis=1)
        _, _, f = scores_from_confusion(tot)
        fm, fs_ = f.mean(axis=1), f[:, cfg["tasks"][task].index("S")]
        sd = lambda v: v.std(ddof=1) if len(v) > 1 else 0.0  # noqa: E731
        excl_rows.append([task, inp, f"{fm.mean():.3f} ± {sd(fm):.3f}", f"{fs_.mean():.3f} ± {sd(fs_):.3f}"])

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary.to_csv(out_dir / "metrics_summary.csv", index=False)
    conf.to_csv(out_dir / "confusion.csv", index=False)
    ci.to_csv(out_dir / "bootstrap_ci.csv", index=False)
    diff.to_csv(out_dir / "bootstrap_diff.csv", index=False)
    acc_df.to_csv(out_dir / "beat_accounting.csv", index=False)
    by_record.to_csv(out_dir / "by_record.csv", index=False)
    np.savez_compressed(out_dir / "counts.npz", record_ids=record_ids, noises=np.array(noises), snrs=np.array(snrs),
                        **{f"{t}__{i}": c for (t, i), c in counts.items()})
    comparison = ""
    if fcfg["enabled"]:
        base_dir = resolve_path(cfg["paths"]["results_dir"])
        cmp = compare_with_nofilter(cfg, counts, base_dir, out_dir, noises, snrs, record_ids, transform.name)
        quality = signal_quality(store, noises, snrs)
        quality.assign(filter=transform.name).to_csv(out_dir / "signal_quality.csv", index=False)
        if cmp is not None:
            comparison = comparison_markdown(cmp, cfg, noises, snrs, quality)
            plot_comparison(base_dir / "metrics_summary.csv", summary, cfg, noises, out_dir / "figures", transform.name)
    plot_all(summary, conf, cfg, noises, out_dir / "figures")
    times["metric, bootstrap, hình"] = time.perf_counter() - t0
    write_report(out_dir, {"cfg": cfg, "summary": summary, "noises": noises, "snrs": snrs, "branch": transform.name,
                           "warnings": warnings, "acc_part": acc_part, "missing": missing, "ci": ci, "conf": conf, "diff": diff,
                           "n_boot": int(cfg["eval"]["bootstrap_samples"]), "by_record": by_record, "exclude": exclude,
                           "excl_rows": excl_rows, "comparison": comparison, "prelim": preliminary_comparison(cfg, counts, noises, snrs), "times": times,
                           "snr_train": _fmt_snr(dcfg["dataset"]["snr_train"]), "protocol": protocol})
    if warnings:
        print("CẢNH BÁO kết quả quá đẹp, kiểm tra rò rỉ trước khi báo cáo:\n" + "\n".join(warnings), flush=True)
    print(json.dumps({k: round(v, 1) for k, v in times.items()}, ensure_ascii=False), flush=True)
    print(f"-> {out_dir}", flush=True)


def main() -> None:
    setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--set", nargs="*", default=[], help="override dạng a.b=value")
    parser.add_argument("--time-limit-hours", type=float, default=None,
                        help="không tạo cache mới sau mốc này; thoát mã 3, chạy lại để tiếp tục")
    args = parser.parse_args()
    cfg = load_cfg(args.config, args.set, args.debug)
    if args.time_limit_hours is not None:
        cfg["_deadline"] = time.time() + 3600.0 * args.time_limit_hours
    try:
        run(cfg)
    except TimeLimitReached as e:
        print(f"DỪNG THEO GIỚI HẠN THỜI GIAN: {e}", flush=True)
        raise SystemExit(3) from e


if __name__ == "__main__":
    main()
