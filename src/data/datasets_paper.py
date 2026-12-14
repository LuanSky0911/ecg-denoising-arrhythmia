"""Dataset I / II / III của bài báo MP-ECGNet (Huynh) cho khử nhiễu.

Dựng theo mục III của bài và giả định trong `docs/paper_details.md` (Q2, Q3, Q5):
- 15 bản ghi `paper_records` (configs/splits.yaml), kênh MLII chọn **theo tên**.
- Đoạn 1024 mẫu, mặc định không chồng lấp (hop = 1024) -> 15 x 634 = 9 510 đoạn
  (bài báo ghi 8 254; khác biệt chưa giải thích được, xem paper_details Q3).
- Chia ngẫu nhiên **theo đoạn** 95 % train / 5 % test (giống bài), rồi tách thêm
  `val_frac` của phần train làm validation cho early stopping.
- Nhiễu NSTDB kênh 0, lấy đoạn ở vị trí ngẫu nhiên trên **toàn bộ** bản ghi nhiễu
  (Dataset I/II không tách nhiễu theo thời gian, đúng bài gốc).
- Train: on-the-fly, mỗi epoch sinh lại nhiễu (loại nhiễu và SNR rút ngẫu nhiên cho từng đoạn).
- Val / test: tạo cố định bằng seed cho **mọi tổ hợp** loại nhiễu x SNR.

Dataset II chỉ khác ở danh sách SNR (-10..-1 dB) -> chỉ cần đổi config.

`dataset.split_level` (Dataset I/II):
- `segment` (mặc định, như trên): không đoạn sạch nào nằm ở hai tập.
- `sample` (giao thức 24000/2700/1400 theo con số GVHD, thứ tự chia/cộng nhiễu là GIẢ ĐỊNH,
  xem paper_details A5): mỗi đoạn được ghép với **mọi** SNR, mỗi tổ hợp một loại nhiễu và vị trí
  ngẫu nhiên, tạo một lần cố định; xáo trộn theo **mẫu** rồi chia. Một đoạn sạch có thể nằm ở cả
  train và test (rò rỉ theo đoạn), đo bằng `leakage_report()`.

Dataset III (`build_dataset3`, giả định paper_details Q1/Q3/Q5):
- Train 44 bản ghi, test 4 bản ghi (`splits.yaml: dataset3_test`, GIẢ ĐỊNH 111, 213, 222, 233).
- **Cả 2 kênh** của mỗi bản ghi, mỗi kênh là một mẫu đơn kênh độc lập; tên kênh đọc từ
  header và lưu theo từng đoạn (`CleanSegments.lead`).
- Kênh nhiễu NSTDB: kênh 0 cho MLII, kênh 1 cho kênh còn lại (chọn theo **tên**; bản ghi 114
  có MLII ở vị trí 1). Bản ghi 102/104 không có MLII -> theo vị trí trong header (V5 -> 0, V2 -> 1).
- Nhiễu **tách theo thời gian**: 70 % đầu cho train/val, 30 % cuối cho test.
- Val: tách ngẫu nhiên `val_frac` **theo đoạn** từ 44 bản ghi train (chỉ dùng cho early stopping).
- SNR train ~ U[-10, 10]; test cố định: mỗi đoạn x mỗi loại nhiễu x `eval_repeats`, SNR rút
  đều trong [-10, 10] với seed cố định (`snr_eval: {uniform: [-10, 10]}`).

Hai cách chuẩn hóa (min-max [0, 1] theo từng đoạn):
- `independent` (metric chính, khớp bài báo): sạch và nhiễu chuẩn hóa **độc lập**, mỗi
  tín hiệu dùng min/max của chính nó.
- `noisy_ref` (metric phụ, thực tế hơn): cả hai dùng min/max của **tín hiệu nhiễu**, nên
  có thể khôi phục thang mV từ đầu ra mô hình mà không cần biết tín hiệu sạch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.data.mitdb import read_lead
from src.data.noise import add_noise, load_noise, sample_noise, temporal_split

NORM_MODES: tuple[str, ...] = ("independent", "noisy_ref")
_EPS = 1e-8


# --------------------------------------------------------------------------- cắt đoạn
def segment_signal(x: np.ndarray, seg_len: int, hop: int | None = None) -> np.ndarray:
    """Cắt tín hiệu 1D thành các đoạn `(n, seg_len)`, bắt đầu từ mẫu 0, bỏ phần dư cuối.

    `hop = seg_len` (mặc định) là không chồng lấp; `hop < seg_len` là có chồng lấp.
    """
    hop = hop or seg_len
    if len(x) < seg_len:
        return np.empty((0, seg_len), dtype=x.dtype)
    n = 1 + (len(x) - seg_len) // hop
    idx = np.arange(seg_len)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


@dataclass
class CleanSegments:
    """Các đoạn ECG sạch (mV) cùng nguồn gốc của chúng."""

    clean: np.ndarray   # (N, L) mV
    record: np.ndarray  # (N,) số hiệu bản ghi
    start: np.ndarray   # (N,) chỉ số mẫu bắt đầu trong bản ghi
    lead: np.ndarray | None = None      # (N,) tên kênh (Dataset III); None = một kênh
    noise_ch: np.ndarray | None = None  # (N,) kênh NSTDB dùng cho đoạn; None = kênh duy nhất

    def subset(self, idx: np.ndarray) -> "CleanSegments":
        """Lấy các đoạn theo chỉ số."""
        pick = lambda a: None if a is None else a[idx]  # noqa: E731
        return CleanSegments(self.clean[idx], self.record[idx], self.start[idx], pick(self.lead), pick(self.noise_ch))


def load_clean_segments(
    mitdb_dir: str | Path, records: list[int], lead: str, seg_len: int, hop: int | None = None,
) -> CleanSegments:
    """Đọc kênh `lead` của các bản ghi và cắt đoạn."""
    hop = hop or seg_len
    segs, recs, starts = [], [], []
    for r in records:
        sig, _ = read_lead(mitdb_dir, r, lead)
        s = segment_signal(sig, seg_len, hop)
        segs.append(s)
        recs.append(np.full(len(s), r))
        starts.append(np.arange(len(s)) * hop)
    return CleanSegments(np.concatenate(segs), np.concatenate(recs), np.concatenate(starts))


def split_indices(n: int, test_frac: float, val_frac: float, seed: int) -> dict[str, np.ndarray]:
    """Chia ngẫu nhiên theo đoạn: `test_frac` cho test, rồi `val_frac` của phần còn lại cho val."""
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(n * test_frac))
    test, rest = perm[:n_test], perm[n_test:]
    n_val = int(round(len(rest) * val_frac))
    return {"train": np.sort(rest[n_val:]), "val": np.sort(rest[:n_val]), "test": np.sort(test)}


# --------------------------------------------------------------------------- nhiễu
def load_noise_pools(
    nstdb_dir: str | Path, types: list[str], channel: int, part: str = "all", train_frac: float = 0.7,
) -> dict[str, np.ndarray]:
    """Đọc các bản ghi nhiễu NSTDB (1 kênh).

    Args:
        part: "all" (Dataset I/II), "train" (70 % đầu) hoặc "test" (30 % cuối) — Dataset III/IV.
    """
    pools = {}
    for name in types:
        x = load_noise(nstdb_dir, name, channel=channel)
        if part != "all":
            tr, te = temporal_split(x, train_frac)
            x = {"train": tr, "test": te}[part]
        pools[name] = x
    return pools


def sample_snr(spec: dict[str, Any], rng: np.random.Generator) -> float:
    """Rút một SNR theo `spec`: `{"values": [...]}` (rời rạc đều) hoặc `{"uniform": [lo, hi]}`."""
    if "values" in spec:
        return float(rng.choice(np.asarray(spec["values"], dtype=np.float64)))
    if "uniform" in spec:
        lo, hi = spec["uniform"]
        return float(rng.uniform(lo, hi))
    raise ValueError(f"snr spec không hợp lệ: {spec}")


def _pool(pools: dict, noise_ch: np.ndarray | None, i: int) -> dict[str, np.ndarray]:
    """Nguồn nhiễu cho đoạn i: `pools` một kênh (`{loại: mảng}`) hoặc nhiều kênh
    (`{kênh: {loại: mảng}}`, chọn theo `noise_ch[i]`)."""
    return pools if noise_ch is None else pools[int(noise_ch[i])]


def make_noisy(
    clean: np.ndarray,
    pools: dict,
    noise_types: list[str],
    snr_spec: dict[str, Any],
    rng: np.random.Generator,
    noise_ch: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cộng nhiễu on-the-fly: mỗi đoạn rút ngẫu nhiên loại nhiễu, SNR và vị trí đoạn nhiễu.

    Args:
        pools: `{loại: mảng}` hoặc `{kênh: {loại: mảng}}` khi có `noise_ch`.
        noise_ch: kênh nhiễu của từng đoạn (Dataset III); None = một kênh.

    Returns:
        `(noisy, types, snrs)` với `noisy` cùng shape `clean` (float64).
    """
    noisy = np.empty(clean.shape, dtype=np.float64)
    types = rng.choice(np.asarray(noise_types), size=len(clean))
    snrs = np.empty(len(clean))
    L = clean.shape[-1]
    for i in range(len(clean)):
        snrs[i] = sample_snr(snr_spec, rng)
        c = clean[i].astype(np.float64)
        noisy[i] = add_noise(c, sample_noise(_pool(pools, noise_ch, i), str(types[i]), L, rng), snrs[i])
    return noisy, types, snrs


@dataclass
class FixedNoisySet:
    """Tập nhiễu cố định cho val/test: mỗi đoạn sạch x mỗi (loại nhiễu, SNR)."""

    clean: np.ndarray       # (M, L) mV
    noisy: np.ndarray       # (M, L) mV
    noise_type: np.ndarray  # (M,) str
    snr: np.ndarray         # (M,) dB mục tiêu
    seg: np.ndarray         # (M,) chỉ số đoạn sạch (trong mảng truyền vào)

    def __len__(self) -> int:
        return len(self.clean)


def build_fixed_set(
    clean: np.ndarray,
    pools: dict,
    noise_types: list[str],
    snr_values: list[float] | dict[str, Any],
    seed: int,
    noise_ch: np.ndarray | None = None,
    repeats: int = 1,
) -> FixedNoisySet:
    """Tạo tập val/test cố định.

    - `snr_values` là danh sách: mọi tổ hợp (loại nhiễu, SNR) cho mỗi đoạn (Dataset I/II).
    - `snr_values = {"uniform": [lo, hi]}`: mỗi đoạn x mỗi loại nhiễu x `repeats`, SNR rút đều
      trong [lo, hi] cho từng mẫu (Dataset III).

    Mỗi tổ hợp có RNG riêng sinh từ `seed` và chỉ số tổ hợp, nên kết quả tất định và không
    phụ thuộc thứ tự gọi.
    """
    parts: dict[str, list] = {k: [] for k in ("clean", "noisy", "noise_type", "snr", "seg")}
    L = clean.shape[-1]
    if isinstance(snr_values, dict):
        combos = [(ti, t, ri, None) for ti, t in enumerate(noise_types) for ri in range(repeats)]
    else:
        combos = [(ti, t, si, float(snr)) for ti, t in enumerate(noise_types) for si, snr in enumerate(snr_values)]
    for ti, t, j, snr in combos:
        rng = np.random.default_rng([seed, ti, j])
        snrs = np.empty(len(clean))
        noisy = np.empty(clean.shape, dtype=np.float64)
        for i in range(len(clean)):
            snrs[i] = sample_snr(snr_values, rng) if snr is None else snr
            c = clean[i].astype(np.float64)
            noisy[i] = add_noise(c, sample_noise(_pool(pools, noise_ch, i), t, L, rng), snrs[i])
        parts["clean"].append(clean.astype(np.float64))
        parts["noisy"].append(noisy)
        parts["noise_type"].append(np.full(len(clean), t))
        parts["snr"].append(snrs)
        parts["seg"].append(np.arange(len(clean)))
    return FixedNoisySet(**{k: np.concatenate(v) for k, v in parts.items()})


# --------------------------------------------------------------------------- chuẩn hóa
def minmax_params(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """min và max theo trục cuối (giữ chiều)."""
    return x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)


def apply_minmax(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(x - lo) / (hi - lo), chặn mẫu số để tránh chia 0 với đoạn phẳng."""
    return (x - lo) / np.maximum(hi - lo, _EPS)


def invert_minmax(xn: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Khôi phục thang gốc từ thang [0, 1]."""
    return xn * np.maximum(hi - lo, _EPS) + lo


def minmax(x: np.ndarray) -> np.ndarray:
    """Min-max [0, 1] theo từng đoạn (trục cuối), dùng min/max của chính `x`."""
    return apply_minmax(x, *minmax_params(x))


def normalize_pair(
    clean: np.ndarray, noisy: np.ndarray, mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chuẩn hóa cặp (sạch, nhiễu) theo `mode`.

    Returns:
        `(x, y, lo, hi)`: `x` là đầu vào mô hình (nhiễu đã chuẩn hóa), `y` là mục tiêu
        (sạch đã chuẩn hóa), `lo/hi` là min/max của **tín hiệu nhiễu** (dùng để khôi phục
        thang mV ở chế độ `noisy_ref`).
    """
    lo, hi = minmax_params(noisy)
    x = apply_minmax(noisy, lo, hi)
    if mode == "independent":
        y = minmax(clean)
    elif mode == "noisy_ref":
        y = apply_minmax(clean, lo, hi)
    else:
        raise ValueError(f"Chế độ chuẩn hóa không hợp lệ: {mode} (chọn trong {NORM_MODES})")
    return x, y, lo, hi


# --------------------------------------------------------------------------- gói dữ liệu
@dataclass
class PaperDenoiseData:
    """Dữ liệu một Dataset (I, II hoặc III) đã chia, kèm nguồn nhiễu và cấu hình nhiễu.

    `pools` dùng cho train/val; `test_pools` cho test (None = dùng chung `pools`, như
    Dataset I/II). Với nhiều kênh nhiễu, pools có dạng `{kênh: {loại: mảng}}` và
    `segments.noise_ch` cho biết kênh của từng đoạn.
    """

    segments: CleanSegments
    split: dict[str, np.ndarray]
    pools: dict
    noise_types: list[str]
    snr_train: dict[str, Any]
    snr_eval: list[float] | dict[str, Any]
    eval_seed: int
    test_pools: dict | None = None
    eval_repeats: int = 1

    def clean(self, part: str) -> np.ndarray:
        """Các đoạn sạch (mV) của phần `part` ("train" / "val" / "test")."""
        return self.segments.clean[self.split[part]]

    def _noise_ch(self, part: str) -> np.ndarray | None:
        nc = self.segments.noise_ch
        return None if nc is None else nc[self.split[part]]

    def train_epoch(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sinh một epoch train on-the-fly. Trả về `(clean, noisy)` thang mV."""
        clean = self.clean("train")
        noisy, _, _ = make_noisy(clean, self.pools, self.noise_types, self.snr_train, rng, self._noise_ch("train"))
        return clean, noisy

    def train_chunks(self, rng: np.random.Generator, chunk_size: int | None):
        """Sinh một epoch train theo từng khối `(clean, noisy)` để giới hạn bộ nhớ.

        Thứ tự đoạn được xáo trộn bằng `rng` trước khi chia khối. `chunk_size=None` ->
        một khối duy nhất, đúng thứ tự gốc (giống `train_epoch`, giữ tái lập Giai đoạn 1).
        """
        if chunk_size is None:
            yield self.train_epoch(rng)
            return
        idx = self.split["train"][rng.permutation(len(self.split["train"]))]
        nc_all = self.segments.noise_ch
        for i in range(0, len(idx), chunk_size):
            sel = idx[i:i + chunk_size]
            clean = self.segments.clean[sel]
            nc = None if nc_all is None else nc_all[sel]
            noisy, _, _ = make_noisy(clean, self.pools, self.noise_types, self.snr_train, rng, nc)
            yield clean.astype(np.float64), noisy

    def fixed_set(self, part: str) -> FixedNoisySet:
        """Tập val/test cố định. Val và test dùng seed khác nhau; test dùng `test_pools` nếu có."""
        offset = {"val": 1, "test": 2}[part]
        pools = self.test_pools if (part == "test" and self.test_pools is not None) else self.pools
        return build_fixed_set(self.clean(part), pools, self.noise_types, self.snr_eval,
                               self.eval_seed * 10 + offset, self._noise_ch(part), self.eval_repeats)

    def leakage_report(self) -> dict[str, int]:
        """Đo chồng lấp **đoạn sạch** giữa các tập (`split` luôn chứa chỉ số đoạn sạch)."""
        seg = {k: np.asarray(v) for k, v in self.split.items()}
        rep: dict[str, int] = {}
        for part in ("test", "val"):
            shared = np.isin(seg[part], seg["train"])
            rep[f"{part}_samples"] = int(len(seg[part]))
            rep[f"{part}_unique_segments"] = int(len(np.unique(seg[part])))
            rep[f"{part}_segments_in_train"] = int(len(np.unique(seg[part][shared])))
            rep[f"{part}_samples_in_train"] = int(shared.sum())
        return rep


@dataclass
class SampleSplitData(PaperDenoiseData):
    """Giao thức `split_level: sample`: các mẫu (đoạn, SNR, loại nhiễu, vị trí) tạo sẵn, cố định.

    `split[part]` là chỉ số đoạn sạch **của từng mẫu** (có thể lặp). Nhiễu không sinh mới mỗi epoch.
    """

    samples: dict[str, FixedNoisySet] = field(default_factory=dict)

    def clean(self, part: str) -> np.ndarray:
        return self.samples[part].clean

    def train_epoch(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Trả về các cặp cố định; `rng` không được dùng (không sinh nhiễu mới)."""
        s = self.samples["train"]
        return s.clean, s.noisy

    def train_chunks(self, rng: np.random.Generator, chunk_size: int | None):
        if chunk_size is None:
            yield self.train_epoch(rng)
            return
        s = self.samples["train"]
        idx = rng.permutation(len(s))
        for i in range(0, len(idx), chunk_size):
            sel = idx[i:i + chunk_size]
            yield s.clean[sel], s.noisy[sel]

    def fixed_set(self, part: str) -> FixedNoisySet:
        return self.samples[part]


def build_sample_split(
    clean: np.ndarray,
    pools: dict,
    noise_types: list[str],
    snr_values: list[float],
    counts: dict[str, int],
    noise_seed: int,
    split_seed: int,
) -> dict[str, FixedNoisySet]:
    """Tạo `len(clean) x len(snr_values)` mẫu cố định rồi chia theo mẫu.

    Mỗi tổ hợp đoạn x SNR nhận một loại nhiễu và một vị trí nhiễu ngẫu nhiên (`noise_seed`). Hoán vị
    các mẫu bằng `split_seed`, lấy lần lượt `counts["train"]`, `["val"]`, `["test"]`; mẫu dư bị bỏ.
    Thứ tự trong mỗi tập là thứ tự hoán vị (tất định, không đổi giữa các lần gọi).
    """
    n, m = len(clean), len(snr_values)
    total = n * m
    need = sum(int(counts[k]) for k in ("train", "val", "test"))
    if need > total:
        raise ValueError(f"sample_split cần {need} mẫu nhưng chỉ có {n} đoạn x {m} SNR = {total} mẫu.")
    L = clean.shape[-1]
    rng = np.random.default_rng(noise_seed)
    names = np.asarray(noise_types)
    noisy = np.empty((total, L), dtype=np.float64)
    types = np.empty(total, dtype=names.dtype)
    snrs = np.empty(total)
    seg = np.empty(total, dtype=np.int64)
    k = 0
    for i in range(n):
        c = clean[i].astype(np.float64)
        for snr in snr_values:
            t = str(rng.choice(names))
            noisy[k] = add_noise(c, sample_noise(pools, t, L, rng), float(snr))
            types[k], snrs[k], seg[k] = t, float(snr), i
            k += 1
    perm = np.random.default_rng(split_seed).permutation(total)
    out: dict[str, FixedNoisySet] = {}
    start = 0
    for part in ("train", "val", "test"):
        sel = perm[start:start + int(counts[part])]
        start += len(sel)
        out[part] = FixedNoisySet(clean[seg[sel]].astype(np.float64), noisy[sel], types[sel], snrs[sel], seg[sel])
    return out


def _snr_eval(spec: Any) -> list[float] | dict[str, Any]:
    return dict(spec) if isinstance(spec, dict) else [float(s) for s in spec]


def build_paper_dataset(
    ds_cfg: dict[str, Any],
    mitdb_dir: str | Path,
    nstdb_dir: str | Path,
    records: list[int],
    max_segments: int | None = None,
) -> PaperDenoiseData:
    """Dựng Dataset I/II từ mục `dataset` trong config.

    Args:
        max_segments: chỉ dùng cho chế độ debug — lấy ngẫu nhiên tối đa chừng này đoạn
            trước khi chia.
    """
    level = ds_cfg.get("split_level", "segment")
    if level not in ("segment", "sample"):
        raise ValueError(f"dataset.split_level không hợp lệ: {level} (chọn segment | sample)")
    seg = load_clean_segments(mitdb_dir, records, ds_cfg["lead"], ds_cfg["seg_len"], ds_cfg.get("hop"))
    if max_segments is not None and max_segments < len(seg.clean):
        keep = np.sort(np.random.default_rng(ds_cfg["split_seed"]).choice(len(seg.clean), max_segments, replace=False))
        seg = seg.subset(keep)
    if level == "sample":
        types, snrs = list(ds_cfg["noise_types"]), _snr_eval(ds_cfg["snr_eval"])
        if isinstance(snrs, dict):
            raise ValueError("split_level=sample cần snr_eval là danh sách mức SNR rời rạc.")
        pools = load_noise_pools(nstdb_dir, types, ds_cfg["noise_channel"], ds_cfg.get("noise_part", "all"),
                                 ds_cfg.get("noise_train_frac", 0.7))
        samples = build_sample_split(seg.clean, pools, types, snrs, ds_cfg["sample_split"],
                                     int(ds_cfg["eval_seed"]), int(ds_cfg["split_seed"]))
        return SampleSplitData(
            segments=seg, split={k: v.seg for k, v in samples.items()}, pools=pools, noise_types=types,
            snr_train=dict(ds_cfg["snr_train"]), snr_eval=snrs, eval_seed=int(ds_cfg["eval_seed"]), samples=samples,
        )
    split = split_indices(len(seg.clean), ds_cfg["test_frac"], ds_cfg["val_frac"], ds_cfg["split_seed"])
    pools = load_noise_pools(nstdb_dir, list(ds_cfg["noise_types"]), ds_cfg["noise_channel"],
                             ds_cfg.get("noise_part", "all"), ds_cfg.get("noise_train_frac", 0.7))
    return PaperDenoiseData(
        segments=seg, split=split, pools=pools, noise_types=list(ds_cfg["noise_types"]),
        snr_train=dict(ds_cfg["snr_train"]), snr_eval=_snr_eval(ds_cfg["snr_eval"]),
        eval_seed=int(ds_cfg["eval_seed"]), eval_repeats=int(ds_cfg.get("eval_repeats", 1)),
    )


# --------------------------------------------------------------------------- Dataset III
def noise_channel_for_lead(leads: list[str], lead: str, primary: str = "MLII") -> int:
    """Kênh NSTDB cho một kênh ECG: 0 cho `primary` (MLII), 1 cho kênh còn lại (theo tên).

    Bản ghi không có `primary` (102, 104): theo vị trí của kênh trong header.
    """
    if primary in leads:
        return 0 if lead == primary else 1
    return leads.index(lead)


def load_two_lead_segments(
    mitdb_dir: str | Path, records: list[int], seg_len: int, hop: int | None = None,
    primary: str = "MLII", dtype: Any = np.float32,
) -> CleanSegments:
    """Đọc **mọi kênh** của các bản ghi (tên kênh lấy từ header), cắt đoạn, gắn tên kênh và
    kênh nhiễu tương ứng. Lưu `dtype` (mặc định float32) để tiết kiệm RAM."""
    from src.data.mitdb import lead_names

    hop = hop or seg_len
    parts: dict[str, list] = {k: [] for k in ("clean", "record", "start", "lead", "noise_ch")}
    for r in records:
        leads = lead_names(mitdb_dir, r)
        for lead in leads:
            sig, _ = read_lead(mitdb_dir, r, lead)
            s = segment_signal(sig, seg_len, hop).astype(dtype)
            n = len(s)
            parts["clean"].append(s)
            parts["record"].append(np.full(n, r))
            parts["start"].append(np.arange(n) * hop)
            parts["lead"].append(np.full(n, lead))
            parts["noise_ch"].append(np.full(n, noise_channel_for_lead(leads, lead, primary)))
    return CleanSegments(**{k: np.concatenate(v) for k, v in parts.items()})


def build_dataset3(
    ds_cfg: dict[str, Any],
    mitdb_dir: str | Path,
    nstdb_dir: str | Path,
    all_records: list[int],
    test_records: list[int],
    max_segments: int | None = None,
) -> PaperDenoiseData:
    """Dựng Dataset III: chia **theo bản ghi** (train = mọi bản ghi trừ `test_records`),
    cả 2 kênh, nhiễu tách theo thời gian (train/val: phần đầu, test: phần cuối).

    Args:
        all_records: mọi bản ghi MIT-BIH (48).
        test_records: bản ghi test (GIẢ ĐỊNH, paper_details Q1).
        max_segments: chỉ cho debug — giữ tối đa chừng này đoạn **mỗi phần** train/test
            (lấy ngẫu nhiên) trước khi tách val.
    """
    missing = set(test_records) - set(all_records)
    if missing:
        raise ValueError(f"Bản ghi test không có trong danh sách: {missing}")
    seg = load_two_lead_segments(mitdb_dir, list(all_records), ds_cfg["seg_len"], ds_cfg.get("hop"),
                                 ds_cfg.get("primary_lead", "MLII"))
    rng = np.random.default_rng(ds_cfg["split_seed"])
    is_test = np.isin(seg.record, test_records)
    train_pool, test_idx = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    if max_segments is not None:
        train_pool = np.sort(rng.choice(train_pool, min(max_segments, len(train_pool)), replace=False))
        test_idx = np.sort(rng.choice(test_idx, min(max_segments, len(test_idx)), replace=False))
    perm = rng.permutation(len(train_pool))
    n_val = int(round(len(train_pool) * ds_cfg["val_frac"]))
    split = {"train": np.sort(train_pool[perm[n_val:]]), "val": np.sort(train_pool[perm[:n_val]]),
             "test": test_idx}
    types = list(ds_cfg["noise_types"])
    frac = ds_cfg.get("noise_train_frac", 0.7)
    chans = sorted(set(int(c) for c in seg.noise_ch))
    pools = {c: load_noise_pools(nstdb_dir, types, c, "train", frac) for c in chans}
    test_pools = {c: load_noise_pools(nstdb_dir, types, c, "test", frac) for c in chans}
    return PaperDenoiseData(
        segments=seg, split=split, pools=pools, noise_types=types, snr_train=dict(ds_cfg["snr_train"]),
        snr_eval=_snr_eval(ds_cfg["snr_eval"]), eval_seed=int(ds_cfg["eval_seed"]),
        test_pools=test_pools, eval_repeats=int(ds_cfg.get("eval_repeats", 1)),
    )
