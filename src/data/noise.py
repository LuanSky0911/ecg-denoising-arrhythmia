"""Nhiễu NSTDB (bw, ma, em): đọc, chia theo thời gian, cắt đoạn và cộng theo SNR mục tiêu.

Công suất tính bằng trung bình bình phương trên **từng đoạn** (không trừ trung bình),
dùng cùng một định nghĩa cho cả việc cộng nhiễu lẫn đo SNR.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NOISE_TYPES: tuple[str, ...] = ("bw", "ma", "em")
MIXED = "mix"
_EPS = 1e-12


def load_noise(nstdb_dir: str | Path, name: str, channel: int | None = None) -> np.ndarray:
    """Đọc bản ghi nhiễu NSTDB.

    Args:
        nstdb_dir: thư mục chứa nstdb.
        name: "bw", "ma" hoặc "em".
        channel: chỉ số kênh (0 hoặc 1); `None` trả về cả 2 kênh dạng (n_samples, 2).
    """
    import wfdb

    if name not in NOISE_TYPES:
        raise ValueError(f"Loại nhiễu không hợp lệ: {name}")
    rec = wfdb.rdrecord(str(Path(nstdb_dir) / name))
    sig = rec.p_signal.astype(np.float64)
    return sig if channel is None else sig[:, channel]


def temporal_split(noise: np.ndarray, train_frac: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Chia nhiễu theo thời gian: `train_frac` đầu cho train/val, phần còn lại cho test.

    Hai phần không giao nhau, nên đoạn nhiễu test không bao giờ xuất hiện khi huấn luyện.
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac phải nằm trong (0, 1).")
    cut = int(round(len(noise) * train_frac))
    return noise[:cut], noise[cut:]


def random_segment(noise: np.ndarray, length: int, rng: np.random.Generator) -> np.ndarray:
    """Lấy một đoạn liên tục dài `length` ở vị trí ngẫu nhiên (trục 0)."""
    if len(noise) < length:
        raise ValueError(f"Nhiễu dài {len(noise)} < độ dài cần lấy {length}.")
    start = int(rng.integers(0, len(noise) - length + 1))
    return noise[start:start + length]


def signal_power(x: np.ndarray) -> float:
    """Công suất trung bình (mean square) của tín hiệu."""
    return float(np.mean(np.square(x)))


def scale_noise_to_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Nhân nhiễu với hệ số sao cho SNR(clean, clean + noise_scaled) = `snr_db`.

    `noise_scaled = noise * sqrt(P_clean / (P_noise * 10^(SNR/10)))`
    """
    if clean.shape != noise.shape:
        raise ValueError(f"Shape khác nhau: {clean.shape} vs {noise.shape}")
    p_clean, p_noise = signal_power(clean), signal_power(noise)
    if p_noise < _EPS:
        raise ValueError("Đoạn nhiễu có công suất ~0, không thể chuẩn hóa SNR.")
    return noise * np.sqrt(p_clean / (p_noise * 10.0 ** (snr_db / 10.0)))


def add_noise(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Trả về `clean + noise` đã được chỉnh theo SNR mục tiêu."""
    return clean + scale_noise_to_snr(clean, noise, snr_db)


def measure_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR (dB) của `noisy` so với `clean`."""
    return 10.0 * np.log10(signal_power(clean) / max(signal_power(noisy - clean), _EPS))


def mix_noises(segments: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Nhiễu hỗn hợp: chuẩn hóa từng thành phần về công suất 1 rồi cộng với trọng số
    Dirichlet(1, ..., 1) ngẫu nhiên. Việc chỉnh SNR làm sau bằng `add_noise`."""
    names = sorted(segments)
    weights = rng.dirichlet(np.ones(len(names)))
    out = np.zeros_like(segments[names[0]], dtype=np.float64)
    for w, n in zip(weights, names):
        seg = segments[n]
        out += w * seg / np.sqrt(max(signal_power(seg), _EPS))
    return out


def sample_noise(
    pools: dict[str, np.ndarray],
    noise_type: str,
    length: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Lấy một đoạn nhiễu loại `noise_type` ("bw", "ma", "em" hoặc "mix") từ `pools`.

    `pools` ánh xạ tên nhiễu -> mảng nhiễu 1D (đã chọn kênh và phần train/test).
    """
    if noise_type == MIXED:
        return mix_noises({n: random_segment(pools[n], length, rng) for n in NOISE_TYPES}, rng)
    return random_segment(pools[noise_type], length, rng)
