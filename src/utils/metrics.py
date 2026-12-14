"""Metric khử nhiễu: RMSE, SNR, SNR_imp, PRD, Pearson r.

Mọi hàm nhận mảng có trục thời gian ở cuối (`(..., L)`) và trả về giá trị **cho từng
đoạn** (mảng shape `(...)`); trung bình trên các đoạn do nơi gọi tự lấy. Công suất là
tổng bình phương, **không trừ trung bình** (cùng định nghĩa với `src/data/noise.py`).

Định nghĩa:
- RMSE  = sqrt(mean((x - x_hat)^2))
- SNR   = 10 log10( sum(x^2) / sum((x_hat - x)^2) )                 [dB]
- SNR_imp = SNR(clean, denoised) - SNR(clean, noisy)                 [dB]
- PRD   = 100 * sqrt( sum((x - x_hat)^2) / sum(x^2) )               [%] (không trừ trung bình)
- r     = hệ số tương quan Pearson giữa x và x_hat
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


def rmse(ref: np.ndarray, est: np.ndarray) -> np.ndarray:
    """RMSE theo trục cuối."""
    ref, est = np.asarray(ref, np.float64), np.asarray(est, np.float64)
    return np.sqrt(np.mean((ref - est) ** 2, axis=-1))


def snr_db(ref: np.ndarray, est: np.ndarray) -> np.ndarray:
    """SNR (dB) của `est` so với tín hiệu chuẩn `ref`."""
    ref, est = np.asarray(ref, np.float64), np.asarray(est, np.float64)
    p_sig = np.sum(ref ** 2, axis=-1)
    p_err = np.sum((est - ref) ** 2, axis=-1)
    return 10.0 * np.log10(np.maximum(p_sig, _EPS) / np.maximum(p_err, _EPS))


def snr_improvement(clean: np.ndarray, noisy: np.ndarray, denoised: np.ndarray) -> np.ndarray:
    """SNR_imp (dB) = SNR đầu ra - SNR đầu vào."""
    return snr_db(clean, denoised) - snr_db(clean, noisy)


def prd(ref: np.ndarray, est: np.ndarray) -> np.ndarray:
    """Percentage root-mean-square difference (%), không trừ trung bình."""
    ref, est = np.asarray(ref, np.float64), np.asarray(est, np.float64)
    return 100.0 * np.sqrt(np.sum((ref - est) ** 2, axis=-1) / np.maximum(np.sum(ref ** 2, axis=-1), _EPS))


def pearson_r(ref: np.ndarray, est: np.ndarray) -> np.ndarray:
    """Hệ số tương quan Pearson theo trục cuối (0 nếu một trong hai tín hiệu hằng)."""
    ref, est = np.asarray(ref, np.float64), np.asarray(est, np.float64)
    a = ref - ref.mean(axis=-1, keepdims=True)
    b = est - est.mean(axis=-1, keepdims=True)
    den = np.sqrt(np.sum(a ** 2, axis=-1) * np.sum(b ** 2, axis=-1))
    return np.where(den > _EPS, np.sum(a * b, axis=-1) / np.maximum(den, _EPS), 0.0)
