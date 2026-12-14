# Thí điểm C7: U-Net + CNN task-aware chung, nhiễu cực nặng, CNN N/S/V sóng + RR

Dữ liệu từ `configs/denoise_unet_dataset4_heavy.yaml`: SNR train/val {'uniform': [-20, -10]} / {'uniform': [-20, -10]}, test [-20.0, -17.0, -15.0, -13.0, -10.0] dB x ['bw', 'ma', 'em', 'mix']; nhiễu NSTDB tách 70/30 theo thời gian. U-Net thuần sha256 `1b365e476ce4`. CNN, RR, cửa sổ nhịp từ `configs/classify_ds1ds2_cnn_unet_heavy.yaml`. C0/C7 seed [0, 1, 2]; chế độ fine-tune joint (U-Net + CNN cùng học); lambda chọn 0.1. Thiết bị cuda.

Kiểm tra quá đẹp (macro-F1 > 0.95, F1 S > 0.9): không có nhóm nào vượt.

## Tiêu chí chốt trước (gộp 20 tổ hợp, mọi bản ghi DS2, bootstrap 95 % theo bản ghi)

- **Tối thiểu, CI(F1 V C7 - C6) > 0:** +0.271 [+0.203, +0.356] -> **ĐẠT**
- **Tốt, C7 ≈ hoặc > C2 (F1 V):** C7 - C2 = -0.014 [-0.051, +0.009]: C7 tương đương (CI chứa 0) so với C2 -> **ĐẠT**
- **Tốt, C7 ≈ hoặc > C2 (macro-F1):** C7 - C2 = +0.002 [-0.016, +0.017]: C7 tương đương (CI chứa 0) so với C2 -> **ĐẠT**
- **Ràng buộc, Pearson r C7 không giảm quá 0.05 so với C4:** C4 0.277, C7 0.354 (giảm -0.077) -> **ĐẠT**

- C6 nạp lại từ `checkpoints/task_aware_unet_heavy/ft_0a2ccb1da653` (lambda 1, seed [0, 1, 2], U-Net cơ sở sha256 khớp): dùng cho chất lượng tín hiệu, tỉ lệ biên độ QRS, hình ví dụ và kiểm tra nhất quán với counts đã lưu.
- C2 nạp từ `results/ds1ds2_cnn_unet_heavy/counts.npz` (`NSV__waveform_rr`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 5, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- C4r nạp từ `results/ds1ds2_cnn_unet_heavy_filtered/counts.npz` (`NSV__waveform_rr`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 5, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- C6 nạp từ `results/task_aware_unet_heavy/counts.npz` (`NSV__C6`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 5, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- L0 nạp từ `results/task_aware_unet_heavy/counts.npz` (`NSV__L0`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 5, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.

## Gộp 20 tổ hợp (trung bình ± SD giữa seed CNN)

| điều kiện | macro-F1 | F1 N | F1 S | F1 V | Se S | +P S | Se V | +P V |
|---|---|---|---|---|---|---|---|---|
| C0 sạch | 0.684 ± 0.002 | 0.965 ± 0.010 | 0.162 ± 0.035 | 0.925 ± 0.021 | 0.154 ± 0.081 | 0.197 ± 0.031 | 0.931 ± 0.027 | 0.923 ± 0.064 |
| C1 nhiễu | 0.436 ± 0.002 | 0.906 ± 0.038 | 0.127 ± 0.060 | 0.274 ± 0.033 | 0.144 ± 0.126 | 0.165 ± 0.028 | 0.343 ± 0.074 | 0.243 ± 0.079 |
| C2 CNN học trên nhiễu | 0.751 ± 0.014 | 0.958 ± 0.004 | 0.497 ± 0.021 | 0.797 ± 0.023 | 0.808 ± 0.018 | 0.360 ± 0.021 | 0.896 ± 0.024 | 0.720 ± 0.052 |
| C4 U-Net thuần | 0.441 ± 0.027 | 0.894 ± 0.077 | 0.175 ± 0.031 | 0.253 ± 0.037 | 0.416 ± 0.220 | 0.126 ± 0.045 | 0.182 ± 0.059 | 0.509 ± 0.207 |
| C4r CNN học lại trên tín hiệu lọc U-Net | 0.725 ± 0.032 | 0.954 ± 0.013 | 0.492 ± 0.036 | 0.729 ± 0.048 | 0.703 ± 0.051 | 0.381 ± 0.049 | 0.931 ± 0.015 | 0.602 ± 0.069 |
| lambda=0 (chỉ MSE) | 0.456 ± 0.009 | 0.914 ± 0.051 | 0.186 ± 0.022 | 0.267 ± 0.061 | 0.366 ± 0.197 | 0.145 ± 0.049 | 0.194 ± 0.087 | 0.553 ± 0.193 |
| C6 task-aware | 0.577 ± 0.036 | 0.911 ± 0.012 | 0.309 ± 0.052 | 0.511 ± 0.055 | 0.466 ± 0.067 | 0.231 ± 0.042 | 0.782 ± 0.025 | 0.381 ± 0.055 |
| C7 task-aware chung (mở băng CNN) | 0.757 ± 0.006 | 0.964 ± 0.001 | 0.523 ± 0.018 | 0.784 ± 0.017 | 0.709 ± 0.024 | 0.416 ± 0.026 | 0.921 ± 0.006 | 0.683 ± 0.029 |

### F1 V theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)

| SNR / nhiễu | C0 sạch | C1 nhiễu | C2 CNN học trên nhiễu | C4 U-Net thuần | C4r CNN học lại trên tín hiệu lọc U-Net | lambda=0 (chỉ MSE) | C6 task-aware | C7 task-aware chung (mở băng CNN) |
|---|---|---|---|---|---|---|---|---|
| -20 | 0.925 ± 0.021 | 0.208 ± 0.032 | 0.729 ± 0.029 | 0.161 ± 0.009 | 0.651 ± 0.054 | 0.169 ± 0.031 | 0.411 ± 0.045 | 0.726 ± 0.018 |
| -17 | 0.925 ± 0.021 | 0.235 ± 0.027 | 0.770 ± 0.026 | 0.202 ± 0.023 | 0.703 ± 0.048 | 0.217 ± 0.049 | 0.472 ± 0.053 | 0.762 ± 0.019 |
| -15 | 0.925 ± 0.021 | 0.261 ± 0.030 | 0.798 ± 0.023 | 0.241 ± 0.041 | 0.738 ± 0.045 | 0.254 ± 0.063 | 0.518 ± 0.056 | 0.789 ± 0.015 |
| -13 | 0.925 ± 0.021 | 0.294 ± 0.034 | 0.830 ± 0.021 | 0.289 ± 0.049 | 0.766 ± 0.044 | 0.304 ± 0.075 | 0.558 ± 0.061 | 0.811 ± 0.017 |
| -10 | 0.925 ± 0.021 | 0.383 ± 0.035 | 0.871 ± 0.016 | 0.371 ± 0.062 | 0.806 ± 0.043 | 0.389 ± 0.088 | 0.615 ± 0.070 | 0.839 ± 0.017 |
| bw | 0.925 ± 0.021 | 0.418 ± 0.041 | 0.907 ± 0.007 | 0.352 ± 0.047 | 0.802 ± 0.046 | 0.387 ± 0.065 | 0.691 ± 0.081 | 0.865 ± 0.014 |
| ma | 0.925 ± 0.021 | 0.174 ± 0.037 | 0.768 ± 0.029 | 0.265 ± 0.027 | 0.687 ± 0.057 | 0.263 ± 0.047 | 0.496 ± 0.055 | 0.774 ± 0.016 |
| em | 0.925 ± 0.021 | 0.261 ± 0.064 | 0.768 ± 0.030 | 0.139 ± 0.036 | 0.744 ± 0.035 | 0.153 ± 0.071 | 0.453 ± 0.049 | 0.763 ± 0.018 |
| mix | 0.925 ± 0.021 | 0.269 ± 0.029 | 0.760 ± 0.027 | 0.232 ± 0.034 | 0.694 ± 0.051 | 0.237 ± 0.054 | 0.445 ± 0.050 | 0.742 ± 0.021 |

### macro-F1 theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)

| SNR / nhiễu | C0 sạch | C1 nhiễu | C2 CNN học trên nhiễu | C4 U-Net thuần | C4r CNN học lại trên tín hiệu lọc U-Net | lambda=0 (chỉ MSE) | C6 task-aware | C7 task-aware chung (mở băng CNN) |
|---|---|---|---|---|---|---|---|---|
| -20 | 0.684 ± 0.002 | 0.406 ± 0.009 | 0.725 ± 0.012 | 0.397 ± 0.042 | 0.692 ± 0.029 | 0.412 ± 0.018 | 0.524 ± 0.026 | 0.730 ± 0.009 |
| -17 | 0.684 ± 0.002 | 0.418 ± 0.003 | 0.740 ± 0.013 | 0.418 ± 0.031 | 0.714 ± 0.029 | 0.434 ± 0.009 | 0.556 ± 0.031 | 0.747 ± 0.008 |
| -15 | 0.684 ± 0.002 | 0.431 ± 0.001 | 0.752 ± 0.014 | 0.437 ± 0.026 | 0.729 ± 0.031 | 0.451 ± 0.006 | 0.580 ± 0.037 | 0.761 ± 0.005 |
| -13 | 0.684 ± 0.002 | 0.445 ± 0.001 | 0.763 ± 0.015 | 0.458 ± 0.021 | 0.739 ± 0.034 | 0.473 ± 0.009 | 0.600 ± 0.040 | 0.768 ± 0.005 |
| -10 | 0.684 ± 0.002 | 0.483 ± 0.004 | 0.779 ± 0.019 | 0.492 ± 0.020 | 0.755 ± 0.036 | 0.508 ± 0.017 | 0.630 ± 0.052 | 0.780 ± 0.005 |
| bw | 0.684 ± 0.002 | 0.509 ± 0.047 | 0.793 ± 0.015 | 0.477 ± 0.018 | 0.759 ± 0.033 | 0.503 ± 0.012 | 0.671 ± 0.064 | 0.796 ± 0.005 |
| ma | 0.684 ± 0.002 | 0.390 ± 0.027 | 0.741 ± 0.013 | 0.449 ± 0.024 | 0.707 ± 0.034 | 0.456 ± 0.005 | 0.576 ± 0.036 | 0.751 ± 0.007 |
| em | 0.684 ± 0.002 | 0.399 ± 0.061 | 0.739 ± 0.014 | 0.393 ± 0.044 | 0.728 ± 0.028 | 0.410 ± 0.019 | 0.538 ± 0.026 | 0.747 ± 0.006 |
| mix | 0.684 ± 0.002 | 0.436 ± 0.003 | 0.737 ± 0.014 | 0.435 ± 0.024 | 0.708 ± 0.032 | 0.445 ± 0.005 | 0.538 ± 0.028 | 0.737 ± 0.007 |

### F1 S theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)

| SNR / nhiễu | C0 sạch | C1 nhiễu | C2 CNN học trên nhiễu | C4 U-Net thuần | C4r CNN học lại trên tín hiệu lọc U-Net | lambda=0 (chỉ MSE) | C6 task-aware | C7 task-aware chung (mở băng CNN) |
|---|---|---|---|---|---|---|---|---|
| -20 | 0.162 ± 0.035 | 0.116 ± 0.053 | 0.490 ± 0.008 | 0.160 ± 0.033 | 0.478 ± 0.020 | 0.167 ± 0.027 | 0.268 ± 0.022 | 0.501 ± 0.012 |
| -17 | 0.162 ± 0.035 | 0.118 ± 0.058 | 0.493 ± 0.015 | 0.166 ± 0.028 | 0.486 ± 0.028 | 0.176 ± 0.022 | 0.292 ± 0.037 | 0.516 ± 0.015 |
| -15 | 0.162 ± 0.035 | 0.125 ± 0.062 | 0.498 ± 0.019 | 0.177 ± 0.033 | 0.496 ± 0.036 | 0.185 ± 0.023 | 0.311 ± 0.055 | 0.529 ± 0.018 |
| -13 | 0.162 ± 0.035 | 0.130 ± 0.063 | 0.500 ± 0.025 | 0.184 ± 0.031 | 0.496 ± 0.044 | 0.196 ± 0.021 | 0.326 ± 0.062 | 0.529 ± 0.021 |
| -10 | 0.162 ± 0.035 | 0.144 ± 0.067 | 0.506 ± 0.037 | 0.193 ± 0.032 | 0.502 ± 0.051 | 0.209 ± 0.026 | 0.349 ± 0.086 | 0.538 ± 0.027 |
| bw | 0.162 ± 0.035 | 0.163 ± 0.118 | 0.510 ± 0.032 | 0.172 ± 0.021 | 0.515 ± 0.042 | 0.192 ± 0.011 | 0.382 ± 0.113 | 0.555 ± 0.019 |
| ma | 0.162 ± 0.035 | 0.052 ± 0.054 | 0.496 ± 0.008 | 0.179 ± 0.027 | 0.482 ± 0.032 | 0.187 ± 0.021 | 0.318 ± 0.054 | 0.513 ± 0.016 |
| em | 0.162 ± 0.035 | 0.144 ± 0.020 | 0.491 ± 0.032 | 0.176 ± 0.048 | 0.487 ± 0.040 | 0.186 ± 0.041 | 0.267 ± 0.020 | 0.515 ± 0.020 |
| mix | 0.162 ± 0.035 | 0.120 ± 0.061 | 0.493 ± 0.016 | 0.175 ± 0.027 | 0.481 ± 0.031 | 0.182 ± 0.019 | 0.277 ± 0.029 | 0.508 ± 0.016 |

## Hiệu ghép cặp B - A (bootstrap theo bản ghi, 95 %)

### Tập bản ghi `all`, gộp 20 tổ hợp

| B - A | metric | hiệu [CI] |
|---|---|---|
| C7 - C6 | macro-F1 | +0.166 [+0.102, +0.232] |
| C7 - C6 | F1 N | +0.053 [+0.038, +0.071] |
| C7 - C6 | F1 S | +0.173 [+0.029, +0.327] |
| C7 - C6 | F1 V | +0.271 [+0.203, +0.356] |
| C7 - C2 | macro-F1 | +0.002 [-0.016, +0.017] |
| C7 - C2 | F1 N | +0.006 [+0.000, +0.011] |
| C7 - C2 | F1 S | +0.016 [-0.018, +0.043] |
| C7 - C2 | F1 V | -0.014 [-0.051, +0.009] |
| C7 - C4r | macro-F1 | +0.030 [+0.013, +0.045] |
| C7 - C4r | F1 N | +0.010 [+0.004, +0.016] |
| C7 - C4r | F1 S | +0.026 [-0.008, +0.052] |
| C7 - C4r | F1 V | +0.054 [+0.025, +0.085] |
| C7 - C4 | macro-F1 | +0.291 [+0.201, +0.385] |
| C7 - C4 | F1 N | +0.071 [+0.052, +0.093] |
| C7 - C4 | F1 S | +0.283 [+0.055, +0.512] |
| C7 - C4 | F1 V | +0.520 [+0.372, +0.605] |
| C7 - C1 | macro-F1 | +0.295 [+0.192, +0.400] |
| C7 - C1 | F1 N | +0.058 [+0.031, +0.089] |
| C7 - C1 | F1 S | +0.326 [+0.036, +0.601] |
| C7 - C1 | F1 V | +0.502 [+0.396, +0.569] |
| C7 - C0 | macro-F1 | +0.043 [-0.094, +0.183] |
| C7 - C0 | F1 N | -0.000 [-0.022, +0.034] |
| C7 - C0 | F1 S | +0.278 [-0.077, +0.652] |
| C7 - C0 | F1 V | -0.149 [-0.306, -0.050] |
| C6 - C4 | macro-F1 | +0.126 [+0.067, +0.179] |
| C6 - C4 | F1 N | +0.017 [+0.004, +0.031] |
| C6 - C4 | F1 S | +0.110 [+0.018, +0.192] |
| C6 - C4 | F1 V | +0.250 [+0.104, +0.356] |
| C6 - C2 | macro-F1 | -0.163 [-0.236, -0.095] |
| C6 - C2 | F1 N | -0.048 [-0.070, -0.027] |
| C6 - C2 | F1 S | -0.158 [-0.327, -0.011] |
| C6 - C2 | F1 V | -0.285 [-0.381, -0.210] |

### Tập bản ghi `excl_232`, gộp 20 tổ hợp

| B - A | metric | hiệu [CI] |
|---|---|---|
| C7 - C6 | macro-F1 | +0.131 [+0.099, +0.172] |
| C7 - C6 | F1 N | +0.049 [+0.037, +0.064] |
| C7 - C6 | F1 S | +0.059 [+0.023, +0.120] |
| C7 - C6 | F1 V | +0.283 [+0.216, +0.373] |
| C7 - C2 | macro-F1 | +0.005 [-0.008, +0.014] |
| C7 - C2 | F1 N | +0.007 [+0.002, +0.012] |
| C7 - C2 | F1 S | +0.017 [-0.003, +0.033] |
| C7 - C2 | F1 V | -0.010 [-0.043, +0.012] |
| C7 - C4r | macro-F1 | +0.031 [+0.012, +0.048] |
| C7 - C4r | F1 N | +0.010 [+0.004, +0.016] |
| C7 - C4r | F1 S | +0.027 [-0.016, +0.058] |
| C7 - C4r | F1 V | +0.057 [+0.026, +0.088] |
| C7 - C4 | macro-F1 | +0.236 [+0.184, +0.278] |
| C7 - C4 | F1 N | +0.064 [+0.049, +0.079] |
| C7 - C4 | F1 S | +0.102 [+0.047, +0.175] |
| C7 - C4 | F1 V | +0.543 [+0.427, +0.618] |
| C7 - C1 | macro-F1 | +0.222 [+0.178, +0.264] |
| C7 - C1 | F1 N | +0.049 [+0.027, +0.071] |
| C7 - C1 | F1 S | +0.097 [+0.026, +0.180] |
| C7 - C1 | F1 V | +0.520 [+0.441, +0.585] |
| C7 - C0 | macro-F1 | -0.057 [-0.110, +0.000] |
| C7 - C0 | F1 N | -0.014 [-0.025, -0.004] |
| C7 - C0 | F1 S | -0.029 [-0.090, +0.080] |
| C7 - C0 | F1 V | -0.128 [-0.248, -0.038] |
| C6 - C4 | macro-F1 | +0.106 [+0.058, +0.145] |
| C6 - C4 | F1 N | +0.015 [+0.002, +0.026] |
| C6 - C4 | F1 S | +0.043 [+0.015, +0.072] |
| C6 - C4 | F1 V | +0.260 [+0.122, +0.365] |
| C6 - C2 | macro-F1 | -0.126 [-0.174, -0.090] |
| C6 - C2 | F1 N | -0.043 [-0.061, -0.026] |
| C6 - C2 | F1 S | -0.042 [-0.103, -0.006] |
| C6 - C2 | F1 V | -0.293 [-0.397, -0.215] |

### F1 V C7 - C6 theo SNR x loại nhiễu

| SNR | bw | ma | em | mix | gộp |
|---|---|---|---|---|---|
| -20 | +0.206 [+0.130, +0.307] | +0.323 [+0.233, +0.408] | +0.336 [+0.239, +0.422] | +0.327 [+0.226, +0.410] | +0.309 [+0.230, +0.396] |
| -17 | +0.183 [+0.104, +0.288] | +0.291 [+0.211, +0.376] | +0.321 [+0.245, +0.407] | +0.311 [+0.232, +0.393] | +0.287 [+0.218, +0.371] |
| -15 | +0.163 [+0.078, +0.274] | +0.275 [+0.204, +0.357] | +0.314 [+0.248, +0.394] | +0.287 [+0.216, +0.371] | +0.269 [+0.202, +0.356] |
| -13 | +0.163 [+0.076, +0.285] | +0.252 [+0.180, +0.343] | +0.289 [+0.226, +0.369] | +0.275 [+0.208, +0.357] | +0.252 [+0.182, +0.340] |
| -10 | +0.156 [+0.062, +0.279] | +0.221 [+0.143, +0.310] | +0.254 [+0.187, +0.335] | +0.246 [+0.171, +0.330] | +0.223 [+0.146, +0.314] |

### F1 V C7 - C2 theo SNR x loại nhiễu

| SNR | bw | ma | em | mix | gộp |
|---|---|---|---|---|---|
| -20 | -0.033 [-0.075, -0.008] | +0.023 [+0.002, +0.042] | -0.000 [-0.041, +0.033] | -0.012 [-0.046, +0.014] | -0.003 [-0.034, +0.020] |
| -17 | -0.038 [-0.094, -0.010] | +0.011 [-0.011, +0.031] | -0.003 [-0.039, +0.024] | -0.012 [-0.043, +0.011] | -0.008 [-0.039, +0.013] |
| -15 | -0.043 [-0.110, -0.009] | +0.005 [-0.025, +0.026] | +0.006 [-0.028, +0.029] | -0.015 [-0.054, +0.011] | -0.010 [-0.046, +0.013] |
| -13 | -0.047 [-0.117, -0.013] | -0.003 [-0.037, +0.020] | -0.013 [-0.060, +0.017] | -0.026 [-0.067, -0.001] | -0.021 [-0.062, +0.003] |
| -10 | -0.067 [-0.157, -0.021] | -0.021 [-0.067, +0.006] | -0.023 [-0.078, +0.005] | -0.033 [-0.089, -0.002] | -0.035 [-0.090, -0.006] |

### F1 V C7 - C4r theo SNR x loại nhiễu

| SNR | bw | ma | em | mix | gộp |
|---|---|---|---|---|---|
| -20 | +0.093 [+0.049, +0.142] | +0.098 [+0.059, +0.137] | +0.042 [+0.009, +0.076] | +0.063 [+0.028, +0.096] | +0.073 [+0.039, +0.107] |
| -17 | +0.070 [+0.033, +0.112] | +0.092 [+0.051, +0.134] | +0.021 [-0.004, +0.043] | +0.048 [+0.017, +0.078] | +0.057 [+0.028, +0.088] |
| -15 | +0.057 [+0.020, +0.103] | +0.084 [+0.047, +0.123] | +0.016 [-0.006, +0.034] | +0.043 [+0.017, +0.068] | +0.050 [+0.023, +0.078] |
| -13 | +0.053 [+0.017, +0.098] | +0.080 [+0.043, +0.119] | +0.006 [-0.021, +0.026] | +0.040 [+0.012, +0.068] | +0.045 [+0.017, +0.075] |
| -10 | +0.042 [+0.000, +0.083] | +0.060 [+0.024, +0.098] | -0.003 [-0.031, +0.014] | +0.026 [-0.004, +0.051] | +0.032 [-0.000, +0.058] |

## Chất lượng tín hiệu trên DS2 (trung bình theo đoạn, rồi theo SNR và seed)

| điều kiện | nhiễu | RMSE mV | Pearson r | SNR_imp dB |
|---|---|---|---|---|
| C1 nhiễu | bw | 2.805 | 0.222 | 0.00 |
| C1 nhiễu | em | 2.805 | 0.153 | 0.00 |
| C1 nhiễu | ma | 2.805 | 0.199 | 0.00 |
| C1 nhiễu | mix | 2.805 | 0.178 | 0.00 |
| C4 U-Net thuần | bw | 1.219 | 0.345 | 7.85 |
| C4 U-Net thuần | em | 0.726 | 0.312 | 11.91 |
| C4 U-Net thuần | ma | 1.784 | 0.219 | 4.81 |
| C4 U-Net thuần | mix | 1.559 | 0.231 | 6.00 |
| C6 task-aware | bw | 1.648 | 0.653 | 5.05 |
| C6 task-aware | em | 1.745 | 0.381 | 4.34 |
| C6 task-aware | ma | 1.939 | 0.521 | 3.73 |
| C6 task-aware | mix | 1.942 | 0.428 | 3.56 |
| C7 task-aware chung (mở băng CNN) | bw | 1.057 | 0.429 | 8.69 |
| C7 task-aware chung (mở băng CNN) | em | 0.795 | 0.363 | 11.06 |
| C7 task-aware chung (mở băng CNN) | ma | 1.735 | 0.319 | 5.05 |
| C7 task-aware chung (mở băng CNN) | mix | 1.550 | 0.305 | 5.95 |
| C1 nhiễu | all | 2.805 | 0.188 | 0.00 |
| C4 U-Net thuần | all | 1.322 | 0.277 | 7.64 |
| C6 task-aware | all | 1.818 | 0.496 | 4.17 |
| C7 task-aware chung (mở băng CNN) | all | 1.284 | 0.354 | 7.69 |

## Độ trung thành biên độ QRS (peak-to-peak trong ±50 ms quanh R, lọc / sạch)

Trung vị [Q1, Q3] (số nhịp), gộp 20 tổ hợp và các seed; 1 = đúng biên độ, > 1 phóng đại, < 1 làm phẳng. C1 = tín hiệu nhiễu chưa lọc (tham chiếu).

| điều kiện | N | S | V |
|---|---|---|---|
| C1 nhiễu | 1.30 [1.08, 1.92] (n=710920) | 1.20 [1.03, 1.66] (n=29440) | 1.30 [1.07, 1.86] (n=51900) |
| C4 U-Net thuần | 0.75 [0.42, 0.98] (n=710920) | 0.77 [0.40, 0.98] (n=29440) | 0.60 [0.35, 0.83] (n=51900) |
| C6 task-aware | 2.24 [1.71, 2.80] (n=2132760) | 2.15 [1.69, 2.58] (n=88320) | 2.14 [1.61, 2.74] (n=155700) |
| C7 task-aware chung (mở băng CNN) | 1.10 [0.70, 1.34] (n=2132760) | 1.10 [0.67, 1.32] (n=88320) | 0.96 [0.62, 1.21] (n=155700) |


Lớp V theo loại nhiễu:

| điều kiện | bw | ma | em | mix |
|---|---|---|---|---|
| C1 nhiễu | 1.10 [1.02, 1.27] (n=12975) | 1.52 [1.20, 2.26] (n=12975) | 1.38 [1.05, 2.04] (n=12975) | 1.42 [1.13, 2.03] (n=12975) |
| C4 U-Net thuần | 0.77 [0.57, 0.91] (n=12975) | 0.59 [0.36, 0.83] (n=12975) | 0.43 [0.25, 0.70] (n=12975) | 0.55 [0.32, 0.81] (n=12975) |
| C6 task-aware | 2.17 [1.79, 2.64] (n=38925) | 2.21 [1.65, 2.83] (n=38925) | 2.02 [1.35, 2.72] (n=38925) | 2.13 [1.54, 2.79] (n=38925) |
| C7 task-aware chung (mở băng CNN) | 1.12 [0.93, 1.30] (n=38925) | 0.93 [0.59, 1.20] (n=38925) | 0.80 [0.46, 1.10] (n=38925) | 0.89 [0.55, 1.18] (n=38925) |


## Kiểm tra nhất quán với lần chạy trước (confusion theo seed, nhiễu, SNR, bản ghi)

Khác nhau nhỏ có thể do GPU không tất định khi huấn luyện lại C0. Phân tích dùng C0/C1/C4 tính trong lần này (cùng C0 khởi tạo C7) và C6/lambda0 đã lưu (số đã báo cáo).

| điều kiện | kết quả | chi tiết |
|---|---|---|
| C6 (tính lại / đã lưu) | trùng hoàn toàn | 0 / 2376780 nhịp đổi dự đoán (0.000 %) |
| C0 | trùng hoàn toàn | 0 / 2376780 nhịp đổi dự đoán (0.000 %) |
| C1 | trùng hoàn toàn | 0 / 2376780 nhịp đổi dự đoán (0.000 %) |
| C4 | trùng hoàn toàn | 0 / 2376780 nhịp đổi dự đoán (0.000 %) |


## Huấn luyện (chỉ DS1)

C0 (CNN trên nhịp sạch, chọn epoch theo DS1_val sạch):

| seed | epoch tốt nhất | epoch chạy | val sạch macro-F1 | giây |
|---|---|---|---|---|
| 0 | 12 | 20 | 0.5927 | 24 |
| 1 | 8 | 16 | 0.5826 | 11 |
| 2 | 7 | 15 | 0.5452 | 10 |

Chọn lambda trên DS1_val (seed 0): {'0.1': 0.7095126456098946, '1': 0.6966298293745031} -> **lambda = 0.1**.

| lambda | seed | epoch tốt nhất | val macro-F1 epoch 0 -> best | val F1 V best | val RMSE 0 -> best | val r 0 -> best | giây |
|---|---|---|---|---|---|---|---|
| 0.1 | 0 | 14/40 | 0.3988 -> 0.7095 | 0.652 | 0.1465 -> 0.1336 | 0.242 -> 0.331 | 845 |
| 0.1 | 1 | 12/40 | 0.4108 -> 0.7091 | 0.635 | 0.1465 -> 0.1338 | 0.242 -> 0.309 | 841 |
| 0.1 | 2 | 14/40 | 0.3374 -> 0.7132 | 0.637 | 0.1465 -> 0.1323 | 0.242 -> 0.325 | 844 |
| 1 | 0 | 14/40 | 0.3988 -> 0.6966 | 0.625 | 0.1465 -> 0.1532 | 0.242 -> 0.359 | 842 |

## Thời gian

- dựng dữ liệu: 4 s
- C0: 52 s
- fine-tune (lần chạy này): 3398 s
- đánh giá DS2: 547 s
- metric, bootstrap, hình: 8 s

## Thiết kế và hạn chế

- Cắt nhịp khả vi: đầu ra U-Net (thang noisy_ref) -> mV bằng min/max của tín hiệu nhiễu -> indexing nâng cao tại `rel + [-before, after)` -> z-score (ddof 0, chặn 1e-8), khớp `cut_beats` numpy (`tests/test_task_aware.py`).
- C7 (joint): U-Net khởi tạo từ checkpoint thuần (C4), CNN khởi tạo từ C0 cùng seed (huấn luyện lại trên nhịp sạch với đúng config/seed của C6; so khớp với C0 của C6 ở mục kiểm tra nhất quán). Gradient của MSE + lambda * CE vào CẢ U-Net và CNN.
- Khi huấn luyện, CNN ở train mode (BN cập nhật running mean/var, dropout bật); khi validate/test ở eval. BN của U-Net giữ thống kê cố định như C6. Adam, hai nhóm tham số (lr U-Net `finetune.lr`, lr CNN `finetune.lr_classifier`).
- MSE trên thang noisy_ref như khi huấn luyện U-Net; CE có trọng số lớp nghịch tần suất trên nhịp N/S/V DS1_train.
- RR lấy từ annotation (không chịu ảnh hưởng nhiễu), chuẩn hóa bằng trung bình/độ lệch chuẩn DS1_train như C0 và C2.
- Nhịp có cửa sổ vượt biên đoạn 1024 mẫu bị bỏ theo quy tắc hiện có (khoảng 80 % số nhịp DS2 được đánh giá). F, Q không phân loại.
- Chọn epoch và lambda chỉ trên DS1_val (nhiễu cố định, cùng vùng 70 % NSTDB với train). DS2 chỉ đánh giá một lần cuối.
- Epoch 0 (U-Net thuần + C0, tức C4) là ứng viên chọn epoch: nếu fine-tune không cải thiện val thì C7 của seed đó trùng C4.
- Nhiễu train và thứ tự đoạn sinh như C6 (`default_rng([noise_seed, seed, epoch])`, cùng noise_seed), nên 30 epoch đầu C7 thấy đúng dữ liệu C6 đã thấy; C7 chạy 40 epoch. Không có đối chứng lambda = 0 riêng: dùng lambda0 của C6.
- C7 dùng CNN riêng của nó trên DS2, nên C7 - C6 gộp hai thay đổi (CNN học trên tín hiệu lọc + U-Net học tiếp) so với C6.
- C2, C4r (CNN học lại trên tín hiệu lọc U-Net thuần), C6, lambda0 nạp từ counts.npz của các lần chạy trước khi ghép cặp được (cùng bản ghi, lưới, số nhịp thật theo lớp; nhiễu test sinh tất định từ cùng denoise_config). C0, C1, C4, C7 tính trong lần này.
- Tỉ lệ biên độ QRS: peak-to-peak (mV) trong cửa sổ ±`eval.qrs.half_window_ms` quanh R (annotation) của tín hiệu lọc chia cho của tín hiệu sạch, trên nhịp N/S/V DS2 được phân loại; bỏ nhịp có QRS sạch < `min_clean_ptp_mv`. Trung vị và IQR tính từ histogram log2 (bin 0.02 log2), gộp 20 tổ hợp và các seed. 1 = đúng biên độ; > 1 phóng đại; < 1 làm phẳng.
- C4 là MỘT U-Net (1 seed huấn luyện) dùng với 3 CNN; C7 có 3 U-Net (mỗi seed CNN một lần fine-tune). Độ lệch chuẩn seed vì thế không phản ánh biến thiên khởi tạo của U-Net thuần.
- Bootstrap theo 22 bản ghi DS2 (S tập trung ở ít bản ghi, nên kèm phân tích bỏ 232). Mỗi nhịp xuất hiện ở 20 tổ hợp: các mẫu không độc lập.
