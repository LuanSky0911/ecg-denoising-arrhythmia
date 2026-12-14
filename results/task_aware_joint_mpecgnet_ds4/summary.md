# C7: MP-ECGNet + CNN task-aware chung (Dataset IV, SNR [-10, 10] dB), CNN N/S/V sóng + RR

Dữ liệu từ `configs/denoise_mpecgnet_dataset4.yaml`: SNR train/val {'uniform': [-10, 10]} / {'uniform': [-10, 10]}, test [-10.0, -5.0, -1.0, 0.0, 3.0, 5.0, 7.0, 10.0] dB x ['bw', 'ma', 'em', 'mix']; nhiễu NSTDB tách 70/30 theo thời gian. Bộ khử nhiễu thuần `mp_ecgnet` sha256 `59cb1c333006`, suy luận fp16; loss khử nhiễu `mp`, huấn luyện fp32. CNN, RR, cửa sổ nhịp từ `configs/classify_ds1ds2_cnn.yaml`. C0/C7 seed [0, 1, 2]; chế độ fine-tune joint (bộ khử nhiễu + CNN cùng học); lambda chọn 0.1. Đối chứng lambda = 0 seed không chạy. Thiết bị cuda.

Kiểm tra quá đẹp (macro-F1 > 0.95, F1 S > 0.9): không có nhóm nào vượt.

## Tiêu chí chốt trước (gộp 32 tổ hợp, mọi bản ghi DS2, bootstrap 95 % theo bản ghi)

- **Tối thiểu, CI(F1 V C7 - C6) > 0:** +0.079 [+0.038, +0.144] -> **ĐẠT**
- **Tối thiểu (hoặc), C7 ≈ hoặc > C4r (F1 V và macro-F1):** F1 V +0.007 [-0.042, +0.035], macro-F1 -0.019 [-0.063, +0.022] -> **ĐẠT**; tiêu chí tối thiểu chung: **ĐẠT**
- **Tốt, C7 ≈ hoặc > C2 (F1 V):** C7 - C2 = -0.028 [-0.080, +0.001]: C7 tương đương (CI chứa 0) so với C2 -> **ĐẠT**
- **Tốt, C7 ≈ hoặc > C2 (macro-F1):** C7 - C2 = -0.010 [-0.067, +0.030]: C7 tương đương (CI chứa 0) so với C2 -> **ĐẠT**
- **Ràng buộc, Pearson r C7 không giảm quá 0.05 so với C4:** C4 0.875, C7 0.881 (giảm -0.006) -> **ĐẠT**

- C2 nạp từ `results/ds1ds2_cnn_kaggle/counts.npz` (`NSV__waveform_rr`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 8, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- C4r nạp từ `results/ds1ds2_cnn_filtered/counts.npz` (`NSV__waveform_rr`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 8, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- C4 nạp từ `results/task_aware_mpecgnet_ds4/counts.npz` (`NSV__C4`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 8, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- C6 nạp từ `results/task_aware_mpecgnet_ds4/counts.npz` (`NSV__C6`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 8, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- L0 nạp từ `results/task_aware_mpecgnet_ds4/counts.npz` (`NSV__L0`, 3 seed): cùng 22 bản ghi, cùng lưới 4 x 8, cùng số nhịp thật theo từng (nhiễu, SNR, bản ghi, lớp). Nhiễu test sinh từ cùng `Dataset4Data.test_chunks()` (cùng denoise_config, eval_seed) nên cùng tín hiệu nhiễu theo cách dựng.
- Chất lượng tín hiệu C4 (RMSE, Pearson r, SNR_imp) lấy từ `results/task_aware_mpecgnet_ds4/signal_quality.csv`.
- Chất lượng tín hiệu C6 (RMSE, Pearson r, SNR_imp) lấy từ `results/task_aware_mpecgnet_ds4/signal_quality.csv`.
- Tỉ lệ biên độ QRS C4 nạp từ `results/task_aware_mpecgnet_ds4/qrs_hist.npz` (cùng bin, lớp, lưới; histogram C1 trùng lần này).
- Tỉ lệ biên độ QRS C6 nạp từ `results/task_aware_mpecgnet_ds4/qrs_hist.npz` (cùng bin, lớp, lưới; histogram C1 trùng lần này).
- Hình nhịp V: thêm C4, L0, C6 từ `results/task_aware_mpecgnet_ds4/example_beats.npz` (cùng nhịp, cùng tín hiệu).

## Gộp 32 tổ hợp (trung bình ± SD giữa seed CNN)

| điều kiện | macro-F1 | F1 N | F1 S | F1 V | Se S | +P S | Se V | +P V |
|---|---|---|---|---|---|---|---|---|
| C0 sạch | 0.684 ± 0.002 | 0.965 ± 0.010 | 0.162 ± 0.035 | 0.925 ± 0.021 | 0.154 ± 0.081 | 0.197 ± 0.031 | 0.931 ± 0.027 | 0.923 ± 0.064 |
| C1 nhiễu | 0.617 ± 0.002 | 0.950 ± 0.016 | 0.184 ± 0.067 | 0.716 ± 0.045 | 0.193 ± 0.138 | 0.211 ± 0.018 | 0.738 ± 0.075 | 0.712 ± 0.129 |
| C2 CNN học trên nhiễu | 0.780 ± 0.022 | 0.955 ± 0.010 | 0.485 ± 0.057 | 0.899 ± 0.010 | 0.915 ± 0.008 | 0.332 ± 0.052 | 0.927 ± 0.015 | 0.874 ± 0.018 |
| C4 MP-ECGNet thuần + C0 | 0.633 ± 0.021 | 0.954 ± 0.016 | 0.196 ± 0.032 | 0.749 ± 0.078 | 0.173 ± 0.076 | 0.260 ± 0.045 | 0.941 ± 0.022 | 0.629 ± 0.111 |
| C4r CNN học lại trên tín hiệu lọc MP-ECGNet | 0.793 ± 0.011 | 0.966 ± 0.004 | 0.549 ± 0.048 | 0.864 ± 0.030 | 0.876 ± 0.063 | 0.403 ± 0.057 | 0.880 ± 0.060 | 0.859 ± 0.106 |
| lambda=0 (chỉ loss gốc MP-ECGNet) | 0.654 ± 0.010 | 0.957 ± 0.014 | 0.216 ± 0.048 | 0.788 ± 0.060 | 0.200 ± 0.107 | 0.279 ± 0.043 | 0.925 ± 0.030 | 0.693 ± 0.102 |
| C6 MP-ECGNet task-aware | 0.656 ± 0.014 | 0.959 ± 0.011 | 0.208 ± 0.029 | 0.800 ± 0.054 | 0.186 ± 0.071 | 0.261 ± 0.038 | 0.921 ± 0.027 | 0.713 ± 0.101 |
| C7 MP-ECGNet + CNN task-aware chung | 0.770 ± 0.025 | 0.967 ± 0.004 | 0.469 ± 0.075 | 0.874 ± 0.005 | 0.597 ± 0.081 | 0.387 ± 0.073 | 0.915 ± 0.016 | 0.838 ± 0.021 |

### F1 V theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)

| SNR / nhiễu | C0 sạch | C1 nhiễu | C2 CNN học trên nhiễu | C4 MP-ECGNet thuần + C0 | C4r CNN học lại trên tín hiệu lọc MP-ECGNet | lambda=0 (chỉ loss gốc MP-ECGNet) | C6 MP-ECGNet task-aware | C7 MP-ECGNet + CNN task-aware chung |
|---|---|---|---|---|---|---|---|---|
| -10 | 0.925 ± 0.021 | 0.381 ± 0.039 | 0.769 ± 0.023 | 0.475 ± 0.087 | 0.719 ± 0.060 | 0.530 ± 0.091 | 0.551 ± 0.097 | 0.720 ± 0.023 |
| -5 | 0.925 ± 0.021 | 0.565 ± 0.040 | 0.862 ± 0.014 | 0.667 ± 0.089 | 0.831 ± 0.039 | 0.715 ± 0.079 | 0.728 ± 0.073 | 0.838 ± 0.004 |
| -1 | 0.925 ± 0.021 | 0.703 ± 0.040 | 0.907 ± 0.006 | 0.782 ± 0.075 | 0.879 ± 0.024 | 0.816 ± 0.054 | 0.826 ± 0.047 | 0.888 ± 0.007 |
| 0 | 0.925 ± 0.021 | 0.734 ± 0.039 | 0.915 ± 0.008 | 0.808 ± 0.071 | 0.887 ± 0.021 | 0.839 ± 0.048 | 0.847 ± 0.041 | 0.897 ± 0.009 |
| 3 | 0.925 ± 0.021 | 0.803 ± 0.037 | 0.932 ± 0.004 | 0.853 ± 0.061 | 0.901 ± 0.017 | 0.879 ± 0.035 | 0.885 ± 0.026 | 0.913 ± 0.012 |
| 5 | 0.925 ± 0.021 | 0.839 ± 0.038 | 0.938 ± 0.004 | 0.874 ± 0.056 | 0.906 ± 0.017 | 0.897 ± 0.028 | 0.905 ± 0.017 | 0.920 ± 0.015 |
| 7 | 0.925 ± 0.021 | 0.865 ± 0.038 | 0.943 ± 0.006 | 0.888 ± 0.050 | 0.911 ± 0.016 | 0.910 ± 0.023 | 0.915 ± 0.014 | 0.924 ± 0.016 |
| 10 | 0.925 ± 0.021 | 0.893 ± 0.032 | 0.949 ± 0.007 | 0.902 ± 0.045 | 0.913 ± 0.016 | 0.923 ± 0.015 | 0.928 ± 0.010 | 0.928 ± 0.016 |
| bw | 0.925 ± 0.021 | 0.847 ± 0.009 | 0.943 ± 0.010 | 0.849 ± 0.069 | 0.904 ± 0.019 | 0.886 ± 0.038 | 0.893 ± 0.028 | 0.918 ± 0.015 |
| ma | 0.925 ± 0.021 | 0.712 ± 0.051 | 0.894 ± 0.012 | 0.725 ± 0.086 | 0.859 ± 0.048 | 0.763 ± 0.070 | 0.780 ± 0.063 | 0.858 ± 0.005 |
| em | 0.925 ± 0.021 | 0.626 ± 0.101 | 0.879 ± 0.018 | 0.724 ± 0.071 | 0.847 ± 0.020 | 0.764 ± 0.061 | 0.769 ± 0.058 | 0.866 ± 0.002 |
| mix | 0.925 ± 0.021 | 0.727 ± 0.035 | 0.883 ± 0.011 | 0.711 ± 0.080 | 0.849 ± 0.036 | 0.752 ± 0.065 | 0.771 ± 0.061 | 0.858 ± 0.003 |

### macro-F1 theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)

| SNR / nhiễu | C0 sạch | C1 nhiễu | C2 CNN học trên nhiễu | C4 MP-ECGNet thuần + C0 | C4r CNN học lại trên tín hiệu lọc MP-ECGNet | lambda=0 (chỉ loss gốc MP-ECGNet) | C6 MP-ECGNet task-aware | C7 MP-ECGNet + CNN task-aware chung |
|---|---|---|---|---|---|---|---|---|
| -10 | 0.684 ± 0.002 | 0.482 ± 0.004 | 0.728 ± 0.024 | 0.520 ± 0.038 | 0.723 ± 0.016 | 0.550 ± 0.037 | 0.553 ± 0.046 | 0.695 ± 0.025 |
| -5 | 0.684 ± 0.002 | 0.558 ± 0.007 | 0.763 ± 0.024 | 0.603 ± 0.028 | 0.774 ± 0.012 | 0.629 ± 0.022 | 0.631 ± 0.028 | 0.752 ± 0.024 |
| -1 | 0.684 ± 0.002 | 0.615 ± 0.006 | 0.781 ± 0.024 | 0.647 ± 0.019 | 0.798 ± 0.013 | 0.665 ± 0.009 | 0.666 ± 0.014 | 0.776 ± 0.023 |
| 0 | 0.684 ± 0.002 | 0.625 ± 0.007 | 0.784 ± 0.023 | 0.656 ± 0.016 | 0.802 ± 0.014 | 0.673 ± 0.005 | 0.673 ± 0.011 | 0.780 ± 0.024 |
| 3 | 0.684 ± 0.002 | 0.653 ± 0.008 | 0.792 ± 0.022 | 0.672 ± 0.013 | 0.811 ± 0.013 | 0.688 ± 0.004 | 0.687 ± 0.005 | 0.789 ± 0.025 |
| 5 | 0.684 ± 0.002 | 0.666 ± 0.007 | 0.796 ± 0.021 | 0.680 ± 0.011 | 0.814 ± 0.013 | 0.695 ± 0.006 | 0.696 ± 0.006 | 0.790 ± 0.025 |
| 7 | 0.684 ± 0.002 | 0.672 ± 0.007 | 0.798 ± 0.020 | 0.682 ± 0.009 | 0.817 ± 0.013 | 0.698 ± 0.008 | 0.697 ± 0.008 | 0.794 ± 0.027 |
| 10 | 0.684 ± 0.002 | 0.681 ± 0.007 | 0.803 ± 0.020 | 0.687 ± 0.009 | 0.818 ± 0.012 | 0.701 ± 0.011 | 0.701 ± 0.010 | 0.796 ± 0.029 |
| bw | 0.684 ± 0.002 | 0.667 ± 0.024 | 0.800 ± 0.019 | 0.671 ± 0.017 | 0.811 ± 0.014 | 0.692 ± 0.001 | 0.688 ± 0.006 | 0.794 ± 0.029 |
| ma | 0.684 ± 0.002 | 0.601 ± 0.036 | 0.776 ± 0.027 | 0.616 ± 0.025 | 0.787 ± 0.020 | 0.638 ± 0.015 | 0.637 ± 0.020 | 0.756 ± 0.032 |
| em | 0.684 ± 0.002 | 0.587 ± 0.035 | 0.772 ± 0.020 | 0.631 ± 0.019 | 0.789 ± 0.015 | 0.650 ± 0.010 | 0.655 ± 0.013 | 0.768 ± 0.018 |
| mix | 0.684 ± 0.002 | 0.622 ± 0.009 | 0.773 ± 0.023 | 0.617 ± 0.022 | 0.786 ± 0.011 | 0.640 ± 0.013 | 0.644 ± 0.018 | 0.763 ± 0.024 |

### F1 S theo SNR (gộp loại nhiễu) và theo loại nhiễu (gộp SNR)

| SNR / nhiễu | C0 sạch | C1 nhiễu | C2 CNN học trên nhiễu | C4 MP-ECGNet thuần + C0 | C4r CNN học lại trên tín hiệu lọc MP-ECGNet | lambda=0 (chỉ loss gốc MP-ECGNet) | C6 MP-ECGNet task-aware | C7 MP-ECGNet + CNN task-aware chung |
|---|---|---|---|---|---|---|---|---|
| -10 | 0.162 ± 0.035 | 0.143 ± 0.068 | 0.468 ± 0.060 | 0.188 ± 0.016 | 0.500 ± 0.049 | 0.206 ± 0.022 | 0.188 ± 0.017 | 0.412 ± 0.054 |
| -5 | 0.162 ± 0.035 | 0.170 ± 0.069 | 0.474 ± 0.058 | 0.198 ± 0.027 | 0.529 ± 0.051 | 0.221 ± 0.042 | 0.212 ± 0.018 | 0.452 ± 0.066 |
| -1 | 0.162 ± 0.035 | 0.191 ± 0.070 | 0.482 ± 0.059 | 0.200 ± 0.036 | 0.547 ± 0.049 | 0.218 ± 0.053 | 0.211 ± 0.027 | 0.471 ± 0.070 |
| 0 | 0.162 ± 0.035 | 0.189 ± 0.073 | 0.484 ± 0.057 | 0.200 ± 0.037 | 0.552 ± 0.050 | 0.217 ± 0.051 | 0.208 ± 0.029 | 0.473 ± 0.076 |
| 3 | 0.162 ± 0.035 | 0.200 ± 0.073 | 0.488 ± 0.057 | 0.197 ± 0.035 | 0.562 ± 0.048 | 0.218 ± 0.053 | 0.209 ± 0.031 | 0.483 ± 0.078 |
| 5 | 0.162 ± 0.035 | 0.199 ± 0.067 | 0.492 ± 0.056 | 0.199 ± 0.034 | 0.565 ± 0.046 | 0.220 ± 0.055 | 0.215 ± 0.038 | 0.481 ± 0.081 |
| 7 | 0.162 ± 0.035 | 0.190 ± 0.065 | 0.494 ± 0.053 | 0.192 ± 0.036 | 0.570 ± 0.044 | 0.216 ± 0.055 | 0.207 ± 0.043 | 0.486 ± 0.087 |
| 10 | 0.162 ± 0.035 | 0.188 ± 0.060 | 0.500 ± 0.054 | 0.191 ± 0.034 | 0.572 ± 0.044 | 0.212 ± 0.056 | 0.208 ± 0.047 | 0.488 ± 0.090 |
| bw | 0.162 ± 0.035 | 0.193 ± 0.087 | 0.497 ± 0.051 | 0.200 ± 0.032 | 0.559 ± 0.048 | 0.222 ± 0.052 | 0.205 ± 0.034 | 0.493 ± 0.089 |
| ma | 0.162 ± 0.035 | 0.130 ± 0.075 | 0.479 ± 0.058 | 0.169 ± 0.027 | 0.537 ± 0.043 | 0.195 ± 0.042 | 0.175 ± 0.019 | 0.442 ± 0.096 |
| em | 0.162 ± 0.035 | 0.210 ± 0.043 | 0.482 ± 0.060 | 0.220 ± 0.035 | 0.555 ± 0.060 | 0.232 ± 0.051 | 0.241 ± 0.036 | 0.473 ± 0.048 |
| mix | 0.162 ± 0.035 | 0.185 ± 0.073 | 0.482 ± 0.058 | 0.192 ± 0.032 | 0.545 ± 0.048 | 0.215 ± 0.045 | 0.207 ± 0.024 | 0.464 ± 0.071 |

## Hiệu ghép cặp B - A (bootstrap theo bản ghi, 95 %)

### Tập bản ghi `all`, gộp 32 tổ hợp

| B - A | metric | hiệu [CI] |
|---|---|---|
| C7 - C2 | macro-F1 | -0.010 [-0.067, +0.030] |
| C7 - C2 | F1 N | +0.012 [-0.005, +0.028] |
| C7 - C2 | F1 S | -0.016 [-0.137, +0.077] |
| C7 - C2 | F1 V | -0.028 [-0.080, +0.001] |
| C7 - C4r | macro-F1 | -0.019 [-0.063, +0.022] |
| C7 - C4r | F1 N | +0.001 [-0.012, +0.010] |
| C7 - C4r | F1 S | -0.065 [-0.166, +0.032] |
| C7 - C4r | F1 V | +0.007 [-0.042, +0.035] |
| C7 - C6 | macro-F1 | +0.096 [+0.004, +0.189] |
| C7 - C6 | F1 N | +0.009 [-0.004, +0.029] |
| C7 - C6 | F1 S | +0.202 [-0.048, +0.471] |
| C7 - C6 | F1 V | +0.079 [+0.038, +0.144] |
| C7 - C4 | macro-F1 | +0.118 [+0.015, +0.220] |
| C7 - C4 | F1 N | +0.014 [-0.000, +0.034] |
| C7 - C4 | F1 S | +0.210 [-0.057, +0.495] |
| C7 - C4 | F1 V | +0.131 [+0.071, +0.213] |
| C6 - C4 | macro-F1 | +0.022 [+0.010, +0.033] |
| C6 - C4 | F1 N | +0.005 [+0.002, +0.009] |
| C6 - C4 | F1 S | +0.008 [-0.012, +0.023] |
| C6 - C4 | F1 V | +0.052 [+0.030, +0.077] |
| C6 - L0 | macro-F1 | +0.002 [-0.005, +0.009] |
| C6 - L0 | F1 N | +0.002 [-0.000, +0.003] |
| C6 - L0 | F1 S | -0.007 [-0.022, +0.007] |
| C6 - L0 | F1 V | +0.012 [+0.000, +0.023] |

### Tập bản ghi `excl_232`, gộp 32 tổ hợp

| B - A | metric | hiệu [CI] |
|---|---|---|
| C7 - C2 | macro-F1 | +0.015 [-0.011, +0.036] |
| C7 - C2 | F1 N | +0.018 [+0.006, +0.031] |
| C7 - C2 | F1 S | +0.043 [-0.016, +0.085] |
| C7 - C2 | F1 V | -0.015 [-0.045, +0.006] |
| C7 - C4r | macro-F1 | +0.008 [-0.019, +0.026] |
| C7 - C4r | F1 N | +0.006 [+0.000, +0.013] |
| C7 - C4r | F1 S | +0.004 [-0.065, +0.040] |
| C7 - C4r | F1 V | +0.015 [-0.023, +0.041] |
| C7 - C6 | macro-F1 | +0.021 [-0.000, +0.051] |
| C7 - C6 | F1 N | +0.001 [-0.006, +0.008] |
| C7 - C6 | F1 S | -0.017 [-0.056, +0.045] |
| C7 - C6 | F1 V | +0.080 [+0.038, +0.146] |
| C7 - C4 | macro-F1 | +0.037 [+0.010, +0.072] |
| C7 - C4 | F1 N | +0.007 [-0.002, +0.017] |
| C7 - C4 | F1 S | -0.024 [-0.066, +0.041] |
| C7 - C4 | F1 V | +0.126 [+0.068, +0.211] |
| C6 - C4 | macro-F1 | +0.015 [+0.008, +0.023] |
| C6 - C4 | F1 N | +0.006 [+0.003, +0.009] |
| C6 - C4 | F1 S | -0.006 [-0.015, -0.000] |
| C6 - C4 | F1 V | +0.046 [+0.028, +0.067] |
| C6 - L0 | macro-F1 | +0.005 [-0.000, +0.010] |
| C6 - L0 | F1 N | +0.002 [+0.000, +0.004] |
| C6 - L0 | F1 S | +0.001 [-0.007, +0.008] |
| C6 - L0 | F1 V | +0.012 [+0.001, +0.024] |

### F1 V C7 - C2 theo SNR x loại nhiễu

| SNR | bw | ma | em | mix | gộp |
|---|---|---|---|---|---|
| -10 | -0.040 [-0.103, -0.003] | -0.072 [-0.148, -0.009] | -0.031 [-0.095, +0.026] | -0.057 [-0.111, -0.010] | -0.050 [-0.109, -0.005] |
| -5 | -0.030 [-0.094, +0.001] | -0.041 [-0.125, +0.015] | -0.013 [-0.075, +0.053] | -0.025 [-0.081, +0.019] | -0.027 [-0.082, +0.012] |
| -1 | -0.024 [-0.084, +0.002] | -0.038 [-0.114, +0.005] | -0.008 [-0.049, +0.042] | -0.018 [-0.064, +0.018] | -0.022 [-0.071, +0.008] |
| 0 | -0.025 [-0.083, +0.001] | -0.031 [-0.108, +0.013] | -0.006 [-0.047, +0.046] | -0.019 [-0.070, +0.019] | -0.020 [-0.070, +0.011] |
| 3 | -0.028 [-0.096, +0.001] | -0.028 [-0.096, +0.007] | -0.012 [-0.040, +0.019] | -0.018 [-0.065, +0.012] | -0.022 [-0.071, +0.004] |
| 5 | -0.029 [-0.089, -0.002] | -0.027 [-0.095, +0.007] | -0.006 [-0.041, +0.025] | -0.019 [-0.070, +0.007] | -0.020 [-0.072, +0.004] |
| 7 | -0.026 [-0.085, -0.001] | -0.027 [-0.094, +0.004] | -0.010 [-0.040, +0.014] | -0.022 [-0.073, +0.002] | -0.022 [-0.073, +0.001] |
| 10 | -0.029 [-0.090, -0.003] | -0.030 [-0.103, -0.000] | -0.014 [-0.045, +0.004] | -0.024 [-0.081, -0.000] | -0.024 [-0.080, -0.001] |

### F1 V C7 - C4r theo SNR x loại nhiễu

| SNR | bw | ma | em | mix | gộp |
|---|---|---|---|---|---|
| -10 | +0.013 [-0.042, +0.044] | -0.015 [-0.062, +0.020] | +0.008 [-0.029, +0.037] | -0.007 [-0.045, +0.020] | -0.001 [-0.044, +0.028] |
| -5 | +0.010 [-0.047, +0.043] | -0.014 [-0.082, +0.025] | +0.013 [-0.016, +0.033] | +0.005 [-0.044, +0.033] | +0.004 [-0.047, +0.032] |
| -1 | +0.008 [-0.053, +0.044] | -0.010 [-0.079, +0.025] | +0.021 [-0.008, +0.044] | +0.003 [-0.049, +0.032] | +0.005 [-0.045, +0.034] |
| 0 | +0.012 [-0.042, +0.046] | -0.008 [-0.079, +0.029] | +0.020 [-0.008, +0.041] | +0.003 [-0.049, +0.033] | +0.007 [-0.043, +0.035] |
| 3 | +0.009 [-0.052, +0.048] | -0.001 [-0.063, +0.033] | +0.019 [-0.014, +0.043] | +0.006 [-0.044, +0.035] | +0.008 [-0.043, +0.038] |
| 5 | +0.012 [-0.041, +0.047] | +0.003 [-0.058, +0.038] | +0.018 [-0.017, +0.042] | +0.012 [-0.037, +0.043] | +0.011 [-0.038, +0.042] |
| 7 | +0.013 [-0.041, +0.050] | +0.005 [-0.052, +0.038] | +0.017 [-0.017, +0.041] | +0.008 [-0.044, +0.038] | +0.011 [-0.038, +0.041] |
| 10 | +0.013 [-0.040, +0.052] | +0.010 [-0.050, +0.050] | +0.014 [-0.027, +0.041] | +0.014 [-0.035, +0.046] | +0.013 [-0.037, +0.047] |

### F1 V C7 - C6 theo SNR x loại nhiễu

| SNR | bw | ma | em | mix | gộp |
|---|---|---|---|---|---|
| -10 | +0.118 [+0.063, +0.194] | +0.164 [+0.112, +0.209] | +0.177 [+0.121, +0.226] | +0.163 [+0.117, +0.205] | +0.165 [+0.112, +0.213] |
| -5 | +0.042 [+0.018, +0.085] | +0.114 [+0.055, +0.175] | +0.137 [+0.054, +0.233] | +0.127 [+0.068, +0.195] | +0.112 [+0.053, +0.185] |
| -1 | +0.011 [-0.007, +0.033] | +0.069 [+0.025, +0.126] | +0.086 [+0.022, +0.202] | +0.080 [+0.030, +0.155] | +0.065 [+0.024, +0.135] |
| 0 | +0.009 [-0.010, +0.028] | +0.056 [+0.021, +0.106] | +0.075 [+0.016, +0.188] | +0.067 [+0.023, +0.141] | +0.054 [+0.019, +0.120] |
| 3 | -0.001 [-0.030, +0.019] | +0.036 [+0.013, +0.075] | +0.043 [-0.002, +0.133] | +0.037 [+0.012, +0.084] | +0.030 [+0.007, +0.073] |
| 5 | -0.000 [-0.026, +0.018] | +0.023 [+0.008, +0.048] | +0.025 [-0.007, +0.079] | +0.019 [+0.001, +0.051] | +0.017 [+0.001, +0.045] |
| 7 | -0.003 [-0.030, +0.015] | +0.016 [+0.005, +0.032] | +0.016 [-0.010, +0.055] | +0.014 [-0.007, +0.043] | +0.011 [-0.006, +0.034] |
| 10 | -0.007 [-0.038, +0.014] | +0.000 [-0.018, +0.014] | +0.003 [-0.022, +0.026] | +0.005 [-0.013, +0.021] | +0.000 [-0.022, +0.017] |

## Chất lượng tín hiệu trên DS2 (trung bình theo đoạn, rồi theo SNR và seed)

| điều kiện | nhiễu | RMSE mV | Pearson r | SNR_imp dB |
|---|---|---|---|---|
| C1 nhiễu | bw | 0.526 | 0.711 | 0.00 |
| C1 nhiễu | em | 0.526 | 0.633 | 0.00 |
| C1 nhiễu | ma | 0.526 | 0.687 | 0.00 |
| C1 nhiễu | mix | 0.526 | 0.666 | 0.00 |
| C4 MP-ECGNet thuần + C0 | bw | 0.331 | 0.911 | 4.35 |
| C4 MP-ECGNet thuần + C0 | em | 0.247 | 0.845 | 5.68 |
| C4 MP-ECGNet thuần + C0 | ma | 0.324 | 0.884 | 4.10 |
| C4 MP-ECGNet thuần + C0 | mix | 0.306 | 0.862 | 4.41 |
| C6 MP-ECGNet task-aware | bw | 0.324 | 0.917 | 4.50 |
| C6 MP-ECGNet task-aware | em | 0.251 | 0.852 | 5.62 |
| C6 MP-ECGNet task-aware | ma | 0.324 | 0.891 | 4.20 |
| C6 MP-ECGNet task-aware | mix | 0.306 | 0.868 | 4.48 |
| C7 MP-ECGNet + CNN task-aware chung | bw | 0.332 | 0.915 | 4.20 |
| C7 MP-ECGNet + CNN task-aware chung | em | 0.258 | 0.853 | 5.35 |
| C7 MP-ECGNet + CNN task-aware chung | ma | 0.331 | 0.889 | 3.95 |
| C7 MP-ECGNet + CNN task-aware chung | mix | 0.313 | 0.868 | 4.23 |
| C1 nhiễu | all | 0.526 | 0.674 | 0.00 |
| C4 MP-ECGNet thuần + C0 | all | 0.302 | 0.875 | 4.63 |
| C6 MP-ECGNet task-aware | all | 0.301 | 0.882 | 4.70 |
| C7 MP-ECGNet + CNN task-aware chung | all | 0.308 | 0.881 | 4.43 |

## Độ trung thành biên độ QRS (peak-to-peak trong ±50 ms quanh R, lọc / sạch)

Trung vị [Q1, Q3] (số nhịp), gộp mọi tổ hợp test và các seed; 1 = đúng biên độ, > 1 phóng đại, < 1 làm phẳng. C1 = tín hiệu nhiễu chưa lọc (tham chiếu).

| điều kiện | N | S | V |
|---|---|---|---|
| C1 nhiễu | 1.01 [0.99, 1.07] (n=1137472) | 1.01 [0.99, 1.04] (n=47104) | 1.01 [0.99, 1.07] (n=83040) |
| C6 MP-ECGNet task-aware | 0.95 [0.89, 1.04] (n=3412416) | 0.96 [0.90, 1.05] (n=141312) | 0.96 [0.90, 1.02] (n=249120) |
| C4 MP-ECGNet thuần + C0 | 0.93 [0.89, 0.97] (n=1137472) | 0.94 [0.90, 0.97] (n=47104) | 0.94 [0.89, 0.98] (n=83040) |
| C7 MP-ECGNet + CNN task-aware chung | 0.99 [0.93, 1.04] (n=3412416) | 1.00 [0.94, 1.04] (n=141312) | 0.99 [0.93, 1.04] (n=249120) |


Lớp V theo loại nhiễu:

| điều kiện | bw | ma | em | mix |
|---|---|---|---|---|
| C1 nhiễu | 1.01 [0.99, 1.02] (n=20760) | 1.03 [1.00, 1.12] (n=20760) | 1.01 [0.98, 1.08] (n=20760) | 1.02 [0.99, 1.09] (n=20760) |
| C6 MP-ECGNet task-aware | 0.97 [0.93, 1.03] (n=62280) | 0.95 [0.89, 1.02] (n=62280) | 0.94 [0.87, 1.01] (n=62280) | 0.95 [0.89, 1.02] (n=62280) |
| C4 MP-ECGNet thuần + C0 | 0.95 [0.92, 0.99] (n=20760) | 0.94 [0.89, 0.98] (n=20760) | 0.92 [0.86, 0.97] (n=20760) | 0.94 [0.88, 0.98] (n=20760) |
| C7 MP-ECGNet + CNN task-aware chung | 1.00 [0.95, 1.05] (n=62280) | 0.98 [0.93, 1.04] (n=62280) | 0.97 [0.90, 1.03] (n=62280) | 0.98 [0.92, 1.04] (n=62280) |


## Kiểm tra nhất quán với lần chạy trước (confusion theo seed, nhiễu, SNR, bản ghi)

Khác nhau nhỏ có thể do GPU không tất định khi huấn luyện lại C0. Phân tích dùng C0/C1/C4 tính trong lần này (cùng C0 khởi tạo C7) và C6/lambda0 đã lưu (số đã báo cáo).

| điều kiện | kết quả | chi tiết |
|---|---|---|
| C0 | trùng hoàn toàn | 0 / 3802848 nhịp đổi dự đoán (0.000 %) |
| C1 | trùng hoàn toàn | 0 / 3802848 nhịp đổi dự đoán (0.000 %) |


## Huấn luyện (chỉ DS1)

C0 (CNN trên nhịp sạch, chọn epoch theo DS1_val sạch):

| seed | epoch tốt nhất | epoch chạy | val sạch macro-F1 | giây |
|---|---|---|---|---|
| 0 | 12 | 20 | 0.5927 | 14 |
| 1 | 8 | 16 | 0.5826 | 11 |
| 2 | 7 | 15 | 0.5452 | 10 |

Chọn lambda trên DS1_val (seed 0): {'0.1': 0.551344898069202, '1': 0.5478632682268044} -> **lambda = 0.1**.

| lambda | seed | epoch tốt nhất | val macro-F1 epoch 0 -> best | val F1 V best | val RMSE 0 -> best | val r 0 -> best | giây |
|---|---|---|---|---|---|---|---|
| 0.1 | 0 | 2/30 | 0.4934 -> 0.5513 | 0.586 | 0.1177 -> 0.1217 | 0.893 -> 0.898 | 6825 |
| 0.1 | 1 | 1/30 | 0.5151 -> 0.5158 | 0.432 | 0.1177 -> 0.1203 | 0.893 -> 0.898 | 6826 |
| 0.1 | 2 | 23/30 | 0.4346 -> 0.5285 | 0.453 | 0.1177 -> 0.1138 | 0.893 -> 0.897 | 6825 |
| 1 | 0 | 2/30 | 0.4934 -> 0.5479 | 0.565 | 0.1177 -> 0.1207 | 0.893 -> 0.895 | 6822 |

## Thời gian

- dựng dữ liệu: 3 s
- C0: 36 s
- fine-tune (lần chạy này): 27393 s
- đánh giá DS2: 10406 s
- metric, bootstrap, hình: 8 s

## Thiết kế và hạn chế

- Bộ khử nhiễu là MP-ECGNet Dataset IV (checkpoint thuần, chỉ thấy DS1). STFT/iSTFT là phép torch khả vi trong mô hình: đoạn nhiễu (thang noisy_ref) -> STFT -> (biên độ nén, pha) -> mạng -> iSTFT -> đoạn lọc (thang noisy_ref) -> mV bằng min/max của tín hiệu nhiễu (như `NoisyRefFilter`) -> cắt nhịp khả vi tại `rel + [-before, after)` -> z-score -> CNN (`tests/test_task_aware_mpecgnet.py` kiểm tra gradient qua STFT/iSTFT và khớp đường numpy/suy luận).
- Loss khử nhiễu = loss gốc của MP-ECGNet (magnitude, phase, complex, SI-SNR, trọng số 1/1/2/1 của `train.mp_loss`) qua balancer EnCodec trên (biên độ, pha); CE là thêm một thành phần của balancer với trọng số lambda x tổng trọng số khử nhiễu, nên CE chiếm tỉ lệ lambda / (1 + lambda) chuẩn gradient (lambda 0.1 -> 9 %, 1 -> 50 %). EMA của balancer khởi tạo từ checkpoint thuần. lambda = 0 là đúng loss huấn luyện gốc (đối chứng 'chỉ huấn luyện thêm'). CE có trọng số lớp nghịch tần suất (N/S/V DS1_train).
- C7 (joint): MP-ECGNet khởi tạo từ checkpoint thuần (C4), CNN khởi tạo từ C0 cùng seed (huấn luyện lại với đúng config/seed của lần chạy C6; so khớp C0/C1 ở mục kiểm tra nhất quán). CNN nhận lambda x dCE/dθ (Adam, lr `finetune.lr_classifier`), ở train mode khi học (BN cập nhật, dropout bật), eval khi validate/test. MP-ECGNet không có BN/dropout.
- RR lấy từ annotation (không chịu ảnh hưởng nhiễu), chuẩn hóa bằng trung bình/độ lệch chuẩn DS1_train như C0 và C2.
- Nhịp có cửa sổ vượt biên đoạn 1024 mẫu bị bỏ theo quy tắc hiện có (khoảng 80 % số nhịp DS2 được đánh giá). F, Q không phân loại.
- Chọn epoch và lambda chỉ trên DS1_val (nhiễu cố định, vùng 70 % NSTDB, SNR U[-10, 10]). DS2 chỉ đánh giá một lần cuối.
- Giảm tính toán có chủ đích (MP-ECGNet chậm khoảng 40 lần U-Net mỗi bước): mỗi epoch là `finetune.steps_per_epoch` bước đầu của một hoán vị ngẫu nhiên DS1_train (tập con khác nhau mỗi epoch); val dùng mỗi đoạn DS1_val một loại nhiễu luân phiên (mọi nhịp val giữ một lần); suy luận val/DS2 bằng autocast `denoiser.infer_amp` (STFT/iSTFT fp32), huấn luyện `finetune.amp`.
- Epoch 0 (MP-ECGNet thuần + C0, tức C4) là ứng viên chọn epoch: nếu fine-tune không cải thiện val thì C7 của seed đó trùng C4.
- Nhiễu train và thứ tự đoạn sinh như C6 (cùng noise_seed), nên các epoch đầu C7 thấy đúng dữ liệu C6 đã thấy. Không chạy đối chứng lambda = 0 riêng: nạp lambda0 của C6.
- C7 dùng CNN riêng của nó trên DS2, nên C7 - C6 gộp hai thay đổi (CNN học trên tín hiệu lọc + bộ khử nhiễu học tiếp).
- C2, C4r, C4, C6, lambda0 nạp từ counts.npz của các lần chạy trước khi ghép cặp được (cùng bản ghi, lưới, số nhịp thật theo lớp); chất lượng tín hiệu, tỉ lệ QRS và hình của C4/C6 nạp từ kết quả C6 (histogram C1 phải trùng). C0, C1, C7 tính trong lần này.
- C4 là MỘT MP-ECGNet (1 seed huấn luyện) dùng với 3 CNN; C6/C7 có 3 bộ lọc (mỗi seed CNN một lần fine-tune). Độ lệch chuẩn seed vì thế không phản ánh biến thiên khởi tạo của MP-ECGNet thuần.
- C2 (CNN [16, 32, 64, 64] học trên nhịp nhiễu, `results/ds1ds2_cnn_kaggle`) và C4r (CNN học lại trên tín hiệu lọc MP-ECGNet fp32, `results/ds1ds2_cnn_filtered`) chạy ở phiên Kaggle khác; ghép cặp vì cùng bản ghi, lưới 32 tổ hợp và số nhịp thật theo (nhiễu, SNR, bản ghi, lớp), nhiễu test sinh tất định từ cùng denoise_config.
- Bootstrap theo 22 bản ghi DS2 (S tập trung ở ít bản ghi, nên kèm phân tích bỏ 232). Mỗi nhịp xuất hiện ở 32 tổ hợp: các mẫu không độc lập.
- Tỉ lệ biên độ QRS: peak-to-peak (mV) trong cửa sổ ±`eval.qrs.half_window_ms` quanh R (annotation) của tín hiệu lọc chia cho của tín hiệu sạch, trên nhịp N/S/V DS2 được phân loại; bỏ nhịp có QRS sạch < `min_clean_ptp_mv`. Trung vị và IQR từ histogram log2, gộp mọi tổ hợp và seed. 1 = đúng biên độ; > 1 phóng đại; < 1 làm phẳng.
