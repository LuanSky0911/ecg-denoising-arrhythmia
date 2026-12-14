# Chẩn đoán nhánh lọc + RR (quick_ns_ds1_full)

**SƠ BỘ, không phải C2/C5/RQ2.**

Thời gian chạy lượt ghi file này: 15.9 phút (phần đã có cache không tính lại).

## Phần A: tín hiệu

Cửa sổ P: [-250, -100] ms so với R; cửa sổ QRS: [-50, 50] ms. Thang `zscore_nhip` là đúng đầu vào CNN, thang `minmax_doan` là thang của MP-ECGNet. Tỉ lệ biên độ và năng lượng là so với tín hiệu sạch cùng thang. Với nhịp S đến sớm, cửa sổ P có thể chứa cả sóng T của nhịp trước.

### Thang zscore_nhip

| lớp | SNR | vùng | n | RMSE nhiễu | RMSE lọc | r nhiễu | r lọc | biên độ nhiễu | biên độ lọc | năng lượng nhiễu | năng lượng lọc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | all | P | 76821 | 0.375 | 0.104 | 0.627 | 0.878 | 1.84 | 0.91 | 3.60 | 0.87 |
| N | all | QRS | 76821 | 0.368 | 0.158 | 0.985 | 0.995 | 0.91 | 1.00 | 0.84 | 1.00 |
| N | -1 | P | 25607 | 0.505 | 0.124 | 0.508 | 0.830 | 2.23 | 0.90 | 5.17 | 0.88 |
| N | -1 | QRS | 25607 | 0.537 | 0.202 | 0.973 | 0.992 | 0.86 | 1.00 | 0.74 | 1.00 |
| N | 3 | P | 25607 | 0.364 | 0.101 | 0.631 | 0.884 | 1.80 | 0.90 | 3.37 | 0.86 |
| N | 3 | QRS | 25607 | 0.346 | 0.151 | 0.988 | 0.996 | 0.92 | 1.00 | 0.85 | 1.00 |
| N | 7 | P | 25607 | 0.256 | 0.088 | 0.741 | 0.919 | 1.49 | 0.92 | 2.25 | 0.88 |
| N | 7 | QRS | 25607 | 0.221 | 0.122 | 0.995 | 0.998 | 0.96 | 1.00 | 0.92 | 1.00 |
| S | all | P | 1674 | 0.390 | 0.179 | 0.742 | 0.861 | 1.38 | 0.87 | 1.65 | 0.79 |
| S | all | QRS | 1674 | 0.364 | 0.203 | 0.987 | 0.994 | 0.91 | 1.00 | 0.84 | 1.02 |
| S | -1 | P | 558 | 0.531 | 0.206 | 0.648 | 0.823 | 1.57 | 0.85 | 2.01 | 0.76 |
| S | -1 | QRS | 558 | 0.529 | 0.246 | 0.976 | 0.991 | 0.84 | 0.99 | 0.73 | 1.01 |
| S | 3 | P | 558 | 0.370 | 0.175 | 0.748 | 0.858 | 1.36 | 0.87 | 1.61 | 0.81 |
| S | 3 | QRS | 558 | 0.339 | 0.202 | 0.990 | 0.995 | 0.92 | 1.00 | 0.85 | 1.01 |
| S | 7 | P | 558 | 0.267 | 0.156 | 0.831 | 0.902 | 1.22 | 0.88 | 1.33 | 0.81 |
| S | 7 | QRS | 558 | 0.225 | 0.162 | 0.995 | 0.996 | 0.96 | 1.01 | 0.92 | 1.02 |

### Thang minmax_doan

| lớp | SNR | vùng | n | RMSE nhiễu | RMSE lọc | r nhiễu | r lọc | biên độ nhiễu | biên độ lọc | năng lượng nhiễu | năng lượng lọc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| N | all | P | 76821 | 0.100 | 0.027 | 0.627 | 0.878 | 1.71 | 0.87 | 3.32 | 0.81 |
| N | all | QRS | 76821 | 0.102 | 0.038 | 0.985 | 0.995 | 0.84 | 0.96 | 0.70 | 0.93 |
| N | -1 | P | 25607 | 0.139 | 0.031 | 0.508 | 0.830 | 2.04 | 0.85 | 4.83 | 0.77 |
| N | -1 | QRS | 25607 | 0.143 | 0.046 | 0.973 | 0.992 | 0.76 | 0.94 | 0.57 | 0.90 |
| N | 3 | P | 25607 | 0.097 | 0.026 | 0.631 | 0.884 | 1.67 | 0.87 | 3.09 | 0.80 |
| N | 3 | QRS | 25607 | 0.098 | 0.037 | 0.988 | 0.996 | 0.85 | 0.96 | 0.71 | 0.93 |
| N | 7 | P | 25607 | 0.065 | 0.023 | 0.741 | 0.919 | 1.41 | 0.90 | 2.03 | 0.85 |
| N | 7 | QRS | 25607 | 0.065 | 0.030 | 0.995 | 0.998 | 0.91 | 0.98 | 0.82 | 0.96 |
| S | all | P | 1674 | 0.089 | 0.037 | 0.742 | 0.861 | 1.34 | 0.83 | 1.66 | 0.72 |
| S | all | QRS | 1674 | 0.090 | 0.042 | 0.987 | 0.994 | 0.86 | 0.96 | 0.73 | 0.94 |
| S | -1 | P | 558 | 0.128 | 0.043 | 0.648 | 0.823 | 1.51 | 0.79 | 2.07 | 0.67 |
| S | -1 | QRS | 558 | 0.130 | 0.050 | 0.976 | 0.991 | 0.77 | 0.93 | 0.60 | 0.89 |
| S | 3 | P | 558 | 0.083 | 0.037 | 0.748 | 0.858 | 1.32 | 0.83 | 1.61 | 0.73 |
| S | 3 | QRS | 558 | 0.085 | 0.042 | 0.990 | 0.995 | 0.86 | 0.96 | 0.73 | 0.94 |
| S | 7 | P | 558 | 0.057 | 0.032 | 0.831 | 0.902 | 1.20 | 0.86 | 1.32 | 0.77 |
| S | 7 | QRS | 558 | 0.056 | 0.034 | 0.995 | 0.996 | 0.93 | 0.99 | 0.86 | 0.99 |

### Lọc so với nhiễu theo bản ghi (thang z-score, gộp SNR)

| vùng | lớp | hiệu RMSE | bản ghi RMSE tốt hơn | hiệu r | bản ghi r tốt hơn |
|---|---|---|---|---|---|
| P | N | -0.270 | 15/15 | +0.251 | 15/15 |
| P | S | -0.210 | 9/9 | +0.119 | 9/9 |
| QRS | N | -0.210 | 15/15 | +0.010 | 15/15 |
| QRS | S | -0.161 | 9/9 | +0.007 | 7/9 |

Hình: `figures/mean_beats.png`, `figures/example_s_beats.png`.

## Phần B: early stopping so với epoch cố định

Epoch cố định: CNN 11, chỉ RR 19, lấy từ best_epoch theo val của lần trước (xem config). Train trên đúng các bản ghi train cũ, không dùng val, lấy mô hình ở epoch cuối.

### Phạm vi: tat_ca

| nhánh | macro-F1 early | macro-F1 cố định | F1 S early | F1 S cố định | recall S early | recall S cố định |
|---|---|---|---|---|---|---|
| khong_loc | 0.483 ± 0.002 | 0.474 ± 0.038 | 0.038 ± 0.015 | 0.055 ± 0.016 | 0.130 ± 0.071 | 0.226 ± 0.086 |
| mp_ecgnet | 0.463 ± 0.020 | 0.456 ± 0.027 | 0.047 ± 0.028 | 0.063 ± 0.023 | 0.249 ± 0.165 | 0.390 ± 0.095 |
| khong_loc_rr | 0.665 ± 0.044 | 0.594 ± 0.036 | 0.353 ± 0.087 | 0.247 ± 0.053 | 0.564 ± 0.163 | 0.799 ± 0.051 |
| mp_ecgnet_rr | 0.577 ± 0.041 | 0.531 ± 0.019 | 0.203 ± 0.065 | 0.144 ± 0.036 | 0.518 ± 0.027 | 0.589 ± 0.161 |
| chi_rr | 0.745 ± 0.006 | 0.735 ± 0.007 | 0.509 ± 0.011 | 0.493 ± 0.013 | 0.952 ± 0.007 | 0.960 ± 0.007 |

Bootstrap 2000 lần theo bản ghi, 95 %, chỉ để tham khảo vì có rất ít bản ghi:

| lần chạy | B - A | hiệu macro-F1 | hiệu F1 S |
|---|---|---|---|
| early_stopping | mp_ecgnet - khong_loc | -0.017 [-0.080, +0.031] | +0.014 [-0.012, +0.055] |
| early_stopping | mp_ecgnet_rr - khong_loc_rr | -0.079 [-0.158, -0.012] | -0.130 [-0.270, -0.020] |
| early_stopping | khong_loc_rr - khong_loc | +0.182 [+0.067, +0.313] | +0.313 [+0.088, +0.575] |
| early_stopping | mp_ecgnet_rr - mp_ecgnet | +0.120 [+0.051, +0.223] | +0.169 [+0.032, +0.382] |
| early_stopping | khong_loc_rr - chi_rr | -0.083 [-0.228, -0.025] | -0.164 [-0.445, -0.052] |
| early_stopping | mp_ecgnet_rr - chi_rr | -0.162 [-0.318, -0.064] | -0.295 [-0.585, -0.112] |
| epoch_co_dinh | mp_ecgnet - khong_loc | -0.016 [-0.076, +0.041] | +0.013 [-0.012, +0.059] |
| epoch_co_dinh | mp_ecgnet_rr - khong_loc_rr | -0.046 [-0.103, +0.014] | -0.069 [-0.149, +0.014] |
| epoch_co_dinh | khong_loc_rr - khong_loc | +0.115 [+0.040, +0.195] | +0.182 [+0.032, +0.329] |
| epoch_co_dinh | mp_ecgnet_rr - mp_ecgnet | +0.086 [+0.037, +0.160] | +0.101 [+0.012, +0.262] |
| epoch_co_dinh | khong_loc_rr - chi_rr | -0.150 [-0.283, -0.054] | -0.263 [-0.539, -0.091] |
| epoch_co_dinh | mp_ecgnet_rr - chi_rr | -0.196 [-0.363, -0.076] | -0.332 [-0.620, -0.122] |

### Phạm vi: bo_209

| nhánh | macro-F1 early | macro-F1 cố định | F1 S early | F1 S cố định | recall S early | recall S cố định |
|---|---|---|---|---|---|---|
| khong_loc | 0.479 ± 0.005 | 0.462 ± 0.032 | 0.028 ± 0.008 | 0.021 ± 0.005 | 0.187 ± 0.085 | 0.162 ± 0.079 |
| mp_ecgnet | 0.455 ± 0.017 | 0.441 ± 0.023 | 0.028 ± 0.002 | 0.026 ± 0.003 | 0.290 ± 0.080 | 0.323 ± 0.075 |
| khong_loc_rr | 0.589 ± 0.008 | 0.541 ± 0.021 | 0.200 ± 0.012 | 0.127 ± 0.027 | 0.506 ± 0.031 | 0.569 ± 0.084 |
| mp_ecgnet_rr | 0.534 ± 0.040 | 0.497 ± 0.003 | 0.111 ± 0.063 | 0.073 ± 0.006 | 0.445 ± 0.096 | 0.560 ± 0.118 |
| chi_rr | 0.677 ± 0.003 | 0.666 ± 0.006 | 0.369 ± 0.006 | 0.349 ± 0.011 | 0.895 ± 0.017 | 0.913 ± 0.017 |

Bootstrap 2000 lần theo bản ghi, 95 %, chỉ để tham khảo vì có rất ít bản ghi:

| lần chạy | B - A | hiệu macro-F1 | hiệu F1 S |
|---|---|---|---|
| early_stopping | mp_ecgnet - khong_loc | -0.020 [-0.080, +0.030] | +0.007 [-0.013, +0.045] |
| early_stopping | mp_ecgnet_rr - khong_loc_rr | -0.051 [-0.121, +0.003] | -0.079 [-0.213, +0.006] |
| early_stopping | khong_loc_rr - khong_loc | +0.123 [+0.057, +0.259] | +0.197 [+0.066, +0.469] |
| early_stopping | mp_ecgnet_rr - mp_ecgnet | +0.092 [+0.044, +0.228] | +0.110 [+0.019, +0.406] |
| early_stopping | khong_loc_rr - chi_rr | -0.105 [-0.256, -0.027] | -0.204 [-0.504, -0.050] |
| early_stopping | mp_ecgnet_rr - chi_rr | -0.156 [-0.353, -0.046] | -0.284 [-0.660, -0.075] |
| epoch_co_dinh | mp_ecgnet - khong_loc | -0.019 [-0.078, +0.037] | +0.009 [-0.007, +0.049] |
| epoch_co_dinh | mp_ecgnet_rr - khong_loc_rr | -0.037 [-0.084, +0.024] | -0.040 [-0.118, +0.044] |
| epoch_co_dinh | khong_loc_rr - khong_loc | +0.088 [+0.031, +0.202] | +0.122 [+0.017, +0.348] |
| epoch_co_dinh | mp_ecgnet_rr - mp_ecgnet | +0.070 [+0.030, +0.161] | +0.073 [+0.006, +0.265] |
| epoch_co_dinh | khong_loc_rr - chi_rr | -0.142 [-0.316, -0.043] | -0.258 [-0.603, -0.071] |
| epoch_co_dinh | mp_ecgnet_rr - chi_rr | -0.180 [-0.390, -0.060] | -0.299 [-0.704, -0.092] |

### Epoch cố định, macro-F1 theo SNR

| SNR | khong_loc | mp_ecgnet | khong_loc_rr | mp_ecgnet_rr | chi_rr |
|---|---|---|---|---|---|
| -1 | 0.471 ± 0.034 | 0.454 ± 0.029 | 0.603 ± 0.034 | 0.530 ± 0.018 | 0.735 ± 0.007 |
| 3 | 0.475 ± 0.040 | 0.457 ± 0.026 | 0.592 ± 0.036 | 0.532 ± 0.021 | 0.735 ± 0.007 |
| 7 | 0.478 ± 0.042 | 0.456 ± 0.027 | 0.588 ± 0.037 | 0.532 ± 0.018 | 0.735 ± 0.007 |

## Kết luận theo tiêu chí ghi trước trong config

- Toàn bộ bản ghi: Không rõ: kết quả không rơi vào hai trường hợp đã định trước.
- Khi bỏ bản ghi [209]: Không rõ: kết quả không rơi vào hai trường hợp đã định trước.

## Hạn chế

- MP-ECGNet đã học từ khoảng 95 % số đoạn này; chỉ 15 bản ghi; không phải inter-patient DS1/DS2; giả định N/S chưa xác nhận.
- Epoch cố định lấy từ best_epoch của lần trước, vốn nhiễu do val khó (bản ghi 202); một con số chung chưa chắc hợp với mọi nhánh.
- Bootstrap theo bản ghi chỉ để tham khảo; độ lệch chuẩn chỉ phản ánh seed CNN với phép chia cố định.
