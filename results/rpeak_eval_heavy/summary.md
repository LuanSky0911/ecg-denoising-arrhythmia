# Phát hiện R-peak sau khử nhiễu trên DS2 (results/rpeak_eval_heavy)

Nghiên cứu/giáo dục, không phải đánh giá lâm sàng.

## Thiết kế
- Dữ liệu: `configs/denoise_unet_dataset4_heavy.yaml` (`Dataset4Data.test_chunks()`), 13948 đoạn 1024 mẫu DS2 (22 bản ghi), nhiễu bw, ma, em, mix × SNR -20, -17, -15, -13, -10 dB.
- Phát hiện theo từng đoạn: `nk.ecg_clean(method='neurokit')` rồi `nk.ecg_peaks(method='neurokit')` (neurokit2 0.2.13).
- Chấm: ghép một-một với annotation nhịp AAMI (loại annotation không phải nhịp), dung sai ±50 ms, chỉ chấm annotation/đỉnh trong [300 ms, 1024 mẫu − 150 ms) của mỗi đoạn; đoạn được đệm phản xạ 500 ms mỗi bên trước khi phát hiện. 41743 annotation được chấm mỗi tổ hợp (trên 49651 annotation nhịp thuộc các đoạn).
- Gộp: cộng TP/FP/FN qua tổ hợp và bản ghi rồi tính Se, +P, F1; C6/C7: trung bình (± sd) metric của 3 seed.
- Bootstrap 2000 lần theo bản ghi DS2 (ghép cặp), khoảng 95 % percentile.
- BPW: `classical_denoise('bandpass_wavelet')` với mục `classical` của `configs/denoise_unet_dataset4_heavy.yaml`.
- C4: `checkpoints/dataset4_unet_heavy/unet1d_noisy_ref_seed0.pt` sha256 1b365e476ce4.
- C6: U-Net trong `checkpoints/task_aware_unet_heavy/ft_0a2ccb1da653/ft_lam1_seed{0,1,2}.pt` (mode frozen, eval mode, U-Net cơ sở sha256 khớp).
- C7: U-Net trong `checkpoints/task_aware_joint_unet_heavy/ft_ba4201eb478e/ft_lam0.1_seed{0,1,2}.pt` (mode joint, eval mode, U-Net cơ sở sha256 khớp).
- Thời gian chạy: 31.2 phút; lỗi neurokit (coi như không có đỉnh): {'C1': 0, 'BPW': 0, 'C4': 0, 'C6': 0, 'C7': 0, 'clean': 0}.

## Kiểm tra trên tín hiệu sạch

Theo đoạn: Se 0.9818, +P 0.9557, F1 0.9686 (ngưỡng config 0.95). Đối chiếu phát hiện trên toàn bản ghi sạch (không cắt đoạn, chấm mọi annotation): F1 0.9686. Bản ghi F1 < 0.97:

| Bản ghi | F1 toàn bản ghi | +P toàn bản ghi | Se toàn bản ghi | F1 theo đoạn |
|---|---|---|---|---|
| 113 | 0.775 | 0.633 | 0.999 | 0.792 |
| 200 | 0.952 | 0.953 | 0.952 | 0.953 |
| 222 | 0.784 | 0.783 | 0.784 | 0.775 |
| 231 | 0.885 | 0.793 | 1.000 | 0.888 |

## Gộp 20 tổ hợp

| Điều kiện | Se | +P | F1 |
|---|---|---|---|
| Sạch (trần) | 0.982 | 0.956 | 0.969 |
| C1 nhiễu | 0.556 | 0.539 | 0.548 |
| Bandpass + wavelet | 0.572 | 0.528 | 0.549 |
| C4 U-Net thuần | 0.722 | 0.755 | 0.738 |
| C6 task-aware (CNN đóng băng) | 0.753 | 0.635 | 0.689 ± 0.029 |
| C7 task-aware chung | 0.758 | 0.722 | 0.739 ± 0.004 |

## F1 theo loại nhiễu (gộp SNR)

| Điều kiện | bw | ma | em | mix |
|---|---|---|---|---|
| Sạch (trần) | 0.969 | 0.969 | 0.969 | 0.969 |
| C1 nhiễu | 0.896 | 0.536 | 0.313 | 0.474 |
| Bandpass + wavelet | 0.886 | 0.547 | 0.311 | 0.476 |
| C4 U-Net thuần | 0.875 | 0.695 | 0.707 | 0.672 |
| C6 task-aware (CNN đóng băng) | 0.869 | 0.732 | 0.560 | 0.607 |
| C7 task-aware chung | 0.880 | 0.734 | 0.676 | 0.666 |

## F1 theo SNR (gộp loại nhiễu)

| Điều kiện | -20 dB | -17 dB | -15 dB | -13 dB | -10 dB |
|---|---|---|---|---|---|
| Sạch (trần) | 0.969 | 0.969 | 0.969 | 0.969 | 0.969 |
| C1 nhiễu | 0.403 | 0.482 | 0.541 | 0.602 | 0.700 |
| Bandpass + wavelet | 0.411 | 0.486 | 0.543 | 0.603 | 0.697 |
| C4 U-Net thuần | 0.572 | 0.688 | 0.752 | 0.805 | 0.862 |
| C6 task-aware (CNN đóng băng) | 0.567 | 0.646 | 0.696 | 0.740 | 0.795 |
| C7 task-aware chung | 0.610 | 0.698 | 0.749 | 0.793 | 0.842 |

## Se theo lớp nhịp (gộp)

| Điều kiện | N (n=743160) | S (n=30820) | V (n=54080) | F (n=6660) | Q (n=140) |
|---|---|---|---|---|---|
| Sạch (trần) | 0.986 | 0.998 | 0.908 | 0.994 | 0.857 |
| C1 nhiễu | 0.561 | 0.572 | 0.470 | 0.586 | 0.379 |
| Bandpass + wavelet | 0.577 | 0.590 | 0.487 | 0.601 | 0.371 |
| C4 U-Net thuần | 0.727 | 0.765 | 0.628 | 0.778 | 0.414 |
| C6 task-aware (CNN đóng băng) | 0.756 | 0.777 | 0.682 | 0.821 | 0.524 |
| C7 task-aware chung | 0.763 | 0.789 | 0.654 | 0.815 | 0.476 |

## Hiệu ghép cặp (B − A), 95 % CI bootstrap theo bản ghi

### Bản ghi: tất cả

| B − A | ΔF1 | ΔSe | Δ+P |
|---|---|---|---|
| C7 − C4 | +0.001 [-0.009, +0.011] | +0.035 [+0.026, +0.047] | -0.033 [-0.044, -0.024] |
| C7 − C1 | +0.192 [+0.175, +0.206] | +0.202 [+0.187, +0.214] | +0.183 [+0.162, +0.199] |
| C7 − BPW | +0.190 [+0.175, +0.203] | +0.186 [+0.171, +0.198] | +0.194 [+0.175, +0.209] |
| C7 − C6 | +0.050 [+0.042, +0.059] | +0.005 [-0.003, +0.012] | +0.087 [+0.079, +0.093] |
| C4 − C1 | +0.191 [+0.173, +0.205] | +0.166 [+0.144, +0.184] | +0.216 [+0.200, +0.228] |

### Bản ghi: bỏ 232

| B − A | ΔF1 | ΔSe | Δ+P |
|---|---|---|---|
| C7 − C4 | +0.002 [-0.008, +0.012] | +0.036 [+0.026, +0.048] | -0.032 [-0.043, -0.023] |
| C7 − C1 | +0.191 [+0.174, +0.206] | +0.200 [+0.186, +0.213] | +0.183 [+0.162, +0.201] |
| C7 − BPW | +0.190 [+0.174, +0.204] | +0.185 [+0.169, +0.197] | +0.194 [+0.174, +0.210] |
| C7 − C6 | +0.049 [+0.041, +0.059] | +0.004 [-0.003, +0.012] | +0.086 [+0.078, +0.093] |
| C4 − C1 | +0.189 [+0.170, +0.204] | +0.164 [+0.142, +0.182] | +0.215 [+0.199, +0.227] |

### ΔF1 theo loại nhiễu và theo SNR (mọi bản ghi)

| B − A | bw | ma | em | mix | -20 dB | -17 dB | -15 dB | -13 dB | -10 dB |
|---|---|---|---|---|---|---|---|---|---|
| C7 − C4 | +0.006 [-0.009, +0.020] | +0.038 [+0.027, +0.049] | -0.031 [-0.040, -0.022] | -0.006 [-0.015, +0.003] | +0.039 [+0.026, +0.050] | +0.010 [-0.001, +0.020] | -0.002 [-0.013, +0.008] | -0.012 [-0.023, -0.002] | -0.021 [-0.030, -0.011] |
| C7 − C1 | -0.015 [-0.033, -0.001] | +0.198 [+0.174, +0.218] | +0.364 [+0.332, +0.389] | +0.193 [+0.174, +0.208] | +0.207 [+0.183, +0.227] | +0.216 [+0.195, +0.233] | +0.209 [+0.190, +0.225] | +0.190 [+0.172, +0.205] | +0.141 [+0.123, +0.156] |
| C7 − BPW | -0.005 [-0.022, +0.008] | +0.187 [+0.165, +0.206] | +0.365 [+0.333, +0.391] | +0.190 [+0.173, +0.205] | +0.199 [+0.176, +0.219] | +0.212 [+0.192, +0.229] | +0.207 [+0.189, +0.222] | +0.190 [+0.173, +0.204] | +0.144 [+0.126, +0.159] |
| C7 − C6 | +0.012 [+0.003, +0.021] | +0.002 [-0.007, +0.012] | +0.117 [+0.105, +0.128] | +0.060 [+0.050, +0.069] | +0.043 [+0.034, +0.053] | +0.052 [+0.043, +0.060] | +0.053 [+0.044, +0.062] | +0.053 [+0.044, +0.062] | +0.046 [+0.036, +0.057] |
| C4 − C1 | -0.021 [-0.032, -0.012] | +0.160 [+0.142, +0.175] | +0.395 [+0.358, +0.422] | +0.198 [+0.181, +0.213] | +0.168 [+0.140, +0.193] | +0.206 [+0.180, +0.226] | +0.211 [+0.189, +0.228] | +0.203 [+0.186, +0.216] | +0.162 [+0.149, +0.174] |

## Hạn chế
- Đoạn chỉ 1024 mẫu (2.84 s) và phát hiện theo từng đoạn: neurokit2 thiếu ngữ cảnh dài (ngưỡng thích nghi, khoảng trễ tối thiểu giữa hai đỉnh), và khoảng 7 % vùng mỗi đoạn (sát biên) không được chấm. Kết quả trên bản ghi liên tục với khử nhiễu cửa sổ trượt có thể khác.
- Nhiễu cộng và chuẩn hóa SNR theo từng đoạn (như mọi thí nghiệm Dataset IV), không theo toàn bản ghi.
- Chỉ một bộ phát hiện (neurokit2 'neurokit', mặc định), không tinh chỉnh cho từng điều kiện; bộ phát hiện khác có thể xếp hạng khác.
- Vị trí annotation do người gán; dung sai ±50 ms. Một số nhịp V có QRS âm/rộng có thể lệch đỉnh > 50 ms dù phát hiện đúng.
- U-Net thuần (C4) chỉ 1 seed; C6/C7 3 seed nhưng cùng một U-Net cơ sở. Khoảng bootstrap theo 22 bản ghi chỉ mang tính tham khảo; các tổ hợp nhiễu dùng chung bản ghi nên không độc lập.
- F1 R-peak chỉ đo một khía cạnh của tín hiệu lọc; không phải đánh giá chất lượng đọc của bác sĩ, không khẳng định giá trị lâm sàng.

Tệp: `metrics.csv` (Se/+P/F1 theo điều kiện × seed × nhiễu × SNR, kèm dòng gộp), `class_se.csv`, `diffs.csv`, `counts.npz` (TP/FP/FN theo bản ghi), `clean_per_record.csv`, `figures/f1_vs_snr.png`, `figures/se_vs_snr.png`, `figures/ppv_vs_snr.png`.
