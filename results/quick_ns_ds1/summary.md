# Thí nghiệm sơ bộ N/S: không lọc so với lọc MP-ECGNet

**SƠ BỘ, không phải kết quả RQ2.**

**KHÔNG ĐÁNG TIN:** test CNN chỉ có 5 nhịp S gốc (< 30), từ 5 đoạn; 45 mẫu S là các bản nhiễu của chúng.

## Bộ khử nhiễu

- Checkpoint: `checkpoints/dataset1_mpecgnet/mp_ecgnet_independent_seed0.pt`, best_epoch 85, `batch_first=True`, sha256 `804883c962fe`.
- RMSE test 0.034669 (mong đợi 0.03466856182078113).

## Dữ liệu CNN

| split | n_segments | n_segments_with_S | n_records | n_records_with_S | records_with_S | beats_N | beats_S | samples_N | samples_S |
|---|---|---|---|---|---|---|---|---|---|
| train | 286 | 9 | 15 | 5 | 205 209 220 223 234 | 775 | 16 | 6975 | 144 |
| val | 95 | 6 | 15 | 3 | 209 220 223 | 262 | 6 | 2358 | 54 |
| test | 95 | 5 | 15 | 2 | 209 223 | 272 | 5 | 2448 | 45 |

## Kết quả tổng (trung bình ± độ lệch chuẩn giữa các seed)

| nhánh | macro-F1 | F1 S | Prec S | Recall S | F1 N | Prec N | Recall N |
|---|---|---|---|---|---|---|---|
| khong_loc | 0.506 ± 0.022 | 0.027 ± 0.046 | 0.024 ± 0.042 | 0.030 ± 0.051 | 0.985 ± 0.003 | 0.982 ± 0.001 | 0.987 ± 0.007 |
| mp_ecgnet | 0.519 ± 0.044 | 0.051 ± 0.089 | 0.061 ± 0.105 | 0.044 ± 0.077 | 0.988 ± 0.002 | 0.983 ± 0.001 | 0.993 ± 0.005 |
| toan_N | 0.495 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.991 ± 0.000 | 0.982 ± 0.000 | 1.000 ± 0.000 |

## Theo SNR

| SNR | macro-F1 khong_loc | macro-F1 mp_ecgnet | macro-F1 toan_N | F1 S khong_loc | F1 S mp_ecgnet |
|---|---|---|---|---|---|
| -1 | 0.504 ± 0.021 | 0.503 ± 0.016 | 0.495 ± 0.000 | 0.028 ± 0.048 | 0.021 ± 0.036 |
| 3 | 0.493 ± 0.001 | 0.521 ± 0.046 | 0.495 ± 0.000 | 0.000 ± 0.000 | 0.053 ± 0.092 |
| 7 | 0.519 ± 0.044 | 0.542 ± 0.083 | 0.495 ± 0.000 | 0.051 ± 0.089 | 0.095 ± 0.165 |

## Theo loại nhiễu

| loại nhiễu | macro-F1 khong_loc | macro-F1 mp_ecgnet | macro-F1 toan_N | F1 S khong_loc | F1 S mp_ecgnet |
|---|---|---|---|---|---|
| bw | 0.493 ± 0.001 | 0.526 ± 0.055 | 0.495 ± 0.000 | 0.000 ± 0.000 | 0.063 ± 0.110 |
| em | 0.508 ± 0.029 | 0.516 ± 0.039 | 0.495 ± 0.000 | 0.037 ± 0.064 | 0.046 ± 0.080 |
| ma | 0.508 ± 0.022 | 0.517 ± 0.041 | 0.495 ± 0.000 | 0.027 ± 0.046 | 0.048 ± 0.082 |

## Confusion matrix tổng theo từng seed (S là lớp dương)

| nhánh | seed | TN | FP | FN | TP |
|---|---|---|---|---|---|
| khong_loc | 0 | 2426 | 22 | 45 | 0 |
| khong_loc | 1 | 2425 | 23 | 45 | 0 |
| khong_loc | 2 | 2397 | 51 | 41 | 4 |
| mp_ecgnet | 0 | 2445 | 3 | 45 | 0 |
| mp_ecgnet | 1 | 2421 | 27 | 39 | 6 |
| mp_ecgnet | 2 | 2424 | 24 | 45 | 0 |
| toan_N | 0 | 2448 | 0 | 45 | 0 |

## Hiệu mp_ecgnet - khong_loc (bootstrap theo đoạn sạch, 95 %)

- Macro-F1: +0.012 [-0.013, +0.046]
- F1 lớp S: +0.020 [-0.028, +0.090]

## Hạn chế

- Đây là thí nghiệm sơ bộ, không phải C2/C5 và không phải kết quả RQ2.
- Không inter-patient: cùng bản ghi/bệnh nhân có mặt ở cả train và test của CNN (chỉ tách theo đoạn sạch).
- MP-ECGNet đã học từ chính các bệnh nhân này (đoạn khác), nên nhánh lọc có lợi thế không tổng quát hóa được.
- Chỉ dùng tập test Dataset I (15 bản ghi, 476 đoạn sạch): kích thước nhỏ, S tập trung ở rất ít bản ghi.
- Nhiễu NSTDB không tách theo thời gian: đoạn nhiễu có thể trùng giữa train và test của CNN.
- Một mẫu sạch được nhân thành 9 tổ hợp nhiễu nên các mẫu không độc lập: số nhịp gốc mới là cỡ mẫu thực.
- Một phép chia cố định: độ lệch chuẩn chỉ phản ánh seed của CNN, không phản ánh biến thiên do phép chia.
- Giả định 2 lớp N/S và dữ liệu test Dataset I chưa được bạn của user xác nhận. Checkpoint MP-ECGNet là r2 (best epoch 85).
