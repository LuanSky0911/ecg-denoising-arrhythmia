# Thí nghiệm sơ bộ N/S trên toàn bộ đoạn Dataset I, k-fold theo bản ghi

**SƠ BỘ, không phải C2/C5/RQ2.**

## Bộ khử nhiễu

- Checkpoint: `checkpoints/dataset1_mpecgnet/mp_ecgnet_independent_seed0.pt` (r2), sha256 `804883c962fe`.
- RMSE [0,1]: 0.0347 trên đoạn denoiser chưa thấy, 0.0337 trên đoạn đã thấy.

## Số nhịp theo bản ghi

| record | fold_test | ann_N | ann_S | beats_N | beats_S | samples_N | samples_S |
|---|---|---|---|---|---|---|---|
| 100 | 4 | 2239 | 33 | 1788 | 22 | 5364 | 66 |
| 103 | 3 | 2082 | 2 | 1668 | 2 | 5004 | 6 |
| 106 | 1 | 1507 | 0 | 1218 | 0 | 3654 | 0 |
| 109 | 1 | 2492 | 0 | 2002 | 0 | 6006 | 0 |
| 115 | 2 | 1953 | 0 | 1566 | 0 | 4698 | 0 |
| 116 | 2 | 2302 | 1 | 1850 | 0 | 5550 | 0 |
| 123 | 4 | 1515 | 0 | 1216 | 0 | 3648 | 0 |
| 202 | 3 | 2061 | 55 | 1646 | 43 | 4938 | 129 |
| 205 | 3 | 2571 | 3 | 2080 | 2 | 6240 | 6 |
| 209 | 0 | 2621 | 383 | 2125 | 314 | 6375 | 942 |
| 220 | 1 | 1954 | 94 | 1577 | 77 | 4731 | 231 |
| 223 | 2 | 2045 | 73 | 1650 | 57 | 4950 | 171 |
| 230 | 0 | 2255 | 0 | 1807 | 0 | 5421 | 0 |
| 231 | 3 | 1568 | 1 | 1248 | 1 | 3744 | 3 |
| 234 | 4 | 2700 | 50 | 2166 | 40 | 6498 | 120 |

## Phép chia theo fold

| fold | test_records | val_records | train_N | val_N | test_N | train_S | val_S | test_S |
|---|---|---|---|---|---|---|---|---|
| 0 | 209 230 | 100 202 | 18241 | 3434 | 3932 | 179 | 65 | 314 |
| 1 | 106 109 220 | 202 205 | 17084 | 3726 | 4797 | 436 | 45 | 77 |
| 2 | 115 116 223 | 106 202 | 17677 | 2864 | 5066 | 458 | 43 | 57 |
| 3 | 103 202 205 231 | 223 230 | 15508 | 3457 | 6642 | 453 | 57 | 48 |
| 4 | 100 123 234 | 116 223 | 16937 | 3500 | 5170 | 439 | 57 | 62 |

## Kết quả gộp các fold (trung bình ± độ lệch chuẩn giữa các seed)

| nhánh | macro-F1 | F1 S | Prec S | Recall S | F1 N | Prec N | Recall N |
|---|---|---|---|---|---|---|---|
| khong_loc | 0.483 ± 0.002 | 0.038 ± 0.015 | 0.022 ± 0.008 | 0.130 ± 0.071 | 0.928 ± 0.015 | 0.979 ± 0.001 | 0.882 ± 0.029 |
| mp_ecgnet | 0.463 ± 0.020 | 0.047 ± 0.028 | 0.026 ± 0.015 | 0.249 ± 0.165 | 0.880 ± 0.028 | 0.980 ± 0.004 | 0.799 ± 0.046 |
| khong_loc_rr | 0.665 ± 0.044 | 0.353 ± 0.087 | 0.259 ± 0.061 | 0.564 ± 0.163 | 0.977 ± 0.003 | 0.990 ± 0.004 | 0.965 ± 0.006 |
| mp_ecgnet_rr | 0.577 ± 0.041 | 0.203 ± 0.065 | 0.129 ± 0.052 | 0.518 ± 0.027 | 0.950 ± 0.017 | 0.989 ± 0.001 | 0.915 ± 0.032 |
| chi_rr | 0.745 ± 0.006 | 0.509 ± 0.011 | 0.348 ± 0.010 | 0.952 ± 0.007 | 0.980 ± 0.001 | 0.999 ± 0.000 | 0.961 ± 0.002 |
| toan_N | 0.495 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.989 ± 0.000 | 0.979 ± 0.000 | 1.000 ± 0.000 |

## Theo fold (macro-F1 / F1 S, trung bình seed)

| nhánh | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| khong_loc | 0.526 / 0.105 | 0.490 / 0.059 | 0.454 / 0.006 | 0.455 / 0.026 | 0.499 / 0.007 |
| mp_ecgnet | 0.486 / 0.099 | 0.373 / 0.025 | 0.416 / 0.028 | 0.489 / 0.051 | 0.499 / 0.020 |
| khong_loc_rr | 0.826 / 0.673 | 0.668 / 0.356 | 0.725 / 0.455 | 0.525 / 0.103 | 0.640 / 0.286 |
| mp_ecgnet_rr | 0.689 / 0.443 | 0.518 / 0.168 | 0.615 / 0.235 | 0.518 / 0.095 | 0.583 / 0.172 |
| chi_rr | 0.798 / 0.643 | 0.897 / 0.797 | 0.934 / 0.870 | 0.542 / 0.132 | 0.941 / 0.884 |
| toan_N | 0.481 / 0.000 | 0.496 / 0.000 | 0.497 / 0.000 | 0.498 / 0.000 | 0.497 / 0.000 |

## Macro-F1 theo SNR

| SNR | khong_loc | mp_ecgnet | khong_loc_rr | mp_ecgnet_rr | chi_rr | toan_N |
|---|---|---|---|---|---|---|
| -1 | 0.478 ± 0.005 | 0.464 ± 0.018 | 0.673 ± 0.037 | 0.578 ± 0.039 | 0.745 ± 0.006 | 0.495 ± 0.000 |
| 3 | 0.482 ± 0.003 | 0.464 ± 0.021 | 0.662 ± 0.049 | 0.579 ± 0.042 | 0.745 ± 0.006 | 0.495 ± 0.000 |
| 7 | 0.488 ± 0.002 | 0.462 ± 0.021 | 0.661 ± 0.047 | 0.574 ± 0.042 | 0.745 ± 0.006 | 0.495 ± 0.000 |

## F1 S theo SNR

| SNR | khong_loc | mp_ecgnet | khong_loc_rr | mp_ecgnet_rr | chi_rr |
|---|---|---|---|---|---|
| -1 | 0.035 ± 0.011 | 0.046 ± 0.028 | 0.368 ± 0.073 | 0.206 ± 0.061 | 0.509 ± 0.011 |
| 3 | 0.037 ± 0.018 | 0.048 ± 0.028 | 0.348 ± 0.096 | 0.207 ± 0.067 | 0.509 ± 0.011 |
| 7 | 0.041 ± 0.017 | 0.047 ± 0.029 | 0.345 ± 0.091 | 0.197 ± 0.066 | 0.509 ± 0.011 |

## Macro-F1 theo loại nhiễu

| loại nhiễu | khong_loc | mp_ecgnet | khong_loc_rr | mp_ecgnet_rr | chi_rr | toan_N |
|---|---|---|---|---|---|---|
| bw | 0.493 ± 0.007 | 0.461 ± 0.021 | 0.661 ± 0.047 | 0.576 ± 0.042 | 0.745 ± 0.005 | 0.495 ± 0.000 |
| em | 0.475 ± 0.009 | 0.463 ± 0.020 | 0.672 ± 0.035 | 0.580 ± 0.041 | 0.737 ± 0.008 | 0.495 ± 0.000 |
| ma | 0.481 ± 0.001 | 0.465 ± 0.019 | 0.663 ± 0.053 | 0.575 ± 0.039 | 0.751 ± 0.005 | 0.494 ± 0.000 |

## F1 S theo loại nhiễu

| loại nhiễu | khong_loc | mp_ecgnet | khong_loc_rr | mp_ecgnet_rr | chi_rr |
|---|---|---|---|---|---|
| bw | 0.046 ± 0.022 | 0.047 ± 0.032 | 0.344 ± 0.093 | 0.202 ± 0.067 | 0.510 ± 0.008 |
| em | 0.033 ± 0.015 | 0.046 ± 0.025 | 0.368 ± 0.067 | 0.207 ± 0.067 | 0.495 ± 0.015 |
| ma | 0.037 ± 0.012 | 0.048 ± 0.028 | 0.347 ± 0.105 | 0.201 ± 0.060 | 0.523 ± 0.009 |

## Confusion matrix gộp theo từng seed (S là lớp dương)

| nhánh | seed | TN | FP | FN | TP |
|---|---|---|---|---|---|
| khong_loc | 0 | 70312 | 6509 | 1586 | 88 |
| khong_loc | 1 | 66673 | 10148 | 1429 | 245 |
| khong_loc | 2 | 66304 | 10517 | 1353 | 321 |
| mp_ecgnet | 0 | 65125 | 11696 | 1455 | 219 |
| mp_ecgnet | 1 | 58108 | 18713 | 1375 | 299 |
| mp_ecgnet | 2 | 60829 | 15992 | 943 | 731 |
| khong_loc_rr | 0 | 74285 | 2536 | 1045 | 629 |
| khong_loc_rr | 1 | 74467 | 2354 | 567 | 1107 |
| khong_loc_rr | 2 | 73651 | 3170 | 578 | 1096 |
| mp_ecgnet_rr | 0 | 73088 | 3733 | 801 | 873 |
| mp_ecgnet_rr | 1 | 68344 | 8477 | 764 | 910 |
| mp_ecgnet_rr | 2 | 69549 | 7272 | 855 | 819 |
| chi_rr | 0 | 73953 | 2868 | 90 | 1584 |
| chi_rr | 1 | 73689 | 3132 | 84 | 1590 |
| chi_rr | 2 | 73845 | 2976 | 66 | 1608 |
| toan_N | 0 | 76821 | 0 | 1674 | 0 |

## Hiệu giữa các nhánh (bootstrap 2000 lần theo bản ghi, 95 %)

Chỉ có 15 bản ghi, trong đó 9 có S và 5 có từ 30 nhịp S gốc trở lên: khoảng này chỉ mang tính tham khảo, không phải khoảng tin cậy chặt.

| B - A | hiệu macro-F1 | hiệu F1 S |
|---|---|---|
| mp_ecgnet - khong_loc | -0.017 [-0.080, +0.031] | +0.014 [-0.012, +0.055] |
| mp_ecgnet_rr - khong_loc_rr | -0.079 [-0.158, -0.012] | -0.130 [-0.270, -0.020] |
| khong_loc_rr - khong_loc | +0.182 [+0.067, +0.313] | +0.313 [+0.088, +0.575] |
| mp_ecgnet_rr - mp_ecgnet | +0.120 [+0.051, +0.223] | +0.169 [+0.032, +0.382] |
| khong_loc_rr - chi_rr | -0.083 [-0.228, -0.025] | -0.164 [-0.445, -0.052] |
| mp_ecgnet_rr - chi_rr | -0.162 [-0.318, -0.064] | -0.295 [-0.585, -0.112] |

## Theo bản ghi có S (F1 S từ số đếm trung bình giữa các seed)

| record | beats_S | F1_S_khong_loc | F1_S_mp_ecgnet | F1_S_khong_loc_rr | F1_S_mp_ecgnet_rr | F1_S_chi_rr |
|---|---|---|---|---|---|---|
| 209 | 314 | 0.121 | 0.185 | 0.722 | 0.452 | 0.692 |
| 220 | 77 | 0.132 | 0.474 | 0.772 | 0.806 | 0.925 |
| 223 | 57 | 0.041 | 0.128 | 0.591 | 0.248 | 0.925 |
| 202 | 43 | 0.040 | 0.055 | 0.108 | 0.096 | 0.129 |
| 234 | 40 | 0.011 | 0.000 | 0.283 | 0.059 | 0.823 |
| 100 | 22 | 0.013 | 0.042 | 0.318 | 0.349 | 0.978 |
| 103 | 2 | 0.001 | 0.000 | 0.036 | 0.022 | 0.727 |
| 205 | 2 | 0.010 | 0.032 | 0.063 | 0.095 | 0.273 |
| 231 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Bỏ bản ghi [209] khỏi phần gộp (trung bình ± độ lệch chuẩn seed)

| nhánh | macro-F1 | F1 S |
|---|---|---|
| khong_loc | 0.479 ± 0.005 | 0.028 ± 0.008 |
| mp_ecgnet | 0.455 ± 0.017 | 0.028 ± 0.002 |
| khong_loc_rr | 0.589 ± 0.008 | 0.200 ± 0.012 |
| mp_ecgnet_rr | 0.534 ± 0.040 | 0.111 ± 0.063 |
| chi_rr | 0.677 ± 0.003 | 0.369 ± 0.006 |

## Riêng các nhịp thuộc 476 đoạn denoiser chưa thấy

Không báo kết quả riêng: các đoạn này chỉ có 27 nhịp S gốc, dưới ngưỡng 30, nên con số không đáng tin.

## Hạn chế

- Đây là thí nghiệm sơ bộ, không phải C2/C5 và không phải kết quả RQ2.
- MP-ECGNet đã học từ khoảng 95 % số đoạn này (90.25 % train, 4.75 % val cho early stopping), kể cả khi các đoạn đó nằm ở test của CNN, nên đầu ra lọc thuận lợi hơn thực tế.
- Chỉ dùng 15 bản ghi Dataset I; không phải inter-patient DS1/DS2.
- S tập trung ở rất ít bản ghi, nên kết quả gộp phụ thuộc mạnh vào các bản ghi đó.
- RR tính từ annotation nên không chịu ảnh hưởng của nhiễu, và vị trí nhịp được giả định biết đúng.
- Average RR tính trên toàn bản ghi, gồm cả các nhịp sau nhịp đang xét (không dùng nhãn).
- Nhiễu NSTDB không tách theo thời gian: đoạn nhiễu có thể trùng giữa train và test của CNN.
- Ba bản nhiễu của một nhịp không độc lập: số nhịp gốc mới là cỡ mẫu thực.
- Bản ghi val do quy tắc trung vị số S chọn, có fold val rất khó (202 ở fold 0, 1, 2: S gần như không tách được bằng RR), nên early stopping ở các fold đó kém tin cậy.
- Baseline chỉ RR không phụ thuộc nhiễu: chênh lệch của nó theo loại nhiễu chỉ do tập nhịp được gán ngẫu nhiên cho mỗi loại.
- Độ lệch chuẩn giữa các seed chỉ phản ánh khởi tạo CNN với phép chia cố định.
- Giả định 2 lớp N/S chưa được bạn của user xác nhận. Checkpoint MP-ECGNet là r2 (best epoch 85).
