# Nhật ký thí nghiệm

Mỗi mục: ngày · config · metric chính · nhận xét. Mới nhất ở trên cùng.

---

## 2026-12-06 — Kiểm tra lại C0 và C4r: vì sao macro-F1 C0 (0,567) thấp hơn C4r (0,609) (phân tích lại, KHÔNG chạy mới, KHÔNG đổi số chính)
- **Lý do:** kiểm tra chênh lệch giữa C0 và C4r. Đọc lại `autobeat.py` (`stage_train`, `fit_auto`,
  `get_signals`, `versions`) và tính lại từ `results/ds1ds2_autobeat/{counts.npz,train_history.csv,train_summary.csv}`.
- **Không thấy lỗi quy trình/rò rỉ.** Hai điều kiện dùng cùng DS2 (22 bản ghi, 32 tổ hợp), cùng CNN, cùng siêu tham số, cùng cách chấm đầu-cuối;
  `stage_train` kiểm tra không bản ghi DS2/máy tạo nhịp trong train/val. Khác biệt do thiết kế: C0 học 1 bản sạch (`versions` trả `["c"]`) và
  chọn epoch trên 1 bản sạch của DS1_val; C4r học xoay vòng 8 bản nhiễu đã lọc và chọn epoch trên 4 bản nhiễu đã lọc của DS1_val.
- **Hiệu C4r − C0 (không căn đỉnh, bootstrap ghép cặp 2 000 lần theo bản ghi, đầu-cuối): +0,042 [−0,040; +0,103], KHÔNG có ý nghĩa**;
  bỏ bản ghi 232: +0,006 [−0,057; +0,056]; chỉ nhịp tìm đúng: +0,053 [−0,025; +0,115]. Theo lớp (đầu-cuối): F1 N +0,000, F1 S +0,100
  [−0,045; +0,223], F1 V +0,026 [−0,116; +0,142] (đều chứa 0). Bản căn đỉnh: −0,009 [−0,059; +0,062] (mục 2026-11-21).
- **Theo seed (macro-F1 đầu-cuối):** C0 0,495 / 0,608 / 0,596; C4r 0,619 / 0,582 / 0,624. Seed 1 và 2 của C0 ngang hoặc hơn C4r; mức trung bình
  thấp của C0 chủ yếu do seed 0 (0,495). SD giữa seed: C0 0,062, C4r 0,023.
- **Đường val của C0 rất nhiễu, của C4r phẳng** (`train_history.csv`, macro-F1 đầu-cuối val theo epoch): C0 seed 0 dao động 0,32–0,59, seed 1
  0,14–0,53, seed 2 0,39–0,58, epoch tốt nhất là một đỉnh nhọn (seed 0: 0,32 → 0,59 → 0,46); C4r mọi seed trong 0,36–0,44 từ epoch 4 trở đi (chỉ một epoch đầu
  tụt xuống 0,27 ở seed 2). Do đó epoch được chọn của C0 gần như ngẫu nhiên. Không so được giá trị val giữa C0 (0,53–0,59) và C4r (0,44): hai tập val khác nhau
  (sạch so với nhiễu đã lọc).
- **Kết luận:** C0 < C4r ở bản chính không phải bất thường thống kê và không do lỗi; là phương sai lớn của C0 (chọn epoch trên val nhiễu, seed 0), bản ghi 232
  (3/4 nhịp S), lệch đỉnh nhịp V (mục 2026-11-21) và việc C4r được học trên 8 bản nhiễu. Khi báo cáo: viết "C4r không khác C0 có ý nghĩa", không viết
  "C4r vượt C0". Chưa chạy: C0 thêm seed (3–7) hoặc C0 có augmentation dịch cửa sổ để tách riêng ảnh hưởng của lượng dữ liệu; chỉ làm nếu GVHD yêu cầu.

---

## 2026-12-04 — C3r: bandpass + wavelet, CNN học lại trên DS1 đã lọc, R-peak tự động (Pha 1, baseline cổ điển), chạy local

Config `configs/classify_ds1ds2_autobeat_bpw.yaml` (không căn đỉnh, chính) và `configs/classify_ds1ds2_autobeat_bpw_realign.yaml`
(căn đỉnh ±50 ms, độ nhạy); code `src/classification/autobeat.py` (thêm `ClassicalFilter`, `eval.stored_results`,
`eval.stored_rpeak`, `seed_diff.csv`; mặc định giữ hành vi cũ), từ commit a5ce80f (chưa commit).
Nguồn số: `results/ds1ds2_autobeat_bpw/` và `results/ds1ds2_autobeat_bpw/realign/`. C2, C4r nạp từ `results/ds1ds2_autobeat/`
và `results/ds1ds2_autobeat_c0diag/realign/`, không chạy lại.

- **Bộ lọc:** `classical_denoise('bandpass_wavelet')` với mục `classical` của `denoise_mpecgnet_dataset4.yaml` + `restore_dc`,
  theo đoạn 1024 mẫu (mV). RMSE mV trên DS2 theo SNR trùng `results/dataset4/metrics.csv` (bandpass_wavelet, noisy_ref) đến 3 chữ số
  (vd -10 dB: 1.100, 10 dB: 0.168 so với nhiễu 0.146).
- **Ghép cặp đã kiểm tra:** C4r − C2 tính lại trong lần chạy này trùng hẳn số cũ (+0.111 [+0.054, +0.155]; realign +0.104
  [+0.045, +0.156]); đỉnh phát hiện trên tín hiệu nhiễu test trùng cache cũ ở 32/32 tổ hợp (cùng lần nhiễu); cùng số nhịp annotation
  theo (nhiễu, SNR, bản ghi, lớp).
- **Rò rỉ:** bộ lọc không có tham số học; CNN chỉ học DS1_train, chọn epoch theo macro-F1 đầu-cuối trên DS1_val; `check_parts`/
  `check_inter_patient` qua. Không nhóm nào vượt ngưỡng "quá đẹp".

| DS2 đầu-cuối, gộp 32 tổ hợp, TB ± SD 3 seed | C2 | C3r (BPW) | C4r (MP-ECGNet) |
|---|---|---|---|
| macro-F1, không căn (chính) | 0.497 ± 0.024 | 0.505 ± 0.024 | 0.609 ± 0.023 |
| F1 S / F1 V, không căn | 0.080 / 0.551 | 0.073 / 0.590 | 0.238 / 0.670 |
| macro-F1 chỉ nhịp ghép được, không căn | 0.582 | 0.581 | 0.658 |
| macro-F1, căn đỉnh | 0.518 ± 0.018 | 0.501 ± 0.018 | 0.622 ± 0.014 |
| F1 S / F1 V, căn đỉnh | 0.076 / 0.605 | 0.107 / 0.556 | 0.225 / 0.716 |
| macro-F1 chỉ nhịp ghép được, căn đỉnh | 0.607 | 0.577 | 0.675 |

| Hiệu macro-F1 (bootstrap 2000 theo bản ghi) | đầu-cuối | bỏ 232 | chỉ nhịp ghép được | theo seed 0/1/2 |
|---|---|---|---|---|
| C3r − C2, không căn | +0.008 [-0.000, +0.015] | +0.008 [-0.001, +0.016] | -0.000 [-0.012, +0.009] | -0.010 / +0.016 / +0.017 |
| C4r − C3r, không căn | **+0.103 [+0.046, +0.147]** | +0.066 [+0.041, +0.092] | +0.076 [+0.016, +0.124] | +0.122 / +0.096 / +0.092 |
| C3r − C2, căn đỉnh | -0.017 [-0.045, +0.013] | -0.028 [-0.053, -0.007] | -0.030 [-0.072, +0.012] | -0.054 / +0.006 / -0.003 |
| C4r − C3r, căn đỉnh | **+0.121 [+0.061, +0.171]** | +0.094 [+0.051, +0.142] | +0.098 [+0.031, +0.165] | +0.134 / +0.119 / +0.111 |

- **Kết luận:** bandpass + wavelet gần như không giúp so với CNN học thẳng trên nhiễu (C3r ≈ C2: +0.008 không căn, -0.017 căn đỉnh,
  CI chứa 0 ở cả hai bản). Lợi ích của C4r **không phải do "cứ lọc rồi học lại"**: MP-ECGNet hơn bộ lọc cổ điển +0.10 đến +0.12
  macro-F1, dương ở 3/3 seed, ở cả hai bản, ở mọi SNR và (căn đỉnh) cả 4 loại nhiễu.
- C3r − C2 không căn: F1 V +0.039 [+0.025, +0.049]*, F1 S -0.007 (CI chứa 0); khi căn đỉnh dấu F1 V đảo (-0.049*), F1 S +0.032 (CI chứa 0).
  Các hiệu nhỏ của C3r so với C2 **không ổn định theo cách xử lý đỉnh** nên không nên diễn giải.
- R-peak F1 (±50 ms, gộp nhiễu), không căn: -10 dB nhiễu 0.667 / BPW 0.678 / MP-ECGNet 0.873; 0 dB 0.895 / 0.899 / 0.964; gộp
  0.877 / 0.881 / 0.954. BPW − nhiễu chỉ +0.004 [+0.002, +0.006]; MP-ECGNet − BPW +0.074 [+0.056, +0.094]. Ở bw, BPW tốt
  (F1 0.90 ở -10 dB); ở em gần như vô dụng (0.485 ở -10 dB). Lý do: neurokit `ecg_clean` đã có thông cao 0.5 Hz, nên BPW chỉ
  thêm phần wavelet + thông thấp 40 Hz, mà nhiễu ma/em nằm trong dải QRS.
- Thời gian (local, RTX 2050 cho CNN): không căn 6,4 phút (lọc 72 s CPU, detect 184 s, train 81 s, evaluate 36 s); căn đỉnh 5,5 phút
  (dùng chung tín hiệu lọc).
- **Hạn chế:** bộ lọc theo đoạn 1024 (như Dataset IV) nên có mối nối giống C4r; chỉ một cấu hình BPW (tham số Dataset IV, không tinh
  chỉnh cho phân loại, cố ý vì tinh chỉnh trên DS2 là rò rỉ); CI bootstrap không gồm phương sai seed; ở bản căn đỉnh CNN C3r dừng
  sớm (epoch tốt nhất 4–9, val 0.40–0.41, thấp hơn bản không căn 0.42–0.43), không chạy lại. Không khẳng định giá trị lâm sàng.

## 2026-11-23 — Pha 2 C7 (RQ3) fine-tune chung với R-peak tự động + căn đỉnh, Kaggle (2 phiên) — đã đối chiếu zip

Config `configs/task_aware_joint_mpecgnet_ds4_auto.yaml`, commit 13714aa; λ ∈ {0.1, 1} chọn theo DS1_val seed 0 → λ = 0.1. Hai giá trị **hòa ở đúng điểm epoch 0**, nên chọn λ nhỏ hơn theo quy tắc hòa. 3 seed.
Phiên 1 hết giờ (11,4 h) ở 28/32 tổ hợp; phiên 2 chạy tiếp bằng `RESUME_FROM` (chép 13 file), 19 phút.
Nguồn số: `results/task_aware_joint_mpecgnet_ds4_auto/`, ghép cặp với C0–C4r (realign, local) và C6/L0 (Kaggle).

**Chọn epoch trên DS1_val (tính cả epoch 0 = MP-ECGNet thuần + C0):** seed 0 → epoch 0 (cả hai λ), seed 1 → epoch 1 (0.408 → 0.464), seed 2 → epoch 0.
Fine-tune chung làm giảm val macro-F1 so với điểm xuất phát ở 2/3 seed, nên **C7 seed 0 và 2 chính là C4**. Đối chiếu DS2 khớp: macro-F1 C7 − C4 là 0.000 ở seed 0 và −0.0001 ở seed 2.

| DS2 đầu-cuối, gộp 32 tổ hợp | C2 | C4 | C6 | C7 | C4r |
|---|---|---|---|---|---|
| macro-F1 (TB ± SD seed) | 0.518 ± 0.018 | 0.555 ± 0.005 | 0.568 ± 0.017 | 0.589 ± 0.057 | 0.622 ± 0.014 |
| macro-F1 seed 0 / 1 / 2 | 0.538 / 0.514 / 0.502 | 0.551 / 0.553 / 0.561 | 0.585 / 0.568 / 0.550 | 0.551 / **0.655** / 0.561 | 0.618 / 0.638 / 0.610 |
| F1 S / F1 V | 0.076 / 0.605 | 0.169 / 0.588 | 0.170 / 0.620 | 0.182 / 0.661 | 0.225 / 0.716 |
| macro-F1 chỉ nhịp ghép được | 0.607 | 0.602 | 0.615 | 0.640 | 0.675 |

| Hiệu macro-F1, bootstrap theo bản ghi | đầu-cuối | bỏ 232 | chỉ nhịp ghép được | theo seed 0 / 1 / 2 (đầu-cuối) |
|---|---|---|---|---|
| **C7 − C4r** (quyết định) | -0.033 [-0.079, +0.013] | -0.003 [-0.041, +0.020] | -0.035 [-0.085, +0.015] | -0.067 / +0.017 / -0.050 |
| C7 − C2 | +0.071 [+0.038, +0.090] | +0.063 [+0.032, +0.085] | +0.033 [-0.002, +0.053] | +0.014 / +0.142 / +0.059 |
| C7 − C6 | +0.022 [+0.013, +0.030] | +0.023 [+0.011, +0.031] | +0.025 [+0.013, +0.035] | -0.033 / +0.088 / +0.010 |
| C7 − C4 | +0.034 [+0.024, +0.041] | +0.032 [+0.023, +0.040] | +0.038 [+0.026, +0.047] | 0.000 / +0.102 / 0.000 |

- **Theo tiêu chí ghi trước: KHÔNG ĐẠT.** C7 − C4r có CI chứa 0 và chỉ dương ở 1/3 seed. Kết luận: chưa có bằng chứng task-aware (cả C6 lẫn C7) hơn phương án khử nhiễu + học lại CNN. C7 cũng không kém C4r có ý nghĩa.
- Các hiệu C7 − C2/C4/C6 có dấu * là do **một seed** (seed 1, 1 epoch fine-tune chung). Bootstrap theo bản ghi không gồm phương sai seed, nên không được báo các hiệu này như kết quả vững.
- Theo loại nhiễu, C7 − C2: em +0.145*, mix +0.054*, bw +0.028, ma +0.018 (bw/ma không có ý nghĩa). C7 − C4r âm ở cả 4 loại, CI đều chứa 0.
- R-peak F1: C7 − C4 = 0.000 ở mọi SNR. RMSE mV ở -10 dB: C7 0.695, L0 0.678, C6 0.713.
- Cờ nhất quán C1 = false (80,2 % ô), cùng nguyên nhân môi trường Kaggle như mục C6. Không nhóm nào vượt ngưỡng "quá đẹp".
- **Không** chạy lại với `select_include_init = false` hay đổi λ/epoch: làm vậy là chỉnh theo DS2, trái tiêu chí đã ghi.

### Đính chính mục C6 (phân tích thêm 2026-11-23, không chạy lại)
Mục C6 ghi "C6 > C2 ổn định". Tách theo cách chấm thì C6 hơn C2 **gần như hoàn toàn nhờ phát hiện nhịp**, không phải nhờ phân loại:

| macro-F1 | đầu-cuối | chỉ nhịp ghép được | đầu-cuối bỏ 232 | ghép được bỏ 232 |
|---|---|---|---|---|
| C6 − C2 | +0.050 [+0.021, +0.068] | +0.008 [-0.021, +0.028] | +0.040 [+0.016, +0.060] | -0.004 [-0.027, +0.018] |
| C4r − C2 | +0.104 [+0.045, +0.156] | +0.068 [+0.004, +0.122] | +0.066 [+0.037, +0.097] | +0.023 [-0.001, +0.057] |

- Trên nhịp ghép được, C6 − C2: F1 V **-0.056 [-0.104, -0.024]** (kém hơn), F1 S +0.078 [+0.007, +0.121].
- Theo seed, C6 − C2 chỉ nhịp ghép được: +0.015 / +0.008 / +0.001.
- Cách nói đúng: khử nhiễu giúp hệ thống tự động **tìm nhịp** tốt hơn (R-peak F1 ở -10 dB: 0.665 → 0.874). Với nhịp đã tìm đúng, CNN đóng băng sau MP-ECGNet task-aware phân loại ngang CNN học trên nhiễu.

## 2026-11-22 — Pha 2 C6 (RQ3) với R-peak tự động + căn đỉnh, Kaggle — đã đối chiếu zip

Config `configs/task_aware_mpecgnet_ds4_auto.yaml`, commit ee1c376; λ = 1, 3 seed + L0 (λ = 0, chỉ seed 0); 9,56 h T4, chạy hết.
Nguồn số: `results/task_aware_mpecgnet_ds4_auto/`. C0/C1/C2/C4/C4r nạp từ `results/ds1ds2_autobeat_c0diag/realign` (chạy local); L0/C6 tính trên Kaggle.

| DS2 đầu-cuối, gộp 32 tổ hợp | C0 | C1 | C2 | C4 | L0 | C6 | C4r |
|---|---|---|---|---|---|---|---|
| macro-F1 | 0.613 | 0.463 | 0.518 | 0.555 | 0.556 | 0.568 ± 0.017 | 0.622 |
| F1 S | 0.175 | 0.087 | 0.076 | 0.169 | 0.169 | 0.170 | 0.225 |
| F1 V | 0.725 | 0.460 | 0.605 | 0.588 | 0.594 | 0.620 | 0.716 |

| Hiệu, bootstrap theo bản ghi | macro-F1 | F1 V | macro-F1 bỏ 232 |
|---|---|---|---|
| C6 − C4 | +0.012 [+0.005, +0.018] | +0.032 [+0.019, +0.049] | +0.009 [+0.004, +0.016] |
| C6 − L0 | +0.011 [+0.004, +0.015] | +0.026 [+0.011, +0.035] | +0.008 [+0.003, +0.014] |
| C6 − C2 | +0.050 [+0.021, +0.068] | +0.015 [-0.030, +0.063] | +0.040 [+0.016, +0.060] |
| C6 − C4r | -0.055 [-0.098, -0.009] | -0.096 [-0.196, -0.021] | -0.026 [-0.060, -0.002] |

- Nhận xét: task-aware với CNN đóng băng cho lợi ích trung bình nhỏ và **không nhất quán giữa các seed** so với C4, không cải thiện F1 S, kém C4r. C6 hơn C2 về macro-F1 và F1 S; F1 V không khác có ý nghĩa.
- macro-F1 theo seed 0/1/2: C6 − C4 +0.033 / +0.015 / **-0.010**; C6 − L0 +0.026 / +0.014 / **-0.006**; C6 − C2 +0.047 / +0.054 / +0.048. Vậy C6 > C2 ổn định, còn lợi ích của CE thì chưa.
- R-peak F1: C6 − C4 +0.001 [-0.000, +0.002] (không đổi). RMSE mV ở -10 dB: C6 0.713, L0 0.678 (CE làm tín hiệu kém hơn ở SNR thấp).
- Epoch tốt nhất: C6 13 / 17 / 1, L0 10. L0 chỉ 1 seed và bootstrap theo bản ghi không gồm phương sai seed, nên C6 − L0 chưa đủ để khẳng định lợi ích của CE.
- **Nhất quán:** C1 tính lại trên Kaggle chỉ trùng 80,2 % số ô (seed × nhiễu × SNR × bản ghi) với bản local. Tính lại local trùng 100 % (cả float64 và float32), nên lệch do môi trường Kaggle; đối chiếu `counts.npz`: phát hiện đỉnh trùng 100 %, chỉ 0,009 % số đếm đổi lớp dự đoán, macro-F1 gộp lệch ≤ 0.00002 mỗi seed, theo nhiễu × SNR ≤ 0.00009. Không ảnh hưởng các hiệu.
- **Lệch đường code:** C4/C4r Pha 1 dò đỉnh trên tín hiệu lọc lưu float16, `evaluate_filters` (L0/C6) dùng float32. Đo local C4 ở mix_-10 và mix_5: ép float16 thì trùng 100 %; float32 đổi 55–79 % số ô nhưng macro-F1 chỉ lệch ≤ 0.0004. Mới đo 2/32 tổ hợp.
- Không nhóm nào vượt ngưỡng "quá đẹp".

### Kết luận C6 và hạn chế khi báo cáo
- RQ2: khả quan. C4r tốt nhất hiện tại: C4r − C2 +0.104 [+0.045, +0.156], dương ở cả 3 seed; không căn đỉnh +0.111 [+0.054, +0.155].
- RQ3: chưa có bằng chứng ổn định rằng CE giúp (C6 − C4 đổi dấu theo seed).
- **C6 > C2 không đồng đều theo loại nhiễu:**

| macro-F1 | em | mix | ma | bw |
|---|---|---|---|---|
| C6 − C2 | +0.121 [+0.083, +0.145] | +0.035 [+0.008, +0.052] | -0.003 [-0.036, +0.020] | +0.007 [-0.039, +0.043] |
| C4r − C2 | +0.172 [+0.101, +0.230] | +0.085 [+0.036, +0.129] | +0.059 [+0.014, +0.094] | +0.060 [-0.011, +0.127] |

- **Căn đỉnh ±50 ms được chọn sau chẩn đoán trên DS2 (lựa chọn có dùng thông tin test).** C4 − C2: không căn +0.004 [-0.021, +0.029], có căn +0.037 [+0.010, +0.057]. Phải báo cả hai bản Pha 1; C6 chưa chạy bản không căn nên C6 − C2 có thể phụ thuộc bước này.

### Tiêu chí đọc C7 (đề xuất, ghi trước khi có kết quả C7)
- So sánh quyết định: C7 − C4r, macro-F1 đầu-cuối gộp 32 tổ hợp.
- Coi task-aware có ích khi CI 95 % không chứa 0 **và** hiệu dương ở cả 3 seed. Ngược lại kết luận: chưa có bằng chứng task-aware hơn khử nhiễu + học lại CNN.
- Luôn kèm: bỏ bản ghi 232, theo loại nhiễu, F1 S/V, RMSE. Không đổi lambda, epoch hay căn đỉnh theo kết quả DS2.

## 2026-11-21 — Chẩn đoán: vì sao C0 không còn là cận trên trong autobeat (chẩn đoán, KHÔNG thay kết quả chính)
- **Code/kết quả:** `src/classification/autobeat_c0diag.py` (độ lệch đỉnh, phân rã theo lớp/bản ghi) -> `results/ds1ds2_autobeat_c0diag/*.csv`.
  Thêm vào `autobeat.py` các tùy chọn mặc định tắt: `detector.realign_ms`, `train_overrides`, `paths.filtered_dir` (kết quả chính không đổi,
  12 test đạt). Biến thể: `results/ds1ds2_autobeat_c0diag/realign/` (căn đỉnh, mọi điều kiện, 3 seed) và `realign_c0long/` (C0, max 60 epoch,
  patience 20). Không chạy biến thể augmentation (bước 1–2 đã đủ giải thích).
- **Bước 1, căn cửa sổ:** đỉnh neurokit trên nhịp V lệch có hệ thống so với annotation R: DS2 sạch 45 % nhịp V |lệch| > 25 ms (trung bình −20 ms;
  200, 233 trung vị −42 ms), DS1_train chỉ 12 % → lệch phân bố khác nhau giữa train và test. N/S ~2 %. DS1_val: bản ghi 207 có N lệch −67 ms
  (14 % nhịp N val lệch > 50 ms) làm val chọn epoch nhiễu. Lệch như nhau ở sạch/nhiễu/lọc (đặc tính bộ phát hiện).
  Căn lại đỉnh về cực đại |ecg_clean| trong ±50 ms: V lệch > 25 ms còn 16 % (DS2) / 18 % (DS1); val N lệch > 50 ms còn 0 %.
- **Kết quả căn đỉnh (e2e, 3 seed):** C0 0.567 ± 0.062 → **0.613 ± 0.018**; C4r 0.609 → 0.622; C2 0.497 → 0.518; C4 0.501 → 0.555; C1 0.447 → 0.463.
  C0 − C4r −0.009 [−0.059, +0.062] (bỏ 232: +0.027 [−0.020, +0.072]); C0 − C2 +0.095 [+0.050, +0.161].
  **C4r − C2: +0.111 → +0.104 [+0.045, +0.156]** (bỏ 232: +0.074 → +0.066), kết luận không đổi. R-peak F1 gần như không đổi (sạch 0.969 → 0.971).
- **Bước 2, lượng huấn luyện:** số bước mỗi epoch như nhau (C0 1 bản sạch, C2/C4r 1 trong 8 bản nhiễu, mỗi bản ~41k nhịp); C0 dừng ở 12–18
  epoch, C2 17–29. Val e2e của C0 dao động mạnh giữa các epoch (0.14–0.59). Huấn luyện lâu hơn (đỉnh đã căn): C0 0.596 ± 0.013, KHÔNG tốt hơn
  (0.613). Không phải nguyên nhân.
- **Bước 3, phân rã (trước khi căn):** C0 phụ thuộc seed: 0.495 / 0.608 / 0.596 (seed 0: FP V 2 065 ở 213 và 1 014 ở 231). FP V ~1 040 ở 113
  có ở cả 3 seed (C4r ~300). Bỏ 232: C0 0.569 ≈ C4r 0.575; C4r thắng chủ yếu F1 S ở 232 (0.54 so với 0.16; 232 chứa 1 381/1 834 nhịp S).
  C0 tách lớp: annotation 0.684 → tự động chỉ nhịp ghép được 0.605 (căn đỉnh: 0.651) → đầu-cuối 0.567 (căn đỉnh: 0.613). Tức là khoảng
  0.04–0.05 do lệch cửa sổ, ~0.04 do đỉnh giả/nhịp sót, ~0.03 còn lại do tập nhịp khác và RR từ đỉnh phát hiện.
- **Kết luận:** nguyên nhân chính là **căn cửa sổ nhịp V** (lệch đỉnh không đều theo lớp và khác nhau giữa DS1/DS2), cộng với **phương sai seed**
  lớn của C0 do val chọn epoch nhiễu. Sau khi căn, C0 lại ngang C4r (không khác có ý nghĩa) và hơn C2 có ý nghĩa. Lớp S vẫn yếu ở mọi điều kiện.
- **Đề xuất Pha 2:** dùng căn đỉnh (`detector.realign_ms: 50`) cho MỌI điều kiện như một phần của bộ phát hiện; báo C0 với ≥ 3 seed (tốt hơn 5)
  kèm SD; gọi C0 là "tham chiếu tín hiệu sạch" thay vì "cận trên" vì CNN học trên nhiễu (C4r) có thể ngang/hơn do được tăng cường dữ liệu.

## 2026-11-19 — Pha 1 RQ2: N/S/V với R-PEAK TỰ ĐỘNG (bỏ vị trí nhịp + RR từ annotation, theo yêu cầu GVHD)
- **Config:** `configs/classify_ds1ds2_autobeat.yaml` (dữ liệu, nhiễu, cửa sổ nhịp, 8 RR, CNN [16, 32, 64, 64] + RR, huấn luyện lấy
  nguyên từ `classify_ds1ds2_cnn.yaml`). Code `src/classification/autobeat.py`, test `tests/test_autobeat.py` (11 passed).
  Kết quả `results/ds1ds2_autobeat/` (summary.md, bootstrap_diff.csv, rpeak_detection*.csv, annotation_vs_auto.csv, figures/).
  Chạy local RTX 2050 (2026-11-20/21): khử nhiễu MP-ECGNet fp16 ~92 phút ở lần chạy cuối, cộng ~30 phút ở 2 lần bị ngắt (1 lần hết RAM, 1 lần máy khởi động lại; chạy tiếp từ cache),
  detect 3 phút, train 4 phút, evaluate 2,5 phút.
- **Thiết kế:** các đoạn 1024 mẫu phủ liên tục mỗi bản ghi (634 đoạn, bỏ 784 mẫu cuối), nên ghép lại thành tín hiệu liên tục cho sạch / nhiễu /
  đã lọc (MP-ECGNet `mp_ecgnet_noisy_ref_seed0.pt`, sha 59cb1c33..., khử theo đoạn rồi ghép). neurokit2 `ecg_clean` + `ecg_peaks` trên cả bản ghi.
  Nhãn: ghép một-một đỉnh–annotation nhịp gần nhất ±150 ms; đỉnh ghép F/Q bị bỏ qua (như cũ). RR 8 đặc trưng tính trên chuỗi đỉnh phát hiện.
  Metric chính **đầu-cuối**: nhịp N/S/V không phát hiện = FN của lớp đó, đỉnh giả = FP cho lớp dự đoán. Chọn epoch theo macro-F1 đầu-cuối trên DS1_val.
  Cùng nhiễu train (8 lần, seed 20263), val (20261), test (eval_seed 2026) như các lần trước.
- **DS2, gộp 32 tổ hợp, đầu-cuối, CNN sóng + RR, 3 seed:**

  | điều kiện | macro-F1 | F1 S | F1 V | Se S | +P S | Se V | +P V |
  |---|---|---|---|---|---|---|---|
  | C0 sạch | 0.567 ± 0.062 | 0.138 | 0.644 | 0.214 | 0.103 | 0.915 | 0.508 |
  | C1 nhiễu + C0 | 0.447 ± 0.037 | 0.090 | 0.429 | 0.187 | 0.062 | 0.727 | 0.312 |
  | C2 CNN học trên nhiễu | 0.497 ± 0.024 | 0.080 | 0.551 | 0.166 | 0.053 | 0.788 | 0.430 |
  | C4 MP-ECGNet + C0 | 0.501 ± 0.033 | 0.143 | 0.475 | 0.202 | 0.113 | 0.903 | 0.326 |
  | C4r CNN học trên tín hiệu lọc | **0.609 ± 0.023** | 0.238 | 0.670 | 0.453 | 0.162 | 0.808 | 0.609 |

- **Hiệu ghép cặp (bootstrap 2000 theo bản ghi, đầu-cuối):** C4 − C1 +0.054 [+0.034, +0.074]; **C4r − C2 +0.111 [+0.054, +0.155]**
  (F1 S +0.158, F1 V +0.119, có ý nghĩa); C4 − C2 +0.004 [−0.021, +0.029] (F1 S +0.063 *, F1 V −0.075 *); C2 − C1 +0.050 *; C4r − C4 +0.108 *.
  Bỏ bản ghi 232: C4r − C2 +0.074 [+0.048, +0.099]. C4r − C2 dương có ý nghĩa ở mọi SNR (−10 dB: +0.122; 10 dB: +0.084).
- **So với cách cũ (annotation):** cách cũ lạc quan về macro-F1 +0.12 (C0), +0.17 (C1), +0.28 (C2), +0.13 (C4), +0.19 (C4r); F1 S của C2 từ 0.485
  xuống 0.080. Tập nhịp khác nhau nên chỉ đặt cạnh nhau, không ghép cặp. **Thứ hạng đổi:** với annotation C2 ≈ C4r; với R-peak tự động C4r > C2
  rõ, vì RR của C2 tính trên đỉnh phát hiện từ tín hiệu nhiễu (−10 dB: 15 100 đỉnh giả, 8 900 nhịp N bị sót / 22 bản ghi; tín hiệu lọc: 5 900 và 3 700).
- **R-peak F1 (±50 ms, tín hiệu liên tục, 22 bản ghi DS2):** sạch 0.969; nhiễu 0.667 (−10 dB) → 0.957 (10 dB); lọc 0.873 → 0.979. Lọc − nhiễu
  +0.206 [+0.194, +0.218] ở −10 dB, dương có ý nghĩa ở mọi SNR; lọc − sạch chỉ âm có ý nghĩa ở −10 dB (−0.095).
- **Mối nối đoạn:** nhiễu cộng độc lập theo đoạn nên 45 % đỉnh giả của tín hiệu lọc (54 % với bw) nằm trong ±100 ms quanh mối nối (vùng này chỉ
  chiếm 7 %, tín hiệu sạch 8 %). Độ nhạy bỏ vùng mối nối: kết luận không đổi (C4r − C2 +0.117 *, C4 − C1 +0.065 *).
- **Nhận xét trung thực:**
  1. Không có kết quả quá đẹp (macro-F1 tối đa 0.67, F1 S tối đa 0.30).
  2. C0 (sạch) KHÔNG phải cận trên: C0 0.567 < C4r 0.609, và RR-only C0 (0.616) > sóng + RR C0. Có thể do C0 chỉ học một bản sạch (không có
     tăng cường nhiễu như C2/C4r) và cửa sổ cắt quanh đỉnh neurokit không căn đúng R. SD giữa seed của C0 lớn (F1 V ± 0.12). Chưa kiểm chứng nguyên nhân.
  3. F1 S rất thấp ở mọi điều kiện (≤ 0.30, +P S ≤ 0.16): đỉnh giả + RR nhiễu làm nhiều nhịp bị gán S. Lớp S là điểm yếu chính của pipeline tự động.
  4. Khử nhiễu MP-ECGNet giúp cả phát hiện R-peak và phân loại đầu-cuối; khi CNN học lại trên tín hiệu lọc (C4r), hơn C2 có ý nghĩa thống kê.
  Hạn chế: MP-ECGNet 1 seed, suy luận fp16; neurokit mặc định; nhiễu theo đoạn (mối nối); val ít nhịp S. Không khẳng định giá trị lâm sàng.

## 2026-11-16 — C7 chính thức (RQ3): fine-tune chung MP-ECGNet + CNN, Dataset IV — KẾT QUẢ KAGGLE
- **Config:** `configs/task_aware_joint_mpecgnet_ds4.yaml` (phương án A: 30 epoch × 150 bước, lr MP-ECGNet 7e-5, lr CNN 1e-4, fp32;
  suy luận fp16). Kaggle T4, 1 phiên 10,6 h (fine-tune 7,6 h, DS2 2,9 h). Kết quả `results/task_aware_joint_mpecgnet_ds4/`.
  Kiểm tra nhất quán: C0/C1 tính lại trùng hoàn toàn lần chạy C6 (0 / 3 802 848 nhịp đổi dự đoán). C2, C4r, C4, C6, L0 ghép cặp được.
- **Chọn lambda (seed 0):** 0.1 → 0.551, 1 → 0.548 (gần như hòa). **Epoch tốt nhất rất sớm:** 2, 1, 23 (seed 0, 1, 2) trên 30.
  Sau vài epoch, val macro-F1 giảm (khoảng 0.55 → 0.45–0.48) trong khi CE train vẫn giảm, tức là quá khớp vào bệnh nhân DS1_train.
  Mô hình được chọn ở 2 / 3 seed chỉ sau 150–300 bước. DS1_val chỉ có 146 nhịp S, nên việc chọn epoch nhiễu nhiều.
- **DS2, gộp 32 tổ hợp, 3 seed:** C7 macro-F1 0.770 ± 0.025, F1 S 0.469, F1 V 0.874 ± 0.005, Se S 0.597, +P V 0.838
  (C2 0.780 / 0.485 / 0.899; C4r 0.793 / 0.549 / 0.864; C6 0.656 / 0.208 / 0.800).
- **Hiệu ghép cặp (bootstrap theo bản ghi):**

  | So sánh | macro-F1 | F1 S | F1 V |
  |---|---|---|---|
  | C7 − C2 | −0.010 [−0.067, +0.030] | −0.016 [−0.137, +0.077] | −0.028 [−0.080, +0.001] |
  | C7 − C4r | −0.019 [−0.063, +0.022] | −0.065 [−0.166, +0.032] | +0.007 [−0.042, +0.035] |
  | C7 − C6 | +0.096 [+0.004, +0.189] | +0.202 [−0.048, +0.471] | +0.079 [+0.038, +0.144] |
  | C7 − C4 | +0.118 [+0.015, +0.220] | +0.210 [−0.057, +0.495] | +0.131 [+0.071, +0.213] |
  | C7 − C2, bỏ 232 | +0.015 [−0.011, +0.036] | +0.043 [−0.016, +0.085] | −0.015 [−0.045, +0.006] |

  Theo SNR, C7 − C2 F1 V âm có ý nghĩa ở −10 dB (−0.050 [−0.109, −0.005]), các SNR còn lại CI chứa 0.
- **Độ trung thành:** RMSE 0.308 mV (C4 0.302), Pearson r 0.881 (C4 0.875), SNR_imp 4.43 dB (C4 4.63). Tỉ lệ biên độ QRS trung vị
  N/S/V 0.99 / 1.00 / 0.99 (C4 0.93–0.94 làm phẳng nhẹ, C6 0.95–0.96).
- **Tiêu chí chốt trước:** tối thiểu ĐẠT (C7 − C6 F1 V > 0; C7 ≈ C4r); "tốt" C7 ≈ C2 ĐẠT theo định nghĩa CI chứa 0; ràng buộc r ĐẠT.
- **Nhận xét:**
  1. Lặp lại kết quả thí điểm U-Net: fine-tune chung cho hiệu năng phân loại không khác C2 có ý nghĩa thống kê, đồng thời giữ tín hiệu lọc
     gần như MP-ECGNet thuần, với biên độ QRS đúng hơn C4. Đây là kết quả chính của RQ3.
  2. "Không khác có ý nghĩa" không có nghĩa là "tương đương": ước lượng điểm F1 V thấp hơn C2 0.028, CI chạm 0 (+0.001), và Se S thấp hơn
     nhiều (0.60 so với 0.92). Bỏ bản ghi 232 thì chênh lệch macro-F1 và F1 S chuyển sang dương.
  3. **Khác thí điểm U-Net:** ở đây C7 không hơn C4r (F1 V +0.007, CI chứa 0). Với MP-ECGNet, tín hiệu thuần đã đủ tốt nên phần lợi chủ yếu
     đến từ việc bộ phân loại thích nghi với tín hiệu lọc, không phải từ việc sửa bộ lọc theo CE. Điều này khớp với epoch tốt nhất rất sớm.
     Với U-Net ở nhiễu cực nặng, C7 hơn C4r rõ (+0.054).
  4. Không có kết quả quá đẹp. Hạn chế: MP-ECGNet 1 seed huấn luyện; CNN đơn giản, C0 yếu ở lớp S; RR từ annotation; rút gọn 150 bước/epoch;
     chọn epoch trên val ít nhịp S. Không khẳng định giá trị lâm sàng.
- **Bước tiếp đề xuất:** R-peak F1 cho C4/C6/C7 MP-ECGNet (local); bộ phân loại mạnh hơn (ResNet-1D) để nâng trần C0.

## 2026-11-16 — C6 chính thức (RQ3): MP-ECGNet task-aware, CNN C0 đóng băng, Dataset IV — KẾT QUẢ KAGGLE
- **Config:** `configs/task_aware_mpecgnet_ds4.yaml`, phương án A đã chốt (20 epoch × 150 bước, batch 16, fp32, lr 7e-5; suy luận fp16).
  Kaggle T4, 2 phiên (10,7 h + 0,6 h, phiên 2 chạy tiếp từ RESUME_FROM, 29/32 tổ hợp DS2 đã xong ở phiên 1). T4 1,37 s/bước.
  Kết quả `results/task_aware_mpecgnet_ds4/` (summary.md, criteria.json, bootstrap_diff.csv, signal_quality.csv, qrs_amplitude.csv).
- **Chọn lambda trên DS1_val (seed 0):** 0.1 → 0.543, 1 → 0.532 (lambda = 1 làm loss gốc MP-ECGNet xấu rõ, −6,4 → −2, r val 0,89 → 0,86).
  Đối chứng L0 (lambda = 0) đạt 0.526; dao động val giữa các epoch khoảng ±0,03 nên chênh lệch giữa các lambda trên val không đáng tin.
- **DS2, gộp 32 tổ hợp, trung bình ± SD 3 seed CNN:**

  | điều kiện | macro-F1 | F1 S | F1 V | +P V |
  |---|---|---|---|---|
  | C0 sạch | 0.684 ± 0.002 | 0.162 | 0.925 | 0.923 |
  | C1 nhiễu | 0.617 ± 0.002 | 0.184 | 0.716 | 0.712 |
  | C2 CNN học trên nhiễu | 0.780 ± 0.022 | 0.485 | 0.899 | 0.874 |
  | C4 MP-ECGNet thuần + C0 | 0.633 ± 0.021 | 0.196 | 0.749 | 0.629 |
  | C4r CNN học lại trên tín hiệu lọc | 0.793 ± 0.011 | 0.549 | 0.864 | 0.859 |
  | L0 (chỉ loss gốc) | 0.654 ± 0.010 | 0.216 | 0.788 | 0.693 |
  | **C6** | 0.656 ± 0.014 | 0.208 | 0.800 | 0.713 |

- **Hiệu ghép cặp (bootstrap 2000 lần theo bản ghi, đếm gộp):**
  - C6 − C4: F1 V +0.052 [+0.030, +0.077]; macro-F1 +0.022 [+0.010, +0.033]. **Đạt tiêu chí tối thiểu.**
  - C6 − L0: F1 V +0.012 [+0.000, +0.023]; macro-F1 +0.002 [−0.005, +0.009]; F1 S −0.007 [−0.022, +0.007].
  - C6 − C2: F1 V −0.107 [−0.215, −0.044]; macro-F1 −0.107 [−0.253, +0.023]. Hai số trùng ở 3 chữ số là ngẫu nhiên: macro = (ΔN + ΔS + ΔV)/3 = (+0.003 − 0.217 − 0.107)/3.
  - C6 − C4r: F1 V −0.072 [−0.163, −0.017].
- **Độ trung thành:** Pearson r DS2 C4 0.875 → C6 0.882 (L0 tương đương); RMSE gần như không đổi (khoảng 0,25–0,33 mV theo loại nhiễu).
  Tỉ lệ biên độ QRS trung vị nhịp V: C4 0.94, L0 0.95, C6 0.96. Không có hiện tượng phóng đại QRS như thí điểm C6 U-Net (khoảng 2,1).
- **Nhận xét:**
  1. Phần lớn mức tăng C6 − C4 đến từ việc huấn luyện thêm MP-ECGNet trên DS1 (L0 − C4 khoảng +0.04 F1 V), không phải từ CE.
     Đóng góp riêng của task-aware khi C0 đóng băng chỉ khoảng +0.01 F1 V (CI chạm 0) và không có ở macro-F1 hay lớp S. Khi viết báo cáo
     không được gán cả +0.052 cho task-aware.
  2. C6 thua xa C2 và C4r. Nút thắt là C0: ngay trên tín hiệu sạch, Se S chỉ 0.15, nên tối ưu bộ lọc theo C0 không cứu được lớp S.
     Kết luận này giống thí điểm U-Net, nên C7 (fine-tune chung) mới là phép thử chính của RQ3.
  3. Nhãn "ĐẠT" cho tiêu chí macro-F1 C6 ≈ C2 trong criteria.json chỉ có nghĩa là CI chứa 0, do CI rất rộng (lớp S tập trung ở vài bản ghi).
     Đây không phải bằng chứng tương đương, vì chênh lệch điểm là −0.11. Không được báo cáo như "C6 ngang C2".
  4. Kết quả không "quá đẹp": không nhóm nào có macro-F1 > 0.95 hay F1 S > 0.9.

## 2026-11-15 — C6/C7 chính thức (RQ3) với MP-ECGNet Dataset IV: CÀI ĐẶT (C6 đã chạy, xem mục trên)
- **Config:** `configs/task_aware_mpecgnet_ds4.yaml` (C6, CNN C0 đóng băng), `configs/task_aware_joint_mpecgnet_ds4.yaml` (C7,
  kế thừa C6, mở băng CNN). Code `src/pipeline/task_aware.py` (cùng pipeline với thí điểm U-Net), test
  `tests/test_task_aware_mpecgnet.py`. Notebook Kaggle `notebooks/kaggle_task_aware_mpecgnet_ds4.ipynb`, rồi
  `notebooks/kaggle_task_aware_joint_mpecgnet_ds4.ipynb` (C7 cần kết quả C6).
- **Thiết kế:** khởi tạo từ MP-ECGNet Dataset IV thuần (`mp_ecgnet_noisy_ref_seed0.pt`, sha256 `59cb1c3330068a4a`, chỉ thấy DS1)
  và C0 (CNN [16, 32, 64, 64] sóng + RR trên nhịp sạch DS1_train). Loss khử nhiễu = loss gốc MP-ECGNet qua balancer (EMA khởi tạo
  từ checkpoint), CE là thành phần thêm chiếm lambda / (1 + lambda) chuẩn gradient; lambda ∈ {0.1, 1} chọn trên DS1_val
  (101, 205, 207, 223); đối chứng lambda = 0 (đúng loss gốc) seed 0. Cắt nhịp khả vi sau iSTFT, thang mV theo min/max tín hiệu nhiễu.
  lr MP-ECGNet 7e-5 (lr tại best epoch), lr CNN (C7) 1e-4. Khác thí điểm U-Net (MSE) nên lambda không so trực tiếp.
- **Giảm tính toán (mặc định đề xuất, chốt sau benchmark T4):** C6 20 epoch, C7 30 epoch, mỗi epoch 150 bước (tập con ngẫu nhiên
  khoảng 21 % DS1_train), val một loại nhiễu mỗi đoạn, suy luận val/DS2 fp16 (C4r vẫn là fp32 từ lần chạy trước), huấn luyện fp32.
- **DS2:** C0, C1, C4, L0, C6 tính trong lần chạy C6; C2 (`results/ds1ds2_cnn_kaggle`) và C4r (`results/ds1ds2_cnn_filtered`) nạp
  để ghép cặp. C7 nạp C4/C6/L0 từ kết quả C6.
- **Trạng thái:** pytest đạt, debug local chạy hết (không phải kết quả). Chưa có số liệu.

## 2026-11-14 — Phát hiện R-peak (neurokit2) trên tín hiệu lọc DS2, nhiễu cực nặng [-20, -10] dB: C1 / BPW / C4 / C6 / C7
- **Mục đích:** kiểm tra tín hiệu lọc của C7 có dùng được cho tác vụ khác (phát hiện R-peak) không, vì C2 không cho ra tín hiệu.
- **Config/code:** `configs/rpeak_eval_heavy.yaml`, `python -m src.denoising.rpeak_eval --config configs/rpeak_eval_heavy.yaml`, module `src/denoising/rpeak_eval.py`, test `tests/test_rpeak_eval.py` (pytest toàn bộ 199 passed). Kết quả ở `results/rpeak_eval_heavy/` (summary.md, metrics.csv, diffs.csv, class_se.csv, figures/). Chạy local trên RTX 2050 + 3 worker CPU, 31 phút.
- **Thiết kế:**
  - Dữ liệu: 13 948 đoạn DS2 × 20 tổ hợp, cùng nhiễu test như các thí nghiệm trước.
  - Phát hiện theo từng đoạn: `nk.ecg_clean` rồi `nk.ecg_peaks` (method 'neurokit'). Đoạn được đệm phản xạ 500 ms mỗi bên, vì neurokit luôn bỏ đỉnh trong 0.3 s đầu.
  - Chấm: ghép một-một với annotation nhịp AAMI, dung sai ±50 ms. Chỉ chấm trong [300 ms, cuối − 150 ms) của mỗi đoạn.
  - C6/C7 lấy trung bình 3 seed. Bootstrap 2000 lần theo bản ghi.
- **Trần trên tín hiệu sạch:** F1 0.969, thấp hơn mốc 0.99 dự kiến. Phát hiện trên toàn bản ghi cũng cho 0.969, nên giới hạn đến từ bộ phát hiện neurokit (bản ghi 113, 222, 231 có +P thấp), không phải từ việc cắt đoạn. Ngưỡng kiểm tra được hạ xuống 0.95 và ghi trong config.
- **F1 gộp:** sạch 0.969 · C1 nhiễu 0.548 · bandpass+wavelet 0.549 · C4 0.738 · C6 0.689 ± 0.029 · **C7 0.739 ± 0.004**.
- **Hiệu ghép cặp (95 % CI):**

| So sánh | ΔF1 | ΔSe | Δ+P |
|---|---|---|---|
| C7 − C4 | +0.001 [−0.009, +0.011] | +0.035 [+0.026, +0.047] | −0.033 [−0.044, −0.024] |
| C7 − C1 | +0.192 [+0.175, +0.206] | — | — |
| C7 − BPW | +0.190 [+0.175, +0.203] | — | — |
| C7 − C6 | +0.050 [+0.042, +0.059] | — | +0.087 [+0.079, +0.093] |

  Bỏ bản ghi 232 kết quả không đổi.
- **Theo nhiễu/SNR, C7 − C4:**
  - Theo SNR: +0.039 ở −20 dB, giảm dần, −0.021 ở −10 dB.
  - Theo loại nhiễu: MA +0.038, EM −0.031.
  - BW: lọc không giúp so với nhiễu (C1 0.896, C4 0.875, C7 0.880), vì neurokit đã tự lọc trôi đường nền.
- **Nhận xét:**
  - Fine-tune task-aware chung **giữ nguyên** khả năng phát hiện R-peak của U-Net thuần: F1 tương đương, Se cao hơn, +P thấp hơn. Cả hai cao hơn tín hiệu nhiễu khoảng 0.19 F1.
  - C6 kém hơn (+P thấp, nhiều đỉnh giả), phù hợp với việc C6 phóng đại QRS.
  - Kết hợp với mục C7 bên dưới: C7 ngang C2 về phân loại và còn cho ra tín hiệu giúp phát hiện R-peak tốt hơn tín hiệu nhiễu, điều C2 không làm được.
  - Tuy vậy F1 0.74 vẫn xa trần 0.97: ở nhiễu cực nặng, tín hiệu lọc chưa đủ tin cậy để thay tín hiệu sạch.
- **Hạn chế:** chỉ một bộ phát hiện; đoạn ngắn 2.84 s, chấm khoảng 84 % mỗi đoạn; C4 chỉ 1 seed; nhiễu cộng theo đoạn. Không khẳng định giá trị lâm sàng.

---

## 2026-11-14 — C7: fine-tune chung U-Net + CNN, nhiễu cực nặng, N/S/V sóng + RR — KẾT QUẢ KAGGLE (thí điểm RQ3)
- **Chạy:** Kaggle T4, fine-tune 3 398 s, DS2 547 s. Kết quả `results/task_aware_joint_unet_heavy/` (kèm `kaggle_logs/`, `criteria.json`, `qrs_amplitude.csv`, `figures/`). Kiểm tra nhất quán: C0/C1/C4 tính lại và C6 nạp lại trùng hoàn toàn lần trước (0 / 2 376 780 nhịp đổi dự đoán). C2, C4r, C6, λ0 ghép cặp được.
- **λ chọn trên DS1_val:** 0.1 (macro-F1 val 0.710 so với 0.697 của λ = 1). Epoch tốt nhất 12–14/40, đã hội tụ.
- **DS2, gộp 20 tổ hợp (3 seed):**

| | macro-F1 | F1 S | F1 V | RMSE mV | Pearson r | SNR_imp | QRS V lọc/sạch (trung vị) |
|---|---|---|---|---|---|---|---|
| C2 CNN học trên nhiễu | 0.751 | 0.497 | 0.797 | — | — | — | — |
| C4 U-Net thuần + C0 | 0.441 | 0.175 | 0.253 | 1.32 | 0.277 | 7.6 | 0.60 (làm phẳng) |
| C4r CNN học lại trên tín hiệu lọc U-Net | 0.725 | 0.492 | 0.729 | 1.32 | 0.277 | 7.6 | 0.60 |
| C6 (CNN đóng băng) | 0.577 | 0.309 | 0.511 | 1.82 | 0.496 | 4.2 | 2.14 (phóng đại) |
| **C7 (fine-tune chung)** | **0.757** | **0.523** | **0.784** | **1.28** | 0.354 | 7.7 | **0.96** |

- **Tiêu chí chốt trước: ĐẠT CẢ BA.**
  - C7 − C6, F1 V: +0.271 [+0.203, +0.356].
  - C7 − C2 tương đương: macro-F1 +0.002 [−0.016, +0.017], F1 V −0.014 [−0.051, +0.009], F1 S +0.016 [−0.018, +0.043]. Bỏ bản ghi 232 kết quả tương tự.
  - Pearson r 0.354 ≥ C4 0.277.
- **Đối chứng quan trọng:** C7 − C4r cho F1 V +0.054 [+0.025, +0.085], macro-F1 +0.030 [+0.013, +0.045]. Fine-tune cả bộ lọc tốt hơn chỉ học lại bộ phân loại trên tín hiệu lọc thuần.
- **Theo nhiễu và SNR:** C7 − C2 F1 V ≈ 0 ở −20 đến −15 dB. Ở −10 dB hơi âm (−0.035 [−0.090, −0.006]). BW âm nhẹ ở mọi SNR (−0.03 đến −0.07). MA dương ở −20 dB (+0.023).
- **Nhận xét:**
  - Ở nhiễu cực nặng, fine-tune chung cho hiệu năng phân loại **ngang C2**. Đồng thời tín hiệu lọc tốt hơn U-Net thuần về mọi mặt: RMSE 1.28 so với 1.32 mV, r 0.354 so với 0.277, SNR_imp tương đương. Biên độ QRS đúng hơn hẳn: trung vị tỉ lệ 0.96–1.10, so với 0.60–0.77 của C4 (làm phẳng) và 2.1–2.2 của C6 (phóng đại). Đây là kết quả đầu tiên cho thấy có thể vừa giữ hiệu năng như C2 vừa có tín hiệu lọc dùng được.
  - Giới hạn: tín hiệu C7 vẫn còn lệch đường nền ở hình ví dụ, và r chỉ 0.35, nên chưa phải ECG sạch. Không khẳng định dùng được cho bác sĩ đọc khi chưa đánh giá R-peak F1 và chưa có đánh giá định tính. "Ngang C2" là không phân biệt được trong khoảng tin cậy, không phải tốt hơn. CNN đơn giản, U-Net 1 seed, RR từ annotation. Không có kết quả quá đẹp.
- **Bước tiếp đề xuất:** đo R-peak F1 (neurokit2) trên tín hiệu C4/C7; áp dụng C6/C7 cho MP-ECGNet Dataset IV ở [−10, 10] dB (RQ3 chính thức).
- **Cài đặt (trước khi chạy):**
- **Code/config:** chế độ `finetune.mode: joint` trong `src/pipeline/task_aware.py` (dùng chung luồng C6); `configs/task_aware_joint_unet_heavy.yaml` kế thừa config C6 qua `base_config`; test `tests/test_task_aware_joint.py`; notebook `notebooks/kaggle_task_aware_joint_unet_heavy.ipynb`. Kết quả sẽ ở `results/task_aware_joint_unet_heavy/`.
- **Thiết kế chốt trước khi chạy:** U-Net khởi tạo từ checkpoint thuần (sha256 `1b365e476ce4`), CNN khởi tạo từ C0 (huấn luyện lại đúng như C6, so khớp với C0/C1/C4 đã lưu). Loss `MSE(noisy_ref) + λ·CE` (trọng số lớp như C6), gradient vào cả U-Net và CNN; CNN train mode (BN cập nhật, dropout bật), BN U-Net cố định; Adam lr 1e-4 cho cả hai (nhóm tham số riêng). λ ∈ {0.1, 1} chọn trên DS1_val (seed 0), 40 epoch, chọn epoch theo macro-F1 N/S/V DS1_val (epoch 0 = C4 + C0 là ứng viên); nhiễu train như C6. DS2 một lần: C0/C1/C4/C7 tính lại; C2, C4r (CNN học lại trên tín hiệu lọc), C6, λ0 nạp từ `counts.npz` cũ (đã kiểm tra ghép cặp được). Metric mới: tỉ lệ biên độ QRS lọc / sạch (peak-to-peak ±50 ms quanh R) theo lớp, trung vị và IQR.
- **Tiêu chí:** tối thiểu CI(F1 V C7 − C6) > 0; tốt nếu C7 ≈ (CI chứa 0) hoặc > C2 ở macro-F1 và F1 V; ràng buộc Pearson r C7 ≥ C4 − 0.05; báo tỉ lệ biên độ QRS cho C4/C6/C7; kiểm tra quá đẹp (macro-F1 > 0.95, F1 S > 0.9).
- **Tốc độ đo (RTX 2050):** joint ~24.6 ms/bước so với frozen ~20.3 ms/bước (714 bước/epoch, val ~3.3 s). Ước lượng T4: ~1.3–1.6 giờ (4 lần fine-tune × 40 epoch + DS2). Debug CPU đã chạy hết đường chạy (số liệu debug không dùng).

---

## 2026-11-14 — Thí điểm C6 task-aware (U-Net nhiễu cực nặng, CNN N/S/V sóng + RR): KẾT QUẢ KAGGLE (RQ3 thí điểm, chưa phải C6 chính thức với MP-ECGNet)
- **Chạy:** Kaggle T4, notebook `kaggle_task_aware_unet_heavy.ipynb`, sha256 U-Net khớp `1b365e476ce4`. Fine-tune 4 701 s, đánh giá DS2 541 s. Kết quả `results/task_aware_unet_heavy/` (kèm `kaggle_logs/`, `criteria.json`, `figures/example_V_beats.png`).
- **Chọn λ trên DS1_val (seed 0):** macro-F1 0.480 (λ 0.01), 0.479 (0.1), 0.489 (1), gần như hòa → λ = 1. Epoch tốt nhất 30/30 ở 4/5 lần fine-tune λ > 0, tức **chưa hội tụ**.
- **DS2, N/S/V sóng + RR, gộp 20 tổ hợp (3 seed):**

| | macro-F1 | F1 S | F1 V | Pearson r | RMSE mV | SNR_imp |
|---|---|---|---|---|---|---|
| C0 sạch | 0.684 | 0.162 | 0.925 | — | — | — |
| C1 nhiễu | 0.436 | 0.127 | 0.274 | 0.188 | 2.81 | 0 |
| C2 CNN học trên nhiễu | **0.751** | **0.497** | **0.797** | — | — | — |
| C4 U-Net thuần | 0.441 | 0.175 | 0.253 | 0.277 | 1.32 | 7.6 |
| λ = 0 (chỉ MSE) | 0.456 | 0.186 | 0.267 | 0.282 | 1.23 | 8.2 |
| C6 task-aware | 0.577 | 0.309 | 0.511 | **0.496** | 1.82 | 4.2 |

- **Tiêu chí chốt trước:** tối thiểu ĐẠT — F1 V C6 − C4 +0.250 [+0.104, +0.356] (bỏ 232: +0.260 [+0.122, +0.365]); C6 − λ0 +0.236 [+0.090, +0.341], nên không phải do huấn luyện thêm. Tốt KHÔNG ĐẠT — C6 − C2: F1 V −0.285 [−0.381, −0.210], macro-F1 −0.163 [−0.236, −0.095]. Ràng buộc Pearson r ĐẠT (0.277 → 0.496). C6 > C4 ở mọi SNR và mọi loại nhiễu.
- **Nhận xét:**
  - Fine-tune theo CE khắc phục được phần lớn thiệt hại của khử nhiễu thuần với bộ phân loại sạch (F1 V 0.25 → 0.51), nhưng còn xa C2.
  - **Nút thắt là bộ phân loại sạch C0**: trên DS2 sạch, macro-F1 chỉ 0.684 (thấp hơn C2 trên nhiễu 0.751), F1 S 0.162, kém xa chỉ RR (≈ 0.43). CNN học trên sạch overfit dạng sóng DS1 và tổng quát kém sang bệnh nhân mới; C2 được 8 lần nhiễu làm tăng cường dữ liệu. C6 đóng băng C0 nên bị giới hạn bởi trần này, nhất là lớp S.
  - **Tín hiệu C6 không trung thành:** Pearson r tăng mạnh nhưng RMSE tăng (1.32 → 1.82 mV), SNR_imp giảm (7.6 → 4.2 dB). Hình nhịp V cho thấy C6 phóng đại QRS (biên độ gấp 2–3 lần, đôi khi rộng ra) — bộ lọc "vẽ" đặc trưng mà CNN cần thay vì khôi phục tín hiệu thật. Không được mô tả tín hiệu C6 là ECG sạch dùng được cho bác sĩ.
  - Không có kết quả quá đẹp. Hạn chế: thí điểm với U-Net 1 seed và CNN đơn giản, RR từ annotation, λ chọn trên val có ít nhịp S (146), fine-tune chưa hội tụ.
- **Hướng tiếp theo đề xuất:** C7 (mở băng CNN, fine-tune chung, khởi tạo từ C0 hoặc C2); C0 tốt hơn (tăng cường dữ liệu, ResNet-1D); thêm ràng buộc biên độ để tín hiệu trung thành hơn; sau đó áp dụng cho MP-ECGNet Dataset IV.
- **Cài đặt (trước khi chạy):** đã chạy debug CPU để kiểm tra đường chạy; số liệu debug không dùng.
- **Code/config:** `src/pipeline/task_aware.py`, `configs/task_aware_unet_heavy.yaml`, `tests/test_task_aware.py`, notebook `notebooks/kaggle_task_aware_unet_heavy.ipynb`. Kết quả sẽ ở `results/task_aware_unet_heavy/`.
- **Thiết kế đã chốt trước khi chạy:** C0 = CNN `[16, 32, 64, 64]` + 8 RR huấn luyện trên nhịp sạch DS1_train (3 seed). Fine-tune U-Net thuần (sha256 `1b365e476ce4`) với `MSE(noisy_ref) + λ·CE`, CNN C0 đóng băng, BN U-Net cố định, Adam lr 1e-4, 30 epoch, nhiễu U[-20, -10] vùng 70 % NSTDB, chọn epoch theo macro-F1 N/S/V trên DS1_val (epoch 0 cũng là ứng viên). λ ∈ {0.01, 0.1, 1} chọn trên DS1_val với seed 0; đối chứng λ = 0 cho cả 3 seed. DS2 đánh giá một lần: C0, C1, C4, λ0, C6, C2 (nạp từ `results/ds1ds2_cnn_unet_heavy/counts.npz`, đã kiểm tra cùng tập nhịp). Tiêu chí: tối thiểu CI(F1 V C6 − C4) > 0; tốt nếu C6 ≈ hoặc > C2; ràng buộc Pearson r C6 ≥ C4 − 0.05.
- **Tốc độ đo:** RTX 2050 ~25 ms/bước (714 bước/epoch, val ~3.4 s); ước lượng T4 ~2–2.5 giờ cho 8 lần fine-tune + đánh giá DS2.

---

## 2026-11-14 — Nhiễu cực nặng SNR [-20, -10] dB trên DS1/DS2: U-Net 1D + CNN lọc / không lọc (theo yêu cầu GVHD; chưa phải C2/C4 đầy đủ, 1 seed bộ lọc)
- **Mục đích:** GVHD đề nghị thử lại ở SNR -20 đến -10 dB, chạy toàn bộ bản ghi bằng U-Net. Train và test đều trong [-20, -10] dB, Dataset IV (DS1 train/val, DS2 test, nhiễu NSTDB chia 70/30 theo thời gian).
- **Config/code:** `configs/denoise_unet_dataset4_heavy.yaml` (U-Net 1D 1 855 249 tham số, `noisy_ref`, SNR train/val U[-20, -10], test {-20, -17, -15, -13, -10} × {bw, ma, em, mix}), `configs/classify_ds1ds2_cnn_unet_heavy.yaml` (CNN `[16, 32, 64, 64]`, RR 8 đặc trưng từ annotation, seed 0/1/2, bootstrap 2 000 lần theo bản ghi DS2). Notebook `notebooks/kaggle_heavy_unet_ds1ds2.ipynb`, Kaggle T4. Kết quả: `results/dataset4_unet_heavy/` (kèm `kaggle_logs/`), `results/ds1ds2_cnn_unet_heavy/`, `results/ds1ds2_cnn_unet_heavy_filtered/`.
- **Huấn luyện U-Net:** best epoch 174/189 (dừng sớm, completed=True), 53.3 phút; checkpoint sha256 `1b365e476ce4`, trùng digest bộ lọc mà nhánh CNN có lọc dùng. CNN: không lọc ~4 phút, có lọc ~5 phút.
- **Khử nhiễu trên DS2 (`noisy_ref`, trung bình 20 tổ hợp):**

| Phương pháp | RMSE [0,1] | RMSE mV | SNR_imp (dB) | Pearson r |
|---|---|---|---|---|
| Nhiễu | 0.280 | 2.80 | 0 | 0.188 |
| Bandpass + wavelet | 0.215 | 2.10 | 3.0 | 0.345 |
| U-Net 1D | 0.139 | 1.32 | 7.6 | 0.277 |

  Theo loại nhiễu, SNR_imp của U-Net: EM 11.9 dB, BW 7.9, mix 6.0, MA 4.8. Pearson r của U-Net **thấp hơn bandpass** ở BW (0.34 so với 0.62) và MA (0.22 so với 0.33), chỉ cao hơn ở EM (0.31 so với 0.17). Như vậy RMSE giảm mạnh nhưng hình dạng chưa được phục hồi: đầu ra bị kéo về dạng trung bình, biên độ nhỏ. SNR đầu ra vẫn âm ở hầu hết tổ hợp (ví dụ bw/-20: -11 dB, ma/-20: -15 dB).
- **Phân loại, gộp 20 tổ hợp (trung bình 3 seed):**

| Bài toán | Đầu vào | Không lọc | Lọc U-Net | Hiệu (lọc − không lọc) [95 % CI] |
|---|---|---|---|---|
| N/S | sóng + RR, macro-F1 | 0.761 | 0.756 | −0.005 [−0.044, +0.025] |
| N/S | sóng + RR, F1 S | 0.548 | 0.544 | −0.005 [−0.080, +0.047] |
| N/S/V | sóng + RR, macro-F1 | 0.751 | 0.725 | **−0.026 [−0.045, −0.010]** |
| N/S/V | sóng + RR, F1 V | 0.797 | 0.729 | **−0.068 [−0.108, −0.035]** |
| N/S/V | chỉ sóng, F1 V | 0.402 | 0.304 | **−0.098 [−0.123, −0.052]** |
| N/S/V | chỉ sóng, macro-F1 | 0.443 | 0.371 | **−0.073 [−0.085, −0.053]** |

  Chỉ RR (không phụ thuộc nhiễu): N/S macro-F1 0.741, N/S/V 0.696, F1 V 0.707. Bỏ bản ghi 232, xu hướng giữ nguyên: N/S/V sóng + RR F1 V −0.066 [−0.110, −0.032]; N/S sóng + RR F1 S −0.041 [−0.121, −0.015].
- **Theo loại nhiễu (N/S/V sóng + RR, hiệu F1 V):** BW −0.09 đến −0.12, MA ≈ −0.08, mix ≈ −0.06, EM −0.01 đến −0.04 (phần lớn khoảng chứa 0). Thiệt hại lớn nhất ở BW và MA, đúng các loại nhiễu mà Pearson r của U-Net thua bandpass. EM, nơi U-Net phục hồi tốt nhất, gần như không bị thiệt.
- **Nhận xét:**
  - Ở [-20, -10] dB, lọc U-Net **không giúp** phân loại mà còn làm giảm có ý nghĩa F1 V và macro-F1 N/S/V. Lớp S không đổi rõ. Kết quả này cùng chiều với các lần trước (MP-ECGNet DS1/DS2 ở [-10, 10]: F1 V −0.035; Dataset II: lọc làm kém đi).
  - Không lọc, dạng sóng nhiễu vẫn bổ sung thông tin cho lớp V so với chỉ RR (+0.091 [+0.021, +0.162]). Có lọc, phần bổ sung này còn +0.023 [−0.046, +0.089], tức bộ lọc xóa đi phần lớn thông tin hình dạng hữu ích cho V.
  - Giả thuyết (chưa kiểm chứng): U-Net tối ưu MSE ở SNR đầu vào cực thấp cho ra tín hiệu "trung bình hóa", làm mất đặc trưng QRS rộng của nhịp V. Bộ phân loại trên tín hiệu nhiễu tự học bỏ qua nhiễu tốt hơn.
  - Với dạng sóng + RR, F1 S tăng nhẹ khi SNR giảm (0.525 ở -10 dB → 0.563 ở -20 dB), vì mô hình dựa vào RR nhiều hơn khi sóng vô dụng. RR lấy từ annotation nên không phản ánh lỗi phát hiện R-peak; ở -20 dB, phát hiện R-peak thực tế gần như không khả thi.
  - Không có kết quả vượt ngưỡng quá đẹp. Hạn chế: 1 seed bộ lọc, CNN đơn giản, RR từ annotation (xem `summary.md`).

---

## 2026-11-07 — Sơ bộ N/S ở nhiễu rất nặng (SNR -10..-1 dB), lọc U-Net 1D Dataset II (KHÔNG phải C2/C5, KHÔNG phải RQ2)
- **Mục đích:** thử nhanh (gợi ý của bạn cùng nhóm) xem ở nhiễu rất nặng, lọc bằng bộ khử nhiễu có giúp CNN phân loại N/S không.
- **Config/code:** `configs/classify_quick_ns_ds2_unet.yaml`, `python -m src.classification.quick_two_class --config configs/classify_quick_ns_ds2_unet.yaml` (`mode: records`). Thiết kế giống hệt `quick_ns_ds1_full` (15 bản ghi, 5 fold theo bản ghi, val 2 bản ghi, CNN `[16, 32, 64, 64]`, RR từ annotation, seed 0/1/2, bootstrap 2 000 lần theo bản ghi; phép chia fold trùng hoàn toàn). Chỉ đổi: dữ liệu/pool nhiễu từ `configs/denoise_dataset2.yaml` (NSTDB bw/ma/em kênh 0, toàn bản ghi); **SNR {-10, -7, -4, -1} dB** (lưới gọn, trung bình -5.5 dB như cả dải Dataset II), mỗi (đoạn, SNR) một loại nhiễu ngẫu nhiên, noise_seed 2026; bộ lọc **U-Net 1D Dataset II** (`checkpoints/dataset2_baselines/unet1d_independent_seed0.pt`, sha256 `e3a524507dc1`, best epoch 106), đầu vào min-max theo chính tín hiệu nhiễu (`independent`). Code: thêm tùy chọn `denoiser.label`, `report.*`, `eval.bootstrap_by_snr` vào `quick_two_class.py`; mặc định giữ hành vi cũ. Kết quả: `results/quick_ns_ds2_unet/` (`summary.md`, `bootstrap_diff.csv`, `bootstrap_diff_by_snr.csv`, `unseen_segments.csv`, `run_log.txt`, `figures/`).
- **Kiểm tra bộ lọc:** RMSE [0,1] 0.0458 trên 476 đoạn U-Net chưa thấy (mong đợi 0.0457 từ `results/dataset2_baselines/`), 0.0453 trên đoạn đã thấy. 38 040 mẫu đoạn, 104 660 mẫu nhịp (25 607 N / 558 S gốc x 4).
- **Thời gian thật (RTX 2050):** toàn bộ 2 168 s (36 phút): khử nhiễu ~25 s, huấn luyện 75 mô hình 2 117 s.
- **Gộp các fold (trung bình ± SD seed):**

| nhánh | macro-F1 | F1 S |
|---|---|---|
| không lọc | 0.477 ± 0.006 | 0.037 ± 0.013 |
| U-Net | 0.477 ± 0.022 | 0.089 ± 0.014 |
| không lọc + RR | 0.734 ± 0.013 | 0.486 ± 0.023 |
| U-Net + RR | 0.606 ± 0.020 | 0.265 ± 0.029 |
| chỉ RR | 0.748 ± 0.001 | 0.516 ± 0.002 |
| toàn N | 0.495 | 0.000 |

- **Hiệu [bootstrap theo bản ghi, 95 %]:** U-Net - không lọc: macro-F1 -0.003 [-0.062, +0.047], F1 S +0.047 [+0.007, +0.094]. U-Net + RR - không lọc + RR: macro-F1 **-0.133 [-0.252, -0.034]**, F1 S **-0.231 [-0.439, -0.052]**. Theo SNR gần như không đổi: ở mọi mức -10/-7/-4/-1, hiệu macro-F1 có RR từ -0.128 đến -0.141 (khoảng đều âm), hiệu F1 S chỉ dạng sóng +0.043 đến +0.050 (khoảng đều dương).
- **Riêng 476 đoạn U-Net chưa thấy:** chỉ 27 nhịp S gốc (1 309 N), dưới ngưỡng 30: chỉ nêu, không kết luận (macro-F1 không lọc + RR 0.693, U-Net + RR 0.595).
- **So với `quick_ns_ds1_full` (MP-ECGNet, SNR {-1, 3, 7}; chỉ tham khảo, khác bộ lọc và SNR):** cùng chiều. Ở đó lọc + RR - không lọc + RR là -0.079 [-0.158, -0.012] macro-F1, ở đây -0.133. Chỉ dạng sóng: cả hai đều gần mức toàn N (macro-F1 0.46-0.48).
- **Nhận xét:** ở nhiễu rất nặng, lọc U-Net **không giúp** phân loại N/S trên 15 bản ghi này: không có RR thì cả hai nhánh đều dưới baseline toàn N (lọc chỉ tăng recall S, đổi lại nhiều FP hơn); có RR thì lọc **làm xấu đi rõ** (FP tăng từ ~3 200 lên ~10 000 mỗi seed). Không nhánh nào hơn chỉ RR (0.748); lớp S ở đây đến gần hết từ RR. Không vượt ngưỡng quá đẹp (macro-F1 lớn nhất 0.748, F1 S 0.516).
- **Điểm bất thường:** (1) không lọc + RR ở -10..-1 dB (0.734) **cao hơn** chính nhánh đó trong `quick_ns_ds1_full` ở -1..7 dB (0.665), dù nhiễu nặng hơn. Giả thuyết chưa kiểm chứng: dạng sóng nhiễu nặng gần như vô dụng nên CNN dựa hẳn vào RR (tiến về chỉ RR 0.748), còn ở nhiễu nhẹ dạng sóng gây quá khớp theo bản ghi; thêm 1/3 mẫu nhân bản cũng có thể đóng góp. (2) Theo SNR các metric gần như phẳng ở mọi nhánh, nghĩa là mức nhiễu trong dải này không phải yếu tố quyết định. (3) Lọc + RR kém ở bản ghi 209 (F1 S 0.348 so với 0.823) và 234 (0.059 so với 0.577), cùng bản ghi gây kém ở `quick_ns_ds1_full`; nguyên nhân vẫn chưa xác định (xem mục chẩn đoán 2026-11-02).
- **Hạn chế:** **rò rỉ bộ lọc**: U-Net đã học từ ~95 % đoạn của chính 15 bản ghi này (chia theo đoạn), nên nhánh lọc thậm chí còn được lợi; kết quả kém vẫn kém dù có lợi thế này. Không inter-patient; S tập trung ở 209; RR từ annotation (rất lạc quan ở -10 dB); nhiễu NSTDB không tách theo thời gian; chỉ 4 mức SNR; bộ lọc 1 seed, có thể chưa hội tụ; SD seed chỉ phản ánh khởi tạo CNN. Pytest: `tests/test_quick_two_class.py`, `test_quick_ns_diag.py`, `test_ds1ds2_cnn.py` **44 passed** (3 test mới).

---

## 2026-11-06 — U-Net 1D trên Dataset II, thử nhanh nhiễu nặng (RQ1, baseline; 1 seed)
- **Mục đích:** thử nhanh ý tưởng huấn luyện bộ khử nhiễu ở nhiễu rất nặng trước khi tốn ~15 giờ GPU cho MP-ECGNet Dataset II.
- **Config:** `configs/denoise_dataset2.yaml`, chỉ `unet1d` (`--set train.models=[unet1d]`), seed 0, giao thức `independent`, lr 1e-3, batch 16, `max_epochs` 120, patience 15. RTX 2050. Kết quả: `results/dataset2_baselines/`; checkpoint `checkpoints/dataset2_baselines/unet1d_independent_seed0.pt`.
- **Huấn luyện:** 120 epoch, 1 465 s (24 phút), **best epoch 106** (val MSE 0.003496). Chạm trần `max_epochs` trong khi best epoch gần cuối, nên **có thể chưa hội tụ hẳn**.
- **Test (bw/ma/em x SNR -10..-1 dB), RMSE [0,1] `independent`:**

| Phương pháp | -10 dB | -5 dB | -1 dB | BW | EM | MA | **Trung bình** | Pearson r |
|---|---|---|---|---|---|---|---|---|
| nhiễu | 0.2705 | 0.2127 | 0.1634 | 0.2038 | 0.2231 | 0.2280 | 0.2183 | 0.450 |
| bandpass + wavelet | 0.2000 | 0.1545 | 0.1227 | 0.0832 | 0.2041 | 0.1961 | 0.1611 | 0.639 |
| **U-Net 1D** | 0.0556 | 0.0428 | 0.0387 | 0.0379 | 0.0480 | 0.0499 | **0.0453** | 0.938 |
| Bài báo GVHD: MP-ECGNet | | | | | | | 0.034 | |

  SNR_imp/PRD/RMSE mV chỉ có cho phương pháp cổ điển (checkpoint `independent` không đưa đầu ra về mV): bandpass + wavelet SNR_imp 2.87 dB (bw 4.37, em 1.44, ma 2.80).
- **Nhận xét:** U-Net giảm RMSE khoảng 4.8 lần so với tín hiệu nhiễu và r 0.91 ngay ở -10 dB; bộ lọc cổ điển gần như không xử lý được em và ma. U-Net Dataset II (0.0453) kém U-Net Dataset I (0.038) đúng chiều kỳ vọng vì nhiễu nặng hơn; chưa bằng mốc MP-ECGNet 0.034 của bài báo (bài báo không có U-Net nên không so trực tiếp). Không chạm ngưỡng nghi rò rỉ.
- **Hạn chế:** 1 seed; có thể chưa hội tụ; Dataset II chia ngẫu nhiên theo đoạn nên cùng bệnh nhân ở cả train và test (giống Dataset I), lạc quan hơn inter-patient; chưa đánh giá phân loại. Mục này ghi từ `summary.md` và `train_summary.csv`.

---

## 2026-11-04 — CNN có lọc MP-ECGNet so với không lọc trên DS1/DS2, N/S và N/S/V (chưa phải C2/C5 đầy đủ)
- **Chạy:** Kaggle T4, commit `7748cc2`, `notebooks/kaggle_classify_ds1ds2.ipynb`, `configs/classify_ds1ds2_cnn.yaml` (`filter.batch_size=32`). Bộ lọc: checkpoint MP-ECGNet Dataset IV seed 0 (sha256 `59cb1c3330068a4a`, chỉ thấy DS1). Nhánh có lọc lọc **cả train/val lẫn test** rồi huấn luyện CNN trên tín hiệu đã lọc; nhánh không lọc huấn luyện trên tín hiệu nhiễu (giống C2). Hai nhánh cùng nhịp, cùng nhiễu, cùng 3 seed, chạy cùng phiên. Kết quả: `results/ds1ds2_cnn_filtered/` (`summary.md`, `filter_minus_nofilter.csv`, `signal_quality.csv`, `figures/compare_*.png`, `kaggle_logs/`); nhánh không lọc chạy lại trên Kaggle ở `results/ds1ds2_cnn_kaggle/`.
- **Thời gian:** lọc train/val 31 phút, lọc + đánh giá DS2 2 h 19 phút, huấn luyện 18 CNN 3 phút.
- **Chất lượng tín hiệu trên các đoạn test đã lọc:** SNR_imp trung bình 6.8-9.8 dB ở -10 dB, 0.1-0.7 dB ở 10 dB; ở 10 dB 44-50 % đoạn bị xấu đi (khớp `results/dataset4/`).
- **Hiệu có lọc - không lọc, gộp 32 tổ hợp [bootstrap ghép cặp theo bản ghi, 95 %]:**

| Bài toán | Đầu vào | macro-F1 | F1 S | F1 V |
|---|---|---|---|---|
| N/S | dạng sóng | -0.029 [-0.120, +0.048] | -0.086 [-0.245, +0.058] | |
| N/S | dạng sóng + RR | +0.018 [-0.010, +0.046] | +0.030 [-0.020, +0.080] | |
| N/S/V | dạng sóng | +0.021 [-0.026, +0.075] | -0.023 [-0.102, +0.063] | +0.073 [-0.009, +0.175] |
| N/S/V | dạng sóng + RR | +0.013 [-0.016, +0.035] | **+0.064 [+0.008, +0.106]** | -0.035 [-0.078, +0.013] |

  Giá trị tuyệt đối N/S/V dạng sóng + RR: macro-F1 0.780 → 0.793, F1 S 0.485 → 0.549, F1 V 0.899 → 0.864. Bỏ bản ghi 232: hiệu F1 S dạng sóng + RR N/S +0.034 [-0.004, +0.085], N/S/V +0.039 [+0.010, +0.079].
- **Theo SNR (N/S/V, dạng sóng + RR):** hiệu F1 S dương ở mọi SNR (+0.032 ở -10 dB đến +0.075 ở 3-7 dB). Hiệu F1 V âm ở mọi SNR (-0.028 đến -0.050), rõ nhất ở -10 dB (-0.050 [-0.096, -0.001]), nghĩa là lọc làm giảm F1 V **cả ở SNR thấp**, nơi bộ lọc tăng SNR nhiều nhất. Hiệu macro-F1 khoảng 0 ở -10 dB, +0.011 đến +0.019 ở -5 đến 10 dB, mọi khoảng chứa 0.
- **Tái lập nhánh không lọc (Kaggle so với local):** RR-only và toàn N trùng hoàn toàn; mô hình có dạng sóng khác (GPU khác CPU, không tất định). Chênh lệch Kaggle - local: N/S sóng + RR macro-F1 +0.014 (0.751 → 0.765), F1 S +0.022; N/S/V sóng + RR macro-F1 +0.001, F1 V +0.009, F1 S -0.008. So sánh lọc chỉ dùng bản không lọc cùng phiên Kaggle.
- **Nhận xét:** lọc MP-ECGNet **chưa cải thiện rõ macro-F1** so với huấn luyện thẳng trên tín hiệu nhiễu: hiệu +0.01 đến +0.02, khoảng chứa 0, cùng cỡ chênh lệch giữa hai lần chạy không lọc trên hai môi trường. Có đánh đổi giữa lớp: F1 S tăng (có ý nghĩa ở N/S/V), F1 V giảm. Giả thuyết **chưa kiểm chứng** cho F1 V: bộ khử nhiễu tối ưu RMSE, nhịp V hiếm trong train (2 433 nhịp) nên hình dạng QRS rộng có thể bị làm mượt; cần xem RMSE/hình dạng theo lớp nhịp. Lớp S vẫn chủ yếu đến từ RR (chỉ dạng sóng F1 S <= 0.16 ở cả hai nhánh). Không có kết quả vượt ngưỡng quá đẹp (macro-F1 lớn nhất 0.818, F1 S lớn nhất 0.615).
- **Hạn chế:** như mục 2026-11-02 (CNN đơn giản, RR từ annotation, bỏ 20 % nhịp ở biên đoạn, không có F/Q). Bộ lọc 1 seed. Bootstrap chỉ phản ánh biến thiên giữa bản ghi; độ lệch chuẩn seed chỉ phản ánh khởi tạo.

---

## 2026-11-03/04 — MP-ECGNet Dataset IV seed 0: huấn luyện và đánh giá trên DS2 (RQ2, bộ khử nhiễu)
- **Huấn luyện:** Kaggle T4, commit `028abe6`, `configs/denoise_mpecgnet_dataset4.yaml` (`noisy_ref`, `batch_first: true`). 990 ms/bước, khoảng 15 phút/epoch (đo thật; benchmark 100 bước cho 871 ms/bước). Early stopping epoch 44, **best epoch 36** theo `val_complex` 0.0535 (val MSE 0.01355); `_best_rmse` ở epoch 42 (val MSE 0.01140). 654 phút. Checkpoint chính sha256 `59cb1c3330068a4a`; lựa chọn checkpoint chỉ theo DS1_val.
- **Đánh giá DS2:** 13 948 đoạn x 4 loại nhiễu x 8 SNR = 446 336 mẫu, phiên Kaggle riêng 2 h 12 phút. Kết quả: `results/dataset4/` (`metrics.csv`, `summary.md`, `figures/`; `per_segment.csv.gz` 104 MB không commit). Số dưới đây khớp `metrics.csv` (mỗi tổ hợp 13 948 đoạn).

| SNR_imp (dB) | -10 | -5 | -1 | 0 | 3 | 5 | 7 | 10 | trung bình |
|---|---|---|---|---|---|---|---|---|---|
| MP-ECGNet | 7.81 | 7.01 | 5.98 | 5.68 | 4.46 | 3.44 | 2.35 | 0.34 | 4.63 |
| bandpass + wavelet | 2.96 | 2.70 | 2.31 | 2.17 | 1.64 | 1.12 | 0.49 | -0.73 | 1.58 |
| wavelet | 2.37 | 2.24 | 2.05 | 1.99 | 1.71 | 1.39 | 1.01 | 0.22 | 1.62 |

  RMSE mV trung bình: nhiễu 0.526, bandpass + wavelet 0.426, MP-ECGNet 0.302. Pearson r: 0.674 / 0.739 / 0.875. Theo loại nhiễu, SNR_imp MP-ECGNet bw 4.35, em 5.68, ma 4.10, mix 4.41 dB.
- **Nhận xét:** MP-ECGNet tốt hơn các bộ lọc cổ điển ở mọi tổ hợp SNR <= 7 dB, chênh nhiều nhất ở em (bộ lọc cổ điển gần như không xử lý được). Ở 10 dB lợi ích gần như biến mất: SNR_imp 0.34 dB, RMSE mV 0.153 so với tín hiệu nhiễu 0.146; với bw/10 dB bộ lọc cổ điển tốt hơn (1.12 so với 0.43 dB). Ở -10 dB RMSE vẫn còn 0.70 mV. Không so được với RQ1 vì khác chuẩn hóa (`noisy_ref` so với `independent`).
- **Hạn chế:** 1 seed; chưa tính R-peak F1; chưa có U-Net 1D trên DS1 để so (C4).

---

## 2026-11-02 — CNN không lọc trên inter-patient DS1/DS2, N/S và N/S/V (chưa phải C2 đầy đủ; nhánh lọc CHƯA chạy)
- **Config/code:** `configs/classify_ds1ds2_cnn.yaml`, `src/classification/ds1ds2_cnn.py`. Kết quả: `results/ds1ds2_cnn/` (`summary.md`, `metrics.csv`, `bootstrap_*.csv`, `by_record.csv`, `counts.npz`, `figures/`).
- **Dữ liệu:** train 18 bản ghi DS1, val `101, 205, 207, 223`, test DS2 từ `Dataset4Data.test_chunks()` (32 tổ hợp). Train: 8 lần nhiễu cố định trên mỗi đoạn, vùng 70 %, SNR ~ U[-10, 10], bw/ma/em/mix. Chọn epoch chỉ theo macro-F1 DS1_val. CNN `[16, 32, 64, 64]`, class-weighted CE, 3 seed.
- **Nhịp DS2 giữ lại (N/S/V/F/Q):** 35 546 / 1 472 / 2 595 / 320 / 5, trên tổng annotation 44 259 / 1 837 / 3 221 / 388 / 7 (bỏ khoảng 20 % ở biên đoạn và phần dư). 39 938 x 32 = 1 278 016 mẫu; F, Q không phân loại, không gộp.
- **RR:** từ annotation, không chịu nhiễu. Average RR lũy tiến; post-RR nhìn trước một nhịp. 8 đặc trưng (sơ bộ + pre/local).
- **Gộp 32 tổ hợp (trung bình ± SD seed) [bootstrap theo bản ghi, 95 %]:**

| Bài toán | Đầu vào | macro-F1 | F1 S | F1 V |
|---|---|---|---|---|
| N/S | toàn N | 0.490 | 0.000 | |
| N/S | chỉ dạng sóng | 0.526 ± 0.024 [0.475, 0.577] | 0.109 ± 0.062 [0.005, 0.215] | |
| N/S | chỉ RR | 0.741 ± 0.008 [0.534, 0.897] | 0.521 ± 0.013 [0.107, 0.820] | |
| N/S | dạng sóng + RR | 0.751 ± 0.031 [0.531, 0.901] | 0.538 ± 0.053 [0.094, 0.826] | |
| N/S/V | toàn N | 0.315 | 0.000 | 0.000 |
| N/S/V | chỉ dạng sóng | 0.557 ± 0.033 [0.460, 0.611] | 0.073 ± 0.021 [0.005, 0.136] | 0.682 ± 0.082 [0.407, 0.825] |
| N/S/V | chỉ RR | 0.696 ± 0.009 [0.532, 0.810] | 0.429 ± 0.033 [0.044, 0.718] | 0.707 ± 0.010 [0.429, 0.850] |
| N/S/V | dạng sóng + RR | 0.779 ± 0.017 [0.628, 0.884] | 0.493 ± 0.029 [0.063, 0.789] | 0.890 ± 0.015 [0.730, 0.940] |

- **Nhận xét:** bản ghi 232 chiếm 76 % nhịp S giữ lại; bỏ 232, F1 S N/S còn 0.196 (sóng + RR), 0.203 (chỉ RR). N/S: dạng sóng + RR không khác chỉ RR (hiệu macro-F1 +0.004 [-0.032, +0.038]). N/S/V: dạng sóng giúp lớp V (hiệu F1 V +0.187 [+0.052, +0.351]). Lớp S gần như không phụ thuộc SNR vì thông tin đến từ RR; F1 V của sóng + RR giảm từ 0.947 (10 dB) xuống 0.752 (-10 dB). Không có nhóm nào vượt ngưỡng quá đẹp (macro-F1 lớn nhất 0.810, F1 S lớn nhất 0.554).
- **Thứ tự theo val và theo DS2 khác nhau ở N/S/V:** val macro-F1 chỉ RR 0.667 > sóng + RR 0.539, trên DS2 ngược lại. Không dùng DS2 để chọn đầu vào.
- **Thời gian (RTX 2050):** huấn luyện 18 mô hình 305 s, đánh giá DS2 89 s, metric + bootstrap + hình 7 s. Chạy lại từ checkpoint cho `counts.npz` trùng hoàn toàn.
- **Khác C2:** CNN thay vì ResNet-1D, không trộn 20 % nhịp sạch, nhiễu theo đoạn thay vì toàn bản ghi, không có F/Q. Nhánh lọc mới kiểm tra đường chạy bằng checkpoint debug ở scratchpad, không có kết quả.

---

## 2026-11-02 — Dataset IV cho MP-ECGNet (RQ2): mới cài đặt, CHƯA huấn luyện
- **Trạng thái:** chưa có checkpoint và chưa có metric Dataset IV. Mới chạy `--debug` trên CPU (dữ liệu nhỏ, 2 epoch); số RMSE debug không có ý nghĩa.
- **Config:** `configs/denoise_mpecgnet_dataset4.yaml`; code `src/data/dataset4.py`; notebook `notebooks/kaggle_train_denoise.ipynb`. Loss/optimizer như `_advisor_bal`, nhưng `batch_first: true`, khác cấu hình tái hiện RQ1 có chủ đích.
- **Dữ liệu:** MLII, đoạn 1024 không chồng lấp. Train 18 bản ghi / 11 412 đoạn; val `101, 205, 207, 223` / 2 536 đoạn; test DS2 22 bản ghi / 13 948 đoạn. Test đầy đủ 13 948 x 4 x 8 = 446 336 mẫu.
- **Số nhịp trong các đoạn giữ lại (N/S/V/F/Q):** train 37 801 / 757 / 3 032 / 390 / 6; val 8 011 / 182 / 754 / 25 / 2; test 44 202 / 1 836 / 3 218 / 388 / 7. Phần dư cuối bản ghi bỏ 49 / 12 / 61 nhịp.
- **Nhiễu:** NSTDB kênh 0, train/val trong 455 000 mẫu đầu, test trong 195 000 mẫu cuối. Train SNR ~ U[-10, 10], bw/ma/em/mix.
- **Giả định:** val = mỗi đoạn x 4 loại nhiễu, SNR cố định rút từ U[-10, 10] (10 144 mẫu), dùng chung vùng nhiễu với train nên chỉ đo tổng quát hóa sang bệnh nhân mới; patience 8 và `monitor: complex` lấy từ `_advisor_bal`. Chưa hỏi GVHD (B2).
- **Hạn chế của `independent`:** đầu vào suy luận được, đầu ra không khôi phục được thang mV. Trên DS1_val, ngay cả với đầu ra hoàn hảo, nghịch đảo bằng min/max nhiễu cho RMSE trung vị 1.348 mV (SNR [-10, -8]), 0.406 mV ([-1, 1]), 0.112 mV ([8, 10]). Ghép cửa sổ chồng lấp 512 mẫu (18 bản ghi DS1_train, tín hiệu sạch): RMSE vùng chồng lấp giữa hai thang trung vị 0.016, p90 0.096, p99 0.291. **Đã chốt:** Dataset IV dùng `noisy_ref` (config và `eval.protocols`), RQ1 vẫn dùng `independent`; số RMSE [0,1] của Dataset IV vì vậy không so trực tiếp với RQ1. `--debug` train → evaluate với `noisy_ref` chạy hết trên CPU.
- **Đo trên máy này (CPU):** dựng dữ liệu 1.3 s; sinh tập val 0.42 s; sinh nhiễu một epoch 0.46 s; một tổ hợp test 0.32 s (bw), 0.95 s (mix); bộ lọc cổ điển 0.3-0.9 s/tổ hợp; RSS đỉnh 1.1 GB khi duyệt theo tổ hợp. `--debug` train 1 epoch 26 s, thêm 1 epoch bằng `--resume` 27 s, evaluate 108 s.
- **ƯỚC TÍNH, chưa đo trên T4:** dùng ~880 ms/bước và ~16 ms/mẫu val của thiết lập cũ (khác trọng số loss): 713 bước ≈ 10.5 phút + val ≈ 2.7 phút ≈ 13 phút/epoch, tức ~50 epoch/phiên 11 h. Evaluate test ≈ 2 h, nên chạy ở phiên riêng. Cần `--benchmark` trên T4 trước khi tin các số này.
- **Kiểm tra hồi quy:** `evaluate --debug` trước và sau khi sửa: Dataset I (có FCN-DAE), Dataset III và `_advisor_bal` có `metrics.csv` và `per_segment.csv.gz` trùng hoàn toàn. Hai tập sau chỉ so các phương pháp không cần checkpoint; chưa so nhánh MP-ECGNet của chúng. `train.py` chỉ đổi docstring.
- **Pytest:** toàn bộ **131 passed** (15 test mới trong `tests/test_dataset4.py`).

---

## 2026-11-02 — Chẩn đoán nhánh lọc + RR của sơ bộ N/S (KHÔNG phải C2/C5, KHÔNG phải RQ2)
- **Config:** `configs/classify_quick_ns_ds1_diag.yaml`; code `src/classification/quick_ns_diag.py`; kết quả `results/quick_ns_ds1_diag/`. Dùng lại cache và phân fold của `quick_ns_ds1_full`, không huấn luyện lại MP-ECGNet.
- **Phần B, epoch cố định (CNN 11, chỉ RR 19, lấy từ best_epoch theo val lần trước), macro-F1 / F1 S:** không lọc 0.474 / 0.055; lọc 0.456 / 0.063; không lọc + RR 0.594 / 0.247; lọc + RR 0.531 / 0.144; chỉ RR 0.735 / 0.493.
- **Hiệu lọc+RR - không lọc+RR (bootstrap theo bản ghi, chỉ tham khảo):** macro-F1 -0.046 [-0.103, +0.014], F1 S -0.069 [-0.149, +0.014]; lần early stopping là -0.079 [-0.158, -0.012]. Theo tiêu chí ghi trước: **không rõ**, cả khi bỏ bản ghi 209.
- **Phần A, vùng trước QRS [-250, -100] ms, thang z-score:** so với tín hiệu nhiễu, tín hiệu lọc gần tín hiệu sạch hơn ở mọi bản ghi (S: r 0.742 → 0.861, RMSE 0.390 → 0.179). Sau lọc, S phục hồi kém hơn N (RMSE 0.179 so với 0.104; năng lượng 0.79 so với 0.87 của tín hiệu sạch).
- **Nhận xét:** chưa xác định được nguyên nhân; giả thuyết lọc làm mất sóng P chưa được xác nhận. Dừng chẩn đoán trên 15 bản ghi, chuyển sang DS1/DS2.
- **Hạn chế:** như thí nghiệm mở rộng bên dưới; cửa sổ của nhịp S đến sớm có thể chứa sóng T của nhịp trước; một số epoch dùng chung chưa chắc hợp với mọi nhánh; epoch lấy từ best_epoch vốn nhiễu do val khó.
- **Thời gian:** lượt ghi kết quả cuối 15.9 phút trên RTX 2050. **Pytest:** 116 passed.

---

## 2026-11-02 — Sơ bộ N/S mở rộng: 9 510 đoạn, k-fold theo bản ghi, có RR (KHÔNG phải C2/C5, KHÔNG phải RQ2)
- **Config:** `configs/classify_quick_ns_ds1_full.yaml`; kết quả `results/quick_ns_ds1_full/`; cache `data/processed/quick_ns_ds1_full/`.
- **Thiết kế:** mỗi đoạn x SNR {-1, 3, 7} một loại nhiễu ngẫu nhiên (28 530 mẫu); MP-ECGNet **r2** (best epoch 85, sha256 `804883c962fe`); 5 fold theo bản ghi, val 2 bản ghi lấy từ train; 3 seed. Giả định 2 lớp N/S chưa được xác nhận.
- **Dữ liệu:** 25 607 N và 558 S gốc (mỗi nhịp 3 bản nhiễu). 9/15 bản ghi có S, 5 bản ghi có từ 30 S; riêng 209 chiếm 314 S.
- **RMSE [0,1]:** 0.0347 trên 476 đoạn denoiser chưa thấy, 0.0337 trên đoạn đã thấy.
- **Macro-F1 / F1 S gộp:** không lọc 0.483 / 0.038; lọc 0.463 / 0.047; không lọc + RR 0.665 / 0.353; lọc + RR 0.577 / 0.203; chỉ RR 0.745 / 0.509; toàn N 0.495 / 0.
- **Hiệu (bootstrap theo bản ghi, chỉ tham khảo):** lọc - không lọc macro-F1 -0.017 [-0.080, +0.031], F1 S +0.014 [-0.012, +0.055]; lọc+RR - không lọc+RR macro-F1 -0.079 [-0.158, -0.012], F1 S -0.130 [-0.270, -0.020].
- **Nhận xét:** không có bằng chứng lọc giúp ích; khi có RR, nhánh lọc còn có dấu hiệu kém hơn. RR tạo ra phần lớn tín hiệu, và baseline chỉ RR tốt hơn mọi nhánh có CNN. Chưa tìm nguyên nhân nhánh lọc kém hơn. Không chạm ngưỡng nghi rò rỉ. Không báo riêng 476 đoạn chưa thấy vì chỉ có 27 nhịp S gốc (< 30).
- **Hạn chế:** MP-ECGNet đã học từ khoảng 95 % số đoạn này nên đầu ra lọc thuận lợi hơn thực tế; chỉ 15 bản ghi, không phải DS1/DS2; RR từ annotation không chịu ảnh hưởng nhiễu, average RR dùng cả toàn bản ghi; nhiễu không tách theo thời gian; bản ghi 202 ở val của fold 0, 1, 2 làm early stopping kém tin cậy; độ lệch chuẩn chỉ phản ánh seed CNN.

---

## 2026-11-02 — Sơ bộ N/S: CNN không lọc so với lọc MP-ECGNet (KHÔNG phải C2/C5, KHÔNG phải RQ2)
- **Config:** `configs/classify_quick_ns_ds1.yaml`; code `src/classification/quick_two_class.py`; notebook `notebooks/quick_ns_ds1.ipynb`; kết quả `results/quick_ns_ds1/`.
- **Giả định (bạn của user chưa xác nhận):** 2 lớp N/S (bỏ V/F/Q); dữ liệu là 4 284 mẫu test Dataset I giao thức cũ.
- **Bộ lọc:** MP-ECGNet checkpoint **r2** (best epoch 85, `batch_first=True`, sha256 `804883c962fe`), giao thức `independent`. Kiểm tra lại RMSE test = 0.034669 (mốc 0.034669).
- **Dữ liệu CNN (chia theo đoạn sạch):** nhịp gốc N/S: train 775/16, val 262/6, test 272/**5**. Mỗi nhịp có 9 bản nhiễu. S trong test đến từ 5 đoạn của 2 bản ghi (209, 223).
- **Kết quả test (3 seed):** macro-F1 không lọc 0.506 ± 0.022, lọc 0.519 ± 0.044, dự đoán toàn N 0.495. F1 S 0.027 ± 0.046 và 0.051 ± 0.089. Hiệu macro-F1 của lọc +0.012, bootstrap 95 % theo đoạn [-0.013, +0.046].
- **Nhận xét:** chênh lệch nằm trong độ lệch chuẩn; **chưa có bằng chứng lọc giúp ích**. Cả hai CNN gần như chỉ bằng baseline toàn N. Toàn bộ 6 TP của nhánh lọc đến từ một đoạn (277) ở một seed. Test chỉ có 5 nhịp S gốc nên **không đáng tin**. Không chạm ngưỡng nghi rò rỉ.
- **Hạn chế:** cùng bản ghi/bệnh nhân ở cả train và test CNN; MP-ECGNet đã học từ chính các bệnh nhân này (đoạn khác); kích thước nhỏ; chỉ dùng test Dataset I; không inter-patient; nhiễu NSTDB không tách theo thời gian; các bản nhiễu của một nhịp không độc lập; phép chia cố định nên độ lệch chuẩn chỉ phản ánh seed CNN.

---

## 2026-11-02 — MP-ECGNet theo câu trả lời GVHD: cài đặt và đo (RQ1, CHƯA có kết quả huấn luyện mới)
- **Trạng thái:** chưa huấn luyện đầy đủ. RMSE 0.0347 bên dưới vẫn là của **thiết lập cũ** (`configs/denoise_mpecgnet_dataset1.yaml`), không phải thiết lập theo GVHD.
- **Config mới:** `configs/denoise_mpecgnet_ds1_advisor_{bal,nobal,segment}.yaml`. Xác nhận / giả định: `docs/paper_details.md` A2–A10, Q4, mục "Câu còn phải hỏi lại thầy".
- **Tùy chọn mới, mặc định giữ hành vi cũ:** `models.mp_ecgnet.batch_first`, `train.lr_scheduler`, `train.monitor`, `train.save_best_rmse`, `train.drop_last`, `train.eval_batch_order_seed`, `dataset.split_level`, `dataset.sample_split`, `eval.checkpoint_suffix`. Trọng số 0 thì loss không được tính.
- **Kiểm tra hồi quy:** `--debug` config cũ trên CPU, trước và sau khi sửa code: mọi cột `train_logs` (trừ thời gian) và toàn bộ trọng số checkpoint **trùng từng giá trị**; chỉ thêm cột `lr`.
- **Giao thức sample (dữ liệu thật):** 24000 / 2700 / 1400 mẫu, bỏ 430. **Rò rỉ theo đoạn:** 1 299 / 1 323 đoạn sạch của test cũng có ở train (1 362 / 1 400 mẫu test). Val: 2 418 / 2 459 đoạn, 2 622 / 2 700 mẫu.
- **Debug train → evaluate (40 đoạn, batch 4, 2 epoch, không phải batch 16):** có balancer và không balancer đều chạy hết trên RTX 2050. Số RMSE debug không có ý nghĩa so sánh. Nhận xét cần theo dõi: bản không balancer sau 2 epoch cho Pearson r = −0.81, bản có balancer r = +0.76; SI-SNR không đổi khi đổi dấu, đổi thang và cộng DC, nên không balancer có thể học tín hiệu đảo dấu (chưa kiểm chứng trên lần chạy dài).
- **Lỗi môi trường khi debug:** một lần segfault (rc 139) và các lần OOM/`MemoryError` lúc commit hệ thống chỉ còn ~2.1 / 24 GB; chạy lại cùng lệnh thì qua (nhánh sample). Không thấy lỗi xác định trong code, nhưng nguyên nhân segfault chưa được chứng minh.
- **Đo thật trên RTX 2050 4 GB, fp32, `batch_first=False`, dữ liệu ngẫu nhiên kích thước thật:**

| Thử | Batch 2 | Batch 4 | Batch 6 | Batch 8 / 12 / 16 |
|---|---|---|---|---|
| Train, có balancer | 174 ms, 965 MiB | 357 ms, 1 871 MiB | OOM | OOM |
| Suy luận | | 126 ms, 386 MiB | | batch 8: 299 ms, 728 MiB; batch 16: 802 ms, 1 414 MiB |

  So sánh ở batch 4: `batch_first=True` 320 ms, 1 875 MiB. **Batch 16 không huấn luyện được trên máy này (OOM thật), và không dùng micro-batch được.** Số trên T4 chưa đo.
- **Riêng một TransformerBlock, batch 16, có gradient (đo thật):** `True` 107 ms, 1 584 MiB; `False` 242 ms, 1 557 MiB. Riêng attention: `True` 50 ms, `False` 188 ms. Suy luận cả mô hình batch 16: `True` 454 ms, `False` 798 ms.
- **ƯỚC TÍNH, chưa đo trên T4:** theo độ phức tạp, số phép toán attention của `batch_first=False` gấp `b*f/t = 16` lần ở batch 16 (chuỗi dài 1 040 thay vì 65); đo cục bộ chỉ gấp ~3.8 lần ở riêng attention, ~1.8 lần cả mô hình khi suy luận. VRAM gần như không đổi trên bản torch 2.6+cu118 này; bản torch của Kaggle có thể chọn backend attention khác. Epoch có 1 500 bước so với 537 của thiết lập cũ, nên nếu mỗi bước chậm 1.5–2 lần so với 880 ms/bước đo trên T4: ~33–44 phút/epoch, chưa kể val. Cần chạy `--benchmark 300` trước khi tin các số này.
- **Pytest:** toàn bộ **102 passed** (2026-11-02, sau khi máy khởi động lại; gồm 28 test của `tests/test_advisor_options.py` và 7 test của `tests/test_quick_two_class.py` do khối phân loại thêm).
- **Chưa hoàn tất:** `--debug` của `_advisor_segment` chưa train xong (2 lần OOM trên GPU, 1 lần rc 139 trên CPU, khi thiếu commit); evaluate của nó mới chạy các phương pháp không cần MP-ECGNet. Sau các lần chạy trên, `debug.device` trong cả 3 config đổi sang `cpu`; lần debug bal/nobal thành công chạy trên GPU (tương đương `--set debug.device=cuda`).
- **Nhận xét:** ở bản có balancer, `complex: 1` cho tỉ lệ gradient 1/4, không phải "phức 2", vì balancer triệt tiêu hệ số 2 trong định nghĩa loss (có test). Cần chốt trước khi chạy.

---

## 2026-10-16 — MP-ECGNet Dataset I, Kaggle r1 + r2 (RQ1, đã hội tụ)
- **Lượt chạy:** Kaggle Tesla T4 fp32, batch 16 trực tiếp (`micro_batch=null`), seed 0, `configs/denoise_mpecgnet_dataset1.yaml`.
  - `mpecgnet-ds1-s0-r1 @eb48825`: epoch 1–72, dừng do `time_limit_hours=11`.
  - `mpecgnet-ds1-s0-r2 @3dddca5`: `--resume` epoch 73–100 (r2 lần đầu lỗi khôi phục RNG trên GPU, đã sửa ở 3dddca5).
- **Tốc độ thật trên T4:** ~880 ms/bước, ≈ 10 phút/epoch (533–545 s train + 64–66 s val), VRAM đỉnh 7.7 GB. Tổng 903 phút ≈ 15 giờ GPU.
- **Huấn luyện:** best epoch **85** (val MSE 0.001973, val RMSE 0.0444). Dừng ở epoch 100 (patience 15 hết đúng lúc chạm `max_epochs` 100). Val đi ngang ở 0.0020–0.0023 từ khoảng epoch 60 → coi là đã hội tụ với thiết lập hiện tại.
- **Test Dataset I (4 284 mẫu, giao thức `independent`), checkpoint epoch 85:**

| Phương pháp | SNR −1 | SNR 3 | SNR 7 | BW | MA | EM | **Trung bình** | r |
|---|---|---|---|---|---|---|---|---|
| FCN-DAE (Giai đoạn 1) | 0.049 | 0.042 | 0.039 | 0.040 | 0.044 | 0.045 | 0.043 | 0.949 |
| U-Net 1D (Giai đoạn 1) | 0.045 | 0.036 | 0.032 | 0.035 | 0.039 | 0.039 | 0.038 | 0.961 |
| MP-ECGNet r1 (epoch 72) | 0.042 | 0.035 | 0.030 | 0.030 | 0.037 | 0.040 | 0.0356 | 0.968 |
| **MP-ECGNet r2 (epoch 85)** | 0.041 | 0.034 | 0.030 | 0.030 | 0.035 | 0.039 | **0.0347** | 0.969 |
| Bài báo GVHD: MP-ECGNet / DCGAN-LSTM / FCN-DAE | | | | | | | 0.027 / 0.033 / 0.052 | |

- **Nhận xét:** MP-ECGNet tốt nhất trong các phương pháp đã chạy, ở mọi loại nhiễu và mọi SNR. **Chưa tái hiện được 0.027** của bài (cao hơn khoảng 28 %); hội tụ rồi nên không phải do train thiếu. Nghi vấn: (1) lr 1e-4 cố định (MP-SENet gốc: AdamW 5e-4, giảm dần); (2) trọng số SI-SNR và cách gắn balancer (giả định); (3) trục attention khác code gốc; (4) 9 510 đoạn so với 8 254. Chờ GVHD trả lời trước khi chạy ablation.
- **Lưu ý:** trên Kaggle chưa đánh giá giao thức `noisy_ref`; baseline lấy từ kết quả Giai đoạn 1 (cùng test set, cùng seed chia dữ liệu). Mới 1 seed.

---

## 2026-10-15 — Giai đoạn 2: cài MP-ECGNet, Dataset III, đo tốc độ (RQ1, chưa huấn luyện đầy đủ)
- **Code:** `src/denoising/{stft,mp_ecgnet,losses}.py` (mới), mở rộng `train.py`/`evaluate.py`/`common.py`/`baselines.py` (dùng chung hạ tầng Giai đoạn 1), Dataset III trong `src/data/datasets_paper.py`.
- **Config:** `configs/denoise_mpecgnet_dataset{1,2,3}.yaml`, `configs/denoise_dataset3.yaml` (baseline trên Dataset III). Siêu tham số và giả định: `docs/paper_details.md` Q1, Q3, Q4.
- **Mô hình:** MP-SENet bản Transformer (64 kênh, 4 khối TF-Transformer, β = 2.0, c = 0.3), STFT theo Bảng II (n_fft 256 / hop 16 / win 64 Hann → 129 x 65). **2 263 300 tham số** (bài ghi 2.0M; `channels: 60` cho 1 990 572). Bỏ discriminator PESQ. Attention theo đúng trục thời gian/tần số (`batch_first=True`). Code gốc MP-SENet dùng `batch_first=False` nên thực ra attention dọc trục `b*f`, xem Q4.
- **Loss:** magnitude 0.9, phase 0.3, complex 0.1, consistency 0.1, time 0.2 (code MP-SENet) + SI-SNR 0.2 (giả định). Kết hợp bằng balancer EnCodec trên (biên độ, pha) đầu ra decoder. Adam lr 1e-4, batch 16, early stopping theo val MSE miền thời gian (patience 15).
- **Dataset III:** 48 x 2 kênh x 634 = 60 864 đoạn. Train 44 bản ghi (55 792 đoạn, 2 % làm val), test 111/213/222/233 (GIẢ ĐỊNH, cả 4 là MLII + V1) = 5 072 đoạn x 3 loại nhiễu = 15 216 mẫu, SNR ~ U[−10, 10]. Nhiễu tách theo thời gian 70/30; kênh NSTDB chọn theo tên kênh ECG.
- **Kiểm tra:** pytest **65/65** đạt (thêm 31 test: STFT tái tạo < 1e-5, thực đo ~3e-7; shape đầu-cuối 129 bin / 1024 mẫu; loss = 0 khi dự đoán = đích; balancer; gradient lan về đầu vào; đầu ra không phụ thuộc batch; Dataset III: không giao bản ghi, nhiễu 455 000 / 195 000 mẫu, SNR thực sai số < 0.1 dB). `--debug` train → evaluate chạy hết trên CPU cho Dataset I và III. `--resume` sau khi dừng do `time_limit_hours` cho kết quả **trùng từng chữ số** với lần chạy liên tục.
- **Phát hiện kỹ thuật:** batch 16 **không vừa** RTX 2050 4 GB (OOM ở GRU của TF-Transformer). Batch 8 sát trần và chậm 9 lần (2.9 s/bước). Giải pháp: `train.micro_batch: 4` (tích lũy 4 x 4). Mạng chỉ có InstanceNorm/LayerNorm nên cách này tương đương chính xác batch 16. Trên CPU, batch 16 cũng hết bộ nhớ commit (~4.4 GB trống), nên debug dùng micro-batch 2.

**Đo tốc độ — Dataset I đầy đủ, 300 bước (`--benchmark 300`), RTX 2050 4 GB:**

| Chế độ | ms/bước (batch 16) | Val 4 068 mẫu | VRAM đỉnh | Val RMSE sau 300 bước |
|---|---|---|---|---|
| fp32, micro-batch 4 x 4 (mặc định, bám bài) | 1 586 | 139 s (34 ms/mẫu) | 1 955 MiB | 0.092 |
| bf16 autocast, micro-batch 8 x 2 (`train.amp=bf16`) | 882 | 79 s (19 ms/mẫu) | 2 098 MiB | 0.088 |

(Tín hiệu nhiễu: val RMSE ≈ 0.118. Sau 300 bước, mức này chưa có ý nghĩa so sánh.) Balancer: chuẩn gradient thô của SI-SNR chiếm ~99 % tổng, nên nếu không có balancer thì SI-SNR sẽ lấn át các loss phổ.

**Ước tính thời gian huấn luyện đầy đủ (ƯỚC TÍNH, chưa chạy thật; số epoch đến early stopping chưa biết, giả định 40–100 epoch cho I/II và 15–40 cho III):**

| Dataset | Bước/epoch | RTX 2050 fp32 | RTX 2050 bf16 | Kaggle T4 fp32 (ước tính 1.3–2x RTX 2050, chưa đo) |
|---|---|---|---|---|
| I (8 582 đoạn train) | 537 | ~16.5 phút/epoch → 11–28 h | ~9.2 phút/epoch → 6–15 h | ~8–13 phút/epoch → 6–21 h (1–2 phiên 12 h) |
| II (val 1/3 = 4 520 mẫu) | 537 | ~16.8 phút/epoch → 11–28 h | ~9.3 phút/epoch → 6–16 h | như Dataset I |
| III (54 676 đoạn train) | 3 418 | ~92 phút/epoch → 23–61 h | ~51 phút/epoch → 13–34 h | ~46–70 phút/epoch → 12–47 h (nhiều phiên, có thể vượt quota 30 h/tuần) |

- **Khuyến nghị:** Dataset I và II → Kaggle T4 fp32 (`micro_batch=null`, đúng thiết lập bài báo, 1–2 phiên có `--resume`). Nếu Kaggle bận, chạy RTX 2050 bf16 qua đêm. Dataset III → Kaggle; nên chạy `--benchmark 300` trên T4 trước để đo thật. Nếu fp32 vượt quota thì dùng `train.amp=fp16` và ghi rõ khác biệt. Không nên chạy Dataset III trên máy (23–61 h fp32, RAM căng).
- **Chưa có kết quả RQ1.** Các số RMSE sẽ ghi khi huấn luyện xong.

---

## 2026-10-15 — Giai đoạn 1: baseline khử nhiễu trên Dataset I (RQ1)
- **Config:** `configs/denoise_dataset1.yaml` (Dataset II chỉ đổi SNR: `configs/denoise_dataset2.yaml`, chưa chạy).
- **Lệnh:** `python -m src.denoising.train --config configs/denoise_dataset1.yaml [--set dataset.normalization=noisy_ref]`, rồi `python -m src.denoising.evaluate --config configs/denoise_dataset1.yaml`.
- **Dữ liệu:** 15 bản ghi, MLII, đoạn 1024 không chồng lấp → **9 510 đoạn** (bài báo 8 254). Chia ngẫu nhiên theo đoạn (seed 42): train 8 582 / val 452 / test 476. Train on-the-fly (bw/ma/em × SNR {−1, 3, 7}, vị trí nhiễu ngẫu nhiên trên toàn bản ghi NSTDB kênh 0); val/test cố định cho mọi tổ hợp 3 × 3 (test = 4 284 mẫu).
- **Chuẩn hóa:** metric chính = min-max từng đoạn, sạch và nhiễu độc lập, RMSE thang [0,1]. Metric phụ = chuẩn hóa theo min/max tín hiệu nhiễu (mô hình huấn luyện riêng cho chế độ này), RMSE/SNR_imp/PRD thang mV.
- **Mô hình:** FCN-DAE (Chiang 2019, 80 223 tham số); U-Net 1D 5 tầng (1 855 249 tham số). Adam lr 1e-3, batch 16, MSE, early stopping patience 15 theo val MSE, tối đa 120 epoch, seed 0, RTX 2050.
- **Bộ lọc cổ điển:** Butterworth 0.5–40 Hz bậc 4 zero-phase (`sosfiltfilt`); wavelet sym8, 8 mức, soft-threshold universal với σ = MAD(D1)/0.6745, bỏ hệ số xấp xỉ (< 0.7 Hz); bandpass_wavelet = wavelet (giữ xấp xỉ) → bandpass. Các lựa chọn wavelet được chọn trên **val**, không dùng test.

**RMSE thang [0,1] (metric chính, test, 1 seed):**

| Phương pháp | SNR −1 | SNR 3 | SNR 7 | BW | MA | EM | **Trung bình** | Bài báo |
|---|---|---|---|---|---|---|---|---|
| Nhiễu (không khử) | 0.164 | 0.114 | 0.076 | 0.104 | 0.124 | 0.126 | 0.118 | — |
| Bandpass 0.5–40 Hz | 0.123 | 0.095 | 0.075 | 0.061 | 0.110 | 0.123 | 0.098 | — |
| Wavelet sym8 | 0.125 | 0.090 | 0.064 | 0.054 | 0.110 | 0.115 | 0.093 | — |
| Bandpass + wavelet | 0.122 | 0.094 | 0.074 | 0.060 | 0.107 | 0.122 | 0.097 | — |
| FCN-DAE | 0.049 | 0.042 | 0.039 | 0.040 | 0.044 | 0.045 | **0.043** | 0.052 |
| U-Net 1D | 0.045 | 0.036 | 0.032 | 0.035 | 0.039 | 0.039 | **0.038** | — |

Metric phụ (chuẩn hóa theo nhiễu, thang mV, trung bình): RMSE mV / SNR_imp / PRD — bandpass 0.316 / 1.67 dB / 64.7 %; wavelet 0.311 / 1.84 dB / 63.1 %; FCN-DAE 0.210 / 5.33 dB / 43.2 %; U-Net 0.197 / 5.85 dB / 41.0 %. Pearson r (chính): FCN-DAE 0.949, U-Net 0.961, bandpass 0.820.

Thời gian huấn luyện (GPU): FCN-DAE 7.4 phút (best epoch 73/88), U-Net 14.6 phút (72/87); bản `noisy_ref`: FCN-DAE 7.7 phút, U-Net 20.0 phút (**chạm trần 120 epoch**, val vẫn còn giảm).

**Nhận xét:**
- FCN-DAE tái cài đặt đạt 0.043, **thấp hơn** mốc 0.052 mà bài báo trích. Đây không phải dấu hiệu tốt hơn, vì hai cách dựng thí nghiệm không giống nhau. Nguyên nhân khả dĩ: (1) số đoạn khác (9 510 so với 8 254), cách chọn đoạn của bài chưa rõ; (2) cách chuẩn hóa: ở đây sạch và nhiễu được min-max độc lập, Chiang có thể chuẩn hóa khác; (3) mỗi đoạn test ở đây được đánh giá trên cả 9 tổ hợp nhiễu × SNR, trung bình đều, trong khi Chiang báo cáo theo từng loại nhiễu; (4) train on-the-fly (nhiễu mới mỗi epoch) đóng vai trò tăng cường dữ liệu; (5) số tham số: cấu hình Chiang cho khoảng 80k, bài GVHD ghi 0.3M, nên con số 0.052 có thể đến từ một biến thể khác. Không chỉnh test set để khớp số.
- Lưu ý rò rỉ nằm sẵn trong giao thức của bài (giữ nguyên để so sánh được): chia ngẫu nhiên theo đoạn, nên đoạn test và đoạn train đến từ **cùng bệnh nhân**, và nhiễu test lấy từ cùng bản ghi NSTDB với train. Hai đoạn không trùng mẫu nào, nhưng mức RMSE này **không** phản ánh khả năng tổng quát sang bệnh nhân mới; Dataset III/IV mới đánh giá điều đó.
- Bộ lọc cổ điển chỉ hiệu quả với BW. MA/EM chồng phổ với ECG nên gần như không cải thiện, và với EM ở SNR 7 dB còn tệ hơn tín hiệu nhiễu (bandpass làm méo QRS). Wavelet với σ riêng từng mức xóa mất QRS (val 0.131), nên dùng σ của mức mịn nhất.
- Bandpass→wavelet làm wavelet vô hiệu, vì sau lọc 40 Hz hệ số D1 ≈ 0 nên ngưỡng ≈ 0. Vì vậy đổi thứ tự thành wavelet→bandpass.
- Thang mV: bộ lọc bỏ DC nên được cộng lại trung bình của tín hiệu nhiễu (`classical.restore_dc`). Không làm vậy thì SNR_imp âm, do PRD/SNR được tính không trừ trung bình.

---

## 2026-10-15 — Giai đoạn 0: khung project
- Tạo cấu trúc thư mục, `requirements.txt`, `configs/data.yaml`, `configs/splits.yaml`.
- Module: `src/data/{download,mitdb,aami,splits,noise}.py`, `src/utils/{seed,config}.py`.
- Tải `mitdb`, `nstdb` về `data/raw/`.
- Thống kê nhịp AAMI theo tập: `results/data_stats.csv`.
- Kết quả: pytest 22/22 đạt (gồm SNR thực trên nhiễu NSTDB sai số < 0.1 dB, chọn kênh MLII theo tên).
- Số nhịp DS2 khớp đúng de Chazal (2004): N 44259 · S 1837 · V 3221 · F 388 · Q 7.
- DS1_val = [101, 205, 207, 223] (chọn tất định, ~20% nhịp S và V của DS1).

| Tập | Bản ghi | N | S | V | F | Q |
|---|---|---|---|---|---|---|
| DS1_train | 18 | 37847 | 758 | 3034 | 390 | 6 |
| DS1_val | 4 | 8019 | 186 | 754 | 25 | 2 |
| DS2 | 22 | 44259 | 1837 | 3221 | 388 | 7 |
