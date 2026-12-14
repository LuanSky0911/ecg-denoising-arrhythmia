<div align="center">

# Khử nhiễu ECG và phân loại loạn nhịp tim tự động

**Deep learning-based ECG denoising and automatic arrhythmia classification under real-world noise**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)
![Data](https://img.shields.io/badge/Data-MIT--BIH%20%7C%20NSTDB-204195)
![Evaluation](https://img.shields.io/badge/Evaluation-inter--patient-2E7D32)
![Purpose](https://img.shields.io/badge/Purpose-research%20only-lightgrey)

Khóa luận tốt nghiệp ngành Khoa học dữ liệu<br>
Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp Thành phố Hồ Chí Minh

[Kết quả](#kết-quả) · [Hệ thống](#hệ-thống) · [Cài đặt](#cài-đặt-và-chạy) · [Cấu trúc](#cấu-trúc-dự-án) · [Nhóm thực hiện](#nhóm-thực-hiện)

</div>

---

## Tổng quan

Nhiễu thực (trôi đường nền, nhiễu cơ, chuyển động điện cực) làm hệ thống tự động vừa **tìm sót nhịp** vừa **phân loại sai**. Dự án khử nhiễu bằng **MP-ECGNet** (khôi phục tường minh biên độ và pha trong miền STFT), rồi đo xem việc đó giúp ích bao nhiêu cho phân loại loạn nhịp N/S/V khi SNR giảm từ +10 đến −10 dB.

<div align="center">

| Macro-F1 trên DS2 | Mức tăng so với không khử nhiễu | Cách đánh giá |
|:---:|:---:|:---:|
| **0,497 → 0,609** | **+0,111** (KTC 95 %: +0,054 đến +0,155) | Bệnh nhân test chưa từng thấy, đỉnh R tự động |

</div>

## Câu hỏi nghiên cứu

| | Câu hỏi | Trả lời ngắn |
|---|---|---|
| **RQ1** | Tái hiện được MP-ECGNet không? | Tốt nhất trong các phương pháp đã chạy, nhưng chưa đạt con số của bài gốc |
| **RQ2** | Khử nhiễu giúp phân loại bao nhiêu? | Tăng macro-F1 +0,111, hơn cả bộ lọc cổ điển |
| **RQ3** | Tinh chỉnh bộ khử nhiễu theo nhiệm vụ có tốt hơn không? | Không, với dữ liệu và cấu hình hiện tại |

## Hệ thống

<div align="center">
<img src="assets/pipeline.png" alt="Sơ đồ hệ thống: khử nhiễu, tìm đỉnh R, cắt nhịp, phân loại N/S/V" width="850">
</div>

Ba điểm giữ cho kết quả trung thực:

- **Inter-patient** theo de Chazal et al. (2004): bộ khử nhiễu và bộ phân loại chỉ thấy bệnh nhân DS1.
- **Tự động hoàn toàn:** đỉnh R và khoảng RR lấy từ tín hiệu; annotation chỉ dùng để gán nhãn và chấm điểm. Nhịp sót tính FN, đỉnh giả tính FP.
- **Không rò rỉ nhiễu:** đoạn nhiễu dùng để test tách khỏi đoạn dùng để huấn luyện theo thời gian.

## Kết quả

### Phân loại loạn nhịp (RQ2)

Trung bình ± độ lệch chuẩn của 3 seed, trên 4 loại nhiễu × 8 mức SNR.

| Điều kiện | Mô tả | Macro-F1 (N/S/V) |
|---|---|:---:|
| C0 | Tín hiệu sạch (tham chiếu) | 0,567 ± 0,062 |
| C2 | Tín hiệu nhiễu, không khử nhiễu | 0,497 ± 0,024 |
| C3r | Bandpass + wavelet, huấn luyện lại CNN | 0,505 ± 0,024 |
| **C4r** | **MP-ECGNet, huấn luyện lại CNN** | **0,609 ± 0,023** |

<div align="center">
<img src="assets/rq2_curves.png" alt="Đường cong macro-F1, F1 lớp S và F1 lớp V theo SNR" width="900">
</div>

> C0 là **tham chiếu, không phải cận trên**: hiệu C4r − C0 = +0,042 [−0,040; +0,103], không có ý nghĩa thống kê.

### Khử nhiễu (RQ1)

RMSE trên Dataset I, thang [0,1], càng thấp càng tốt:

| FCN-DAE | U-Net 1D | **MP-ECGNet** | MP-ECGNet (bài gốc công bố) |
|:---:|:---:|:---:|:---:|
| 0,043 | 0,038 | **0,0347** | 0,027 |

<div align="center">
<img src="assets/denoise_example.png" alt="Tín hiệu sạch, tín hiệu nhiễu, bandpass + wavelet và MP-ECGNet" width="850">
<br>
<sub>Ví dụ trên bản ghi 233 của DS2 (mô hình huấn luyện trên DS1, không phải mô hình Dataset I ở bảng trên), nhiễu chuyển động điện cực ở −5 dB. MP-ECGNet giữ phức bộ QRS tốt hơn bộ lọc cổ điển; đường nền và biên độ còn lệch so với tín hiệu sạch.</sub>
</div>

### Tinh chỉnh theo nhiệm vụ (RQ3)

Tinh chỉnh chung MP-ECGNet và bộ phân loại (C7) không tốt hơn C4r: hiệu −0,033 [−0,079; +0,013]. Phép so sánh này dùng bản có căn đỉnh R ±50 ms.

### Hạn chế

- RQ1 chưa đạt con số của bài báo gốc và chỉ có Dataset I.
- MP-ECGNet chỉ huấn luyện với một seed.
- C7 chỉ có bản căn đỉnh.
- Lớp S còn yếu ở mọi điều kiện.
- Dữ liệu chỉ gồm MIT-BIH với nhiễu cộng tổng hợp.

Nhật ký đầy đủ của từng thí nghiệm: [results/EXPERIMENTS.md](results/EXPERIMENTS.md).

## Cài đặt và chạy

Yêu cầu Python 3.10 trở lên; có GPU thì huấn luyện nhanh hơn nhiều.

```bash
git clone https://github.com/LuanSky0911/ecg-denoising-arrhythmia.git
cd ecg-denoising-arrhythmia
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.data.download       # tải MIT-BIH Arrhythmia và NSTDB từ PhysioNet
pytest
```

```bash
# Khử nhiễu (RQ1)
python -m src.denoising.train    --config configs/denoise_mpecgnet_dataset1.yaml
python -m src.denoising.evaluate --config configs/denoise_mpecgnet_dataset1.yaml

# Phân loại đầu-cuối (RQ2), cần checkpoint MP-ECGNet Dataset IV
python -m src.classification.autobeat --config configs/classify_ds1ds2_autobeat.yaml
```

Thêm `--debug` để chạy thử nhanh với ít dữ liệu. Dữ liệu và checkpoint không nằm trong repo do dung lượng.

## Cấu trúc dự án

```
├── configs/              # cấu hình YAML của mọi thí nghiệm, danh sách DS1/DS2
├── src/
│   ├── data/             # tải dữ liệu, nhãn AAMI, chia tập, cộng nhiễu
│   ├── denoising/        # MP-ECGNet, baseline, huấn luyện, đánh giá
│   ├── classification/   # CNN-1D + RR, các điều kiện C0 đến C4r
│   ├── pipeline/         # tinh chỉnh theo nhiệm vụ (C7)
│   └── utils/            # cấu hình, độ đo, vẽ hình, cố định seed
├── notebooks/            # notebook Kaggle gọi code trong src/
├── tests/                # kiểm thử pytest
└── results/              # bảng số, hình, nhật ký thí nghiệm
```

## Nhóm thực hiện

| Sinh viên | Phần phụ trách |
|---|---|
| **Hồ Minh Luân** | Khung dự án, dữ liệu, khử nhiễu (RQ1) |
| **Phan Thành Đạt** | Phân loại, thí nghiệm đầu-cuối (RQ2, RQ3) |

**Giảng viên hướng dẫn:** TS. Huỳnh Công Bằng, TS. Nguyễn Minh Hạnh

## Tài liệu tham khảo

- G. B. Moody, R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database", IEEE Eng. Med. Biol. Mag., 2001.
- P. de Chazal, M. O'Dwyer, R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features", IEEE Trans. Biomed. Eng., 2004.
- Y.-X. Lu, Y. Ai, Z.-H. Ling, MP-SENet, Neural Networks, 2025.
- Huynh C. B., "Deep Learning-based ECG Denoising with Explicit Magnitude and Phase Reconstruction under Severe Real-World Noise" (bản thảo).

Một số chú thích trong mã nguồn trỏ tới ghi chú nội bộ của nhóm (`docs/paper_details.md`), không công bố kèm repo.

---

<div align="center">
<sub>Dự án phục vụ nghiên cứu và học tập. <b>Không phải thiết bị chẩn đoán y tế.</b></sub>
</div>
