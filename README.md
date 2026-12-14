# Khử nhiễu ECG và phân loại loạn nhịp tim tự động dựa trên học sâu

Khóa luận tốt nghiệp ngành Khoa học dữ liệu, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP. Hồ Chí Minh.

- **Sinh viên:** Hồ Minh Luân, Phan Thành Đạt
- **Giảng viên hướng dẫn:** TS. Huỳnh Công Bằng, TS. Nguyễn Minh Hạnh

> Dự án phục vụ nghiên cứu và học tập, **không phải thiết bị chẩn đoán y tế**.

## Câu hỏi nghiên cứu

1. **RQ1:** Tái hiện mô hình khử nhiễu MP-ECGNet (khôi phục tường minh biên độ và pha) trên MIT-BIH với nhiễu thực NSTDB.
2. **RQ2:** Khử nhiễu giúp phục hồi bao nhiêu hiệu năng phân loại loạn nhịp (N/S/V) khi SNR giảm từ +10 đến −10 dB, đánh giá inter-patient (DS1/DS2)?
3. **RQ3:** Tinh chỉnh bộ khử nhiễu theo nhiệm vụ phân loại có tốt hơn khử nhiễu thuần không?

## Kết quả chính

Khử nhiễu, Dataset I (RMSE trên thang [0,1], càng thấp càng tốt):

| Phương pháp | FCN-DAE | U-Net 1D | MP-ECGNet |
|---|---|---|---|
| RMSE | 0,043 | 0,038 | 0,0347 |

Bài báo gốc công bố 0,027 cho MP-ECGNet; khóa luận chưa tái hiện được mức này.

Phân loại trên DS2, đỉnh R phát hiện tự động, chấm đầu-cuối, trung bình ± độ lệch chuẩn 3 seed:

| Điều kiện | Mô tả | Macro-F1 (N/S/V) |
|---|---|---|
| C0 | Tín hiệu sạch (tham chiếu, không phải cận trên) | 0,567 ± 0,062 |
| C2 | Tín hiệu nhiễu, không khử nhiễu | 0,497 ± 0,024 |
| C3r | Bandpass + wavelet, huấn luyện lại CNN | 0,505 ± 0,024 |
| **C4r** | **MP-ECGNet, huấn luyện lại CNN** | **0,609 ± 0,023** |

Chi tiết từng thí nghiệm, kể cả các hạn chế, nằm trong [results/EXPERIMENTS.md](results/EXPERIMENTS.md).

## Cấu trúc

| Thư mục | Nội dung | Phụ trách |
|---|---|---|
| `src/data` | Tải dữ liệu, ánh xạ nhãn AAMI, chia DS1/DS2, cộng nhiễu, Dataset I–IV | Luân |
| `src/denoising` | MP-ECGNet, các baseline, huấn luyện và đánh giá khử nhiễu | Luân |
| `src/utils` | Đọc cấu hình, độ đo, vẽ hình, cố định seed | Luân |
| `src/classification` | Bộ phân loại CNN-1D + RR, phát hiện đỉnh R, các điều kiện C0–C4r | Đạt |
| `src/pipeline` | Tinh chỉnh theo nhiệm vụ (RQ3) | Đạt |
| `src/denoising/rpeak_eval.py` | Đánh giá phát hiện đỉnh R sau khử nhiễu | Đạt |
| `configs`, `notebooks`, `tests`, `results` | Cấu hình YAML, notebook Kaggle, kiểm thử, kết quả | theo phần tương ứng |

## Cài đặt và chạy

Yêu cầu Python 3.10 trở lên; có GPU thì huấn luyện nhanh hơn nhiều.

```bash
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

# Phân loại đầu-cuối (RQ2)
python -m src.classification.autobeat --config configs/classify_ds1ds2_autobeat.yaml
```

Thêm `--debug` để chạy thử nhanh với ít dữ liệu. Dữ liệu và checkpoint không nằm trong repo do dung lượng.

Một số chú thích trong mã nguồn trỏ tới ghi chú nội bộ của nhóm (`docs/paper_details.md`), không công bố kèm repo.

## Nguồn

- MIT-BIH Arrhythmia Database và MIT-BIH Noise Stress Test Database (PhysioNet).
- P. de Chazal, M. O'Dwyer, R. B. Reilly, "Automatic classification of heartbeats using ECG morphology and heartbeat interval features", IEEE Trans. Biomed. Eng., 2004.
- Y.-X. Lu, Y. Ai, Z.-H. Ling, MP-SENet, Neural Networks, 2025.
- Huynh C. B., "Deep Learning-based ECG Denoising with Explicit Magnitude and Phase Reconstruction under Severe Real-World Noise" (bản thảo).
