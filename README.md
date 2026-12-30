# EEG Image Classification Using 1D-CNN

## 1. Giới thiệu đề tài

Phân loại lớp ảnh từ tín hiệu điện não EEG bằng mạng nơ-ron tích chập một chiều (1D-CNN).

Dự án sử dụng phương pháp học sâu để trích xuất đặc trưng từ tín hiệu điện não và dự đoán đối tượng hình ảnh thuộc 40 lớp khác nhau.

## 2. Bộ dữ liệu

Bộ dữ liệu sử dụng: `eeg_14_70.npz`, phiên bản đã tiền xử lý của EEGCVPR40.

- Tổng số mẫu: 11.940.
- Số kênh EEG: 128.
- Số mốc thời gian: 220.
- Số lớp ảnh: 40.
- Tập huấn luyện: 7.959 mẫu.
- Tập xác thực: 1.994 mẫu.
- Tập kiểm tra: 1.987 mẫu.

Link tải bộ dữ liệu: [Bổ sung link Google Drive]

## 3. Kiến trúc mô hình

| Lớp | Thông số |
|---|---|
| Input | 220 × 128 |
| Conv1D | 48 filters, kernel size 5, ReLU |
| MaxPooling1D | Pool size 2 |
| Conv1D | 96 filters, kernel size 3, ReLU |
| MaxPooling1D | Pool size 2 |
| GlobalAveragePooling1D | 96 đặc trưng |
| Dense | 128 neurons, ReLU |
| Dropout | 0.35 |
| Output | 40 neurons, Softmax |

Tổng số tham số: 62.264.

## 4. Thông số huấn luyện

- Optimizer: Adam.
- Learning Rate: 0.001.
- Loss Function: Sparse Categorical Crossentropy.
- Batch Size: 32.
- Epoch tối đa: 40.
- EarlyStopping: patience = 5.
- Random Seed: 42.

## 5. Kết quả thực nghiệm

| Tập dữ liệu | Accuracy |
|---|---:|
| Training | 46.31% |
| Validation | 41.57% |
| Testing | 39.61% |

Kết quả trên được ghi nhận trong báo cáo thực nghiệm của nhóm.

## 6. Hướng dẫn cài đặt và sử dụng

Cài đặt các thư viện cần thiết:

```bash
pip install numpy tensorflow
```

Tải bộ dữ liệu `eeg_14_70.npz` và đặt vào thư mục `data`.

Di chuyển vào thư mục chứa mã nguồn:

```bash
cd code
```

Huấn luyện mô hình:

```bash
python eeg_co_ban.py train
```

Kiểm tra mẫu EEG theo chỉ số:

```bash
python eeg_co_ban.py check 5
```

Kiểm tra mẫu EEG theo mã lớp:

```bash
python eeg_co_ban.py check n03452741
```

File mô hình `model_co_ban_v3.keras` và file lịch sử huấn luyện `lich_su_hoc.npz` sẽ được tạo sau khi huấn luyện thành công.

## 7. Công nghệ sử dụng

- Python
- TensorFlow
- Keras
- NumPy

## 8. Thông tin nhóm thực hiện

- Trường Đại học Nông Lâm Thái Nguyên.
- Sinh viên: Nguyễn Xuân Hùng.
- Sinh viên: Đặng Minh Phúc.
- Học phần: Công cụ và nền tảng trí tuệ nhân tạo.
- Giảng viên hướng dẫn: TS. Vũ Đức Quang.

## 9. Tài liệu tham khảo

Spampinato et al. (2017). Deep Learning Human Mind for Automated Visual Classification. CVPR 2017.

Nguồn tham khảo bộ dữ liệu gốc:

https://github.com/perceivelab/eeg_visual_classification