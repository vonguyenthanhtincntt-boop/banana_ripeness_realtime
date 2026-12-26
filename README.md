# 🍌 BananaRipeness Real-Time Web AI

Ứng dụng web nhận diện và phân loại độ chín quả chuối theo thời gian thực qua **Camera** (Webcam máy tính, IP Webcam điện thoại), **Video tải lên** và **Ảnh tĩnh**.

## Tính năng chính
- Phát hiện và tách nền quả chuối (đơn lẻ & theo nải) bằng **YOLO11-seg** (COCO class `banana`, ID `46`).
- Phân loại **4 mức độ chín**: `Unripe` (Xanh) → `Half-ripe` (Đang chín) → `Ripe` (Chín) → `Overripe` (Quá chín) bằng **MobileNetV2 (ONNX Runtime)**.
- Hiệu chuẩn màu LAB/HSV bảo thủ (`fusion_weight=0.15` + 3 luật chặn lỗi phi vật lý ≥ 2 bậc), bù sáng hai nhánh, chuẩn hóa ROI (`1.55×`, giãn mặt nạ `9×9`), TTA 3 góc và làm mượt nhãn theo thời gian (ByteTrack + Quality-Weighted EMA + Hysteresis).
- Tự động tăng tốc bằng GPU NVIDIA (CUDA FP16 + ONNX Runtime GPU) nếu có, hoặc chạy mượt trên CPU.

## Cấu trúc thư mục
```text
banana_ripeness_realtime/
├── models/                  # Trọng số YOLO11s/n-seg (.pt/.onnx), MobileNetV2 v2.0 (.keras/.onnx) & class_config.json
├── notebooks/               # Notebook huấn luyện v2.0 chống rò rỉ fruit_id, xóa date-stamp & đối chứng 3 mô hình
│   └── Banana_Ripeness_Training.ipynb
├── realtime_core/           # Lõi AI: GPU CUDA, Detector, Classifier, Hiệu chuẩn màu, TTA, Tracker
├── realtime_app/            # Máy chủ FastAPI & Giao diện Web (HTML/CSS/JS)
├── tests/                   # Bộ kiểm thử tự động pytest (9/9 PASSED)
├── captured_samples/        # Ảnh mẫu chụp lưu từ camera/video (tự sinh khi chạy)
├── evaluate_ablation.py     # Script đánh giá Ablation 5 biến thể, YOLO Recall & Benchmark tốc độ
├── requirements.txt         # Thư viện cho máy có GPU NVIDIA (CUDA)
├── requirements-cpu.txt     # Thư viện cho máy chỉ có CPU
├── pytest.ini               # Cấu hình pytest
├── run_realtime.bat         # Script chạy nhanh 1-click trên Windows
└── .gitignore
```

## Mô hình sử dụng & Notebook huấn luyện

| Mô hình | Tệp tin | Nguồn gốc | Ghi chú |
| :--- | :--- | :--- | :--- |
| **MobileNetV2 v2.0 (Phân loại 4 mức độ chín)** | `models/banana_ripeness.onnx` (14,42 MB)<br>`models/banana_ripeness_model.keras` (20,24 MB) | **Tự huấn luyện (v2.0)** | Chia tập sạch theo `fruit_id` (490 quả × 4 góc, 0% rò rỉ), xóa 208 dấu ngày tháng Telea, Fine-Tuning `block_15_expand` + AdamW + Label Smoothing 0,05 |
| **YOLO11s-seg / YOLO11n-seg** | `models/yolo11s-seg.{pt,onnx}`, `models/yolo11n-seg.{pt,onnx}` | Pretrained (Ultralytics COCO) | Dùng để phát hiện & tách nền lớp `banana` (class ID 46; Recall 95,61% trên tập Test) |

### Tóm tắt kết quả thực nghiệm v2.0 (tập Test sạch 74 quả / 296 ảnh)
- **MobileNetV2 (Seed 42, GĐ2):** `78,04%` Acc (95% CI `[72,98%; 82,38%]`), `78,47%` Macro-F1, `0,8824` QWK, `0,2297` MAE, **`0,0383` ECE**, `98,99%` Off-by-1 (`0%` lỗi 3 bậc).
- **MobileNetV2 + TTA 3 góc (ONNX):** **`80,74%` Acc**, **`81,00%` Macro-F1**, **`0,9117` QWK**, **`100,00%` Off-by-1**.
- **Độ ổn định 3 hạt giống (`42, 123, 2026`):** `79,39% ± 2,64%` Acc | `79,88% ± 2,60%` Macro-F1 | `0,8968 ± 0,0209` QWK.
- **Full Pipeline (`YOLO11s-seg + ROI 1,55× + TTA3 + HSV/CIELAB w=0,15`):** `73,31%` Acc, `72,25%` Macro-F1, **`0,0346` ECE** (hiệu chuẩn tốt nhất toàn Ablation).
- **Tốc độ chuẩn hóa (RTX 3050 Laptop 4 GB, `640×480`):** ONNX GPU `6,12 ms` (`163,5/s`), Auto YOLO11s lõi `50,14 ms` (`19,9 FPS`, đầu-cuối + JPEG `58,32 ms` / `17,1 FPS`), Focus Box `22,21 ms` (`45,0 FPS`).

- **Link sổ tay Google Colab đã chạy thực nghiệm (v2.0):** https://colab.research.google.com/drive/1uUfvqjCMqI3z4mYpCwaXcz3cok1xZNqd?usp=sharing
- **Tải notebook huấn luyện mô hình tự train:** [`notebooks/Banana_Ripeness_Training.ipynb`](notebooks/Banana_Ripeness_Training.ipynb)
  - Có thể mở trực tiếp trên **Google Colab** (khuyên dùng GPU T4) hoặc Jupyter Notebook để xem quy trình xử lý dữ liệu, huấn luyện lại mô hình và xuất file `.keras`.
  - Sau khi có file `banana_ripeness_model.keras` (đặt vào `models/banana_ripeness_model.keras`), có thể xuất sang ONNX bằng:
    ```bash
    python -m realtime_core.export_onnx
    ```

## Hướng dẫn cài đặt cho người tải về

### Yêu cầu
- **Python 3.10 – 3.12** (khuyên dùng Python 3.11)
- Kết nối internet khi cài thư viện lần đầu

### Bước 1: Tải mã nguồn
```bash
git clone https://github.com/vonguyenthanhtincntt-boop/banana_ripeness_realtime.git
cd banana_ripeness_realtime
```

### Bước 2: Tạo và kích hoạt môi trường ảo (khuyên dùng)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Bước 3: Cài đặt thư viện
- **Máy chỉ có CPU (phổ thông):**
  ```bash
  pip install --upgrade pip
  pip install -r requirements-cpu.txt
  ```
- **Máy có GPU NVIDIA (CUDA):**
  ```bash
  pip install --upgrade pip
  pip install -r requirements.txt
  # (Tùy chọn) Cài PyTorch hỗ trợ CUDA 13.0 cho YOLO FP16:
  # pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu130
  ```

## Khởi chạy nhanh
- **Cách 1 (1-click trên Windows):** Nhấp đúp file **`run_realtime.bat`** → tự mở `http://127.0.0.1:8000`.
- **Cách 2 (Terminal — mọi hệ điều hành):**
  ```bash
  python -m uvicorn realtime_app.server:app --host 127.0.0.1 --port 8000
  ```
  Sau đó mở trình duyệt tại `http://127.0.0.1:8000`.

## Chạy kiểm thử & Ablation / Benchmark
```bash
# Bộ kiểm thử tự động (9/9 ca PASSED)
python -m pytest -v

# Chạy Nghiên cứu cắt bỏ (5 biến thể), đo YOLO Recall & Benchmark tốc độ
python evaluate_ablation.py
```
*(Một số bài test ảnh mẫu hoặc `evaluate_ablation.py` đọc dữ liệu từ thư mục `ket_qua_bao_cao/` và bộ ảnh sạch nếu có sẵn.)*

## Lưu ý khi sử dụng
- **Webcam máy tính:** nhập index `0` (hoặc `1`, `2` nếu có nhiều camera).
- **IP Webcam điện thoại:** nhập URL hiển thị trên ứng dụng IP Webcam (ví dụ `http://192.168.10.190:8080`).
- **Tài nguyên mô hình:** thư mục `models/` đã kèm sẵn trọng số triển khai (~90 MB gồm ONNX/YOLO + 20,24 MB tệp `.keras` dự phòng) nên có thể chạy ngay sau khi cài thư viện mà không cần huấn luyện lại.
