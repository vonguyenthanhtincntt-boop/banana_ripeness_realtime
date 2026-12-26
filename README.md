# 🍌 BananaRipeness Real-Time Web AI

Ứng dụng web nhận diện và phân loại độ chín quả chuối theo thời gian thực qua **Camera** (Webcam máy tính, IP Webcam điện thoại), **Video tải lên** và **Ảnh tĩnh**.

## Tính năng chính
- Phát hiện và tách nền quả chuối (đơn lẻ & theo nải) bằng **YOLO11-seg** (COCO class `banana`, ID `46`).
- Phân loại **4 mức độ chín**: `Unripe` (Xanh) → `Half-ripe` (Đang chín) → `Ripe` (Chín) → `Overripe` (Quá chín) bằng **MobileNetV2 (ONNX Runtime)**.
- Hiệu chuẩn màu LAB/HSV, tăng cường ảnh, TTA và làm mượt nhãn theo thời gian (tracker + EMA + hysteresis).
- Tự động tăng tốc bằng GPU NVIDIA (CUDA FP16 + ONNX Runtime GPU) nếu có, hoặc chạy mượt trên CPU.

## Cấu trúc thư mục
```text
banana_ripeness_realtime/
├── models/                  # Trọng số YOLO11s/n-seg (.pt/.onnx), MobileNetV2 ONNX & class_config.json
├── notebooks/               # Notebook huấn luyện mô hình phân loại độ chín (tự tải & chạy trên Colab)
│   └── Banana_Ripeness_Training.ipynb
├── realtime_core/           # Lõi AI: GPU CUDA, Detector, Classifier, Hiệu chuẩn màu, TTA, Tracker
├── realtime_app/            # Máy chủ FastAPI & Giao diện Web (HTML/CSS/JS)
├── tests/                   # Bộ kiểm thử tự động pytest
├── captured_samples/        # Ảnh mẫu chụp lưu từ camera/video (tự sinh khi chạy)
├── requirements.txt         # Thư viện cho máy có GPU NVIDIA (CUDA)
├── requirements-cpu.txt     # Thư viện cho máy chỉ có CPU
├── pytest.ini               # Cấu hình pytest
├── run_realtime.bat         # Script chạy nhanh 1-click trên Windows
└── .gitignore
```

## Mô hình sử dụng & Notebook huấn luyện

| Mô hình | Tệp tin | Nguồn gốc | Ghi chú |
| :--- | :--- | :--- | :--- |
| **MobileNetV2 (Phân loại 4 mức độ chín)** | `models/banana_ripeness.onnx` | **Tự huấn luyện** | Huấn luyện bằng transfer learning trên bộ dữ liệu ảnh chuối |
| **YOLO11s-seg / YOLO11n-seg** | `models/yolo11s-seg.{pt,onnx}`, `models/yolo11n-seg.{pt,onnx}` | Pretrained (Ultralytics COCO) | Dùng để phát hiện & tách nền lớp `banana` (class ID 46) |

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

## Chạy kiểm thử
```bash
python -m pytest -v
```
*(Một số bài test ảnh mẫu sẽ tự bỏ qua kiểm tra lưới ảnh ngoài nếu không có thư mục `ket_qua_bao_cao/sample_images.png` đi kèm.)*

## Lưu ý khi sử dụng
- **Webcam máy tính:** nhập index `0` (hoặc `1`, `2` nếu có nhiều camera).
- **IP Webcam điện thoại:** nhập URL hiển thị trên ứng dụng IP Webcam (ví dụ `http://192.168.10.190:8080`).
- **Tài nguyên mô hình:** thư mục `models/` đã kèm sẵn trọng số (~90 MB) nên có thể chạy ngay sau khi cài thư viện mà không cần huấn luyện lại.
