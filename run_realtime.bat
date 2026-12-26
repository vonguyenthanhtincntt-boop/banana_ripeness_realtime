@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   BananaRipeness AI - Nhan dien Do chin Chuoi Thoi gian thuc
echo ============================================================
echo.

if not exist "models\banana_ripeness.onnx" (
    echo [1/2] Dang chuyen doi mo hinh sang ONNX de tang toc CPU...
    python -m realtime_core.export_onnx
    if errorlevel 1 (
        echo [CANH BAO] Khong the chuyen doi ONNX, he thong se tu dong dung Keras du phong.
    )
)

echo [2/2] Dang khoi dong may chu AI tai http://127.0.0.1:8000 ...
echo       Nhan Ctrl+C trong cua so nay de dung chuong trinh.
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8000"
python -m uvicorn realtime_app.server:app --host 127.0.0.1 --port 8000
pause
