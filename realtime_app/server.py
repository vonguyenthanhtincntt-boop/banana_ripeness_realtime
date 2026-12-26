"""
FastAPI server for Real-Time Banana Ripeness Detection.

Supports 3 input modes seamlessly:
1. Browser Camera (WebSocket /ws/browser_camera) - 60 FPS native video with live Canvas overlay.
2. OpenCV Camera / IP Webcam URL (WebSocket /ws/local_camera) - Laptop webcam, USB cam, RTSP/HTTP phone stream.
3. Static Image Upload (POST /api/analyze_image) - Multi-banana detection & ripeness grading.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from realtime_core.camera_manager import CameraCaptureManager
from realtime_core.pipeline import BananaRealtimePipeline, PipelineSettings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("banana_realtime_server")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

pipeline: Optional[BananaRealtimePipeline] = None
camera_manager = CameraCaptureManager(width=800, height=600)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global pipeline
    logger.info("Initializing BananaRealtimePipeline (YOLO11n-seg + MobileNetV2 ONNX)...")
    pipeline = BananaRealtimePipeline(settings=PipelineSettings(), prefer_onnx=True)
    logger.info(
        "Pipeline ready! Detector=%s | Classifier=%s",
        pipeline.detector.backend_label,
        pipeline.classifier.backend,
    )
    yield
    logger.info("Shutting down camera capture...")
    camera_manager.stop()


app = FastAPI(
    title="Banana Ripeness Real-Time AI",
    description="Hệ thống AI nhận diện và phân loại độ chín quả chuối theo thời gian thực qua camera.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _require_pipeline() -> BananaRealtimePipeline:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Mô hình AI đang khởi tạo, vui lòng thử lại sau vài giây.")
    return pipeline


def _encode_jpeg_b64(frame_bgr: np.ndarray, quality: int = 80) -> str:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Không thể mã hóa khung hình sang JPEG.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_image_bytes(raw_bytes: bytes) -> Optional[np.ndarray]:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


class CameraStartRequest(BaseModel):
    source: str = "0"


class SettingsUpdateRequest(BaseModel):
    det_conf: Optional[float] = None
    cls_conf: Optional[float] = None
    detector_profile: Optional[str] = None
    detection_mode: Optional[str] = None
    focus_box_ratio: Optional[float] = None
    enhance_lighting: Optional[bool] = None
    color_calibration: Optional[bool] = None
    use_tta: Optional[bool] = None
    mask_background: Optional[bool] = None
    auto_orient_horizontal: Optional[bool] = None
    show_masks: Optional[bool] = None
    classify_interval: Optional[int] = None
    ema_alpha: Optional[float] = None
    hold_missing_seconds: Optional[float] = None


class CaptureSampleRequest(BaseModel):
    label_override: Optional[str] = None


class VideoControlRequest(BaseModel):
    paused: Optional[bool] = None
    speed: Optional[float] = None
    loop: Optional[bool] = None
    seek_ratio: Optional[float] = None
    restart: bool = False


@app.get("/", include_in_schema=False)
async def index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"error": "Missing frontend static/index.html"}, status_code=404)
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "pipeline_ready": pipeline is not None,
        "camera": camera_manager.get_status(),
    }


@app.get("/api/system")
async def get_system_info():
    pipe = _require_pipeline()
    return {
        **pipe.get_system_info(),
        "camera": camera_manager.get_status(),
    }


@app.get("/api/cameras")
async def list_local_cameras():
    # Stop current OpenCV capture briefly only if not running; otherwise return current + probe safe indices
    status = camera_manager.get_status()
    if status["running"]:
        return {
            "cameras": [{"index": status["source"], "label": f"Đang dùng nguồn {status['source']}"}],
            "note": "Tắt camera OpenCV hiện tại nếu muốn quét lại toàn bộ cổng webcam.",
        }
    cams = await asyncio.to_thread(CameraCaptureManager.probe_local_cameras, 4)
    return {"cameras": cams}


@app.post("/api/camera/start")
async def start_local_camera(req: CameraStartRequest):
    pipe = _require_pipeline()
    pipe.reset_tracking()
    status = await asyncio.to_thread(camera_manager.start, req.source)
    if not status["running"]:
        return JSONResponse(status_code=400, content=status)
    return status


@app.post("/api/camera/stop")
async def stop_local_camera():
    await asyncio.to_thread(camera_manager.stop)
    return camera_manager.get_status()


@app.post("/api/video/upload")
async def upload_and_start_video(
    file: UploadFile = File(...),
    loop: bool = True,
    speed: float = 1.0,
):
    """Upload a video file and play it in wall-clock real time like a live OpenCV camera."""
    pipe = _require_pipeline()
    suffix = Path(file.filename or "upload.mp4").suffix.lower()
    if suffix not in {".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v", ".wmv"}:
        suffix = ".mp4"

    upload_dir = Path(tempfile.gettempdir()) / "banana_realtime_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    temp_path = upload_dir / f"video_{uuid.uuid4().hex[:10]}{suffix}"

    try:
        with temp_path.open("wb") as out_f:
            await asyncio.to_thread(shutil.copyfileobj, file.file, out_f)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Không thể lưu file video tạm: {exc}")

    pipe.reset_tracking()
    status = await asyncio.to_thread(
        camera_manager.start_video_file,
        temp_path,
        file.filename or temp_path.name,
        loop,
        speed,
        True,
    )
    if not status["running"]:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return JSONResponse(status_code=400, content=status)
    return status


@app.post("/api/video/control")
async def control_uploaded_video(req: VideoControlRequest):
    pipe = _require_pipeline()
    if req.restart or req.seek_ratio is not None:
        pipe.reset_tracking()
    status = await asyncio.to_thread(
        camera_manager.control_video,
        req.paused,
        req.speed,
        req.loop,
        req.seek_ratio,
        req.restart,
    )
    return status


@app.post("/api/video/stop")
async def stop_uploaded_video():
    await asyncio.to_thread(camera_manager.stop)
    return camera_manager.get_status()


@app.post("/api/settings")
async def update_settings(req: SettingsUpdateRequest):
    pipe = _require_pipeline()
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    updated = await asyncio.to_thread(pipe.update_settings, updates)
    return {
        "settings": updated,
        "detector_backend": pipe.detector.backend_label,
    }


@app.post("/api/tracking/reset")
async def reset_tracking():
    pipe = _require_pipeline()
    pipe.reset_tracking()
    return {"status": "reset_ok"}


@app.post("/api/capture_sample")
async def capture_sample(req: CaptureSampleRequest):
    pipe = _require_pipeline()
    result = await asyncio.to_thread(pipe.save_snapshot_and_samples, label_override=req.label_override)
    return result


@app.post("/api/analyze_image")
async def analyze_image(file: UploadFile = File(...)):
    pipe = _require_pipeline()
    raw = await file.read()
    frame_bgr = _decode_image_bytes(raw)
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Không thể giải mã file ảnh. Hãy chọn ảnh JPG/PNG/WEBP hợp lệ.")

    # Guard against oversized DSLR images slowing down web display
    h, w = frame_bgr.shape[:2]
    max_side = 1280
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    result = await asyncio.to_thread(pipe.analyze_static_image, frame_bgr, True)
    image_b64 = await asyncio.to_thread(_encode_jpeg_b64, result["annotated_bgr"], 90)
    return {
        "image": image_b64,
        "meta": result["meta"],
    }


@app.websocket("/ws/browser_camera")
async def ws_browser_camera(websocket: WebSocket):
    """
    Receives JPEG frames (binary) from browser webcam (getUserMedia),
    runs real-time banana detection + ripeness classification, and returns JSON metadata
    for smooth 60 FPS client-side Canvas overlay rendering.
    """
    await websocket.accept()
    pipe = _require_pipeline()
    pipe.reset_tracking()
    logger.info("Browser camera WebSocket connected.")

    try:
        while True:
            raw_bytes = await websocket.receive_bytes()
            frame_bgr = _decode_image_bytes(raw_bytes)
            if frame_bgr is None:
                await websocket.send_json({"error": "Khung hình không hợp lệ"})
                continue

            result = await asyncio.to_thread(pipe.process_frame, frame_bgr, False, True)
            await websocket.send_json({"type": "result", "meta": result["meta"]})
    except WebSocketDisconnect:
        logger.info("Browser camera WebSocket disconnected.")
    except Exception as exc:
        logger.warning("Browser camera WebSocket error: %s", exc)


@app.websocket("/ws/local_camera")
async def ws_local_camera(websocket: WebSocket):
    """
    Streams annotated OpenCV frames (Webcam / USB / IP Webcam URL) + JSON ripeness metadata
    synchronized in a single WebSocket channel with natural client backpressure.
    """
    await websocket.accept()
    pipe = _require_pipeline()
    last_seq = -1
    logger.info("Local OpenCV camera WebSocket connected.")

    try:
        while True:
            status = camera_manager.get_status()
            if not status["running"]:
                await websocket.send_json({"type": "status", "camera": status})
                await asyncio.sleep(0.25)
                continue

            seq, frame_bgr = camera_manager.get_latest_frame()
            if frame_bgr is None or seq == last_seq:
                await asyncio.sleep(0.015)
                continue
            last_seq = seq

            result = await asyncio.to_thread(pipe.process_frame, frame_bgr, True, True)
            frame_b64 = await asyncio.to_thread(_encode_jpeg_b64, result["annotated_bgr"], 78)
            await websocket.send_json(
                {
                    "type": "frame",
                    "image": frame_b64,
                    "meta": result["meta"],
                    "camera": camera_manager.get_status(),
                }
            )
            # Yield briefly to keep event loop snappy
            await asyncio.sleep(0.005)
    except WebSocketDisconnect:
        logger.info("Local OpenCV camera WebSocket disconnected.")
    except Exception as exc:
        logger.warning("Local OpenCV camera WebSocket error: %s", exc)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    run_server()
