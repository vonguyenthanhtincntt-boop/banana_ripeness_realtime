"""Threaded low-latency OpenCV, HTTP MJPEG (IP Webcam), and real-time video file capture manager."""

from __future__ import annotations

import logging
import os
import platform
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

logger = logging.getLogger(__name__)


def parse_camera_source(source: str | int) -> int | str:
    """
    Normalize camera source:
    - Numeric string like '0' -> integer webcam index
    - Bare IP:port like '192.168.10.190:8080' -> 'http://192.168.10.190:8080'
    - Full HTTP / HTTPS / RTSP URLs -> preserved as str
    """
    if isinstance(source, int):
        return source
    s = str(source).strip().strip('"').strip("'")
    if s.isdigit():
        return int(s)
    if re.match(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?(/.*)?$", s):
        return "http://" + s
    return s


def resolve_http_stream_url(raw_url: str, timeout: float = 3.5) -> Tuple[Optional[str], str, Optional[str]]:
    """
    Auto-resolve common IP Webcam / DroidCam HTTP stream URLs.
    If the user pastes a base URL like 'http://192.168.10.190:8080', automatically probes
    '/video', '/videofeed', '/mjpegfeed', and '/shot.jpg'.

    Returns:
        (resolved_url, stream_kind['mjpeg' | 'snapshot' | 'none'], error_message)
    """
    base = raw_url.rstrip("/")
    candidates: List[str] = [raw_url]

    # If URL has no path (or just '/'), append common phone camera endpoints automatically
    stripped_scheme = re.sub(r"^https?://", "", base, flags=re.IGNORECASE)
    if "/" not in stripped_scheme:
        for suffix in ("/video", "/videofeed", "/mjpegfeed", "/mjpeg", "/shot.jpg"):
            candidates.append(base + suffix)
    elif not base.lower().endswith(("/video", "/videofeed", "/shot.jpg", "/mjpegfeed")):
        candidates.append(base + "/video")

    last_err = None
    for url in candidates:
        try:
            resp = requests.get(url, stream=True, timeout=(timeout, timeout))
            ct = (resp.headers.get("Content-Type") or "").lower()
            status = resp.status_code
            if status == 200:
                if "multipart" in ct or "mjpeg" in ct:
                    resp.close()
                    return url, "mjpeg", None
                if "image/jpeg" in ct or "image/jpg" in ct:
                    resp.close()
                    return url, "snapshot", None
                # Peek first bytes in case server omitted Content-Type header
                head = next(resp.iter_content(256), b"")
                resp.close()
                if b"\xff\xd8" in head:
                    return url, "mjpeg", None
                if "text/html" in ct:
                    last_err = f"Địa chỉ '{url}' trả về trang web HTML, không phải luồng video."
                    continue
            else:
                resp.close()
                last_err = f"HTTP {status} tại '{url}'."
        except requests.exceptions.ConnectTimeout:
            last_err = (
                f"Hết thời gian kết nối tới '{url}'. Hãy kiểm tra điện thoại và máy tính có dùng "
                "cùng mạng Wi-Fi và ứng dụng IP Webcam đã bấm 'Start server' chưa."
            )
            break
        except requests.exceptions.ConnectionError as exc:
            last_err = (
                f"Không thể kết nối tới '{url}' ({exc.__class__.__name__}). "
                "Kiểm tra lại địa chỉ IP trên điện thoại và đảm bảo cùng mạng Wi-Fi."
            )
            break
        except Exception as exc:
            last_err = str(exc)

    return None, "none", last_err or f"Không tìm thấy luồng video hợp lệ tại '{raw_url}'."


class CameraCaptureManager:
    """
    Producer thread continuously reads from:
    - Local OpenCV VideoCapture (Webcam / USB / RTSP), OR
    - Native low-latency HTTP MJPEG / snapshot stream (Android IP Webcam, DroidCam, iOS IP Cam), OR
    - An uploaded video file paced strictly in wall-clock real time.
    """

    def __init__(self, width: int = 800, height: int = 600) -> None:
        self.target_width = int(width)
        self.target_height = int(height)

        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._http_resp: Optional[requests.Response] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        self._mode: str = "idle"  # "idle" | "camera" | "http_mjpeg" | "http_snapshot" | "video"
        self._source_raw: Optional[str] = None
        self._resolved_url: Optional[str] = None
        self._temp_video_path: Optional[Path] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._actual_size: Tuple[int, int] = (0, 0)
        self._error: Optional[str] = None
        self._connected: bool = False

        # Video file playback state
        self._video_fps: float = 30.0
        self._video_total_frames: int = 0
        self._video_duration: float = 0.0
        self._video_time: float = 0.0
        self._video_paused: bool = False
        self._video_loop: bool = True
        self._video_speed: float = 1.0
        self._video_ended: bool = False
        self._pending_seek_sec: Optional[float] = None

    def _open_capture(self, parsed_source: int | str) -> cv2.VideoCapture:
        if isinstance(parsed_source, int) and platform.system() == "Windows":
            cap = cv2.VideoCapture(parsed_source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(parsed_source)
        else:
            cap = cv2.VideoCapture(parsed_source)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if isinstance(parsed_source, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
                cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    @staticmethod
    def _downscale_if_needed(frame: np.ndarray, max_side: int = 960) -> np.ndarray:
        h, w = frame.shape[:2]
        longest = max(h, w)
        if longest <= max_side:
            return frame
        scale = max_side / float(longest)
        return cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

    def _read_single_mjpeg_frame(self, resp: requests.Response, timeout_sec: float = 5.0) -> Optional[np.ndarray]:
        """Extract one complete JPEG frame (SOI..EOI) from an open MJPEG HTTP response."""
        buf = bytearray()
        deadline = time.monotonic() + timeout_sec
        for chunk in resp.iter_content(chunk_size=16384):
            if self._stop_event.is_set() or time.monotonic() > deadline:
                return None
            if not chunk:
                continue
            buf.extend(chunk)
            start = buf.find(b"\xff\xd8")
            if start != -1:
                end = buf.find(b"\xff\xd9", start + 2)
                if end != -1:
                    jpg_bytes = bytes(buf[start : end + 2])
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        return frame
                    del buf[: end + 2]
            if len(buf) > 4 * 1024 * 1024:
                del buf[: len(buf) // 2]
        return None

    def _start_http_camera(self, raw_url: str) -> Dict[str, Any]:
        resolved_url, kind, err = resolve_http_stream_url(raw_url)
        if resolved_url is None or kind == "none":
            with self._lock:
                self._error = err or f"Không thể kết nối luồng camera HTTP tại '{raw_url}'."
                self._connected = False
                self._source_raw = raw_url
            return self.get_status()

        # Verify first frame immediately so caller gets instant success/error feedback
        first_frame: Optional[np.ndarray] = None
        try:
            if kind == "snapshot":
                r = requests.get(resolved_url, timeout=4.0)
                r.raise_for_status()
                arr = np.frombuffer(r.content, dtype=np.uint8)
                first_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            else:
                r = requests.get(resolved_url, stream=True, timeout=(4.0, 5.0))
                r.raise_for_status()
                self._stop_event.clear()
                first_frame = self._read_single_mjpeg_frame(r, timeout_sec=5.0)
                r.close()
        except Exception as exc:
            with self._lock:
                self._error = f"Kết nối tới '{resolved_url}' thành công nhưng lỗi đọc hình: {exc}"
                self._connected = False
                self._source_raw = raw_url
            return self.get_status()

        if first_frame is None:
            with self._lock:
                self._error = f"Không giải mã được khung hình JPEG từ '{resolved_url}'."
                self._connected = False
                self._source_raw = raw_url
            return self.get_status()

        first_frame = self._downscale_if_needed(first_frame, 960)
        h, w = first_frame.shape[:2]
        with self._lock:
            self._mode = "http_snapshot" if kind == "snapshot" else "http_mjpeg"
            self._source_raw = resolved_url
            self._resolved_url = resolved_url
            self._latest_frame = first_frame
            self._frame_seq = 1
            self._actual_size = (w, h)
            self._error = None
            self._connected = True

        self._stop_event.clear()
        target_fn = self._http_snapshot_loop if kind == "snapshot" else self._http_mjpeg_loop
        self._thread = threading.Thread(target=target_fn, name="HttpCameraReaderThread", daemon=True)
        self._thread.start()
        logger.info("HTTP IP Camera started (%s): %s (%dx%d)", kind, resolved_url, w, h)
        return self.get_status()

    def _http_mjpeg_loop(self) -> None:
        """Low-latency native HTTP MJPEG reader with automatic reconnect on Wi-Fi hiccups."""
        url = self._resolved_url
        if not url:
            return

        while not self._stop_event.is_set():
            resp: Optional[requests.Response] = None
            try:
                resp = requests.get(url, stream=True, timeout=(4.0, 6.0))
                resp.raise_for_status()
                with self._lock:
                    self._http_resp = resp
                    self._connected = True
                    self._error = None

                buf = bytearray()
                for chunk in resp.iter_content(chunk_size=16384):
                    if self._stop_event.is_set():
                        break
                    if not chunk:
                        continue
                    buf.extend(chunk)

                    # Extract the NEWEST complete JPEG in buffer (drops stale buffered frames)
                    last_jpg: Optional[bytes] = None
                    while True:
                        start = buf.find(b"\xff\xd8")
                        if start == -1:
                            if len(buf) > 65536:
                                buf.clear()
                            break
                        end = buf.find(b"\xff\xd9", start + 2)
                        if end == -1:
                            if start > 0:
                                del buf[:start]
                            break
                        last_jpg = bytes(buf[start : end + 2])
                        del buf[: end + 2]

                    if last_jpg is not None:
                        arr = np.frombuffer(last_jpg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            frame = self._downscale_if_needed(frame, 960)
                            h, w = frame.shape[:2]
                            with self._lock:
                                self._latest_frame = frame
                                self._frame_seq += 1
                                self._actual_size = (w, h)
                                self._connected = True
                                self._error = None
            except Exception as exc:
                if not self._stop_event.is_set():
                    logger.warning("HTTP MJPEG stream interrupted (%s), retrying...", exc)
                    with self._lock:
                        self._error = "Tín hiệu Wi-Fi từ điện thoại bị gián đoạn — đang tự kết nối lại..."
                    time.sleep(0.5)
            finally:
                with self._lock:
                    if self._http_resp is resp:
                        self._http_resp = None
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass

    def _http_snapshot_loop(self) -> None:
        """Fallback loop polling JPEG snapshot endpoint (e.g. /shot.jpg)."""
        url = self._resolved_url
        if not url:
            return
        session = requests.Session()
        while not self._stop_event.is_set():
            try:
                r = session.get(url, timeout=3.0)
                if r.status_code == 200:
                    arr = np.frombuffer(r.content, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        frame = self._downscale_if_needed(frame, 960)
                        h, w = frame.shape[:2]
                        with self._lock:
                            self._latest_frame = frame
                            self._frame_seq += 1
                            self._actual_size = (w, h)
                            self._connected = True
                            self._error = None
                time.sleep(0.03)
            except Exception as exc:
                if not self._stop_event.is_set():
                    with self._lock:
                        self._error = f"Gián đoạn kết nối ảnh từ điện thoại ({exc.__class__.__name__})..."
                    time.sleep(0.4)
        session.close()

    def start(self, source: str | int = 0) -> Dict[str, Any]:
        """Start capturing from a local webcam index, HTTP IP Webcam URL, or RTSP URL."""
        self.stop()
        parsed = parse_camera_source(source)

        # Use native low-latency HTTP MJPEG reader for phone IP Webcam URLs
        if isinstance(parsed, str) and parsed.lower().startswith(("http://", "https://")):
            return self._start_http_camera(parsed)

        cap = self._open_capture(parsed)
        if not cap.isOpened():
            cap.release()
            msg = f"Không thể mở camera nguồn '{source}'. Hãy kiểm tra kết nối hoặc quyền truy cập camera."
            with self._lock:
                self._error = msg
                self._connected = False
                self._source_raw = str(source)
            return self.get_status()

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            msg = f"Đã kết nối nguồn '{source}' nhưng không đọc được khung hình."
            with self._lock:
                self._error = msg
                self._connected = False
                self._source_raw = str(source)
            return self.get_status()

        first_frame = self._downscale_if_needed(first_frame, 960)
        h, w = first_frame.shape[:2]
        with self._lock:
            self._cap = cap
            self._mode = "camera"
            self._source_raw = str(source)
            self._latest_frame = first_frame
            self._frame_seq = 1
            self._actual_size = (w, h)
            self._error = None
            self._connected = True

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, name="CameraReaderThread", daemon=True)
        self._thread.start()
        logger.info("Camera started: source=%s resolution=%dx%d", source, w, h)
        return self.get_status()

    def start_video_file(
        self,
        video_path: str | Path,
        display_name: Optional[str] = None,
        loop: bool = True,
        speed: float = 1.0,
        cleanup_on_stop: bool = False,
    ) -> Dict[str, Any]:
        """Play a video file paced in wall-clock real time, behaving like a live camera feed."""
        self.stop()
        path = Path(video_path)
        if not path.exists():
            msg = f"Không tìm thấy file video: {path.name}"
            with self._lock:
                self._error = msg
                self._connected = False
            return self.get_status()

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            msg = "Không thể giải mã file video này. Hãy thử định dạng MP4 (H.264), WEBM hoặc MOV."
            with self._lock:
                self._error = msg
                self._connected = False
            return self.get_status()

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (5.0 <= fps <= 120.0):
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            cap.release()
            msg = "File video không có khung hình hợp lệ để phát."
            with self._lock:
                self._error = msg
                self._connected = False
            return self.get_status()

        first_frame = self._downscale_if_needed(first_frame, 960)
        h, w = first_frame.shape[:2]
        duration = (total_frames / fps) if total_frames > 0 else 0.0

        with self._lock:
            self._cap = cap
            self._mode = "video"
            self._source_raw = display_name or path.name
            self._temp_video_path = path if cleanup_on_stop else None
            self._latest_frame = first_frame
            self._frame_seq = 1
            self._actual_size = (w, h)
            self._error = None
            self._connected = True
            self._video_fps = fps
            self._video_total_frames = total_frames
            self._video_duration = duration
            self._video_time = 0.0
            self._video_paused = False
            self._video_loop = bool(loop)
            self._video_speed = float(np.clip(speed, 0.25, 2.5))
            self._video_ended = False
            self._pending_seek_sec = None

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._video_reader_loop, name="VideoPlaybackThread", daemon=True)
        self._thread.start()
        logger.info(
            "Video real-time playback started: %s (%dx%d @ %.1f FPS, %.1fs)",
            self._source_raw,
            w,
            h,
            fps,
            duration,
        )
        return self.get_status()

    def control_video(
        self,
        paused: Optional[bool] = None,
        speed: Optional[float] = None,
        loop: Optional[bool] = None,
        seek_ratio: Optional[float] = None,
        restart: bool = False,
    ) -> Dict[str, Any]:
        """Update playback state of an active server-side video file."""
        with self._lock:
            if self._mode != "video":
                return self.get_status()
            if paused is not None:
                self._video_paused = bool(paused)
                if not self._video_paused and self._video_ended:
                    self._pending_seek_sec = 0.0
                    self._video_ended = False
            if speed is not None:
                self._video_speed = float(np.clip(float(speed), 0.25, 2.5))
            if loop is not None:
                self._video_loop = bool(loop)
            if restart:
                self._pending_seek_sec = 0.0
                self._video_ended = False
                self._video_paused = False
            elif seek_ratio is not None and self._video_duration > 0:
                clamped = float(np.clip(float(seek_ratio), 0.0, 0.995))
                self._pending_seek_sec = clamped * self._video_duration
                self._video_ended = False
        return self.get_status()

    def _reader_loop(self) -> None:
        consecutive_failures = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break

            ok, frame = cap.read()
            if ok and frame is not None:
                consecutive_failures = 0
                frame = self._downscale_if_needed(frame, 960)
                h, w = frame.shape[:2]
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._actual_size = (w, h)
                    self._connected = True
                    self._error = None
            else:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    with self._lock:
                        self._connected = False
                        self._error = "Mất tín hiệu từ camera. Hãy kiểm tra dây cáp hoặc kết nối mạng."
                    time.sleep(0.25)
                else:
                    time.sleep(0.02)

    def _video_reader_loop(self) -> None:
        """
        Reads frames from a video file strictly paced to wall-clock time.
        """
        current_frame_idx = 0
        last_tick = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            dt = min(0.25, max(0.0, now - last_tick))
            last_tick = now

            with self._lock:
                cap = self._cap
                if cap is None:
                    break
                paused = self._video_paused
                speed = self._video_speed
                loop_enabled = self._video_loop
                fps = self._video_fps
                total_frames = self._video_total_frames
                pending_seek = self._pending_seek_sec
                self._pending_seek_sec = None
                media_time = self._video_time

            if pending_seek is not None:
                media_time = max(0.0, pending_seek)
                target_idx = int(round(media_time * fps))
                if total_frames > 0:
                    target_idx = min(target_idx, max(0, total_frames - 1))
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ok, frame = cap.read()
                if ok and frame is not None:
                    current_frame_idx = target_idx
                    frame = self._downscale_if_needed(frame, 960)
                    h, w = frame.shape[:2]
                    with self._lock:
                        self._latest_frame = frame
                        self._frame_seq += 1
                        self._actual_size = (w, h)
                        self._video_time = media_time
                continue

            if paused:
                time.sleep(0.03)
                continue

            media_time += dt * speed
            target_idx = int(media_time * fps)

            if total_frames > 0 and target_idx >= total_frames:
                if loop_enabled:
                    media_time = 0.0
                    target_idx = 0
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    current_frame_idx = -1
                else:
                    with self._lock:
                        self._video_time = self._video_duration
                        self._video_ended = True
                        self._video_paused = True
                    time.sleep(0.05)
                    continue

            if target_idx <= current_frame_idx:
                with self._lock:
                    self._video_time = media_time
                time.sleep(min(0.015, 0.5 / max(1.0, fps * speed)))
                continue

            gap = target_idx - current_frame_idx - 1
            if gap > 18:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
            elif gap > 0:
                for _ in range(gap):
                    if not cap.grab():
                        break

            ok, frame = cap.read()
            if ok and frame is not None:
                current_frame_idx = target_idx
                frame = self._downscale_if_needed(frame, 960)
                h, w = frame.shape[:2]
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._actual_size = (w, h)
                    self._video_time = media_time
                    self._video_ended = False
            else:
                if loop_enabled:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    current_frame_idx = -1
                    with self._lock:
                        self._video_time = 0.0
                else:
                    with self._lock:
                        self._video_ended = True
                        self._video_paused = True
                time.sleep(0.03)

    def stop(self) -> None:
        """Stop reader/playback thread, close OpenCV or HTTP stream, and clean up temp video if any."""
        self._stop_event.set()
        with self._lock:
            resp = self._http_resp
            self._http_resp = None
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._thread = None

        temp_to_remove: Optional[Path] = None
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._connected = False
            self._mode = "idle"
            self._resolved_url = None
            self._latest_frame = None
            temp_to_remove = self._temp_video_path
            self._temp_video_path = None

        if temp_to_remove is not None and temp_to_remove.exists():
            try:
                os.remove(temp_to_remove)
            except OSError:
                pass

    def get_latest_frame(self) -> Tuple[int, Optional[np.ndarray]]:
        """Return (frame_sequence_number, copy_of_bgr_frame)."""
        with self._lock:
            if self._latest_frame is None:
                return self._frame_seq, None
            return self._frame_seq, self._latest_frame.copy()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            is_active = self._connected and (
                self._cap is not None or self._mode in ("http_mjpeg", "http_snapshot")
            )
            status: Dict[str, Any] = {
                "running": is_active,
                "mode": self._mode,
                "source": self._source_raw,
                "resolution": list(self._actual_size),
                "frame_seq": self._frame_seq,
                "error": self._error,
            }
            if self._mode == "video":
                progress = (self._video_time / self._video_duration) if self._video_duration > 0 else 0.0
                status["video"] = {
                    "fps": round(self._video_fps, 1),
                    "current_time": round(self._video_time, 2),
                    "duration": round(self._video_duration, 2),
                    "progress": round(float(np.clip(progress, 0.0, 1.0)), 4),
                    "paused": self._video_paused,
                    "loop": self._video_loop,
                    "speed": self._video_speed,
                    "ended": self._video_ended,
                }
            return status

    @staticmethod
    def probe_local_cameras(max_indices: int = 4) -> List[Dict[str, Any]]:
        """Quickly probe local webcam indices 0..max_indices-1."""
        found: List[Dict[str, Any]] = []
        use_dshow = platform.system() == "Windows"
        for idx in range(max_indices):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if use_dshow else cv2.VideoCapture(idx)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    found.append({"index": idx, "label": f"Camera #{idx} ({w}×{h})"})
                cap.release()
        return found
