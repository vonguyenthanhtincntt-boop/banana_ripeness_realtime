"""
Adaptive low-light / blur enhancement for webcams & videos (<3 ms/frame).

Important design rule (verified empirically on real test videos):
- Well-lit, sharp frames ('good') are returned UNTOUCHED so YOLO and MobileNetV2 receive
  natural photographic distributions without artificial CLAHE/sharpening halos or color casts.
- Enhancement activates strictly when the frame is genuinely dark, backlit, overexposed, or blurry.
- Classification frames NEVER apply Gray-World white balance, because a large yellow/green banana
  in frame biases the scene average and shifts true yellow peel tones toward green.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Tuple

import cv2
import numpy as np


@lru_cache(maxsize=64)
def _gamma_lut(gamma_key: int) -> np.ndarray:
    """Cached 256-entry gamma LUT (gamma_key = round(gamma * 100))."""
    gamma = max(0.35, min(2.0, gamma_key / 100.0))
    table = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return table


def analyze_lighting(frame_bgr: np.ndarray) -> Dict[str, Any]:
    """Compute lightweight brightness and sharpness diagnostics on a downscaled copy."""
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, 240.0 / max(1, max(h, w)))
    small = cv2.resize(frame_bgr, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    mean_brightness = float(np.mean(gray))
    dark_ratio = float(np.mean(gray < 50))
    bright_ratio = float(np.mean(gray > 235))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if mean_brightness < 68:
        status = "very_dark"
        message = "Ánh sáng rất tối — tự động bù sáng mạnh"
    elif mean_brightness < 92:
        status = "dim"
        message = "Ánh sáng hơi yếu — tự động bù sáng nhẹ"
    elif bright_ratio > 0.28 and dark_ratio > 0.20:
        status = "backlit"
        message = "Phát hiện ngược sáng — cân bằng vùng tối"
    elif mean_brightness > 212:
        status = "overexposed"
        message = "Ánh sáng quá chói — giảm chói nhẹ"
    elif sharpness < 32:
        status = "blurry"
        message = "Ảnh webcam hơi mờ — tăng nét nhẹ"
    else:
        status = "good"
        message = "Ánh sáng ổn định"

    return {
        "status": status,
        "message": message,
        "mean_brightness": round(mean_brightness, 1),
        "sharpness": round(sharpness, 1),
        "dark_ratio": round(dark_ratio, 2),
        "bright_ratio": round(bright_ratio, 2),
    }


def enhance_for_detection(
    frame_bgr: np.ndarray,
    lighting: Dict[str, Any] | None = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Enhance webcam frame for YOLO banana detection ONLY when lighting/sharpness actually needs help.
    Returns frame_bgr unchanged when lighting is already 'good'.
    """
    info = lighting if lighting is not None else analyze_lighting(frame_bgr)
    status = info["status"]

    if status == "good":
        return frame_bgr, info

    mean_b = float(info["mean_brightness"])
    out = frame_bgr

    if status == "blurry":
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=1.1)
        out = cv2.addWeighted(out, 1.22, blurred, -0.22, 0)
        return out, info

    if status == "overexposed":
        out = cv2.LUT(out, _gamma_lut(116))
        return out, info

    # Dark / dim / backlit scenes: adaptive gamma + gentle LAB L-channel CLAHE
    if mean_b < 96.0:
        target = 122.0
        safe_mean = max(24.0, mean_b)
        gamma = float(np.clip(np.log(target / 255.0) / np.log(safe_mean / 255.0), 0.50, 0.90))
        out = cv2.LUT(out, _gamma_lut(int(round(gamma * 100))))

    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clip_limit = 2.4 if status in ("very_dark", "backlit") else 1.8
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return out, info


def enhance_for_classification(
    frame_bgr: np.ndarray,
    lighting: Dict[str, Any] | None = None,
    enable_white_balance: bool = False,
) -> np.ndarray:
    """
    Color-preserving preprocessing before ripeness classification:
    - Leaves well-lit frames completely untouched to preserve exact peel hue.
    - Only lifts severe dark shadows (mean_brightness < 82) via LAB L-channel gamma
      so green/yellow/brown chroma channels (a*, b*) remain faithful.
    """
    info = lighting if lighting is not None else analyze_lighting(frame_bgr)
    mean_b = float(info["mean_brightness"])
    if mean_b >= 82.0:
        return frame_bgr

    safe_mean = max(26.0, mean_b)
    gamma = float(np.clip(np.log(112.0 / 255.0) / np.log(safe_mean / 255.0), 0.60, 0.92))
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_lifted = cv2.LUT(l_ch, _gamma_lut(int(round(gamma * 100))))
    return cv2.cvtColor(cv2.merge((l_lifted, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
