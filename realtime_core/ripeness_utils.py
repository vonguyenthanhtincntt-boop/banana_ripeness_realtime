"""Utilities for ripeness scoring, BananaID-aligned ROI preprocessing, and Vietnamese overlay rendering."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "models" / "class_config.json"


@lru_cache(maxsize=4)
def load_class_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load class names, colors, weights, and Vietnamese metadata from JSON."""
    path = Path(config_path)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    # Safe fallback identical to training notebook
    return {
        "img_size": [224, 224],
        "banana_coco_class_id": 46,
        "background_fill_rgb": [200, 200, 200],
        "class_names": ["Unripe", "Half-ripe", "Ripe", "Overripe"],
        "ripeness_weights": [0.0, 33.3333, 66.6667, 100.0],
        "classes": {
            "Unripe": {
                "vi": "Chuối xanh",
                "vi_full": "Chuối xanh (Unripe)",
                "stage": 1,
                "color_hex": "#22C55E",
                "color_bgr": [94, 197, 34],
                "desc": "Vỏ màu xanh đặc trưng, thịt quả còn cứng.",
                "tip": "Để ở nhiệt độ phòng thêm 3–5 ngày.",
                "shelf_life": "Còn 3–5 ngày mới chín đều",
            },
            "Half-ripe": {
                "vi": "Chuối đang chín",
                "vi_full": "Chuối đang chín (Half-ripe)",
                "stage": 2,
                "color_hex": "#A3E635",
                "color_bgr": [53, 230, 163],
                "desc": "Vỏ chuyển dần từ xanh sang vàng nhạt.",
                "tip": "Sẽ chín ngon sau 1–2 ngày.",
                "shelf_life": "Chín ngon sau 1–2 ngày",
            },
            "Ripe": {
                "vi": "Chuối chín",
                "vi_full": "Chuối chín (Ripe)",
                "stage": 3,
                "color_hex": "#F59E0B",
                "color_bgr": [11, 158, 245],
                "desc": "Vỏ vàng đều đẹp mắt, vị ngọt và hương thơm tối ưu.",
                "tip": "Thời điểm lý tưởng để sử dụng trực tiếp ngay.",
                "shelf_life": "Nên ăn trong 1–2 ngày",
            },
            "Overripe": {
                "vi": "Chuối quá chín",
                "vi_full": "Chuối quá chín (Overripe)",
                "stage": 4,
                "color_hex": "#A16207",
                "color_bgr": [7, 98, 161],
                "desc": "Vỏ xuất hiện nhiều đốm nâu/đen đậm, thịt quả mềm ngọt.",
                "tip": "Nên dùng ngay để làm sinh tố hoặc bánh chuối.",
                "shelf_life": "Cần dùng ngay hôm nay",
            },
        },
    }


def compute_ripeness_score(probs: Sequence[float], config: Optional[Dict[str, Any]] = None) -> float:
    """Compute continuous ripeness index in [0, 100] from 4-class softmax probabilities."""
    cfg = config or load_class_config()
    weights = np.asarray(cfg["ripeness_weights"], dtype=np.float32)
    p = np.asarray(probs, dtype=np.float32)
    p_sum = float(np.sum(p))
    if p_sum > 0:
        p = p / p_sum
    score = float(np.dot(p, weights))
    return float(np.clip(score, 0.0, 100.0))


def summarize_prediction(
    probs: Sequence[float],
    cls_conf_threshold: float = 0.50,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Convert raw probability vector into rich Vietnamese ripeness assessment."""
    cfg = config or load_class_config()
    class_names: List[str] = cfg["class_names"]
    p = np.asarray(probs, dtype=np.float32)
    p_sum = float(np.sum(p))
    if p_sum > 0:
        p = p / p_sum

    pred_idx = int(np.argmax(p))
    pred_key = class_names[pred_idx]
    confidence = float(p[pred_idx]) * 100.0
    score = compute_ripeness_score(p, cfg)
    meta = cfg["classes"][pred_key]

    return {
        "class_key": pred_key,
        "label_vi": meta["vi"],
        "label_vi_full": meta["vi_full"],
        "stage": int(meta["stage"]),
        "confidence": round(confidence, 2),
        "uncertain": confidence < (cls_conf_threshold * 100.0),
        "ripeness_score": round(score, 1),
        "color_hex": meta["color_hex"],
        "color_bgr": meta["color_bgr"],
        "desc": meta["desc"],
        "tip": meta["tip"],
        "shelf_life": meta["shelf_life"],
        "probabilities": {
            cls: round(float(p[idx]) * 100.0, 2) for idx, cls in enumerate(class_names)
        },
    }


def _rotate_image_bound(img: np.ndarray, angle_deg: float, border_value: Tuple[int, int, int] | int) -> np.ndarray:
    """Rotate image around its center by angle_deg (CCW) while expanding canvas so nothing is clipped."""
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = max(1, int(round(h * sin + w * cos)))
    new_h = max(1, int(round(h * cos + w * sin)))
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy
    interp = cv2.INTER_NEAREST if img.ndim == 2 else cv2.INTER_LINEAR
    return cv2.warpAffine(img, M, (new_w, new_h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def _compute_horizontal_alignment_angle(mask_u8: np.ndarray) -> float:
    """Return CCW rotation angle (in degrees) needed to align the mask's major axis horizontally."""
    pts = cv2.findNonZero(mask_u8)
    if pts is None or len(pts) < 20:
        return 0.0
    (_, _), (rw, rh), angle = cv2.minAreaRect(pts)
    if max(rw, rh) < 12 or min(rw, rh) < 4:
        return 0.0
    # Only orient meaningfully elongated objects (avoid spinning near-square shapes)
    if max(rw, rh) / max(1.0, min(rw, rh)) < 1.35:
        return 0.0
    rot = angle + 90.0 if rw < rh else angle
    # Normalize to (-90, 90]
    while rot > 90.0:
        rot -= 180.0
    while rot <= -90.0:
        rot += 180.0
    return float(rot)


def make_tta_views(roi_rgb_float32: np.ndarray) -> List[np.ndarray]:
    """
    Generate 3 lightweight Test-Time Augmentation views from a 224x224 RGB float32 ROI:
      1. Standard aligned view
      2. Horizontal flip (matches training RandomFlip)
      3. Slight 88% center zoom (reduces residual rim/stem/finger artifacts)
    """
    h, w = roi_rgb_float32.shape[:2]
    flipped = np.ascontiguousarray(roi_rgb_float32[:, ::-1, :])

    # 88% center crop resized bilinear back to (w, h)
    mx = max(1, int(round(w * 0.06)))
    my = max(1, int(round(h * 0.06)))
    zoom_crop = roi_rgb_float32[my : h - my, mx : w - mx]
    zoomed = cv2.resize(zoom_crop, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return [roi_rgb_float32, flipped, zoomed]


def compute_roi_quality(
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    det_conf: float = 1.0,
) -> Tuple[float, float]:
    """
    Estimate local ROI sharpness (Laplacian variance) and overall frame quality weight in [0.0, 1.0]
    for Quality-Weighted EMA (downweights blurry motion or edge-clipped frames).
    Returns:
        (quality_weight, roi_sharpness)
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(h_img - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(w_img, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(h_img, int(round(bbox_xyxy[3]))))

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, 0.0

    # Normalize crop size before Laplacian variance so sharpness is resolution-invariant
    ch, cw = crop.shape[:2]
    scale = min(1.0, 160.0 / max(1, max(ch, cw)))
    small = cv2.resize(crop, (max(16, int(cw * scale)), max(16, int(ch * scale))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Very blurry motion frame -> quality 0 (skip EMA overwrite if track already has estimate)
    if sharpness < 18.0:
        q_blur = 0.0
    else:
        q_blur = float(np.clip((sharpness - 18.0) / 72.0, 0.30, 1.0))

    # Mild penalty if banana is partially cut off by camera border
    touches_edge = (x1 <= 3) or (y1 <= 3) or (x2 >= w_img - 4) or (y2 >= h_img - 4)
    q_edge = 0.72 if touches_edge else 1.0

    q_det = float(np.clip(0.65 + 0.35 * min(1.0, float(det_conf) / 0.80), 0.50, 1.0))
    quality = float(np.clip(q_blur * q_edge * q_det, 0.0, 1.0))
    return quality, round(sharpness, 1)


def extract_banana_roi(
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    mask_binary: Optional[np.ndarray] = None,
    contour: Optional[np.ndarray] = None,
    mask_background: bool = True,
    auto_orient_horizontal: bool = True,
    bg_fill_rgb: Tuple[int, int, int] = (200, 200, 200),
    img_size: Tuple[int, int] = (224, 224),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract and normalize a banana ROI to closely match BananaID training photos:
    - Crops bounding box with slight safety margin.
    - Optionally replaces cluttered camera background with neutral light gray using YOLO-seg mask.
    - Optionally aligns tilted/vertical bananas horizontally (0 deg) via cv2.minAreaRect on mask.
    - Centers onto a 3:2 neutral light-gray canvas before bilinear resize to 224x224.

    Returns:
        (model_input_rgb_float32_224, preview_roi_bgr_uint8)
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    pad_x = int(round(bw * 0.12))
    pad_y = int(round(bh * 0.12))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w_img, x2 + pad_x)
    cy2 = min(h_img, y2 + pad_y)

    roi_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    if roi_bgr.size == 0:
        blank = np.full((img_size[1], img_size[0], 3), bg_fill_rgb, dtype=np.uint8)
        return blank.astype(np.float32), cv2.cvtColor(blank, cv2.COLOR_RGB2BGR)

    roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    mask_u8: Optional[np.ndarray] = None

    # Build local-crop mask directly from compact polygon contour (avoids full-frame allocation!)
    if contour is not None and len(contour) >= 3:
        local_poly = np.asarray(contour, dtype=np.int32).copy()
        local_poly[:, 0] -= cx1
        local_poly[:, 1] -= cy1
        mask_u8 = np.zeros(roi_rgb.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask_u8, [local_poly], 255)
        if not np.any(mask_u8):
            mask_u8 = None
    elif mask_binary is not None:
        mask_crop = mask_binary[cy1:cy2, cx1:cx2]
        if mask_crop.shape[:2] == roi_rgb.shape[:2] and np.any(mask_crop > 0):
            mask_u8 = (mask_crop > 0).astype(np.uint8) * 255

    # Apply soft background masking if segmentation mask is available
    # Wider (9x9) dilation + (7x7) feather preserves curved tips/dark peel rims against coarse 160x160 YOLO masks
    if mask_u8 is not None and mask_background:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask_dil = cv2.dilate(mask_u8, kernel, iterations=1)
        alpha = cv2.GaussianBlur(mask_dil, (7, 7), 0).astype(np.float32) / 255.0
        alpha = alpha[:, :, np.newaxis]
        bg_arr = np.full_like(roi_rgb, bg_fill_rgb, dtype=np.float32)
        roi_rgb = np.clip(roi_rgb.astype(np.float32) * alpha + bg_arr * (1.0 - alpha), 0, 255).astype(np.uint8)
        mask_u8 = mask_dil

    # Oriented horizontal alignment: rotate noticeably tilted/vertical bananas (>=15 deg) along major axis to 0 deg
    rh, rw = roi_rgb.shape[:2]
    if auto_orient_horizontal:
        if mask_u8 is not None and np.count_nonzero(mask_u8) >= 80:
            rot_angle = _compute_horizontal_alignment_angle(mask_u8)
            if abs(rot_angle) >= 15.0:
                roi_rot = _rotate_image_bound(roi_rgb, rot_angle, bg_fill_rgb)
                mask_rot = _rotate_image_bound(mask_u8, rot_angle, 0)
                pts = cv2.findNonZero(mask_rot)
                if pts is not None and len(pts) >= 20:
                    rx, ry, rbw, rbh = cv2.boundingRect(pts)
                    if rbw >= 12 and rbh >= 12:
                        roi_rgb = roi_rot[ry : ry + rbh, rx : rx + rbw]
                        rh, rw = roi_rgb.shape[:2]
        elif rh > int(rw * 1.25):
            roi_rgb = cv2.rotate(roi_rgb, cv2.ROTATE_90_CLOCKWISE)
            rh, rw = roi_rgb.shape[:2]

    # Place onto a 3:2 light-gray canvas with BananaID-aligned framing margin (1.55x matches median 0.60 width ratio)
    target_aspect = 1.5  # 384 / 256
    padded_w = int(round(rw * 1.55))
    padded_h = int(round(rh * 1.55))

    if padded_w / max(1, padded_h) < target_aspect:
        canvas_h = padded_h
        canvas_w = int(round(canvas_h * target_aspect))
    else:
        canvas_w = padded_w
        canvas_h = int(round(canvas_w / target_aspect))

    canvas_w = max(canvas_w, rw)
    canvas_h = max(canvas_h, rh)

    canvas = np.full((canvas_h, canvas_w, 3), bg_fill_rgb, dtype=np.uint8)
    offset_x = (canvas_w - rw) // 2
    offset_y = (canvas_h - rh) // 2
    canvas[offset_y : offset_y + rh, offset_x : offset_x + rw] = roi_rgb

    resized_rgb = cv2.resize(canvas, img_size, interpolation=cv2.INTER_LINEAR)
    model_input = resized_rgb.astype(np.float32)
    preview_bgr = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)
    return model_input, preview_bgr


@lru_cache(maxsize=16)
def _load_unicode_font(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a clean Windows/cross-platform TrueType font supporting full Vietnamese accents."""
    candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@lru_cache(maxsize=16)
def _load_unicode_font_bold(size: int = 18) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\tahomabd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return _load_unicode_font(size)


def _hex_to_rgb(color_hex: str) -> Tuple[int, int, int]:
    h = color_hex.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def draw_detections_bgr(
    frame_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    fps: float = 0.0,
    show_masks: bool = True,
    focus_box: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Render crisp bounding boxes, optional subtle segmentation tint, Vietnamese labels,
    ripeness percentage bar, focus viewfinder (when enabled), and FPS badge.
    """
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]

    # 1. Optional subtle segmentation overlay (fast vectorized OpenCV blend)
    if show_masks:
        for det in detections:
            contour = det.get("_contour")
            if contour is not None and len(contour) >= 3:
                color_bgr = tuple(int(c) for c in det.get("color_bgr", [11, 158, 245]))
                overlay = annotated.copy()
                cv2.fillPoly(overlay, [contour], color_bgr)
                cv2.addWeighted(overlay, 0.16, annotated, 0.84, 0, annotated)
                cv2.polylines(annotated, [contour], True, color_bgr, 1, cv2.LINE_AA)

    # 2. Switch once to Pillow for crisp anti-aliased Vietnamese Unicode text & badges
    pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img, "RGBA")

    font_scale = max(14, min(20, int(w / 46)))
    font_bold = _load_unicode_font_bold(font_scale)
    font_small = _load_unicode_font(max(12, font_scale - 3))

    # Optional dimmed surround outside Focus Box so the viewfinder stands out clearly
    if focus_box is not None and len(focus_box) == 4:
        fx1, fy1, fx2, fy2 = [int(round(v)) for v in focus_box]
        dim_layer = np.zeros((h, w, 4), dtype=np.uint8)
        dim_layer[:, :, 3] = 95
        dim_layer[max(0, fy1) : min(h, fy2), max(0, fx1) : min(w, fx2), 3] = 0
        pil_img = Image.alpha_composite(pil_img.convert("RGBA"), Image.fromarray(dim_layer, mode="RGBA")).convert("RGB")
        draw = ImageDraw.Draw(pil_img, "RGBA")

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        color_rgb = _hex_to_rgb(det.get("color_hex", "#F59E0B"))
        track_id = det.get("track_id")
        label_vi = det.get("label_vi", "Chuối")
        conf = det.get("confidence", 0.0)
        score = det.get("ripeness_score", 0.0)
        uncertain = det.get("uncertain", False)
        held = det.get("held", False)
        is_focus = det.get("focus_mode", False)

        # Bounding box with corner highlights
        box_color = (148, 163, 184) if uncertain else color_rgb
        alpha_line = 165 if held else 245
        draw.rectangle([x1, y1, x2, y2], outline=box_color + (alpha_line,), width=3)

        # Crisp corner brackets in Focus Box mode
        if is_focus:
            clen = max(18, min(36, (x2 - x1) // 6))
            for (cx, cy, dx, dy) in [
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ]:
                draw.line([(cx, cy), (cx + dx * clen, cy)], fill=(250, 204, 21, 255), width=5)
                draw.line([(cx, cy), (cx, cy + dy * clen)], fill=(250, 204, 21, 255), width=5)

        # Label pill text
        id_prefix = "🎯 Khung ngắm • " if is_focus else (f"#{track_id} " if track_id is not None else "")
        if uncertain:
            title = f"{id_prefix}Đang nhận diện ({label_vi}? {conf:.0f}%)"
        else:
            title = f"{id_prefix}{label_vi} • {conf:.0f}% | Chín: {score:.0f}%"

        text_bbox = draw.textbbox((0, 0), title, font=font_bold)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]

        pill_pad_x, pill_pad_y = 8, 5
        pill_w = tw + pill_pad_x * 2
        pill_h = th + pill_pad_y * 2

        px1 = max(2, min(x1, w - pill_w - 2))
        py1 = y1 - pill_h - 4
        if py1 < 2:
            py1 = min(h - pill_h - 2, y1 + 4)

        draw.rounded_rectangle(
            [px1, py1, px1 + pill_w, py1 + pill_h],
            radius=6,
            fill=(15, 23, 42, 215),
            outline=box_color + (240,),
            width=2,
        )
        draw.text((px1 + pill_pad_x, py1 + pill_pad_y - 1), title, font=font_bold, fill=(255, 255, 255, 255))

        # Mini ripeness progress bar along bottom edge inside box
        bar_w = max(20, x2 - x1 - 8)
        bar_x1 = x1 + 4
        bar_y1 = max(y1 + 4, y2 - 10)
        bar_y2 = y2 - 4
        if bar_y2 > bar_y1 and bar_w > 24:
            draw.rounded_rectangle([bar_x1, bar_y1, bar_x1 + bar_w, bar_y2], radius=3, fill=(15, 23, 42, 180))
            fill_w = max(4, int(round(bar_w * (score / 100.0))))
            draw.rounded_rectangle([bar_x1, bar_y1, bar_x1 + fill_w, bar_y2], radius=3, fill=box_color + (245,))

    # 3. Top-left HUD pill (FPS & count)
    count = len(detections)
    hud_text = f"FPS: {fps:.1f}  |  Phát hiện: {count} quả chuối" if count > 0 else f"FPS: {fps:.1f}  |  Đưa quả chuối vào khung hình..."
    hb = draw.textbbox((0, 0), hud_text, font=font_small)
    hw = hb[2] - hb[0] + 20
    hh = hb[3] - hb[1] + 12
    draw.rounded_rectangle([12, 12, 12 + hw, 12 + hh], radius=8, fill=(15, 23, 42, 195))
    draw.text((22, 17), hud_text, font=font_small, fill=(241, 245, 249, 255))

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
