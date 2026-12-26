"""
Hybrid HSV/CIELAB banana peel colorimeter & probabilistic calibration layer (v2).

Enhancements (zero retraining):
1. Eroded YOLO segmentation mask strips background borders & gripping fingers.
2. Specular glare removal strips glossy highlight streaks (high L/V + low S) so outdoor/lamp
   reflections don't wash out green peel tones into fake yellow.
3. Synthetic overlay filtering excludes white/black/neon video captions and clothing hues.
4. Morphological spot-vs-patch separation distinguishes fine sugar speckles (fully Ripe)
   from broad contiguous dark-brown/blackened decay patches (Overripe).
5. Smooth probabilistic fusion with MobileNetV2 + physical sanity guards.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


def _gauss(val: float, center: float, sigma: float) -> float:
    return float(np.exp(-0.5 * ((val - center) / max(1e-4, sigma)) ** 2))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def extract_peel_features(
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    mask_binary: Optional[np.ndarray] = None,
    contour: Optional[np.ndarray] = None,
) -> Optional[Dict[str, float]]:
    """Measure physical HSV/CIELAB color + spot-morphology metrics on interior banana peel pixels."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(h - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox_xyxy[3]))))

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    has_mask = False
    m_raw: Optional[np.ndarray] = None
    if contour is not None and len(contour) >= 3:
        local_poly = np.asarray(contour, dtype=np.int32).copy()
        local_poly[:, 0] -= x1
        local_poly[:, 1] -= y1
        m_raw = np.zeros(crop.shape[:2], dtype=np.uint8)
        cv2.fillPoly(m_raw, [local_poly], 255)
    elif mask_binary is not None:
        m_raw = (mask_binary[y1:y2, x1:x2] > 0).astype(np.uint8) * 255

    if m_raw is not None and np.count_nonzero(m_raw) >= 80:
        has_mask = True
        ksize = max(3, min(11, int(min(crop.shape[:2]) * 0.04) | 1))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        m_inner = cv2.erode(m_raw, kernel, iterations=1)
        mask_u8 = m_inner if np.count_nonzero(m_inner) >= 80 else m_raw
    elif m_raw is not None:
        mask_u8 = np.full(crop.shape[:2], 255, dtype=np.uint8)
    else:
        mask_u8 = np.zeros(crop.shape[:2], dtype=np.uint8)
        ch, cw = crop.shape[:2]
        cv2.ellipse(mask_u8, (cw // 2, ch // 2), (max(1, int(cw * 0.35)), max(1, int(ch * 0.35))), 0, 0, 360, 255, -1)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)

    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    L = lab[:, :, 0]
    A = lab[:, :, 1]
    B = lab[:, :, 2]

    valid = mask_u8 > 0
    # 1. Exclude synthetic captions & non-peel clothing hues
    neon_overlay = (S > 225) & (H > 45) & (V > 175)
    white_text = (S < 18) & (V > 232)
    black_stroke = (V < 16) & (S < 30)
    non_peel_hue = (H > 88) & (H < 172) & (S > 35)
    cleaned = valid & (~neon_overlay) & (~white_text) & (~black_stroke) & (~non_peel_hue)

    # 2. Specular glare removal: glossy reflection streaks on curved peel (very bright & washed out)
    # Apply only if enough non-glare peel pixels remain (protects pale peeled bananas)
    specular_glare = ((L > 218) & (S < 62)) | ((V > 234) & (S < 72))
    no_glare = cleaned & (~specular_glare)
    if np.count_nonzero(no_glare) >= max(60, int(0.35 * np.count_nonzero(cleaned))):
        valid = no_glare
    elif np.count_nonzero(cleaned) >= 60:
        valid = cleaned

    valid_count = int(np.count_nonzero(valid))
    if valid_count < 30:
        return None

    # 3. 2D Spatial Spot vs Broad Patch Morphology (inside valid peel mask)
    not_green_2d = (H < 25.5) | (A >= 123.5) | (S < 52.0)
    dark_brown_2d = valid & not_green_2d & ((L < 104) | ((L < 120) & (A > 130) & (H < 21)))
    any_brown_2d = valid & not_green_2d & ((L < 94) | ((L < 124) & (A > 129) & (H < 22)))

    # Morphological opening eliminates tiny ripe sugar freckles while preserving broad overripe patches
    patch_k = max(5, min(15, int(min(crop.shape[:2]) * 0.065) | 1))
    patch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (patch_k, patch_k))
    brown_u8 = dark_brown_2d.astype(np.uint8) * 255
    opened_patches = cv2.morphologyEx(brown_u8, cv2.MORPH_OPEN, patch_kernel)

    patch_ratio = float(np.count_nonzero(opened_patches) / float(valid_count))
    dark_brown_ratio = float(np.count_nonzero(dark_brown_2d) / float(valid_count))
    brown_ratio = float(np.count_nonzero(any_brown_2d) / float(valid_count))
    fine_spot_ratio = max(0.0, brown_ratio - patch_ratio)

    # 4. Vectorized peel color summary on valid pixels
    h_v = H[valid].astype(np.float32)
    s_v = S[valid].astype(np.float32)
    v_v = V[valid].astype(np.float32)
    L_v = L[valid].astype(np.float32)
    a_v = A[valid].astype(np.float32)
    b_v = B[valid].astype(np.float32)

    n = float(len(h_v))
    not_green_v = (h_v < 25.5) | (a_v >= 123.5) | (s_v < 52.0)
    very_dark = (L_v < 82.0) & not_green_v
    any_brown_v = ((L_v < 94.0) | ((L_v < 124.0) & (a_v > 129.0) & (h_v < 22.0))) & not_green_v

    strong_green = (~any_brown_v) & (h_v >= 31.5) & (h_v <= 86.0) & (s_v >= 28.0)
    yellow_green = (~any_brown_v) & (h_v >= 26.8) & (h_v < 31.5) & (s_v >= 28.0)
    ripe_yellow = (~any_brown_v) & (h_v >= 16.0) & (h_v < 28.5) & (s_v >= 35.0) & (v_v >= 90.0)

    return {
        "has_mask": 1.0 if has_mask else 0.0,
        "L_med": float(np.median(L_v)),
        "a_med": float(np.median(a_v)),
        "b_med": float(np.median(b_v)),
        "H_med": float(np.median(h_v)),
        "S_med": float(np.median(s_v)),
        "green_ratio": float(np.sum(strong_green) / n),
        "yg_ratio": float(np.sum(yellow_green) / n),
        "yellow_ratio": float(np.sum(ripe_yellow) / n),
        "brown_ratio": brown_ratio,
        "dark_brown_ratio": dark_brown_ratio,
        "patch_ratio": patch_ratio,
        "fine_spot_ratio": fine_spot_ratio,
        "vdark_ratio": float(np.sum(very_dark) / n),
    }


def color_prior_probabilities(feat: Dict[str, float]) -> np.ndarray:
    """
    Compute smooth 4-class ripeness probability distribution [Unripe, Half-ripe, Ripe, Overripe]
    from HSV + CIELAB peel features and spot/patch morphology.
    """
    L_med = feat["L_med"]
    a_med = feat["a_med"]
    H_med = feat["H_med"]
    green = feat["green_ratio"]
    yg = feat["yg_ratio"]
    yel = feat["yellow_ratio"]
    dark_brown = feat["dark_brown_ratio"]
    patch_ratio = feat["patch_ratio"]
    fine_spot = feat["fine_spot_ratio"]
    vdark = feat["vdark_ratio"]

    # 1. UNRIPE likelihood: clearly green hue (H >= 32) & strong green peel coverage
    s_unripe = (
        0.45 * _sigmoid((green - 0.42) * 9.0)
        + 0.35 * _sigmoid((H_med - 32.2) * 0.95)
        + 0.20 * _sigmoid((115.0 - a_med) * 0.45)
    )
    if green < 0.03 and H_med < 29.0:
        s_unripe *= 0.03
    elif yel > 0.45 and green < 0.14:
        s_unripe *= 0.07
    if dark_brown > 0.30 and green < 0.20:
        s_unripe *= 0.04

    # 2. HALF-RIPE likelihood: yellow-green transition (H ~ 26.5..32) with noticeable green hint
    hue_hr = _gauss(H_med, center=28.8, sigma=2.7)
    a_hr = _gauss(a_med, center=118.5, sigma=4.0)
    low_brown_gate = _sigmoid((0.20 - dark_brown) * 16.0)
    greenish_presence = _sigmoid((green - 0.035) * 32.0) * 0.65 + _sigmoid((H_med - 27.8) * 1.3) * 0.35
    s_half = (0.45 * hue_hr + 0.30 * a_hr + 0.25 * yg) * low_brown_gate * (0.20 + 0.80 * greenish_presence)
    if green > 0.72 and H_med > 33.5:
        s_half *= 0.22
    if dark_brown > 0.28 or vdark > 0.13:
        s_half *= 0.15

    # 3. RIPE likelihood: predominantly yellow peel (smooth yellow OR fine sugar speckles)
    hue_ripe = _gauss(H_med, center=23.0, sigma=4.6)
    yellow_body = _sigmoid((yel - 0.42) * 6.5)
    not_green_gate = _sigmoid((0.06 - green) * 35.0)
    not_black_gate = _sigmoid((0.15 - vdark) * 26.0) * _sigmoid((L_med - 114.0) * 0.08)
    # Fine freckles without large decay patches strongly reinforce fully Ripe
    speckle_bonus = 0.12 if (fine_spot > 0.06 and patch_ratio < 0.14 and yel > 0.45 and L_med >= 130.0) else 0.0
    s_ripe = ((0.40 * hue_ripe + 0.60 * yellow_body) + speckle_bonus) * not_green_gate * not_black_gate
    if green < 0.02 and yel > 0.65 and vdark < 0.06 and dark_brown < 0.20:
        s_ripe = max(s_ripe, 0.86)

    # 4. OVERRIPE likelihood: genuine broad dark-brown patches / heavy blackened degradation
    dark_signal = (
        0.38 * _sigmoid((vdark - 0.13) * 25.0)
        + 0.28 * _sigmoid((dark_brown - 0.30) * 9.0)
        + 0.20 * _sigmoid((patch_ratio - 0.18) * 14.0)
        + 0.14 * _sigmoid((124.0 - L_med) * 0.07)
    )
    if vdark > 0.26 or patch_ratio > 0.34 or (L_med < 102.0 and dark_brown > 0.48):
        s_over = max(dark_signal, 0.96)
    else:
        s_over = dark_signal * _sigmoid((0.12 - green) * 25.0)
        # Keep Overripe moderate when spots are mostly fine speckles on bright yellow peel
        if L_med >= 131.0 and yel >= 0.48 and vdark <= 0.13 and patch_ratio < 0.18 and dark_brown < 0.38:
            s_over *= 0.34

    raw = np.array([s_unripe, s_half, s_ripe, s_over], dtype=np.float32) + 1e-3
    probs = raw / float(np.sum(raw))
    return probs


def calibrate_ripeness_probs(
    cnn_probs: np.ndarray,
    frame_bgr: np.ndarray,
    bbox_xyxy: Sequence[float],
    mask_binary: Optional[np.ndarray] = None,
    contour: Optional[np.ndarray] = None,
    fusion_weight: float = 0.50,
) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    """
    Fuse MobileNetV2 softmax probabilities with HSV/CIELAB peel-color & spot-morphology probabilities.
    """
    p_cnn = np.asarray(cnn_probs, dtype=np.float32)
    p_cnn = p_cnn / max(1e-8, float(np.sum(p_cnn)))

    feat = extract_peel_features(frame_bgr, bbox_xyxy, mask_binary=mask_binary, contour=contour)
    if feat is None:
        return p_cnn, None

    p_col = color_prior_probabilities(feat)

    p_cnn_adj = p_cnn.copy()
    green = feat["green_ratio"]
    yel = feat["yellow_ratio"]
    yg = feat["yg_ratio"]
    vdark = feat["vdark_ratio"]
    dark_brown = feat["dark_brown_ratio"]
    patch_ratio = feat["patch_ratio"]
    L_med = feat["L_med"]
    H_med = feat["H_med"]

    # Guard 1: Bright yellow peel with practically ZERO green cannot be Unripe
    if green < 0.025 and H_med < 29.0 and yel > 0.55:
        p_cnn_adj[0] *= 0.04
        p_cnn_adj[2] = max(p_cnn_adj[2], 0.45)

    # Guard 2: Slightly green / yellow-green transition banana (Half-ripe) shouldn't slam to 95% Unripe
    elif green < 0.22 and (yg > 0.25 or yel > 0.20) and H_med < 29.5 and dark_brown < 0.15:
        p_cnn_adj[0] *= 0.22
        p_cnn_adj[1] = max(p_cnn_adj[1], 0.38)

    # Guard 3: Bright majority-yellow sugar-speckled Ripe banana (low broad patch area) shouldn't slam to 95% Overripe
    if L_med >= 131.0 and yel >= 0.48 and vdark <= 0.13 and patch_ratio < 0.18 and dark_brown < 0.38:
        p_cnn_adj[3] *= 0.22
        p_cnn_adj[2] = max(p_cnn_adj[2], 0.48)

    # Guard 4: Truly dark brown / heavily blackened banana is definitely Overripe
    if vdark > 0.28 or patch_ratio > 0.35 or (L_med < 100.0 and dark_brown > 0.50):
        p_cnn_adj[3] = max(p_cnn_adj[3], 0.85)
        p_cnn_adj[0] *= 0.05
        p_cnn_adj[1] *= 0.05

    p_cnn_adj /= max(1e-8, float(np.sum(p_cnn_adj)))

    w_col = float(np.clip(fusion_weight if feat["has_mask"] > 0.5 else fusion_weight * 0.72, 0.0, 0.85))
    w_cnn = 1.0 - w_col

    fused_lin = w_cnn * p_cnn_adj + w_col * p_col
    fused_geo = np.power(np.maximum(p_cnn_adj, 1e-4), w_cnn) * np.power(np.maximum(p_col, 1e-4), w_col)
    fused_geo /= max(1e-8, float(np.sum(fused_geo)))

    fused = 0.60 * fused_lin + 0.40 * fused_geo
    fused /= max(1e-8, float(np.sum(fused)))
    return fused.astype(np.float32), feat


def summarize_peel_telemetry(feat: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
    """Compact user-facing peel color breakdown for UI explainability."""
    if feat is None:
        return None
    return {
        "green_pct": round(feat["green_ratio"] * 100.0, 1),
        "yellow_pct": round((feat["yellow_ratio"] + feat["yg_ratio"]) * 100.0, 1),
        "brown_pct": round(feat["brown_ratio"] * 100.0, 1),
        "patch_pct": round(feat["patch_ratio"] * 100.0, 1),
    }
