"""
Post-training Ablation Study, YOLO11-seg Detection Recall, In-the-Wild Benchmark,
and Standardized Latency Benchmark (Mean ± Std, p95, Core vs End-to-End).

Run AFTER downloading `banana_ripeness_model.keras` and `results_for_report.zip`
from Google Colab (v2.0):
    1. Copy `banana_ripeness_model.keras` -> `models/banana_ripeness_model.keras`
       (and optionally `../web_demo/banana_ripeness_model.keras`).
    2. Extract `results_for_report.zip` -> `../ket_qua_bao_cao/`.
    3. Export ONNX:
           python -m realtime_core.export_onnx
    4. Run this script:
           python evaluate_ablation.py
    (Optional: pass `--real-world-dir path/to/labeled_real_photos` to evaluate
     Domain Shift on real-world photos structured as Unripe/Half-ripe/Ripe/Overripe.)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from realtime_core.classifier import BananaRipenessClassifier
from realtime_core.pipeline import BananaRealtimePipeline, PipelineSettings
from realtime_core.ripeness_utils import make_tta_views

CLASS_NAMES = ["Unripe", "Half-ripe", "Ripe", "Overripe"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}


def clean_camera_date_stamp(rgb_arr: np.ndarray) -> Tuple[np.ndarray, Optional[str]]:
    """Exact same surgical Telea date-stamp cleaner used in Colab training v2.0."""
    h, w = rgb_arr.shape[:2]
    r = rgb_arr[:, :, 0].astype(np.int16)
    g = rgb_arr[:, :, 1].astype(np.int16)
    b = rgb_arr[:, :, 2].astype(np.int16)
    orange = (r > 145) & (b < 110) & ((r - b) > 65) & ((r - g) > 22)

    zones = [
        ("BL_vert", int(h * 0.70), h, int(w * 0.03), int(w * 0.13)),
        ("BR_horiz", int(h * 0.87), h, int(w * 0.72), int(w * 0.96)),
    ]
    full_mask = np.zeros((h, w), dtype=np.uint8)
    hit_zone = None
    for zname, y1, y2, x1, x2 in zones:
        sub = orange[y1:y2, x1:x2]
        if int(sub.sum()) < 18:
            continue
        ys, xs = np.where(sub)
        patch = rgb_arr[y1:y2, x1:x2]
        non_orange = patch[~sub]
        if len(non_orange) < 50:
            continue
        med_rgb = np.median(non_orange, axis=0)
        if float(med_rgb.mean()) > 130.0 and float(med_rgb.max() - med_rgb.min()) < 25.0:
            by1 = max(0, y1 + int(ys.min()) - 5)
            by2 = min(h, y1 + int(ys.max()) + 6)
            bx1 = max(0, x1 + int(xs.min()) - 5)
            bx2 = min(w, x1 + int(xs.max()) + 6)
            full_mask[by1:by2, bx1:bx2] = 255
            hit_zone = zname

    if hit_zone is None:
        return rgb_arr, None
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    cleaned_bgr = cv2.inpaint(bgr, full_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB), hit_zone


def wilson_ci_95(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> Tuple[float, float]:
    n = len(y_true)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))

    y_oh = np.eye(probs.shape[1], dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs.astype(np.float64) - y_oh) ** 2, axis=1)))
    return float(ece), brier


def summarize_metrics(y_true: np.ndarray, probs: np.ndarray, varieties: Optional[List[str]] = None) -> Dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    n = len(y_true)
    correct = int(np.sum(y_true == y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    ci_lo, ci_hi = wilson_ci_95(correct, n)
    p_mac, r_mac, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    off_by_one = float(np.mean(np.abs(y_true - y_pred) <= 1))
    ece, brier = compute_ece_brier(y_true, probs)

    out: Dict[str, Any] = {
        "n_samples": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        "macro_precision": round(float(p_mac), 4),
        "macro_recall": round(float(r_mac), 4),
        "macro_f1": round(float(f1_mac), 4),
        "weighted_f1": round(f1_w, 4),
        "qwk": round(qwk, 4),
        "ordinal_mae": round(mae, 4),
        "off_by_one_accuracy": round(off_by_one, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
    }
    if varieties is not None:
        v_arr = np.asarray(varieties)
        per_var = {}
        for v in sorted(set(varieties)):
            m = v_arr == v
            per_var[v] = {
                "n": int(np.sum(m)),
                "accuracy": round(float(accuracy_score(y_true[m], y_pred[m])), 4),
                "macro_f1": round(float(f1_score(y_true[m], y_pred[m], average="macro", zero_division=0)), 4),
            }
        out["per_variety"] = per_var
    return out


def load_clean_test_images(manifest_path: Path, dataset_zip_path: Path) -> Tuple[pd.DataFrame, List[np.ndarray]]:
    """Load exact clean Test split images listed in split_manifest.csv from Banana Ripeness Dataset.zip."""
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise RuntimeError(f"Không tìm thấy dòng split=='test' trong {manifest_path}")

    images_rgb: List[np.ndarray] = []
    with zipfile.ZipFile(dataset_zip_path, "r") as zf:
        by_basename = {Path(n).name: n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png"))}
        for _, row in test_df.iterrows():
            fn = Path(str(row["filename"])).name
            if fn not in by_basename:
                raise FileNotFoundError(f"Không tìm thấy ảnh '{fn}' trong {dataset_zip_path}")
            with zf.open(by_basename[fn]) as f:
                rgb = np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("RGB"))
            rgb_clean, _ = clean_camera_date_stamp(rgb)
            images_rgb.append(rgb_clean)

    return test_df, images_rgb


def probs_from_det_dict(det: Dict[str, Any]) -> np.ndarray:
    p_dict = det["probabilities"]
    arr = np.array([float(p_dict[c]) / 100.0 for c in CLASS_NAMES], dtype=np.float32)
    s = float(np.sum(arr))
    return arr / s if s > 0 else np.full(4, 0.25, dtype=np.float32)


def run_ablation_on_bananaid(
    test_df: pd.DataFrame,
    images_rgb: List[np.ndarray],
) -> Dict[str, Any]:
    """Run 5-variant ablation study on the exact clean fruit_id Test set."""
    y_true = test_df["label_idx"].values.astype(int)
    varieties = test_df["variety"].astype(str).tolist() if "variety" in test_df.columns else None

    clf = BananaRipenessClassifier(prefer_onnx=True)
    print(f"\n[Ablation] Classifier backend: {clf.backend} | Test samples: {len(y_true)}")

    # Variant A & B: Direct ONNX raw and +3-view TTA (no YOLO)
    probs_raw: List[np.ndarray] = []
    probs_tta: List[np.ndarray] = []
    for rgb in images_rgb:
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        probs_raw.append(clf.predict_single(resized))
        views = make_tta_views(resized)
        p_v = clf.predict_batch(np.stack(views, axis=0))
        p_t = 0.45 * p_v[0] + 0.30 * p_v[1] + 0.25 * p_v[2]
        probs_tta.append(p_t / max(1e-8, float(np.sum(p_t))))

    # Variant C: YOLO11s-seg + ROI norm + TTA (Color Calibration OFF)
    pipe_no_cal = BananaRealtimePipeline(
        settings=PipelineSettings(
            detector_profile="accurate",
            detection_mode="auto",
            enhance_lighting=True,
            color_calibration=False,
            use_tta=True,
            mask_background=True,
            auto_orient_horizontal=True,
        ),
        prefer_onnx=True,
    )
    probs_yolo_tta: List[np.ndarray] = []
    yolo_detected_count = 0
    for rgb in images_rgb:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = pipe_no_cal.analyze_static_image(bgr, fallback_whole_image=True)
        if not res["meta"]["fallback_whole_image"]:
            yolo_detected_count += 1
        # Pick detection with largest bbox area (main banana)
        dets = res["meta"]["detections"]
        best_det = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
        probs_yolo_tta.append(probs_from_det_dict(best_det))

    # Variant D: Full default realtime pipeline (YOLO11s-seg + ROI + TTA + HSV/CIELAB Calibrator)
    pipe_no_cal.update_settings({"color_calibration": True})
    probs_full: List[np.ndarray] = []
    for rgb in images_rgb:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = pipe_no_cal.analyze_static_image(bgr, fallback_whole_image=True)
        dets = res["meta"]["detections"]
        best_det = max(dets, key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
        probs_full.append(probs_from_det_dict(best_det))

    # Variant E: Focus Box mode (no YOLO, direct center box 58% + TTA + Color Calibrator)
    pipe_no_cal.update_settings({"detection_mode": "focus", "color_calibration": True, "use_tta": True})
    probs_focus: List[np.ndarray] = []
    for rgb in images_rgb:
        pipe_no_cal.reset_tracking()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        res = pipe_no_cal.process_frame(bgr, draw=False, track=False)
        det = res["meta"]["detections"][0]
        probs_focus.append(probs_from_det_dict(det))

    variants = {
        "A_MobileNetV2_ONNX_Raw": summarize_metrics(y_true, np.array(probs_raw), varieties),
        "B_MobileNetV2_ONNX_TTA3": summarize_metrics(y_true, np.array(probs_tta), varieties),
        "C_YOLO11s_ROI_ONNX_TTA3_NoColorCalib": summarize_metrics(y_true, np.array(probs_yolo_tta), varieties),
        "D_FullPipeline_YOLO11s_ROI_TTA3_HSV_LAB": summarize_metrics(y_true, np.array(probs_full), varieties),
        "E_FocusBox_ONNX_TTA3_HSV_LAB": summarize_metrics(y_true, np.array(probs_focus), varieties),
    }

    yolo_recall = yolo_detected_count / max(1, len(y_true))
    ci_lo, ci_hi = wilson_ci_95(yolo_detected_count, len(y_true))
    return {
        "detector_backend": pipe_no_cal.detector.backend_label,
        "classifier_backend": clf.backend,
        "yolo11s_detection_recall": {
            "detected": yolo_detected_count,
            "total": int(len(y_true)),
            "recall": round(yolo_recall, 4),
            "wilson_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
        },
        "variants": variants,
    }


def evaluate_real_world_folder(real_dir: Path) -> Optional[Dict[str, Any]]:
    """Optional In-the-Wild Domain Shift benchmark on user-captured labeled photos."""
    if not real_dir.exists():
        return None
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    samples: List[Tuple[Path, int]] = []
    for cls_name in CLASS_NAMES:
        for cand_name in (cls_name, cls_name.replace("-", "_"), cls_name.lower()):
            cdir = real_dir / cand_name
            if cdir.is_dir():
                for fp in sorted(p for p in cdir.rglob("*") if p.is_file() and p.suffix.lower() in exts):
                    samples.append((fp, CLASS_TO_IDX[cls_name]))
                break
    if not samples:
        return None

    pipe = BananaRealtimePipeline(settings=PipelineSettings(), prefer_onnx=True)
    y_true = np.array([s[1] for s in samples], dtype=int)
    probs_no_cal, probs_full = [], []
    det_hits = 0

    for fp, _ in samples:
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(fp)).convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        pipe.update_settings({"color_calibration": False})
        r0 = pipe.analyze_static_image(bgr, fallback_whole_image=True)
        if not r0["meta"]["fallback_whole_image"]:
            det_hits += 1
        d0 = max(r0["meta"]["detections"], key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
        probs_no_cal.append(probs_from_det_dict(d0))

        pipe.update_settings({"color_calibration": True})
        r1 = pipe.analyze_static_image(bgr, fallback_whole_image=True)
        d1 = max(r1["meta"]["detections"], key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]))
        probs_full.append(probs_from_det_dict(d1))

    return {
        "source_dir": str(real_dir),
        "n_samples": len(samples),
        "yolo_detection_recall": round(det_hits / len(samples), 4),
        "without_color_calibration": summarize_metrics(y_true, np.array(probs_no_cal)),
        "full_pipeline_with_color_calibration": summarize_metrics(y_true, np.array(probs_full)),
    }


def _stats_ms(arr_ms: List[float]) -> Dict[str, float]:
    a = np.asarray(arr_ms, dtype=np.float64)
    mean = float(np.mean(a))
    return {
        "mean_ms": round(mean, 2),
        "std_ms": round(float(np.std(a)), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
        "fps_from_mean": round(1000.0 / max(mean, 1e-3), 1),
    }


def run_latency_benchmark(images_rgb: List[np.ndarray], n_warmup: int = 10, n_runs: int = 60) -> Dict[str, Any]:
    """
    Standardized latency benchmark (640x480 WebSocket frame):
    - Explicitly specifies banana count (1 banana vs 4 bananas)
    - Reports Mean ± Std, p50, p95 latency
    - Separates core `process_frame(draw=False)` from end-to-end `draw=True + JPEG encode`
    """
    # Build reproducible 640x480 scenes containing exactly 1 banana and 4 bananas
    single_bgr = cv2.resize(cv2.cvtColor(images_rgb[0], cv2.COLOR_RGB2BGR), (640, 480), interpolation=cv2.INTER_LINEAR)
    tiles = [
        cv2.resize(cv2.cvtColor(images_rgb[i % len(images_rgb)], cv2.COLOR_RGB2BGR), (320, 240))
        for i in (0, len(images_rgb) // 3, (2 * len(images_rgb)) // 3, len(images_rgb) - 1)
    ]
    quad_bgr = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])

    results: Dict[str, Any] = {
        "frame_resolution": "640x480",
        "warmup_frames": n_warmup,
        "measured_frames": n_runs,
    }

    # 1. Classifier ONNX GPU vs CPU standalone
    import onnxruntime as ort

    onnx_path = PROJECT_ROOT / "models" / "banana_ripeness.onnx"
    dummy_b1 = np.random.uniform(0, 255, size=(1, 224, 224, 3)).astype(np.float32)
    dummy_b3 = np.random.uniform(0, 255, size=(3, 224, 224, 3)).astype(np.float32)

    clf_gpu = BananaRipenessClassifier(prefer_onnx=True)
    for _ in range(n_warmup):
        clf_gpu.predict_batch(dummy_b1)
    t_b1, t_b3 = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        clf_gpu.predict_batch(dummy_b1)
        t_b1.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        clf_gpu.predict_batch(dummy_b3)
        t_b3.append((time.perf_counter() - t0) * 1000.0)
    results["classifier_primary_batch1"] = {"backend": clf_gpu.backend, **_stats_ms(t_b1)}
    results["classifier_primary_batch3_tta"] = {"backend": clf_gpu.backend, **_stats_ms(t_b3)}

    cpu_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = cpu_sess.get_inputs()[0].name
    for _ in range(5):
        cpu_sess.run(None, {in_name: dummy_b1})
    t_cpu = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        cpu_sess.run(None, {in_name: dummy_b1})
        t_cpu.append((time.perf_counter() - t0) * 1000.0)
    results["classifier_cpu_batch1"] = {"backend": "ONNX Runtime (CPU)", **_stats_ms(t_cpu)}

    # 2. Full pipeline modes
    pipe = BananaRealtimePipeline(settings=PipelineSettings(detector_profile="accurate"), prefer_onnx=True)
    results["hardware"] = pipe.get_system_info()["gpu"]

    def bench_mode(label: str, frame: np.ndarray, settings_update: Dict[str, Any], draw: bool, encode_jpg: bool) -> Dict[str, Any]:
        pipe.update_settings(settings_update)
        pipe.reset_tracking()
        for _ in range(n_warmup):
            pipe.process_frame(frame, draw=draw, track=True)

        tot_ms, det_ms, cls_ms, enc_ms = [], [], [], []
        detected_counts = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            out = pipe.process_frame(frame, draw=draw, track=True)
            t1 = time.perf_counter()
            if encode_jpg:
                cv2.imencode(".jpg", out["annotated_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                t2 = time.perf_counter()
                enc_ms.append((t2 - t1) * 1000.0)
                tot_ms.append((t2 - t0) * 1000.0)
            else:
                tot_ms.append((t1 - t0) * 1000.0)
            det_ms.append(float(out["meta"]["latency_ms"]["detect"]))
            cls_ms.append(float(out["meta"]["latency_ms"]["classify"]))
            detected_counts.append(int(out["meta"]["summary"]["total_bananas"]))

        entry: Dict[str, Any] = {
            "label": label,
            "avg_bananas_detected": round(float(np.mean(detected_counts)), 2),
            "detect": _stats_ms(det_ms),
            "classify": _stats_ms(cls_ms),
            "total": _stats_ms(tot_ms),
        }
        if encode_jpg:
            entry["jpeg_encode"] = _stats_ms(enc_ms)
        return entry

    results["auto_yolo11s_1banana_core"] = bench_mode(
        "YOLO11s-seg 640px (1 quả, lõi draw=False)",
        single_bgr,
        {"detector_profile": "accurate", "detection_mode": "auto", "classify_interval": 3},
        draw=False,
        encode_jpg=False,
    )
    results["auto_yolo11s_1banana_e2e"] = bench_mode(
        "YOLO11s-seg 640px (1 quả, đầu-cuối draw=True + JPEG)",
        single_bgr,
        {"detector_profile": "accurate", "detection_mode": "auto", "classify_interval": 3},
        draw=True,
        encode_jpg=True,
    )
    results["auto_yolo11n_1banana_core"] = bench_mode(
        "YOLO11n-seg 480px (1 quả, lõi draw=False)",
        single_bgr,
        {"detector_profile": "fast", "detection_mode": "auto", "classify_interval": 3},
        draw=False,
        encode_jpg=False,
    )
    results["auto_yolo11s_4bananas_core"] = bench_mode(
        "YOLO11s-seg 640px (4 quả cùng lúc, lõi draw=False)",
        quad_bgr,
        {"detector_profile": "accurate", "detection_mode": "auto", "classify_interval": 3},
        draw=False,
        encode_jpg=False,
    )
    results["focus_box_1banana_core"] = bench_mode(
        "Focus Box (bỏ qua YOLO, lõi draw=False)",
        single_bgr,
        {"detection_mode": "focus"},
        draw=False,
        encode_jpg=False,
    )
    return results


def plot_ablation_chart(ablation_res: Dict[str, Any], out_png: Path) -> None:
    labels_pretty = {
        "A_MobileNetV2_ONNX_Raw": "A. MobileNetV2\nONNX thuần",
        "B_MobileNetV2_ONNX_TTA3": "B. + TTA\n(3 góc nhìn)",
        "C_YOLO11s_ROI_ONNX_TTA3_NoColorCalib": "C. + YOLO11s-seg\n& ROI nền xám",
        "D_FullPipeline_YOLO11s_ROI_TTA3_HSV_LAB": "D. Full Pipeline\n(+ HSV/CIELAB)",
        "E_FocusBox_ONNX_TTA3_HSV_LAB": "E. Chế độ\nFocus Box",
    }
    keys = list(labels_pretty.keys())
    accs = [ablation_res["variants"][k]["accuracy"] * 100.0 for k in keys]
    f1s = [ablation_res["variants"][k]["macro_f1"] * 100.0 for k in keys]
    qwks = [ablation_res["variants"][k]["qwk"] * 100.0 for k in keys]

    x = np.arange(len(keys))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - w, accs, w, label="Accuracy (%)", color="#2563EB", edgecolor="black")
    b2 = ax.bar(x, f1s, w, label="Macro-F1 (%)", color="#10B981", edgecolor="black")
    b3 = ax.bar(x + w, qwks, w, label="QWK (×100)", color="#F59E0B", edgecolor="black")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([labels_pretty[k] for k in keys], fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Chỉ số đánh giá (%)")
    ax.set_title("Nghiên cứu cắt bỏ (Ablation Study) trên tập Test độc lập theo fruit_id", fontsize=12.5, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ablation Study & Standardized Latency Benchmark.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=WORKSPACE_ROOT / "ket_qua_bao_cao" / "split_manifest.csv",
        help="Path to split_manifest.csv exported by Colab v2.0",
    )
    parser.add_argument(
        "--dataset-zip",
        type=Path,
        default=WORKSPACE_ROOT / "Banana Ripeness Dataset.zip",
        help="Path to original Banana Ripeness Dataset.zip",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WORKSPACE_ROOT / "ket_qua_bao_cao",
        help="Output directory for JSON/CSV/PNG results",
    )
    parser.add_argument(
        "--real-world-dir",
        type=Path,
        default=WORKSPACE_ROOT / "real_world_test",
        help="Optional folder containing labeled real-world photos (Unripe/Half-ripe/Ripe/Overripe)",
    )
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip latency benchmark")
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {args.manifest}.\n"
            "Hãy chạy sổ tay Colab v2.0, giải nén results_for_report.zip vào thư mục ket_qua_bao_cao/ trước."
        )
    if not args.dataset_zip.exists():
        raise FileNotFoundError(f"Không tìm thấy {args.dataset_zip}.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_df, images_rgb = load_clean_test_images(args.manifest, args.dataset_zip)

    # 1. Ablation Study
    ablation_res = run_ablation_on_bananaid(test_df, images_rgb)

    # 2. Optional Real-World Domain Shift Benchmark
    real_res = evaluate_real_world_folder(args.real_world_dir)
    if real_res is not None:
        ablation_res["real_world_benchmark"] = real_res

    with (args.out_dir / "ablation_results.json").open("w", encoding="utf-8") as f:
        json.dump(ablation_res, f, ensure_ascii=False, indent=2)

    # Export clean CSV summary table
    rows = []
    for vname, m in ablation_res["variants"].items():
        rows.append({
            "Variant": vname,
            "Accuracy (%)": round(m["accuracy"] * 100.0, 2),
            "95% CI Low (%)": round(m["wilson_ci_95"][0] * 100.0, 2),
            "95% CI High (%)": round(m["wilson_ci_95"][1] * 100.0, 2),
            "Macro-F1 (%)": round(m["macro_f1"] * 100.0, 2),
            "QWK": m["qwk"],
            "MAE": m["ordinal_mae"],
            "Off-by-1 (%)": round(m["off_by_one_accuracy"] * 100.0, 2),
            "ECE": m["ece"],
            "Brier": m["brier_score"],
            "Ambon Acc (%)": round(m["per_variety"]["Ambon"]["accuracy"] * 100.0, 2) if "per_variety" in m and "Ambon" in m["per_variety"] else None,
        })
    df_abl = pd.DataFrame(rows)
    df_abl.to_csv(args.out_dir / "ablation_table.csv", index=False, encoding="utf-8-sig")
    plot_ablation_chart(ablation_res, args.out_dir / "ablation_comparison.png")

    print("\n================ KẾT QUẢ ABLATION STUDY ================")
    print(f"YOLO11s-seg Detection Recall: {ablation_res['yolo11s_detection_recall']}")
    print(df_abl.to_string(index=False))

    # 3. Latency Benchmark
    if not args.skip_benchmark:
        bench_res = run_latency_benchmark(images_rgb)
        with (args.out_dir / "benchmark_results.json").open("w", encoding="utf-8") as f:
            json.dump(bench_res, f, ensure_ascii=False, indent=2)
        print("\n================ KẾT QUẢ BENCHMARK ĐỘ TRỄ (640x480) ================")
        for k in (
            "classifier_primary_batch1",
            "classifier_primary_batch3_tta",
            "classifier_cpu_batch1",
            "auto_yolo11s_1banana_core",
            "auto_yolo11s_1banana_e2e",
            "auto_yolo11n_1banana_core",
            "auto_yolo11s_4bananas_core",
            "focus_box_1banana_core",
        ):
            v = bench_res[k]
            if "total" in v:
                t = v["total"]
                print(
                    f"  {v['label']:52s} | Mean={t['mean_ms']:5.2f}±{t['std_ms']:4.2f} ms | "
                    f"p95={t['p95_ms']:5.2f} ms | FPS={t['fps_from_mean']:5.1f} | Det={v['detect']['mean_ms']:5.1f} | Cls={v['classify']['mean_ms']:5.1f}"
                )
            else:
                print(f"  {k:52s} | Mean={v['mean_ms']:5.2f}±{v['std_ms']:4.2f} ms | p95={v['p95_ms']:5.2f} ms | FPS={v['fps_from_mean']:5.1f}")

    print(f"\n[XONG] Đã lưu toàn bộ kết quả tại: {args.out_dir}")


if __name__ == "__main__":
    main()
