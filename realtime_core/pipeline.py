"""End-to-end real-time banana ripeness detection & classification pipeline."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .classifier import BananaRipenessClassifier
from .color_calibrator import calibrate_ripeness_probs, summarize_peel_telemetry
from .detector import BananaDetector, DetectedBanana
from .gpu_runtime import setup_gpu_runtime
from .image_enhance import (
    analyze_lighting,
    enhance_for_classification,
    enhance_for_detection,
)
from .ripeness_utils import (
    PROJECT_ROOT,
    compute_roi_quality,
    draw_detections_bgr,
    extract_banana_roi,
    load_class_config,
    make_tta_views,
    summarize_prediction,
)
from .tracker_smoother import RipenessTrackerSmoother

logger = logging.getLogger(__name__)


@dataclass
class PipelineSettings:
    det_conf: float = 0.20
    cls_conf: float = 0.48
    detector_profile: str = "accurate"  # "accurate" (YOLO11s-seg 480px) | "fast" (YOLO11n-seg 480px)
    detection_mode: str = "auto"  # "auto" (YOLO) | "focus" (Direct center viewfinder box)
    focus_box_ratio: float = 0.58
    enhance_lighting: bool = True
    color_calibration: bool = True
    use_tta: bool = True
    mask_background: bool = True
    auto_orient_horizontal: bool = True
    show_masks: bool = True
    classify_interval: int = 3
    ema_alpha: float = 0.32
    hold_missing_seconds: float = 0.45


class BananaRealtimePipeline:
    """
    Combines low-light/sharpness enhancement + YOLO11s/n-seg banana localization +
    BananaID background normalization + MobileNetV2 ONNX ripeness classification +
    ByteTrack/EMA/Persistence smoothing + optional Direct Focus Box mode for bunches/dark scenes.
    """

    def __init__(
        self,
        settings: Optional[PipelineSettings] = None,
        prefer_onnx: bool = True,
    ) -> None:
        self.config = load_class_config()
        self.settings = settings or PipelineSettings()
        self._lock = threading.Lock()
        self.gpu_info = setup_gpu_runtime()

        self._detectors: Dict[str, BananaDetector] = {}
        primary_det = BananaDetector(
            profile=self.settings.detector_profile,
            conf_threshold=self.settings.det_conf,
            use_tracking=True,
        )
        # Sync setting if fallback occurred
        self.settings.detector_profile = primary_det.profile
        self._detectors[primary_det.profile] = primary_det
        self.detector = primary_det

        self.classifier = BananaRipenessClassifier(prefer_onnx=prefer_onnx)
        self.smoother = RipenessTrackerSmoother(
            ema_alpha=self.settings.ema_alpha,
            classify_interval=self.settings.classify_interval,
            hold_missing_seconds=self.settings.hold_missing_seconds,
        )

        self._fps_ema: float = 0.0
        self._last_frame_ts: Optional[float] = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_annotated_frame: Optional[np.ndarray] = None
        self._last_rois: List[Dict[str, Any]] = []
        self._last_result_meta: Dict[str, Any] = {}

    def _switch_detector_profile(self, profile: str) -> None:
        if profile not in ("accurate", "fast"):
            return
        if profile not in self._detectors:
            det = BananaDetector(
                profile=profile,
                conf_threshold=self.settings.det_conf,
                use_tracking=True,
            )
            self._detectors[det.profile] = det
            self.detector = det
            self.settings.detector_profile = det.profile
        else:
            self.detector = self._detectors[profile]
            self.detector.conf_threshold = self.settings.det_conf
            self.settings.detector_profile = profile
        self.smoother.reset()
        self.detector.reset_tracker()

    def get_system_info(self) -> Dict[str, Any]:
        return {
            "detector_backend": self.detector.backend_label,
            "detector_profile": self.settings.detector_profile,
            "has_segmentation": self.detector.has_segmentation,
            "classifier_backend": self.classifier.backend,
            "gpu": {
                "active": bool(self.detector.use_gpu_cuda or self.classifier.using_gpu),
                "detector_gpu": bool(self.detector.use_gpu_cuda),
                "classifier_gpu": bool(self.classifier.using_gpu),
                "device_name": self.gpu_info.get("device_name", "CPU"),
                "vram_mb": self.gpu_info.get("vram_mb"),
                "provider": self.gpu_info.get("provider", "CPUExecutionProvider"),
            },
            "class_names": self.config["class_names"],
            "classes": self.config["classes"],
            "settings": self.get_settings(),
        }

    def get_settings(self) -> Dict[str, Any]:
        return {
            "det_conf": self.settings.det_conf,
            "cls_conf": self.settings.cls_conf,
            "detector_profile": self.settings.detector_profile,
            "detection_mode": self.settings.detection_mode,
            "focus_box_ratio": self.settings.focus_box_ratio,
            "enhance_lighting": self.settings.enhance_lighting,
            "color_calibration": self.settings.color_calibration,
            "use_tta": self.settings.use_tta,
            "mask_background": self.settings.mask_background,
            "auto_orient_horizontal": self.settings.auto_orient_horizontal,
            "show_masks": self.settings.show_masks,
            "classify_interval": self.settings.classify_interval,
            "ema_alpha": self.settings.ema_alpha,
            "hold_missing_seconds": self.settings.hold_missing_seconds,
        }

    def update_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "detector_profile" in updates:
                new_prof = str(updates["detector_profile"])
                if new_prof in ("accurate", "fast") and new_prof != self.settings.detector_profile:
                    self._switch_detector_profile(new_prof)
            if "detection_mode" in updates:
                new_mode = str(updates["detection_mode"])
                if new_mode in ("auto", "focus") and new_mode != self.settings.detection_mode:
                    self.settings.detection_mode = new_mode
                    self.smoother.reset()
                    self.detector.reset_tracker()
            if "focus_box_ratio" in updates:
                self.settings.focus_box_ratio = float(np.clip(float(updates["focus_box_ratio"]), 0.35, 0.85))
            if "det_conf" in updates:
                self.settings.det_conf = float(np.clip(float(updates["det_conf"]), 0.10, 0.85))
                self.detector.conf_threshold = self.settings.det_conf
            if "cls_conf" in updates:
                self.settings.cls_conf = float(np.clip(float(updates["cls_conf"]), 0.25, 0.95))
            if "enhance_lighting" in updates:
                self.settings.enhance_lighting = bool(updates["enhance_lighting"])
            if "color_calibration" in updates:
                self.settings.color_calibration = bool(updates["color_calibration"])
            if "use_tta" in updates:
                self.settings.use_tta = bool(updates["use_tta"])
            if "mask_background" in updates:
                self.settings.mask_background = bool(updates["mask_background"])
            if "auto_orient_horizontal" in updates:
                self.settings.auto_orient_horizontal = bool(updates["auto_orient_horizontal"])
            if "show_masks" in updates:
                self.settings.show_masks = bool(updates["show_masks"])
            if "classify_interval" in updates:
                val = int(np.clip(int(updates["classify_interval"]), 1, 10))
                self.settings.classify_interval = val
                self.smoother.classify_interval = val
            if "ema_alpha" in updates:
                val = float(np.clip(float(updates["ema_alpha"]), 0.10, 1.0))
                self.settings.ema_alpha = val
                self.smoother.ema_alpha = val
            if "hold_missing_seconds" in updates:
                val = float(np.clip(float(updates["hold_missing_seconds"]), 0.0, 1.5))
                self.settings.hold_missing_seconds = val
                self.smoother.hold_missing_seconds = val
            return self.get_settings()

    def reset_tracking(self) -> None:
        with self._lock:
            self.smoother.reset()
            self.detector.reset_tracker()
            self._fps_ema = 0.0
            self._last_frame_ts = None

    def _build_summary(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        counts = {cls: 0 for cls in self.config["class_names"]}
        scores: List[float] = []
        for d in detections:
            key = d["class_key"]
            if key in counts:
                counts[key] += 1
            scores.append(float(d["ripeness_score"]))

        return {
            "total_bananas": len(detections),
            "counts": counts,
            "avg_ripeness_score": round(float(np.mean(scores)), 1) if scores else None,
        }

    def _apply_stable_class(self, pred: Dict[str, Any], smoothed_probs: np.ndarray, stable_idx: int) -> Dict[str, Any]:
        stable_key = self.config["class_names"][stable_idx]
        if stable_key != pred["class_key"]:
            meta = self.config["classes"][stable_key]
            pred["class_key"] = stable_key
            pred["label_vi"] = meta["vi"]
            pred["label_vi_full"] = meta["vi_full"]
            pred["stage"] = int(meta["stage"])
            pred["confidence"] = round(float(smoothed_probs[stable_idx]) * 100.0, 2)
            pred["color_hex"] = meta["color_hex"]
            pred["color_bgr"] = meta["color_bgr"]
            pred["desc"] = meta["desc"]
            pred["tip"] = meta["tip"]
            pred["shelf_life"] = meta["shelf_life"]
        return pred

    def _predict_rois_with_tta(self, rois: List[np.ndarray]) -> np.ndarray:
        """
        Classify a list of 224x224 RGB float32 ROIs in a single ONNX batch.
        Smart TTA:
        - On GPU: always runs full 3-view TTA (costs ~2 ms extra on RTX 3050).
        - On CPU: uses 3-view TTA for 1-2 bananas; automatically drops to 1-view when >=3 bananas
          appear simultaneously so CPU latency doesn't spike on 12-image batches.
        """
        if not rois:
            return np.zeros((0, 4), dtype=np.float32)

        run_tta = self.settings.use_tta and (self.classifier.using_gpu or len(rois) <= 2)
        if not run_tta:
            return self.classifier.predict_batch(np.stack(rois, axis=0))

        all_views: List[np.ndarray] = []
        for roi in rois:
            all_views.extend(make_tta_views(roi))

        probs_all = self.classifier.predict_batch(np.stack(all_views, axis=0))
        weights = np.array([0.45, 0.30, 0.25], dtype=np.float32)
        grouped = probs_all.reshape(len(rois), 3, -1)
        blended = np.tensordot(grouped, weights, axes=([1], [0]))
        row_sums = np.sum(blended, axis=-1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        return (blended / row_sums).astype(np.float32)

    def _process_focus_box_unlocked(
        self,
        frame_bgr: np.ndarray,
        cls_frame: np.ndarray,
        lighting: Dict[str, Any],
        draw: bool,
        t_start: float,
    ) -> Dict[str, Any]:
        """Direct Focus Box mode: classifies the centered viewfinder box at high speed (~30 FPS)."""
        h, w = frame_bgr.shape[:2]
        ratio = self.settings.focus_box_ratio
        box_w = int(round(w * ratio))
        box_h = int(round(h * min(0.85, ratio * 1.05)))
        x1 = (w - box_w) // 2
        y1 = (h - box_h) // 2
        x2 = x1 + box_w
        y2 = y1 + box_h
        focus_bbox = [float(x1), float(y1), float(x2), float(y2)]

        img_size = tuple(int(v) for v in self.config.get("img_size", [224, 224]))

        t_cls0 = time.perf_counter()
        self.smoother.step_frame()
        tids = self.smoother.assign_track_ids([focus_bbox], external_ids=[1], det_confs=[1.0])
        tid = tids[0]

        crop_bgr = cls_frame[y1:y2, x1:x2]
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(crop_rgb, img_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)

        q_weight, _ = compute_roi_quality(cls_frame, focus_bbox, det_conf=1.0)
        raw_probs = self._predict_rois_with_tta([resized])[0]
        peel_stats = None
        if self.settings.color_calibration:
            raw_probs, feat = calibrate_ripeness_probs(raw_probs, cls_frame, focus_bbox, mask_binary=None)
            peel_stats = summarize_peel_telemetry(feat)
        smoothed_probs, stable_idx = self.smoother.update_probs(
            tid, raw_probs, quality_weight=max(0.25, q_weight), peel_stats=peel_stats
        )
        cls_ms = (time.perf_counter() - t_cls0) * 1000.0

        pred = summarize_prediction(smoothed_probs, cls_conf_threshold=self.settings.cls_conf, config=self.config)
        pred = self._apply_stable_class(pred, smoothed_probs, stable_idx)

        det_public: Dict[str, Any] = {
            "track_id": 1,
            "bbox": [round(v, 1) for v in focus_bbox],
            "det_conf": 100.0,
            "held": False,
            "focus_mode": True,
            **({"peel_stats": peel_stats} if peel_stats else {}),
            **pred,
        }
        detections_public = [det_public]

        total_ms = (time.perf_counter() - t_start) * 1000.0
        fps_display = self._fps_ema if self._fps_ema > 0 else (1000.0 / max(total_ms, 1.0))

        annotated = (
            draw_detections_bgr(
                frame_bgr,
                [dict(det_public)],
                fps=fps_display,
                show_masks=False,
                focus_box=focus_bbox,
            )
            if draw
            else frame_bgr
        )

        meta_result = {
            "timestamp": time.time(),
            "fps": round(fps_display, 1),
            "detection_mode": "focus",
            "focus_box": [round(v, 1) for v in focus_bbox],
            "lighting": lighting,
            "detector_backend": "Khung ngắm trực tiếp (Focus Box)",
            "latency_ms": {
                "detect": 0.0,
                "classify": round(cls_ms, 1),
                "total": round(total_ms, 1),
            },
            "frame_size": [int(w), int(h)],
            "detections": detections_public,
            "summary": self._build_summary(detections_public),
        }

        self._last_raw_frame = frame_bgr.copy()
        self._last_annotated_frame = annotated.copy()
        self._last_rois = [
            {
                "track_id": 1,
                "class_key": pred["class_key"],
                "confidence": pred["confidence"],
                "ripeness_score": pred["ripeness_score"],
                "bbox": focus_bbox,
                "roi_normalized_bgr": cv2.resize(crop_bgr, img_size),
            }
        ]
        self._last_result_meta = meta_result
        return {"meta": meta_result, "annotated_bgr": annotated}

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        draw: bool = True,
        track: bool = True,
    ) -> Dict[str, Any]:
        """Process one live camera frame (thread-safe) and return detections + annotated frame."""
        t_start = time.perf_counter()
        bg_fill = tuple(int(c) for c in self.config.get("background_fill_rgb", [200, 200, 200]))
        img_size = tuple(int(v) for v in self.config.get("img_size", [224, 224]))

        with self._lock:
            now = time.perf_counter()
            if self._last_frame_ts is not None:
                dt = max(1e-4, now - self._last_frame_ts)
                inst_fps = 1.0 / dt
                self._fps_ema = inst_fps if self._fps_ema <= 0 else (0.20 * inst_fps + 0.80 * self._fps_ema)
            self._last_frame_ts = now

            # Analyze lighting & apply separate enhancement profiles for detector vs classifier
            lighting = analyze_lighting(frame_bgr)
            if self.settings.enhance_lighting:
                det_frame, lighting = enhance_for_detection(frame_bgr, lighting)
                cls_frame = enhance_for_classification(frame_bgr, lighting, enable_white_balance=True)
            else:
                det_frame = frame_bgr
                cls_frame = frame_bgr

            # Direct Focus Box mode (bypasses YOLO COCO for huge bunches or extreme low light)
            if self.settings.detection_mode == "focus":
                return self._process_focus_box_unlocked(frame_bgr, cls_frame, lighting, draw, t_start)

            if track:
                self.smoother.step_frame()

            # 1. Detect bananas & banana bunches on light/contrast-enhanced frame
            t_det0 = time.perf_counter()
            need_masks = self.settings.mask_background or self.settings.show_masks
            raw_dets: List[DetectedBanana] = self.detector.detect(
                det_frame,
                conf_threshold=self.settings.det_conf,
                track=track,
                extract_masks=need_masks,
            )
            det_ms = (time.perf_counter() - t_det0) * 1000.0

            # 2. Assign stable track IDs
            if track and raw_dets:
                bboxes = [d.bbox for d in raw_dets]
                ext_ids = [d.track_id for d in raw_dets]
                det_confs = [d.det_conf for d in raw_dets]
                track_ids = self.smoother.assign_track_ids(bboxes, ext_ids, det_confs)
            else:
                track_ids = [i + 1 for i in range(len(raw_dets))]

            # 3. Extract ROIs from color-safe cls_frame, gate severely blurred frames, and batch-classify (with TTA)
            t_cls0 = time.perf_counter()
            rois_to_run: List[np.ndarray] = []
            roi_indices: List[int] = []
            roi_qualities: Dict[int, float] = {}
            preview_rois: Dict[int, np.ndarray] = {}

            for idx, (det, tid) in enumerate(zip(raw_dets, track_ids)):
                need_cls = (not track) or self.smoother.needs_classification(tid)
                if need_cls:
                    q_weight, _ = compute_roi_quality(cls_frame, det.bbox, det.det_conf)
                    # Motion-blur gate: if frame is severely blurred and track already has valid estimate, skip re-eval
                    if track and q_weight <= 0.05 and self.smoother.get_cached_probs(tid) is not None:
                        continue
                    model_in, preview_bgr = extract_banana_roi(
                        frame_bgr=cls_frame,
                        bbox_xyxy=det.bbox,
                        mask_binary=det.mask_binary,
                        contour=det.contour,
                        mask_background=self.settings.mask_background,
                        auto_orient_horizontal=self.settings.auto_orient_horizontal,
                        bg_fill_rgb=bg_fill,
                        img_size=img_size,
                    )
                    rois_to_run.append(model_in)
                    roi_indices.append(idx)
                    roi_qualities[idx] = q_weight
                    preview_rois[idx] = preview_bgr

            batch_probs_map: Dict[int, np.ndarray] = {}
            batch_peel_map: Dict[int, Optional[Dict[str, float]]] = {}
            if rois_to_run:
                probs_batch = self._predict_rois_with_tta(rois_to_run)
                for local_i, det_idx in enumerate(roi_indices):
                    p_raw = probs_batch[local_i]
                    peel_stats = None
                    if self.settings.color_calibration:
                        det_obj = raw_dets[det_idx]
                        p_raw, feat = calibrate_ripeness_probs(
                            p_raw,
                            cls_frame,
                            det_obj.bbox,
                            mask_binary=det_obj.mask_binary,
                            contour=det_obj.contour,
                        )
                        peel_stats = summarize_peel_telemetry(feat)
                    batch_probs_map[det_idx] = p_raw
                    batch_peel_map[det_idx] = peel_stats
            cls_ms = (time.perf_counter() - t_cls0) * 1000.0

            # 4. Assemble smoothed detection results (active + temporarily held tracks)
            detections_for_draw: List[Dict[str, Any]] = []
            detections_public: List[Dict[str, Any]] = []
            saved_rois_cache: List[Dict[str, Any]] = []

            for idx, (det, tid) in enumerate(zip(raw_dets, track_ids)):
                peel_stats: Optional[Dict[str, float]] = None
                if idx in batch_probs_map:
                    peel_stats = batch_peel_map.get(idx)
                    if track:
                        smoothed_probs, stable_idx = self.smoother.update_probs(
                            tid,
                            batch_probs_map[idx],
                            quality_weight=roi_qualities.get(idx, 1.0),
                            peel_stats=peel_stats,
                        )
                    else:
                        smoothed_probs = batch_probs_map[idx]
                        stable_idx = int(np.argmax(smoothed_probs))
                else:
                    cached = self.smoother.get_cached_probs(tid)
                    if cached is not None:
                        smoothed_probs, stable_idx = cached
                        peel_stats = self.smoother.get_cached_peel_stats(tid)
                    else:
                        continue

                pred = summarize_prediction(
                    smoothed_probs,
                    cls_conf_threshold=self.settings.cls_conf,
                    config=self.config,
                )
                pred = self._apply_stable_class(pred, smoothed_probs, stable_idx)

                contour_pts: Optional[List[List[int]]] = None
                if self.settings.show_masks and det.contour is not None and len(det.contour) >= 3:
                    peri = cv2.arcLength(det.contour, True)
                    approx = cv2.approxPolyDP(det.contour, max(2.0, 0.012 * peri), True)
                    contour_pts = approx.reshape(-1, 2).astype(int).tolist()

                item_public: Dict[str, Any] = {
                    "track_id": tid if track else idx + 1,
                    "bbox": [round(v, 1) for v in det.bbox],
                    "det_conf": round(det.det_conf * 100.0, 1),
                    "held": False,
                    **({"contour": contour_pts} if contour_pts else {}),
                    **({"peel_stats": peel_stats} if peel_stats else {}),
                    **pred,
                }
                detections_public.append(item_public)

                item_draw = dict(item_public)
                item_draw["_contour"] = det.contour
                detections_for_draw.append(item_draw)

                if idx in preview_rois:
                    saved_rois_cache.append(
                        {
                            "track_id": tid,
                            "class_key": pred["class_key"],
                            "confidence": pred["confidence"],
                            "ripeness_score": pred["ripeness_score"],
                            "bbox": det.bbox,
                            "roi_normalized_bgr": preview_rois[idx],
                        }
                    )

            # Append short-term held tracks so brief drop-outs don't blink out
            if track:
                for held_st in self.smoother.get_held_tracks(track_ids):
                    if held_st.smoothed_probs is None or held_st.stable_class_idx is None:
                        continue
                    pred = summarize_prediction(
                        held_st.smoothed_probs,
                        cls_conf_threshold=self.settings.cls_conf,
                        config=self.config,
                    )
                    pred = self._apply_stable_class(pred, held_st.smoothed_probs, held_st.stable_class_idx)
                    item_public = {
                        "track_id": held_st.track_id,
                        "bbox": [round(v, 1) for v in held_st.last_bbox],
                        "det_conf": round(held_st.last_det_conf * 100.0, 1),
                        "held": True,
                        **({"peel_stats": held_st.last_peel_stats} if held_st.last_peel_stats else {}),
                        **pred,
                    }
                    detections_public.append(item_public)
                    detections_for_draw.append(dict(item_public))

            total_ms = (time.perf_counter() - t_start) * 1000.0
            fps_display = self._fps_ema if self._fps_ema > 0 else (1000.0 / max(total_ms, 1.0))

            annotated = (
                draw_detections_bgr(
                    frame_bgr,
                    detections_for_draw,
                    fps=fps_display,
                    show_masks=self.settings.show_masks,
                )
                if draw
                else frame_bgr
            )

            meta_result = {
                "timestamp": time.time(),
                "fps": round(fps_display, 1),
                "detection_mode": "auto",
                "lighting": lighting,
                "detector_backend": self.detector.backend_label,
                "latency_ms": {
                    "detect": round(det_ms, 1),
                    "classify": round(cls_ms, 1),
                    "total": round(total_ms, 1),
                },
                "frame_size": [int(frame_bgr.shape[1]), int(frame_bgr.shape[0])],
                "detections": detections_public,
                "summary": self._build_summary(detections_public),
            }

            self._last_raw_frame = frame_bgr.copy()
            self._last_annotated_frame = annotated.copy()
            if saved_rois_cache:
                self._last_rois = saved_rois_cache
            self._last_result_meta = meta_result

            return {
                "meta": meta_result,
                "annotated_bgr": annotated,
            }

    def analyze_static_image(
        self,
        frame_bgr: np.ndarray,
        fallback_whole_image: bool = True,
    ) -> Dict[str, Any]:
        """
        Analyze an uploaded image without polluting live camera tracking state.
        Applies low-light enhancement for detection and falls back to whole-image
        classification if no separate banana box is found.
        """
        t_start = time.perf_counter()
        bg_fill = tuple(int(c) for c in self.config.get("background_fill_rgb", [200, 200, 200]))
        img_size = tuple(int(v) for v in self.config.get("img_size", [224, 224]))

        with self._lock:
            lighting = analyze_lighting(frame_bgr)
            if self.settings.enhance_lighting:
                det_frame, lighting = enhance_for_detection(frame_bgr, lighting)
                cls_frame = enhance_for_classification(frame_bgr, lighting, enable_white_balance=True)
            else:
                det_frame = frame_bgr
                cls_frame = frame_bgr

            raw_dets = self.detector.detect(
                det_frame,
                conf_threshold=min(self.settings.det_conf, 0.22),
                track=False,
                extract_masks=True,
            )

            detections_public: List[Dict[str, Any]] = []
            detections_for_draw: List[Dict[str, Any]] = []
            used_fallback = False

            if raw_dets:
                rois = []
                for det in raw_dets:
                    model_in, _ = extract_banana_roi(
                        frame_bgr=cls_frame,
                        bbox_xyxy=det.bbox,
                        mask_binary=det.mask_binary,
                        contour=det.contour,
                        mask_background=self.settings.mask_background,
                        auto_orient_horizontal=self.settings.auto_orient_horizontal,
                        bg_fill_rgb=bg_fill,
                        img_size=img_size,
                    )
                    rois.append(model_in)

                probs_batch = self._predict_rois_with_tta(rois)
                for idx, (det, probs) in enumerate(zip(raw_dets, probs_batch)):
                    peel_stats = None
                    if self.settings.color_calibration:
                        probs, feat = calibrate_ripeness_probs(
                            probs,
                            cls_frame,
                            det.bbox,
                            mask_binary=det.mask_binary,
                            contour=det.contour,
                        )
                        peel_stats = summarize_peel_telemetry(feat)
                    pred = summarize_prediction(probs, cls_conf_threshold=self.settings.cls_conf, config=self.config)
                    item = {
                        "track_id": idx + 1,
                        "bbox": [round(v, 1) for v in det.bbox],
                        "det_conf": round(det.det_conf * 100.0, 1),
                        "held": False,
                        **({"peel_stats": peel_stats} if peel_stats else {}),
                        **pred,
                    }
                    detections_public.append(item)
                    item_draw = dict(item)
                    item_draw["_contour"] = det.contour
                    detections_for_draw.append(item_draw)

            elif fallback_whole_image:
                used_fallback = True
                h, w = frame_bgr.shape[:2]
                rgb = cv2.cvtColor(cls_frame, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, img_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)
                probs = self.classifier.predict_single(resized)
                pred = summarize_prediction(probs, cls_conf_threshold=self.settings.cls_conf, config=self.config)
                item = {
                    "track_id": 1,
                    "bbox": [0.0, 0.0, float(w), float(h)],
                    "det_conf": 0.0,
                    "held": False,
                    **pred,
                }
                detections_public.append(item)

            total_ms = (time.perf_counter() - t_start) * 1000.0
            annotated = (
                draw_detections_bgr(
                    frame_bgr,
                    detections_for_draw,
                    fps=1000.0 / max(total_ms, 1.0),
                    show_masks=self.settings.show_masks,
                )
                if detections_for_draw
                else frame_bgr.copy()
            )

            return {
                "meta": {
                    "timestamp": time.time(),
                    "lighting": lighting,
                    "detector_backend": self.detector.backend_label,
                    "latency_ms": {"total": round(total_ms, 1)},
                    "frame_size": [int(frame_bgr.shape[1]), int(frame_bgr.shape[0])],
                    "fallback_whole_image": used_fallback,
                    "detections": detections_public,
                    "summary": self._build_summary(detections_public),
                },
                "annotated_bgr": annotated,
            }

    def save_snapshot_and_samples(
        self,
        output_root: Path = PROJECT_ROOT / "captured_samples",
        label_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save latest annotated frame and individual banana crops for inspection / future retraining."""
        with self._lock:
            if self._last_raw_frame is None:
                return {"saved": False, "message": "Chưa có khung hình camera nào để lưu.", "files": []}

            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            snap_dir = output_root / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            saved_files: List[str] = []

            if self._last_annotated_frame is not None:
                snap_path = snap_dir / f"snapshot_{ts}.jpg"
                cv2.imwrite(str(snap_path), self._last_annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                saved_files.append(str(snap_path.relative_to(PROJECT_ROOT)))

            for i, roi_item in enumerate(self._last_rois):
                cls_folder = label_override or roi_item["class_key"]
                crop_dir = output_root / "crops" / cls_folder
                crop_dir.mkdir(parents=True, exist_ok=True)

                x1, y1, x2, y2 = [int(round(v)) for v in roi_item["bbox"]]
                h, w = self._last_raw_frame.shape[:2]
                pad_x = int((x2 - x1) * 0.10)
                pad_y = int((y2 - y1) * 0.10)
                raw_crop = self._last_raw_frame[
                    max(0, y1 - pad_y) : min(h, y2 + pad_y),
                    max(0, x1 - pad_x) : min(w, x2 + pad_x),
                ]
                if raw_crop.size > 0:
                    crop_path = crop_dir / f"banana_{ts}_id{roi_item['track_id']}_{i}.jpg"
                    cv2.imwrite(str(crop_path), raw_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
                    saved_files.append(str(crop_path.relative_to(PROJECT_ROOT)))

            return {
                "saved": True,
                "message": f"Đã lưu {len(saved_files)} file vào thư mục captured_samples/.",
                "files": saved_files,
            }
