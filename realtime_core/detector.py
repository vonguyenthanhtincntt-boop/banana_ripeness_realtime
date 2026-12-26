"""YOLO-based banana detector & background segmenter with automatic RTX GPU (CUDA FP16) acceleration."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .gpu_runtime import setup_gpu_runtime

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
BANANA_COCO_CLASS_ID = 46

# Detector profiles: (model_stem, imgsz_cpu, imgsz_gpu, human_label)
DETECTOR_PROFILES: Dict[str, Tuple[str, int, int, str]] = {
    "accurate": ("yolo11s-seg", 480, 640, "YOLO11s-seg (Nhạy cao)"),
    "fast": ("yolo11n-seg", 480, 480, "YOLO11n-seg (Tốc độ cao)"),
}


@dataclass
class DetectedBanana:
    bbox: List[float]  # [x1, y1, x2, y2] in original frame coordinates
    det_conf: float
    track_id: Optional[int] = None
    mask_binary: Optional[np.ndarray] = None  # Deprecated full-frame mask (kept for backward compatibility)
    contour: Optional[np.ndarray] = None  # Nx2 int32 polygon contour in original frame coords


class BananaDetector:
    """
    Detects and segments bananas (single & bunches) in BGR frames using Ultralytics YOLO11-seg,
    strictly filtering to COCO class ID 46 ('banana').

    Hardware acceleration:
    - When NVIDIA CUDA is available (e.g. RTX 3050), runs PyTorch CUDA FP16 Tensor Cores
      (device=0, half=True) at 640px for ~8-15 ms latency and maximum detection recall.
    - When running on CPU, automatically prefers exported ONNX Runtime weights at 480px.
    """

    def __init__(
        self,
        profile: str = "accurate",
        model_name: Optional[str] = None,
        models_dir: str | Path = MODELS_DIR,
        imgsz: Optional[int] = None,
        conf_threshold: float = 0.20,
        iou_threshold: float = 0.45,
        use_tracking: bool = True,
    ) -> None:
        gpu_info = setup_gpu_runtime()
        from ultralytics import YOLO

        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.use_tracking = bool(use_tracking)

        if profile not in DETECTOR_PROFILES:
            profile = "accurate"
        self.profile = profile
        stem, imgsz_cpu, imgsz_gpu, profile_desc = DETECTOR_PROFILES[profile]
        if model_name is not None:
            stem = Path(model_name).stem

        self.use_gpu_cuda = bool(gpu_info["torch_cuda"])
        self.device: int | str = 0 if self.use_gpu_cuda else "cpu"
        self.use_half = False

        chosen_path, resolved_label, resolved_imgsz = self._resolve_model_path(
            stem, profile_desc, imgsz_cpu, imgsz_gpu
        )
        self.imgsz = int(imgsz) if imgsz is not None else resolved_imgsz
        self.backend_label = resolved_label
        self.has_segmentation = "seg" in Path(chosen_path).stem
        self.use_half = self.use_gpu_cuda and Path(chosen_path).suffix.lower() == ".pt"

        self.model = YOLO(chosen_path, task="segment" if self.has_segmentation else "detect")

        # Warmup once on small blank frame (compiles CUDA kernels / loads ONNX session)
        dummy = np.zeros((320, 320, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            imgsz=self.imgsz,
            classes=[BANANA_COCO_CLASS_ID],
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )
        logger.info(
            "Loaded banana detector: %s (imgsz=%d, device=%s, fp16=%s)",
            self.backend_label,
            self.imgsz,
            self.device,
            self.use_half,
        )

    def _resolve_model_path(
        self,
        stem: str,
        profile_desc: str,
        imgsz_cpu: int,
        imgsz_gpu: int,
    ) -> Tuple[str, str, int]:
        local_pt = self.models_dir / f"{stem}.pt"
        local_onnx = self.models_dir / f"{stem}.onnx"

        # On NVIDIA GPU, PyTorch FP16 (.pt) runs natively on Tensor Cores & supports 640px directly
        if self.use_gpu_cuda:
            if local_pt.exists():
                return str(local_pt), f"{profile_desc} {imgsz_gpu}px [GPU FP16]", imgsz_gpu
            if local_onnx.exists():
                return str(local_onnx), f"{profile_desc} {imgsz_cpu}px [ONNX GPU]", imgsz_cpu

        # On CPU, ONNX Runtime is faster than PyTorch CPU
        if local_onnx.exists():
            return str(local_onnx), f"{profile_desc} {imgsz_cpu}px [ONNX CPU]", imgsz_cpu
        if local_pt.exists():
            return str(local_pt), f"{profile_desc} {imgsz_cpu}px [PyTorch CPU]", imgsz_cpu

        # Fallback to nano model if accurate weights are absent
        if stem != "yolo11n-seg":
            fb_pt = self.models_dir / "yolo11n-seg.pt"
            fb_onnx = self.models_dir / "yolo11n-seg.onnx"
            if self.use_gpu_cuda and fb_pt.exists():
                self.profile = "fast"
                return str(fb_pt), "YOLO11n-seg 480px [GPU FP16]", 480
            if fb_onnx.exists():
                self.profile = "fast"
                return str(fb_onnx), "YOLO11n-seg 480px [ONNX CPU]", 480
            if fb_pt.exists():
                self.profile = "fast"
                return str(fb_pt), "YOLO11n-seg 480px [PyTorch]", 480

        return str(local_pt), f"{profile_desc} [PyTorch]", imgsz_gpu if self.use_gpu_cuda else imgsz_cpu

    def reset_tracker(self) -> None:
        """Reset Ultralytics internal ByteTrack state when switching camera streams."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []

    def detect(
        self,
        frame_bgr: np.ndarray,
        conf_threshold: Optional[float] = None,
        track: Optional[bool] = None,
        extract_masks: bool = True,
    ) -> List[DetectedBanana]:
        """Detect (and optionally track + segment) all bananas/bunches in frame_bgr."""
        conf = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        do_track = self.use_tracking if track is None else bool(track)

        common_kwargs = dict(
            imgsz=self.imgsz,
            classes=[BANANA_COCO_CLASS_ID],
            conf=conf,
            iou=self.iou_threshold,
            device=self.device,
            half=self.use_half,
            verbose=False,
        )

        if do_track:
            results = self.model.track(
                frame_bgr,
                persist=True,
                tracker="bytetrack.yaml",
                **common_kwargs,
            )
        else:
            results = self.model.predict(frame_bgr, **common_kwargs)

        if not results:
            return []

        res = results[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []

        h_img, w_img = frame_bgr.shape[:2]
        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        ids_arr = boxes.id.cpu().numpy().astype(int) if (boxes.id is not None) else None

        masks_obj = res.masks if (extract_masks and self.has_segmentation and res.masks is not None) else None
        polygons = masks_obj.xy if masks_obj is not None else None

        detections: List[DetectedBanana] = []
        for idx in range(len(xyxy_arr)):
            x1, y1, x2, y2 = [float(v) for v in xyxy_arr[idx]]
            x1 = max(0.0, min(float(w_img - 1), x1))
            y1 = max(0.0, min(float(h_img - 1), y1))
            x2 = max(0.0, min(float(w_img), x2))
            y2 = max(0.0, min(float(h_img), y2))
            if (x2 - x1) < 18 or (y2 - y1) < 18:
                continue

            track_id = int(ids_arr[idx]) if ids_arr is not None else None
            contour: Optional[np.ndarray] = None

            # Store compact polygon contour only (avoids allocating full-frame WxH masks per banana!)
            if polygons is not None and idx < len(polygons) and len(polygons[idx]) >= 3:
                contour = np.round(polygons[idx]).astype(np.int32)

            detections.append(
                DetectedBanana(
                    bbox=[x1, y1, x2, y2],
                    det_conf=float(conf_arr[idx]),
                    track_id=track_id,
                    mask_binary=None,
                    contour=contour,
                )
            )

        detections.sort(key=lambda d: d.bbox[0])
        return detections
