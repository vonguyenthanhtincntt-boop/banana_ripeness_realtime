"""Fast banana ripeness classifier supporting ONNX Runtime (primary) with Keras fallback."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

from .gpu_runtime import setup_gpu_runtime

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ONNX_PATH = PROJECT_ROOT / "models" / "banana_ripeness.onnx"
_LOCAL_KERAS = PROJECT_ROOT / "models" / "banana_ripeness_model.keras"
_PARENT_KERAS = PROJECT_ROOT.parent / "web_demo" / "banana_ripeness_model.keras"
DEFAULT_KERAS_PATH = _LOCAL_KERAS if _LOCAL_KERAS.exists() else _PARENT_KERAS


class BananaRipenessClassifier:
    """
    Runs 4-class ripeness classification on 224x224 RGB float32 images in [0, 255].
    Automatically prefers ONNX Runtime (fast startup & low CPU latency) and gracefully
    falls back to Keras if the ONNX file is unavailable.
    """

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ONNX_PATH,
        keras_path: str | Path = DEFAULT_KERAS_PATH,
        prefer_onnx: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.keras_path = Path(keras_path)
        self.backend: str = "uninitialized"
        self.providers: list[str] = []
        self.using_gpu: bool = False
        self._ort_session = None
        self._ort_input_name: Optional[str] = None
        self._ort_static_batch: bool = False
        self._keras_model = None

        if prefer_onnx and self.onnx_path.exists():
            try:
                self._init_onnx()
                return
            except Exception as exc:
                logger.warning("ONNX Runtime initialization failed (%s); falling back to Keras.", exc)

        self._init_keras()

    def _init_onnx(self) -> None:
        gpu_info = setup_gpu_runtime()
        import onnxruntime as ort

        preferred = list(gpu_info["providers_priority"])

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cpu_count = os.cpu_count() or 4
        sess_options.intra_op_num_threads = min(4, max(1, cpu_count // 2))
        sess_options.inter_op_num_threads = 1

        self._ort_session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=preferred,
        )
        in_meta = self._ort_session.get_inputs()[0]
        self._ort_input_name = in_meta.name
        self._ort_static_batch = bool(in_meta.shape and isinstance(in_meta.shape[0], int) and in_meta.shape[0] == 1)
        self.providers = list(self._ort_session.get_providers())
        active_ep = self.providers[0] if self.providers else "CPUExecutionProvider"
        self.using_gpu = active_ep in ("CUDAExecutionProvider", "DmlExecutionProvider")
        ep_tag = "GPU CUDA" if active_ep == "CUDAExecutionProvider" else ("GPU DirectML" if active_ep == "DmlExecutionProvider" else "CPU")
        self.backend = f"ONNX Runtime ({ep_tag})"

        # Warmup single forward pass
        dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
        self._ort_session.run(None, {self._ort_input_name: dummy})
        logger.info("Loaded ripeness classifier via %s (%s) from %s", self.backend, active_ep, self.onnx_path)

    def _init_keras(self) -> None:
        if not self.keras_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy mô hình ONNX ({self.onnx_path}) hoặc Keras ({self.keras_path})."
            )

        import keras

        self._keras_model = keras.models.load_model(str(self.keras_path))
        self.backend = "keras"
        self.providers = ["TensorFlow/Keras"]

        # Warmup single forward pass
        dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
        _ = self._keras_model(dummy, training=False)
        logger.info("Loaded ripeness classifier via Keras from %s", self.keras_path)

    def predict_batch(self, batch_rgb_float32: np.ndarray) -> np.ndarray:
        """
        Predict 4-class softmax probabilities for a batch of images.

        Args:
            batch_rgb_float32: shape (N, 224, 224, 3), dtype float32, values in [0, 255].
        Returns:
            probs: shape (N, 4), dtype float32.
        """
        if batch_rgb_float32.ndim == 3:
            batch_rgb_float32 = np.expand_dims(batch_rgb_float32, axis=0)

        x = np.ascontiguousarray(batch_rgb_float32, dtype=np.float32)

        if self._ort_session is not None and self._ort_input_name is not None:
            if self._ort_static_batch and x.shape[0] > 1:
                outs = [
                    np.asarray(self._ort_session.run(None, {self._ort_input_name: x[i : i + 1]})[0], dtype=np.float32)
                    for i in range(x.shape[0])
                ]
                probs = np.concatenate(outs, axis=0)
            else:
                outputs = self._ort_session.run(None, {self._ort_input_name: x})
                probs = np.asarray(outputs[0], dtype=np.float32)
        elif self._keras_model is not None:
            probs = np.asarray(self._keras_model(x, training=False), dtype=np.float32)
        else:
            raise RuntimeError("Classifier backend is not initialized.")

        # Defensive normalization in case of floating-point drift
        row_sums = np.sum(probs, axis=-1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        return probs / row_sums

    def predict_single(self, img_rgb_float32: np.ndarray) -> np.ndarray:
        """Predict 4-class softmax probabilities for one 224x224 RGB float32 image."""
        return self.predict_batch(img_rgb_float32)[0]
