"""Automatic NVIDIA CUDA / DirectML DLL discovery and verified GPU status for PyTorch & ONNX Runtime."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_CACHED_GPU_INFO: Optional[Dict[str, Any]] = None


def _register_nvidia_pip_dll_dirs() -> List[str]:
    """Register pip-installed nvidia/* and torch/lib directories so Windows DLL loader finds CUDA/cuDNN."""
    added: List[str] = []
    search_dirs: List[Path] = []
    for p in sys.path:
        if not p:
            continue
        root = Path(p)
        torch_lib = root / "torch" / "lib"
        if torch_lib.is_dir():
            search_dirs.append(torch_lib)
        nv_dir = root / "nvidia"
        if nv_dir.is_dir():
            for sub in ("bin", "bin/x86_64", "lib"):
                for dll_dir in nv_dir.glob(f"*/{sub}"):
                    if dll_dir.is_dir():
                        search_dirs.append(dll_dir)

    seen_dirs = set()
    current_path = os.environ.get("PATH", "")
    path_entries = [e.lower() for e in current_path.split(os.pathsep) if e]

    for dll_dir in search_dirs:
        resolved = str(dll_dir.resolve())
        if resolved.lower() in seen_dirs:
            continue
        seen_dirs.add(resolved.lower())
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(resolved)
            except OSError:
                pass
        if resolved.lower() not in path_entries:
            os.environ["PATH"] = resolved + os.pathsep + os.environ.get("PATH", "")
            path_entries.append(resolved.lower())
        added.append(resolved)
    return added


def _query_nvidia_gpu_name() -> tuple[Optional[str], Optional[int]]:
    """Query physical NVIDIA GPU name and total VRAM (MB) via pynvml if available."""
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
        mem_mb = int(pynvml.nvmlDeviceGetMemoryInfo(handle).total // (1024 * 1024))
        pynvml.nvmlShutdown()
        return name, mem_mb
    except Exception:
        return None, None


def _verify_ort_provider(provider_name: str) -> bool:
    """Verify ONNX Runtime can execute a minimal graph on provider_name without missing DLLs."""
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper

        if provider_name not in ort.get_available_providers():
            return False

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
        node = helper.make_node("Relu", ["X"], ["Y"])
        graph = helper.make_graph([node], "gpu_probe", [X], [Y])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

        sess = ort.InferenceSession(model.SerializeToString(), providers=[provider_name])
        if provider_name not in sess.get_providers():
            return False
        out = sess.run(None, {"X": np.array([[1.0, -2.0, 3.0, -4.0]], dtype=np.float32)})
        return out is not None and len(out) == 1
    except Exception as exc:
        logger.warning("ONNX Runtime provider %s check failed: %s", provider_name, exc)
        return False


def setup_gpu_runtime(force_refresh: bool = False) -> Dict[str, Any]:
    """
    Initialize CUDA/cuDNN DLLs (importing PyTorch first when CUDA-enabled so ORT shares its DLLs)
    and verify GPU availability for both PyTorch (YOLO) and ONNX Runtime (MobileNetV2).
    """
    global _CACHED_GPU_INFO
    if _CACHED_GPU_INFO is not None and not force_refresh:
        return dict(_CACHED_GPU_INFO)

    _register_nvidia_pip_dll_dirs()

    # Import torch BEFORE onnxruntime so PyTorch's bundled CUDA/cuDNN DLLs load cleanly on Windows
    torch_cuda = False
    torch_gpu_name: Optional[str] = None
    try:
        import torch

        torch_cuda = bool(torch.cuda.is_available())
        if torch_cuda:
            torch_gpu_name = torch.cuda.get_device_name(0)
    except Exception as exc:
        logger.debug("PyTorch CUDA probe skipped: %s", exc)

    gpu_name, vram_mb = _query_nvidia_gpu_name()
    if torch_gpu_name and not gpu_name:
        gpu_name = torch_gpu_name

    ort_provider = "CPUExecutionProvider"
    providers_priority = ["CPUExecutionProvider"]

    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls(cuda=True, cudnn=True)
            except Exception as exc:
                logger.debug("ort.preload_dlls note: %s", exc)

        if _verify_ort_provider("CUDAExecutionProvider"):
            ort_provider = "CUDAExecutionProvider"
            providers_priority = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif _verify_ort_provider("DmlExecutionProvider"):
            ort_provider = "DmlExecutionProvider"
            providers_priority = ["DmlExecutionProvider", "CPUExecutionProvider"]
    except Exception as exc:
        logger.warning("ONNX Runtime probe failed: %s", exc)

    ort_gpu_active = ort_provider != "CPUExecutionProvider"
    gpu_active = bool(torch_cuda or ort_gpu_active)

    info = {
        "gpu_active": gpu_active,
        "torch_cuda": torch_cuda,
        "ort_gpu": ort_gpu_active,
        "provider": ort_provider,
        "providers_priority": providers_priority,
        "device_name": (gpu_name or "NVIDIA GPU") if gpu_active else "CPU",
        "vram_mb": vram_mb,
    }
    logger.info(
        "Compute runtime: gpu_active=%s | device=%s | torch_cuda=%s | ort_provider=%s",
        info["gpu_active"],
        info["device_name"],
        info["torch_cuda"],
        info["provider"],
    )
    _CACHED_GPU_INFO = info
    return dict(info)
