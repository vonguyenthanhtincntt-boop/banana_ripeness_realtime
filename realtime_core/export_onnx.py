"""
Export web_demo/banana_ripeness_model.keras to models/banana_ripeness.onnx
and verify numerical equivalence & CPU latency speedup against Keras.

Usage:
    python -m realtime_core.export_onnx
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_LOCAL_KERAS = PROJECT_ROOT / "models" / "banana_ripeness_model.keras"
_PARENT_KERAS = PROJECT_ROOT.parent / "web_demo" / "banana_ripeness_model.keras"
KERAS_MODEL_PATH = _LOCAL_KERAS if _LOCAL_KERAS.exists() else _PARENT_KERAS
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "banana_ripeness.onnx"


def _export_with_torch_backend(keras_path: Path, onnx_path: Path) -> None:
    """
    Export Keras 3 .keras model to ONNX via Keras's Torch backend (torch.onnx.export)
    in an isolated subprocess so we don't need tf2onnx or risk protobuf/numpy conflicts.
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_code = f"""
import os
os.environ["KERAS_BACKEND"] = "torch"
import keras

model = keras.models.load_model(r"{keras_path}")
input_spec = [keras.InputSpec(shape=(None, 224, 224, 3), dtype="float32", name="input_image")]
try:
    model.export(r"{onnx_path}", format="onnx", input_signature=input_spec, opset_version=17, verbose=True)
except Exception as exc:
    print("Dynamic batch export note:", exc)
    print("Retrying with static batch=1 signature...")
    input_spec_static = [keras.InputSpec(shape=(1, 224, 224, 3), dtype="float32", name="input_image")]
    model.export(r"{onnx_path}", format="onnx", input_signature=input_spec_static, opset_version=17, verbose=True)
"""
    env = os.environ.copy()
    env["KERAS_BACKEND"] = "torch"
    result = subprocess.run(
        [sys.executable, "-c", export_code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout:
        print(result.stdout.strip())
    if result.returncode != 0:
        if result.stderr:
            print(result.stderr.strip(), file=sys.stderr)
        raise RuntimeError(f"ONNX export subprocess failed with exit code {result.returncode}")


def verify_and_benchmark(keras_path: Path, onnx_path: Path) -> None:
    """Verify ONNX outputs match TensorFlow/Keras and measure CPU inference speedup."""
    import onnxruntime as ort

    # Deterministic synthetic test inputs covering [0, 255]
    rng = np.random.default_rng(42)
    test_single = rng.uniform(0.0, 255.0, size=(1, 224, 224, 3)).astype(np.float32)
    test_batch = rng.uniform(0.0, 255.0, size=(3, 224, 224, 3)).astype(np.float32)

    # 1. ONNX Runtime verification & benchmark
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_meta = sess.get_inputs()[0]
    in_name = in_meta.name
    print(f"\n[ONNX] Input: name={in_name}, shape={in_meta.shape}, type={in_meta.type}")

    onnx_out_single = np.asarray(sess.run(None, {in_name: test_single})[0], dtype=np.float32)
    supports_dynamic_batch = not isinstance(in_meta.shape[0], int)
    if supports_dynamic_batch:
        onnx_out_batch = np.asarray(sess.run(None, {in_name: test_batch})[0], dtype=np.float32)
        print(f"[ONNX] Dynamic batch=3 OK -> output shape {onnx_out_batch.shape}")
    else:
        onnx_out_batch = np.concatenate(
            [np.asarray(sess.run(None, {in_name: test_batch[i : i + 1]})[0], dtype=np.float32) for i in range(3)],
            axis=0,
        )
        print("[ONNX] Static batch=1 model (classifier will loop per ROI).")

    # Warmup & benchmark ONNX
    for _ in range(5):
        sess.run(None, {in_name: test_single})
    n_runs = 30
    t0 = time.perf_counter()
    for _ in range(n_runs):
        sess.run(None, {in_name: test_single})
    onnx_ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    print(f"[ONNX] CPU latency (batch=1): {onnx_ms:.2f} ms ({1000.0 / onnx_ms:.1f} inferences/sec)")

    # 2. Cross-check against TensorFlow/Keras in subprocess to keep memory clean
    check_code = f"""
import json, time
import numpy as np
import keras

rng = np.random.default_rng(42)
test_single = rng.uniform(0.0, 255.0, size=(1, 224, 224, 3)).astype(np.float32)
test_batch = rng.uniform(0.0, 255.0, size=(3, 224, 224, 3)).astype(np.float32)

m = keras.models.load_model(r"{keras_path}")
out_s = np.asarray(m(test_single, training=False), dtype=np.float32)
out_b = np.asarray(m(test_batch, training=False), dtype=np.float32)

t0 = time.perf_counter()
for _ in range(10):
    _ = m(test_single, training=False)
keras_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

print("RESULT_JSON:" + json.dumps({{"single": out_s.tolist(), "batch": out_b.tolist(), "keras_ms": keras_ms}}))
"""
    env = os.environ.copy()
    env["KERAS_BACKEND"] = "tensorflow"
    env.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    proc = subprocess.run([sys.executable, "-c", check_code], env=env, capture_output=True, text=True, check=True)
    payload_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON:")][-1]
    import json

    ref = json.loads(payload_line.split("RESULT_JSON:", 1)[1])
    ref_single = np.asarray(ref["single"], dtype=np.float32)
    ref_batch = np.asarray(ref["batch"], dtype=np.float32)
    keras_ms = float(ref["keras_ms"])

    max_diff_single = float(np.max(np.abs(onnx_out_single - ref_single)))
    max_diff_batch = float(np.max(np.abs(onnx_out_batch - ref_batch)))
    print(f"[Keras TF] CPU latency (batch=1): {keras_ms:.2f} ms")
    print(f"[Speedup]  ONNX Runtime is {keras_ms / max(onnx_ms, 1e-6):.1f}x faster than Keras!")
    print(f"[Parity]   Max abs diff (batch=1): {max_diff_single:.2e} | (batch=3): {max_diff_batch:.2e}")

    if max_diff_single > 1e-3 or max_diff_batch > 1e-3:
        raise AssertionError(
            f"ONNX output drift too large! single={max_diff_single:.4e}, batch={max_diff_batch:.4e}"
        )

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"\n[SUCCESS] Verified {onnx_path} ({size_mb:.2f} MB) matches Keras within tolerance (< 1e-3).")


def main() -> None:
    if not KERAS_MODEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình gốc: {KERAS_MODEL_PATH}")

    print(f"Đang chuyển đổi: {KERAS_MODEL_PATH} -> {ONNX_MODEL_PATH}")
    _export_with_torch_backend(KERAS_MODEL_PATH, ONNX_MODEL_PATH)
    verify_and_benchmark(KERAS_MODEL_PATH, ONNX_MODEL_PATH)


if __name__ == "__main__":
    main()
