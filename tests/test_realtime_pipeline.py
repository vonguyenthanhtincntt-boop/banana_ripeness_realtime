"""Automated tests for real-time banana detection, ROI normalization, smoothing, and FastAPI server."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from realtime_core.ripeness_utils import (
    compute_ripeness_score,
    extract_banana_roi,
    summarize_prediction,
)
from realtime_core.tracker_smoother import RipenessTrackerSmoother

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PARENT_SAMPLE_GRID = PROJECT_ROOT.parent / "ket_qua_bao_cao" / "sample_images.png"
_LOCAL_SAMPLE_GRID = PROJECT_ROOT / "ket_qua_bao_cao" / "sample_images.png"
SAMPLE_GRID_PATH = _LOCAL_SAMPLE_GRID if _LOCAL_SAMPLE_GRID.exists() else _PARENT_SAMPLE_GRID


def test_ripeness_score_and_summary():
    assert compute_ripeness_score([1, 0, 0, 0]) == pytest.approx(0.0, abs=0.1)
    assert compute_ripeness_score([0, 1, 0, 0]) == pytest.approx(33.33, abs=0.2)
    assert compute_ripeness_score([0, 0, 1, 0]) == pytest.approx(66.67, abs=0.2)
    assert compute_ripeness_score([0, 0, 0, 1]) == pytest.approx(100.0, abs=0.1)

    res = summarize_prediction([0.05, 0.10, 0.80, 0.05])
    assert res["class_key"] == "Ripe"
    assert res["stage"] == 3
    assert res["uncertain"] is False
    assert 60.0 < res["ripeness_score"] < 75.0


def test_tracker_smoother_hysteresis_and_skip_interval():
    smoother = RipenessTrackerSmoother(ema_alpha=0.5, hysteresis_margin=0.10, classify_interval=3)

    smoother.step_frame()
    tids = smoother.assign_track_ids([[10, 10, 110, 60]])
    assert tids == [1]
    assert smoother.needs_classification(1) is True

    # Initial classification: Half-ripe
    probs, idx = smoother.update_probs(1, np.array([0.05, 0.70, 0.20, 0.05], dtype=np.float32))
    assert idx == 1

    # Second frame still classifies immediately for fast warm-up
    smoother.step_frame()
    tids = smoother.assign_track_ids([[12, 10, 112, 60]])
    assert tids == [1]
    assert smoother.needs_classification(1) is True
    # Slight wobble toward Ripe should NOT flip class due to hysteresis
    probs, idx = smoother.update_probs(1, np.array([0.05, 0.42, 0.48, 0.05], dtype=np.float32))
    assert idx == 1

    # Next frame should be skipped to save CPU
    smoother.step_frame()
    assert smoother.needs_classification(1) is False
    cached = smoother.get_cached_probs(1)
    assert cached is not None and cached[1] == 1

    # Strong evidence for Ripe eventually flips cleanly
    for _ in range(4):
        smoother.step_frame()
        _, idx = smoother.update_probs(1, np.array([0.01, 0.05, 0.90, 0.04], dtype=np.float32))
    assert idx == 2


def test_extract_banana_roi_background_mask_and_orientation():
    # Vertical yellow rectangle simulating a handheld vertical banana on bright red background
    frame = np.zeros((400, 300, 3), dtype=np.uint8)
    frame[:, :] = (20, 20, 220)  # red BGR clutter
    frame[60:340, 110:190] = (30, 210, 230)  # yellow vertical banana

    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[60:340, 110:190] = 255

    model_in, preview = extract_banana_roi(
        frame_bgr=frame,
        bbox_xyxy=[110, 60, 190, 340],
        mask_binary=mask,
        mask_background=True,
        auto_orient_horizontal=True,
    )
    assert model_in.shape == (224, 224, 3)
    assert model_in.dtype == np.float32
    assert preview.shape == (224, 224, 3)

    # Corner pixels must be neutral BananaID gray (~200), proving cluttered red background was removed
    corner = model_in[5, 5]
    assert np.allclose(corner, [200, 200, 200], atol=5)


def test_pipeline_zero_bananas_and_real_sample_images():
    from realtime_core.pipeline import BananaRealtimePipeline

    pipe = BananaRealtimePipeline(prefer_onnx=True)
    assert "onnx" in pipe.classifier.backend.lower()

    # 1. Blank desk-like image with no bananas -> must detect 0 bananas
    blank = np.full((480, 640, 3), (180, 160, 140), dtype=np.uint8)
    res_blank = pipe.process_frame(blank, draw=True, track=True)
    assert res_blank["meta"]["summary"]["total_bananas"] == 0
    assert res_blank["annotated_bgr"].shape == blank.shape

    # 2. Real BananaID composite grid (contains 16 bananas across 4 ripeness rows)
    if SAMPLE_GRID_PATH.exists():
        grid = cv2.imread(str(SAMPLE_GRID_PATH))
        assert grid is not None
        h, w = grid.shape[:2]

        # Test a multi-banana real scene by cropping top-left Unripe and bottom-right Overripe side-by-side
        unripe_tile = grid[int(h * 0.08) : int(h * 0.28), int(w * 0.01) : int(w * 0.25)]
        ripe_tile = grid[int(h * 0.56) : int(h * 0.76), int(w * 0.51) : int(w * 0.75)]
        scene = np.hstack([unripe_tile, ripe_tile])

        pipe.reset_tracking()
        res_scene = pipe.process_frame(scene, draw=True, track=True)
        dets = res_scene["meta"]["detections"]
        assert len(dets) >= 2, f"Expected >=2 bananas detected in 2-tile scene, got {len(dets)}"
        # Left banana should have lower ripeness score than right banana
        assert dets[0]["ripeness_score"] < dets[-1]["ripeness_score"]


def test_fastapi_endpoints_and_websocket():
    from fastapi.testclient import TestClient
    from realtime_app.server import app

    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert "BananaRipeness AI" in r_root.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["pipeline_ready"] is True

        r_sys = client.get("/api/system")
        assert r_sys.status_code == 200
        sys_data = r_sys.json()
        assert "onnx" in sys_data["classifier_backend"].lower()

        r_set = client.post("/api/settings", json={"det_conf": 0.40, "mask_background": True})
        assert r_set.status_code == 200
        assert r_set.json()["settings"]["det_conf"] == pytest.approx(0.40)

        # Static upload endpoint with blank JPEG (whole-image fallback)
        blank = np.full((320, 480, 3), 200, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", blank)
        assert ok
        r_up = client.post(
            "/api/analyze_image",
            files={"file": ("test.jpg", buf.tobytes(), "image/jpeg")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["image"].startswith("data:image/jpeg;base64,")
        assert r_up.json()["meta"]["fallback_whole_image"] is True

        # Static upload endpoint with real banana image
        if SAMPLE_GRID_PATH.exists():
            grid = cv2.imread(str(SAMPLE_GRID_PATH))
            h, w = grid.shape[:2]
            crop = grid[int(h * 0.56) : int(h * 0.76), int(w * 0.51) : int(w * 0.75)]
            ok2, buf2 = cv2.imencode(".jpg", crop)
            assert ok2
            r_real = client.post(
                "/api/analyze_image",
                files={"file": ("banana.jpg", buf2.tobytes(), "image/jpeg")},
            )
            assert r_real.status_code == 200
            real_meta = r_real.json()["meta"]
            assert real_meta["fallback_whole_image"] is False
            assert real_meta["summary"]["total_bananas"] >= 1

        # Browser WebSocket binary frame round-trip
        with client.websocket_connect("/ws/browser_camera") as ws:
            ws.send_bytes(buf.tobytes())
            reply = ws.receive_json()
            assert reply["type"] == "result"
            assert reply["meta"]["summary"]["total_bananas"] == 0

        # Test switching to Focus Box mode & back to Auto mode
        r_focus = client.post("/api/settings", json={"detection_mode": "focus", "focus_box_ratio": 0.60})
        assert r_focus.status_code == 200
        assert r_focus.json()["settings"]["detection_mode"] == "focus"

        with client.websocket_connect("/ws/browser_camera") as ws:
            ws.send_bytes(buf.tobytes())
            reply = ws.receive_json()
            assert reply["meta"]["detection_mode"] == "focus"
            assert len(reply["meta"]["detections"]) == 1
            assert reply["meta"]["detections"][0]["focus_mode"] is True

        # Switch back to auto + fast profile check
        r_back = client.post("/api/settings", json={"detection_mode": "auto", "detector_profile": "fast"})
        assert r_back.status_code == 200
        assert r_back.json()["settings"]["detector_profile"] == "fast"


def test_low_light_enhancement_and_track_persistence():
    from realtime_core.image_enhance import analyze_lighting, enhance_for_detection
    from realtime_core.pipeline import BananaRealtimePipeline

    # 1. Very dark banana test image (simulate dim indoor webcam at 28% brightness)
    if SAMPLE_GRID_PATH.exists():
        grid = cv2.imread(str(SAMPLE_GRID_PATH))
        h, w = grid.shape[:2]
        bright_banana = grid[int(h * 0.56) : int(h * 0.76), int(w * 0.51) : int(w * 0.75)]
        dark_banana = np.clip(bright_banana.astype(np.float32) * 0.28, 0, 255).astype(np.uint8)

        light_before = analyze_lighting(dark_banana)
        assert light_before["status"] in ("very_dark", "dim")

        enhanced, _ = enhance_for_detection(dark_banana, light_before)
        light_after = analyze_lighting(enhanced)
        assert light_after["mean_brightness"] > light_before["mean_brightness"] + 30.0

        pipe = BananaRealtimePipeline(prefer_onnx=True)
        res_dark = pipe.process_frame(dark_banana, draw=True, track=True)
        assert res_dark["meta"]["summary"]["total_bananas"] >= 1
        assert res_dark["meta"]["lighting"]["status"] in ("very_dark", "dim")

        # 2. Immediately pass a blank frame -> Track Persistence should hold the banana smoothly (<0.45s)
        blank = np.full_like(dark_banana, 120)
        res_held = pipe.process_frame(blank, draw=True, track=True)
        assert res_held["meta"]["summary"]["total_bananas"] >= 1
        assert res_held["meta"]["detections"][0]["held"] is True


def test_uploaded_video_realtime_playback_and_controls(tmp_path):
    from fastapi.testclient import TestClient
    from realtime_app.server import app

    # Create a real short MP4 video containing actual banana frames
    video_path = tmp_path / "banana_demo.mp4"
    w, h = 480, 320
    if SAMPLE_GRID_PATH.exists():
        grid = cv2.imread(str(SAMPLE_GRID_PATH))
        gh, gw = grid.shape[:2]
        frame = cv2.resize(grid[int(gh * 0.56) : int(gh * 0.76), int(gw * 0.51) : int(gw * 0.75)], (w, h))
    else:
        frame = np.full((h, w, 3), 180, dtype=np.uint8)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (w, h))
    assert writer.isOpened()
    for _ in range(30):  # 1.5 seconds of video
        writer.write(frame)
    writer.release()

    with TestClient(app) as client:
        with video_path.open("rb") as vf:
            r_up = client.post(
                "/api/video/upload?loop=true&speed=1.0",
                files={"file": ("banana_demo.mp4", vf, "video/mp4")},
            )
        assert r_up.status_code == 200
        up_data = r_up.json()
        assert up_data["running"] is True
        assert up_data["mode"] == "video"
        assert up_data["video"]["duration"] > 0.5

        # Receive live real-time frame + detections over /ws/local_camera
        with client.websocket_connect("/ws/local_camera") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "frame"
            assert msg["image"].startswith("data:image/jpeg;base64,")
            assert "meta" in msg
            if SAMPLE_GRID_PATH.exists():
                assert msg["meta"]["summary"]["total_bananas"] >= 1
            assert msg["camera"]["mode"] == "video"

        # Pause, seek, speed control, and stop cleanly
        r_ctrl = client.post("/api/video/control", json={"paused": True, "speed": 1.5, "seek_ratio": 0.5})
        assert r_ctrl.status_code == 200
        assert r_ctrl.json()["video"]["paused"] is True
        assert r_ctrl.json()["video"]["speed"] == pytest.approx(1.5)

        r_stop = client.post("/api/video/stop")
        assert r_stop.status_code == 200
        assert r_stop.json()["running"] is False


def test_hybrid_color_calibration_blocks_impossible_predictions():
    from realtime_core.color_calibrator import calibrate_ripeness_probs

    # 1. Pure bright yellow banana (BGR ~ 25, 220, 235) wrongly predicted 95% Unripe by CNN
    yellow_img = np.full((240, 320, 3), (25, 220, 235), dtype=np.uint8)
    mask = np.full((240, 320), 255, dtype=np.uint8)
    cnn_wrong_unripe = np.array([0.95, 0.03, 0.02, 0.0], dtype=np.float32)
    cal_probs, feat = calibrate_ripeness_probs(cnn_wrong_unripe, yellow_img, [20, 20, 300, 220], mask_binary=mask)
    assert feat is not None
    assert int(np.argmax(cal_probs)) == 2  # Corrected to Ripe!

    # 2. Dark brown overripe banana (BGR ~ 25, 45, 75) should firmly predict Overripe
    brown_img = np.full((240, 320, 3), (25, 45, 75), dtype=np.uint8)
    cnn_uncertain = np.array([0.05, 0.15, 0.55, 0.25], dtype=np.float32)
    cal_brown, _ = calibrate_ripeness_probs(cnn_uncertain, brown_img, [20, 20, 300, 220], mask_binary=mask)
    assert int(np.argmax(cal_brown)) == 3  # Overripe!

    # 3. Vibrant green banana (BGR ~ 40, 175, 70) should stay Unripe
    green_img = np.full((240, 320, 3), (40, 175, 70), dtype=np.uint8)
    cnn_green = np.array([0.75, 0.20, 0.05, 0.0], dtype=np.float32)
    cal_green, _ = calibrate_ripeness_probs(cnn_green, green_img, [20, 20, 300, 220], mask_binary=mask)
    assert int(np.argmax(cal_green)) == 0  # Unripe!

    # 4. Green banana with bright white specular glare stripe -> glare filtered out, stays Unripe
    glare_green = green_img.copy()
    glare_green[95:145, 40:280] = (242, 245, 245)  # specular reflection highlight
    cal_glare, feat_glare = calibrate_ripeness_probs(cnn_green, glare_green, [20, 20, 300, 220], mask_binary=mask)
    assert feat_glare is not None and feat_glare["green_ratio"] > 0.70
    assert int(np.argmax(cal_glare)) == 0


def test_oriented_alignment_tta_and_quality_weighted_ema():
    from realtime_core.ripeness_utils import compute_roi_quality, extract_banana_roi, make_tta_views

    # 1. Diagonal 45-deg banana mask aligned horizontally via minAreaRect
    frame = np.full((300, 300, 3), (40, 40, 180), dtype=np.uint8)
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.line(mask, (50, 250), (250, 50), 255, thickness=44)
    cv2.line(frame, (50, 250), (250, 50), (30, 210, 230), thickness=44)

    roi_in, _ = extract_banana_roi(frame, [30, 30, 270, 270], mask_binary=mask, mask_background=True, auto_orient_horizontal=True)
    assert roi_in.shape == (224, 224, 3) and roi_in.dtype == np.float32
    # After 45-deg alignment to 0-deg horizontal, center horizontal band should contain yellow pixels while top/bottom corners stay neutral gray
    assert np.allclose(roi_in[5, 5], [200, 200, 200], atol=8)

    # 2. TTA produces 3 valid float32 views
    views = make_tta_views(roi_in)
    assert len(views) == 3
    for v in views:
        assert v.shape == (224, 224, 3) and v.dtype == np.float32

    # 3. Blur vs Sharp ROI quality scoring
    sharp_box = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.putText(sharp_box, "BANANA", (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    blur_box = cv2.GaussianBlur(sharp_box, (31, 31), 9.0)
    q_sharp, s_sharp = compute_roi_quality(sharp_box, [10, 10, 190, 190], det_conf=0.9)
    q_blur, s_blur = compute_roi_quality(blur_box, [10, 10, 190, 190], det_conf=0.9)
    assert s_sharp > s_blur and q_sharp > 0.7 and q_blur == 0.0

    # 4. Quality-Weighted EMA ignores blurry motion frame (q=0.0) without corrupting track
    smoother = RipenessTrackerSmoother(ema_alpha=0.5)
    smoother.step_frame()
    smoother.assign_track_ids([[10, 10, 100, 60]])
    p1, idx1 = smoother.update_probs(1, np.array([0.05, 0.10, 0.80, 0.05], dtype=np.float32), quality_weight=1.0)
    assert idx1 == 2
    p2, idx2 = smoother.update_probs(1, np.array([0.95, 0.02, 0.02, 0.01], dtype=np.float32), quality_weight=0.0)
    assert idx2 == 2
    assert np.allclose(p1, p2, atol=1e-5)
