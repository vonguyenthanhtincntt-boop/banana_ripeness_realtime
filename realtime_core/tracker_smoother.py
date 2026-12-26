"""Per-banana object tracking fallback and temporal probability smoothing (EMA + Hysteresis)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


@dataclass
class TrackState:
    track_id: int
    last_bbox: List[float]
    last_det_conf: float = 0.0
    smoothed_probs: Optional[np.ndarray] = None
    stable_class_idx: Optional[int] = None
    last_peel_stats: Optional[Dict[str, float]] = None
    num_classifications: int = 0
    last_classified_frame: int = -999
    last_seen_frame: int = 0
    last_seen_ts: float = field(default_factory=time.monotonic)


class RipenessTrackerSmoother:
    """
    Maintains stable banana track IDs and applies Exponential Moving Average (EMA)
    plus Hysteresis and short-term Track Persistence (grace hold) to prevent flickering.
    """

    def __init__(
        self,
        ema_alpha: float = 0.32,
        hysteresis_margin: float = 0.08,
        classify_interval: int = 3,
        max_stale_seconds: float = 3.0,
        hold_missing_seconds: float = 0.45,
        iou_match_threshold: float = 0.22,
    ) -> None:
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.hysteresis_margin = float(max(0.0, hysteresis_margin))
        self.classify_interval = max(1, int(classify_interval))
        self.max_stale_seconds = max(0.5, float(max_stale_seconds))
        self.hold_missing_seconds = max(0.0, float(hold_missing_seconds))
        self.iou_match_threshold = float(iou_match_threshold)

        self._tracks: Dict[int, TrackState] = {}
        self._next_fallback_id: int = 1
        self._frame_counter: int = 0

    def reset(self) -> None:
        """Clear all active tracks (call when switching camera source)."""
        self._tracks.clear()
        self._next_fallback_id = 1
        self._frame_counter = 0

    def step_frame(self) -> int:
        """Advance frame counter and prune tracks that have disappeared."""
        self._frame_counter += 1
        now = time.monotonic()
        stale_ids = [
            tid
            for tid, st in self._tracks.items()
            if (now - st.last_seen_ts) > self.max_stale_seconds
        ]
        for tid in stale_ids:
            del self._tracks[tid]
        return self._frame_counter

    def assign_track_ids(
        self,
        bboxes: List[List[float]],
        external_ids: Optional[List[Optional[int]]] = None,
        det_confs: Optional[List[float]] = None,
    ) -> List[int]:
        """
        Use detector-supplied track IDs (e.g. ByteTrack) when present;
        otherwise match boxes to existing tracks using greedy IoU matching.
        """
        now = time.monotonic()
        assigned: List[int] = []
        used_existing: set[int] = set()

        for idx, bbox in enumerate(bboxes):
            ext_id = external_ids[idx] if external_ids and idx < len(external_ids) else None
            dconf = float(det_confs[idx]) if det_confs and idx < len(det_confs) else 0.0
            if ext_id is not None:
                tid = int(ext_id)
                if tid not in self._tracks:
                    self._tracks[tid] = TrackState(
                        track_id=tid,
                        last_bbox=list(bbox),
                        last_det_conf=dconf,
                        last_seen_frame=self._frame_counter,
                        last_seen_ts=now,
                    )
                else:
                    # Smooth bounding box slightly to dampen jitter
                    prev = self._tracks[tid].last_bbox
                    self._tracks[tid].last_bbox = [
                        0.72 * bbox[i] + 0.28 * prev[i] for i in range(4)
                    ]
                    self._tracks[tid].last_det_conf = dconf
                    self._tracks[tid].last_seen_frame = self._frame_counter
                    self._tracks[tid].last_seen_ts = now
                used_existing.add(tid)
                assigned.append(tid)
                continue

            # Greedy IoU fallback matching
            best_tid: Optional[int] = None
            best_iou = self.iou_match_threshold
            for tid, st in self._tracks.items():
                if tid in used_existing:
                    continue
                iou = compute_iou(bbox, st.last_bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_fallback_id
                self._next_fallback_id += 1
                self._tracks[best_tid] = TrackState(
                    track_id=best_tid,
                    last_bbox=list(bbox),
                    last_det_conf=dconf,
                    last_seen_frame=self._frame_counter,
                    last_seen_ts=now,
                )
            else:
                prev = self._tracks[best_tid].last_bbox
                self._tracks[best_tid].last_bbox = [
                    0.72 * bbox[i] + 0.28 * prev[i] for i in range(4)
                ]
                self._tracks[best_tid].last_det_conf = dconf
                self._tracks[best_tid].last_seen_frame = self._frame_counter
                self._tracks[best_tid].last_seen_ts = now

            used_existing.add(best_tid)
            assigned.append(best_tid)

        return assigned

    def get_held_tracks(self, active_track_ids: Sequence[int]) -> List[TrackState]:
        """
        Return recently seen tracks that dropped out temporarily (within hold_missing_seconds)
        so weak webcam frames / light flicker don't cause detections to blink out.
        """
        if self.hold_missing_seconds <= 0.0:
            return []
        active_set = set(active_track_ids)
        now = time.monotonic()
        held: List[TrackState] = []
        for tid, st in self._tracks.items():
            if tid in active_set:
                continue
            if st.smoothed_probs is None or st.stable_class_idx is None:
                continue
            frames_missed = self._frame_counter - st.last_seen_frame
            if (now - st.last_seen_ts) <= self.hold_missing_seconds or frames_missed <= 2:
                held.append(st)
        held.sort(key=lambda s: s.last_bbox[0])
        return held

    def needs_classification(self, track_id: int) -> bool:
        """
        Decide whether to run the classifier for this banana on the current frame.
        Always classifies immediately on the first 2 observations for fast responsiveness,
        then runs every `classify_interval` frames to maximize CPU FPS.
        """
        st = self._tracks.get(track_id)
        if st is None or st.smoothed_probs is None:
            return True
        if st.num_classifications < 2:
            return True
        return (self._frame_counter - st.last_classified_frame) >= self.classify_interval

    def update_probs(
        self,
        track_id: int,
        raw_probs: np.ndarray,
        quality_weight: float = 1.0,
        peel_stats: Optional[Dict[str, float]] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Update track EMA probability vector using Quality-Weighted EMA and apply hysteresis.
        Low-quality (blurry/edge-clipped) frames receive reduced alpha, while severely blurred
        frames (quality_weight <= 0.05) do not overwrite an already-valid track estimate.
        """
        p = np.asarray(raw_probs, dtype=np.float32)
        p_sum = float(np.sum(p))
        if p_sum > 0:
            p = p / p_sum

        st = self._tracks.get(track_id)
        if st is None:
            st = TrackState(
                track_id=track_id,
                last_bbox=[0.0, 0.0, 0.0, 0.0],
                last_seen_frame=self._frame_counter,
                last_seen_ts=time.monotonic(),
            )
            self._tracks[track_id] = st

        q = float(np.clip(quality_weight, 0.0, 1.0))

        if st.smoothed_probs is None:
            st.smoothed_probs = p.copy()
            if peel_stats is not None:
                st.last_peel_stats = peel_stats
        elif q > 0.05:
            eff_alpha = float(np.clip(self.ema_alpha * q, 0.05, 1.0))
            st.smoothed_probs = eff_alpha * p + (1.0 - eff_alpha) * st.smoothed_probs
            st.smoothed_probs /= max(1e-8, float(np.sum(st.smoothed_probs)))
            if peel_stats is not None:
                st.last_peel_stats = peel_stats
        # If q <= 0.05 and track already initialized, preserve previous sharp smoothed_probs

        st.num_classifications += 1
        st.last_classified_frame = self._frame_counter

        candidate_idx = int(np.argmax(st.smoothed_probs))
        if st.stable_class_idx is None:
            st.stable_class_idx = candidate_idx
        elif candidate_idx != st.stable_class_idx:
            cand_prob = float(st.smoothed_probs[candidate_idx])
            curr_prob = float(st.smoothed_probs[st.stable_class_idx])
            if cand_prob >= curr_prob + self.hysteresis_margin or cand_prob >= 0.60:
                st.stable_class_idx = candidate_idx

        return st.smoothed_probs.copy(), int(st.stable_class_idx)

    def get_cached_probs(self, track_id: int) -> Optional[Tuple[np.ndarray, int]]:
        """Retrieve cached smoothed probabilities and stable class index for skipped frames."""
        st = self._tracks.get(track_id)
        if st is None or st.smoothed_probs is None or st.stable_class_idx is None:
            return None
        return st.smoothed_probs.copy(), int(st.stable_class_idx)

    def get_cached_peel_stats(self, track_id: int) -> Optional[Dict[str, float]]:
        st = self._tracks.get(track_id)
        return st.last_peel_stats if st is not None else None
