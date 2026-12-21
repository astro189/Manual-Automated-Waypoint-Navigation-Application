"""IoU + velocity tracker, Time-to-Collision safety scoring, privacy redaction, and HUD overlay."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mawna.vision.detector import Detection


@dataclass
class TrackedObject:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_name: str
    safety_class: str
    vx: float = 0.0
    vy: float = 0.0
    age: int = 1
    risk_level: str = "SAFE"

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    xx1 = max(a[0], b[0])
    yy1 = max(a[1], b[1])
    xx2 = min(a[2], b[2])
    yy2 = min(a[3], b[3])
    iw = max(0.0, xx2 - xx1)
    ih = max(0.0, yy2 - yy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class MultiObjectTracker:
    """Lightweight IoU + EMA velocity tracker for real-time edge streams."""

    def __init__(self, iou_thresh: float = 0.28, max_missed: int = 6):
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: Dict[int, TrackedObject] = {}
        self.missed: Dict[int, int] = {}

    def update(self, detections: Sequence[Detection], frame_shape: Tuple[int, int, int]) -> Tuple[List[TrackedObject], str]:
        h, w = frame_shape[:2]
        matched_tracks = set()
        matched_dets = set()

        # Predict simple constant-velocity shift before matching
        predicted_boxes: Dict[int, Tuple[float, float, float, float]] = {}
        for tid, trk in self.tracks.items():
            predicted_boxes[tid] = (
                trk.x1 + trk.vx,
                trk.y1 + trk.vy,
                trk.x2 + trk.vx,
                trk.y2 + trk.vy,
            )

        pairs = []
        for di, det in enumerate(detections):
            dbox = (det.x1, det.y1, det.x2, det.y2)
            for tid, pbox in predicted_boxes.items():
                if self.tracks[tid].class_name != det.class_name:
                    continue
                val = _iou(dbox, pbox)
                if val >= self.iou_thresh:
                    pairs.append((val, tid, di))
        pairs.sort(reverse=True)

        for _, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            det = detections[di]
            prev = self.tracks[tid]
            pcx, pcy = prev.center
            dcx, dcy = det.center
            vx = 0.6 * prev.vx + 0.4 * (dcx - pcx)
            vy = 0.6 * prev.vy + 0.4 * (dcy - pcy)
            self.tracks[tid] = TrackedObject(
                track_id=tid,
                x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2,
                score=det.score,
                class_name=det.class_name,
                safety_class=det.safety_class,
                vx=vx, vy=vy,
                age=prev.age + 1,
            )
            self.missed[tid] = 0
            matched_tracks.add(tid)
            matched_dets.add(di)

        # Age out unmatched tracks
        for tid in list(self.tracks.keys()):
            if tid not in matched_tracks:
                self.missed[tid] = self.missed.get(tid, 0) + 1
                if self.missed[tid] > self.max_missed:
                    del self.tracks[tid]
                    del self.missed[tid]

        # Spawn new tracks
        for di, det in enumerate(detections):
            if di in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = TrackedObject(
                track_id=tid,
                x1=det.x1, y1=det.y1, x2=det.x2, y2=det.y2,
                score=det.score,
                class_name=det.class_name,
                safety_class=det.safety_class,
            )
            self.missed[tid] = 0

        # Assess corridor safety risk
        frame_risk = "NOMINAL"
        active_list: List[TrackedObject] = []
        corridor_x1, corridor_x2 = 0.22 * w, 0.78 * w
        for tid, trk in self.tracks.items():
            if self.missed.get(tid, 0) > 0:
                continue
            cx, _ = trk.center
            in_corridor = corridor_x1 <= cx <= corridor_x2
            rel_bottom = trk.y2 / max(1.0, float(h))
            rel_height = (trk.y2 - trk.y1) / max(1.0, float(h))

            if trk.safety_class == "TRAFFIC_SIGN" and trk.class_name == "stop sign":
                trk.risk_level = "CAUTION"
                if frame_risk == "NOMINAL":
                    frame_risk = "CAUTION_STOP_SIGN"
            elif in_corridor and (rel_bottom > 0.76 or rel_height > 0.52):
                trk.risk_level = "HAZARD"
                frame_risk = "HAZARD_REROUTE"
            elif in_corridor and (rel_bottom > 0.56 or rel_height > 0.25):
                trk.risk_level = "CAUTION"
                if frame_risk == "NOMINAL":
                    frame_risk = "CAUTION_SLOW"
            else:
                trk.risk_level = "SAFE"
            active_list.append(trk)

        return active_list, frame_risk


# def apply_privacy_redaction(frame: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
#     """Apply edge privacy blurring on faces (upper person ROI) and vehicle license plates."""
#     out = frame.copy()
#     h, w = out.shape[:2]
#     for det in detections:
#         x1 = max(0, int(det.x1))
#         y1 = max(0, int(det.y1))
#         x2 = min(w, int(det.x2))
#         y2 = min(h, int(det.y2))
#         bw, bh = x2 - x1, y2 - y1
#         if bw < 12 or bh < 12:
#             continue

#         if det.safety_class == "PEDESTRIAN":
#             # Upper 35% of person bbox (face/head privacy region)
#             ry2 = min(y2, y1 + max(8, int(0.35 * bh)))
#             roi = out[y1:ry2, x1:x2]
#             if roi.size > 0:
#                 out[y1:ry2, x1:x2] = cv2.GaussianBlur(roi, (23, 23), 0)
#         elif det.safety_class == "VEHICLE":
#             # Lower-center bumper zone (plate privacy region)
#             px1 = min(x2, x1 + int(0.25 * bw))
#             px2 = max(px1 + 1, x2 - int(0.25 * bw))
#             py1 = max(y1, y1 + int(0.65 * bh))
#             py2 = min(y2, y1 + int(0.92 * bh))
#             roi = out[py1:py2, px1:px2]
#             if roi.size > 0:
#                 out[py1:py2, px1:px2] = cv2.GaussianBlur(roi, (19, 19), 0)
#     return out


def draw_safety_hud(
    frame: np.ndarray,
    tracks: Sequence[TrackedObject],
    frame_risk: str,
    infer_ms: float,
    backend_label: str,
    corridor_path_px: Optional[List[Tuple[int, int]]] = None,
    zone_summary: Optional[str] = None,
) -> np.ndarray:
    """Overlay ego safety corridor, tracks, A* local path, and edge telemetry HUD."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Ego safety corridor polygon
    # poly = np.array(
    #     [
    #         [int(0.22 * w), h - 1],
    #         [int(0.36 * w), int(0.55 * h)],
    #         [int(0.64 * w), int(0.55 * h)],
    #         [int(0.78 * w), h - 1],
    #     ],
    #     dtype=np.int32,
    # )
    # corridor_color = (0, 200, 0) if frame_risk == "NOMINAL" else (
    #     (0, 190, 255) if "CAUTION" in frame_risk else (0, 0, 255)
    # )
    # cv2.polylines(vis, [poly], True, corridor_color, 2, cv2.LINE_AA)

    # if corridor_path_px and len(corridor_path_px) > 1:
    #     pts = np.array(corridor_path_px, dtype=np.int32)
    #     # cv2.polylines(vis, [pts], False, (255, 160, 0), 4, cv2.LINE_AA)
    #     for p in corridor_path_px[::2]:
    #         cv2.circle(vis, p, 4, (255, 220, 0), -1)

    risk_colors = {
        "SAFE": (60, 220, 60),
        "CAUTION": (0, 200, 255),
        "HAZARD": (0, 0, 255),
    }

    for trk in tracks:
        color = risk_colors.get(trk.risk_level, (200, 200, 200))
        p1 = (int(trk.x1), max(40, int(trk.y1)))
        p2 = (int(trk.x2), int(trk.y2))
        cv2.rectangle(vis, p1, p2, color, 2)
        label = f"#{trk.track_id} {trk.class_name} {trk.score:.2f} [{trk.risk_level}]"
        label_y_top = max(40, p1[1] - 22)
        label_y_bot = label_y_top + 22
        cv2.rectangle(vis, (p1[0], label_y_top), (min(w, p1[0] + len(label) * 8 + 6), label_y_bot), color, -1)
        cv2.putText(
            vis, label, (p1[0] + 4, label_y_bot - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA,
        )

    # Top telemetry bar
    cv2.rectangle(vis, (0, 0), (w, 38), (18, 18, 18), -1)
    fps = 1000.0 / infer_ms if infer_ms > 0 else 0.0
    hud_text = f"MAWNA Edge Vision [{backend_label}] | {infer_ms:.1f}ms ({fps:.1f} FPS) | State: {frame_risk}"
    if zone_summary:
        hud_text += f" | Zone: {zone_summary}"
    cv2.putText(
        vis, hud_text, (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )
    return vis
