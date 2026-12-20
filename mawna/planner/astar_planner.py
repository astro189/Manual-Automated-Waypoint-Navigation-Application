"""Turn-penalized, collision-aware dynamic weighted A* planner for MAWNA."""

from dataclasses import dataclass, field
import heapq
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class Spot:
    """Represents a single traversable grid cell extracted from map contours."""

    x: int
    y: int
    w: int
    h: int
    id: int
    neighbors: List[Tuple[int, str]] = field(default_factory=list)
    edge_score: float = 1.0
    dynamic_penalty: float = 0.0
    blocked: bool = False

    @property
    def centre(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)


@dataclass
class DynamicObstacle:
    """Vision-detected obstacle projected onto map pixel coordinates."""

    cx: float
    cy: float
    hard_radius_px: float
    safety_radius_px: float
    penalty_weight: float = 2500.0
    label: str = "hazard"


@dataclass
class PlanResult:
    """Result returned by DynamicAStarPlanner."""

    path_ids: List[int]
    path_pixels: List[Tuple[int, int]]
    expanded_nodes: int
    total_cost: float
    start_id: int
    goal_id: int
    replanned_around_hazards: bool = False


def detect_aruco_markers(img: np.ndarray, draw: bool = False) -> Tuple[Optional[Tuple[int, int]], Optional[np.ndarray], Optional[Tuple[int, int]]]:
    """Detect DICT_4X4_1000 ArUco markers using OpenCV 4.5-4.10+ compatible APIs."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    aruco = cv2.aruco

    if hasattr(aruco, "getPredefinedDictionary"):
        marker_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_1000)
        parameters = aruco.DetectorParameters()
        detector = aruco.ArucoDetector(marker_dict, parameters)
        marker_corners, marker_ids, _ = detector.detectMarkers(gray)
    else:
        marker_dict = aruco.Dictionary_get(aruco.DICT_4X4_1000)
        parameters = aruco.DetectorParameters_create()
        marker_corners, marker_ids, _ = aruco.detectMarkers(
            gray, marker_dict, parameters=parameters
        )

    if not marker_corners or marker_ids is None:
        return None, None, None

    corners = marker_corners[0].reshape(4, 2).astype(np.int32)
    if draw:
        cv2.polylines(img, [corners], True, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(
            img,
            f"id:{int(marker_ids[0][0])}",
            tuple(corners[0].tolist()),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            (0, 0, 255),
            thickness=1,
        )

    peri = cv2.arcLength(corners, True)
    approx = cv2.approxPolyDP(corners, 0.2 * peri, True)
    x, y, w, h = cv2.boundingRect(approx)
    if corners[0][0] - int(corners[0][0]) >= 0.5:
        x += 1
    if corners[0][1] - int(corners[0][1]) >= 0.5:
        y += 1
    center = (x + 1 + w // 2, y + 1 + h // 2)
    return (x, y + 1), marker_ids, center


def path_turn_cost(current_dir: str, neighbor_dir: str, step_cost: float = 116.0) -> float:
    """Compute step + turn penalty matching MAWNA's Phase-2 kinematic turn cost."""
    if current_dir == neighbor_dir:
        turn_cost = 0.0
    elif current_dir in ("F", "B"):
        turn_cost = 500.0 if neighbor_dir in ("L", "R") else 1000.0
    elif current_dir in ("L", "R"):
        turn_cost = 500.0 if neighbor_dir in ("F", "B") else 1000.0
    else:
        turn_cost = 0.0
    return turn_cost + step_cost


class DynamicAStarPlanner:
    """Extracts traversable grid cells from a map image and runs dynamic weighted A*."""

    def __init__(
        self,
        map_image: np.ndarray,
        weight: float = 1.5,
        min_cell_area: float = 50.0,
        use_turn_penalty: bool = True,
        use_collision_awareness: bool = True,
    ):
        self.base_image = map_image.copy()
        self.weight = weight
        self.min_cell_area = min_cell_area
        self.use_turn_penalty = use_turn_penalty
        self.use_collision_awareness = use_collision_awareness
        self.spots: List[Spot] = []
        self.min_contours: List[np.ndarray] = []
        self.aruco_top_left: Optional[Tuple[int, int]] = None
        self.aruco_center: Optional[Tuple[int, int]] = None
        self.aruco_ids: Optional[np.ndarray] = None
        self.start_id: int = 0
        self.w_avg: float = 0.0
        self.h_avg: float = 0.0
        self._build_graph()

    @classmethod
    def from_file(
        cls,
        map_path: Path,
        weight: float = 1.5,
        use_turn_penalty: bool = True,
        use_collision_awareness: bool = True,
    ) -> "DynamicAStarPlanner":
        img = cv2.imread(str(map_path))
        if img is None:
            raise FileNotFoundError(f"Map image not found: {map_path}")
        return cls(
            img,
            weight=weight,
            use_turn_penalty=use_turn_penalty,
            use_collision_awareness=use_collision_awareness,
        )

    def _build_graph(self) -> None:
        work = self.base_image.copy()
        self.aruco_top_left, self.aruco_ids, self.aruco_center = detect_aruco_markers(work, draw=False)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        canny = cv2.Canny(gray, 255, 255)
        contours, _ = cv2.findContours(canny, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        self.spots.clear()
        self.min_contours.clear()
        w_all: List[int] = []
        h_all: List[int] = []
        cell_id = 0

        for contour in contours:
            if cv2.contourArea(contour) <= self.min_cell_area:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.1 * peri, True)
            x, y, w, h = cv2.boundingRect(approx)
            self.min_contours.append(approx)
            self.spots.append(Spot(x=x, y=y, w=w, h=h, id=cell_id))
            w_all.append(w)
            h_all.append(h)
            if self.aruco_top_left is not None and (x, y) == self.aruco_top_left:
                self.start_id = cell_id
            cell_id += 1

        if not self.spots:
            raise RuntimeError("No grid cells detected in map image.")

        # Fallback start detection via nearest cell center to ArUco marker center
        if self.aruco_center is not None and self.spots[self.start_id].id == 0:
            ax, ay = self.aruco_center
            best_id = min(
                range(len(self.spots)),
                key=lambda idx: (self.spots[idx].centre[0] - ax) ** 2 + (self.spots[idx].centre[1] - ay) ** 2,
            )
            if self.aruco_top_left is None or (self.spots[self.start_id].x, self.spots[self.start_id].y) != self.aruco_top_left:
                self.start_id = best_id

        self.w_avg = float(np.mean(w_all))
        self.h_avg = float(np.mean(h_all))
        self._centres_xy = np.array([s.centre for s in self.spots], dtype=np.float64)

        # Fast spatial neighbor lookup using bounding-box center offsets
        for spot in self.spots:
            cx, cy = spot.centre
            for i, cnt in enumerate(self.min_contours):
                if i == spot.id:
                    continue
                if cv2.pointPolygonTest(cnt, (cx + self.w_avg, cy), False) == 1:
                    spot.neighbors.append((i, "R"))
                elif cv2.pointPolygonTest(cnt, (cx - self.w_avg, cy), False) == 1:
                    spot.neighbors.append((i, "L"))
                elif cv2.pointPolygonTest(cnt, (cx, cy + self.h_avg), False) == 1:
                    spot.neighbors.append((i, "B"))
                elif cv2.pointPolygonTest(cnt, (cx, cy - self.h_avg), False) == 1:
                    spot.neighbors.append((i, "F"))

        corner = False
        for spot in self.spots:
            if len(spot.neighbors) < 4:
                spot.edge_score = 1000.0
                corner = True
            else:
                if corner:
                    spot.edge_score = 500.0
                corner = False

    def clear_dynamic_obstacles(self) -> None:
        for spot in self.spots:
            spot.dynamic_penalty = 0.0
            spot.blocked = False

    def apply_dynamic_obstacles(self, obstacles: Sequence[DynamicObstacle]) -> None:
        """Project vision-detected dynamic hazards onto cell penalties and block flags."""
        self.clear_dynamic_obstacles()
        if not obstacles or not self.spots:
            return
        cx = self._centres_xy[:, 0]
        cy = self._centres_xy[:, 1]
        blocked_mask = np.zeros(len(self.spots), dtype=bool)
        penalties = np.zeros(len(self.spots), dtype=np.float64)

        for obs in obstacles:
            dists = np.hypot(cx - obs.cx, cy - obs.cy)
            hard = dists <= obs.hard_radius_px
            blocked_mask |= hard
            halo = (~hard) & (dists <= obs.safety_radius_px)
            if np.any(halo):
                denom = max(1.0, obs.safety_radius_px - obs.hard_radius_px)
                ratios = 1.0 - (dists[halo] - obs.hard_radius_px) / denom
                penalties[halo] = np.maximum(penalties[halo], obs.penalty_weight * ratios)

        blocked_mask[self.start_id] = False
        for idx, spot in enumerate(self.spots):
            if blocked_mask[idx]:
                spot.blocked = True
                spot.dynamic_penalty = float("inf")
            elif penalties[idx] > 0.0:
                spot.dynamic_penalty = float(penalties[idx])

    def plan(
        self,
        goal_id: int,
        start_id: Optional[int] = None,
        obstacles: Optional[Sequence[DynamicObstacle]] = None,
    ) -> PlanResult:
        """Run Turn-Penalized Collision-Aware Dynamic Weighted A* from start_id to goal_id."""
        sid = self.start_id if start_id is None else start_id
        if obstacles is not None:
            self.apply_dynamic_obstacles(obstacles)
            self.spots[goal_id].blocked = False
            self.spots[sid].blocked = False

        n = len(self.spots)
        end_cx, end_cy = self.spots[goal_id].centre
        hue = [abs(s.centre[0] - end_cx) + abs(s.centre[1] - end_cy) for s in self.spots]

        open_heap: List[Tuple[float, int, int, str]] = [(0.0, 0, sid, "F")]
        count = 0
        came_from: List[int] = [-1] * n
        g_score: List[float] = [float("inf")] * n
        g_score[sid] = 0.0
        open_hash = {sid}
        expanded = 0
        use_turn = self.use_turn_penalty
        use_col = self.use_collision_awareness
        weight = self.weight

        while open_heap:
            _, _, current, current_dir = heapq.heappop(open_heap)
            if current not in open_hash:
                continue
            open_hash.remove(current)
            expanded += 1
            if current == goal_id:
                break

            cur_g = g_score[current]
            for neighbor_id, neighbor_dir in self.spots[current].neighbors:
                nb = self.spots[neighbor_id]
                if nb.blocked:
                    continue
                turn_step = path_turn_cost(current_dir, neighbor_dir) if use_turn else 116.0
                dyn_pen = nb.dynamic_penalty if use_col else 0.0
                edge_pen = nb.edge_score if use_col else 0.0
                tentative_g = cur_g + turn_step + dyn_pen
                if tentative_g < g_score[neighbor_id]:
                    came_from[neighbor_id] = current
                    g_score[neighbor_id] = tentative_g
                    h_nb = hue[neighbor_id]
                    if tentative_g < h_nb:
                        f_val = tentative_g + h_nb + edge_pen
                    else:
                        f_val = (tentative_g + (2.0 * weight - 1.0) * h_nb) / weight + edge_pen
                    if neighbor_id not in open_hash:
                        count += 1
                        heapq.heappush(open_heap, (f_val, count, neighbor_id, neighbor_dir))
                        open_hash.add(neighbor_id)

        path_ids: List[int] = []
        if goal_id == sid or came_from[goal_id] != -1:
            cur = goal_id
            while cur != -1:
                path_ids.append(cur)
                cur = came_from[cur]
            path_ids.reverse()

        path_pixels = [
            (int(round(self.spots[idx].centre[0])), int(round(self.spots[idx].centre[1])))
            for idx in path_ids
        ]
        return PlanResult(
            path_ids=path_ids,
            path_pixels=path_pixels,
            expanded_nodes=expanded,
            total_cost=g_score[goal_id],
            start_id=sid,
            goal_id=goal_id,
            replanned_around_hazards=bool(obstacles),
        )

    def render_plan(
        self,
        result: PlanResult,
        obstacles: Optional[Sequence[DynamicObstacle]] = None,
        baseline_result: Optional[PlanResult] = None,
        title: str = "",
    ) -> np.ndarray:
        """Render the map, safety halos, baseline path, and dynamic re-routed path."""
        canvas = self.base_image.copy()

        # Shade dynamic penalty cells & blocked cells
        for spot in self.spots:
            if spot.blocked:
                cv2.rectangle(
                    canvas,
                    (spot.x, spot.y),
                    (spot.x + spot.w, spot.y + spot.h),
                    (0, 0, 180),
                    thickness=cv2.FILLED,
                )
            elif spot.dynamic_penalty > 0:
                cv2.rectangle(
                    canvas,
                    (spot.x, spot.y),
                    (spot.x + spot.w, spot.y + spot.h),
                    (0, 180, 255),
                    thickness=cv2.FILLED,
                )

        # Optional baseline dashed/thin overlay
        if baseline_result and len(baseline_result.path_pixels) > 1:
            pts = np.array(baseline_result.path_pixels, dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (180, 180, 180), thickness=6, lineType=cv2.LINE_AA)

        # Active path
        for idx in result.path_ids:
            s = self.spots[idx]
            cv2.rectangle(
                canvas,
                (s.x + 2, s.y + 2),
                (s.x + s.w - 2, s.y + s.h - 2),
                (0, 140, 255),
                thickness=cv2.FILLED,
            )

        if len(result.path_pixels) > 1:
            pts = np.array(result.path_pixels, dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (255, 80, 0), thickness=5, lineType=cv2.LINE_AA)

        # Start & Goal markers
        if result.path_pixels:
            cv2.circle(canvas, result.path_pixels[0], 18, (0, 220, 0), -1)
            cv2.circle(canvas, result.path_pixels[-1], 18, (255, 0, 200), -1)

        # Draw dynamic obstacle circles + labels
        font_scale_obs = max(0.75, canvas.shape[1] / 2200.0)
        thick_obs = max(2, int(round(canvas.shape[1] / 1800.0)))
        if obstacles:
            for obs in obstacles:
                center = (int(round(obs.cx)), int(round(obs.cy)))
                cv2.circle(canvas, center, int(round(obs.safety_radius_px)), (0, 215, 255), max(3, thick_obs + 2))
                cv2.circle(canvas, center, int(round(obs.hard_radius_px)), (0, 0, 255), max(3, thick_obs + 2))
                cv2.putText(
                    canvas,
                    obs.label,
                    (max(20, center[0] - 180), max(int(120 * font_scale_obs), center[1] - int(obs.hard_radius_px) - 24)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale_obs,
                    (0, 0, 255),
                    thick_obs,
                    cv2.LINE_AA,
                )

        if title:
            banner_h = max(52, int(canvas.shape[0] * 0.055))
            font_scale = max(0.9, canvas.shape[1] / 1500.0)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], banner_h), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                title,
                (24, int(banner_h * 0.7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                max(2, int(round(font_scale * 1.4))),
                cv2.LINE_AA,
            )
        return canvas


def evaluate_path_metrics(
    planner: DynamicAStarPlanner,
    result: PlanResult,
    latency_ms: float = 0.0,
    obstacles: Optional[Sequence[DynamicObstacle]] = None,
) -> Dict[str, object]:
    """Compute path length, 90/180-deg turn count, wall-proximity cells, and hazard clearance."""
    path_ids = result.path_ids
    turns_90 = 0
    turns_180 = 0
    prev_dir: Optional[str] = None
    path_length_px = 0.0

    for i in range(len(path_ids) - 1):
        u_id, v_id = path_ids[i], path_ids[i + 1]
        ux, uy = planner.spots[u_id].centre
        vx, vy = planner.spots[v_id].centre
        path_length_px += float(np.hypot(vx - ux, vy - uy))

        step_dir = next((d for nb_id, d in planner.spots[u_id].neighbors if nb_id == v_id), None)
        if step_dir is None:
            dx, dy = vx - ux, vy - uy
            if abs(dx) >= abs(dy):
                step_dir = "R" if dx >= 0 else "L"
            else:
                step_dir = "B" if dy >= 0 else "F"
        if prev_dir is not None and step_dir != prev_dir:
            if (prev_dir in ("F", "B") and step_dir in ("L", "R")) or (
                prev_dir in ("L", "R") and step_dir in ("F", "B")
            ):
                turns_90 += 1
            else:
                turns_180 += 1
        prev_dir = step_dir

    wall_adjacent = sum(1 for cid in path_ids if len(planner.spots[cid].neighbors) < 4)
    collision_zone_cells = sum(1 for cid in path_ids if planner.spots[cid].edge_score >= 500.0)

    min_clearance_px: Optional[float] = None
    if obstacles and path_ids:
        dists = [
            float(np.hypot(planner.spots[cid].centre[0] - obs.cx, planner.spots[cid].centre[1] - obs.cy))
            for cid in path_ids
            for obs in obstacles
        ]
        min_clearance_px = round(min(dists), 2)

    return {
        "path_len_cells": len(path_ids),
        "path_length_px": round(path_length_px, 1),
        "turns_90": turns_90,
        "turns_180": turns_180,
        "total_turns": turns_90 + turns_180,
        "wall_adjacent_cells": wall_adjacent,
        "collision_zone_cells": collision_zone_cells,
        "min_hazard_clearance_px": min_clearance_px,
        "expanded_nodes": result.expanded_nodes,
        "latency_ms": round(latency_ms, 3),
    }
