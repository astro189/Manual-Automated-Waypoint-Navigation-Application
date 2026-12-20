"""MAWNA Planner Studio: Professional interactive map for single & 2-algo planner comparison.

Features:
- Switchable maps: Final_Map1, Slalom Grid, Custom PNG (--map), and interactive Map Builder.
- Dynamic obstacles: Click/drag to place stationary or moving patrolling hazards with configurable radii.
- Compare Mode (Split-View or Overlay): Run two algorithms simultaneously with live Speed & Safety scorecard.
- Robot simulation: Animate robot step-by-step while moving hazards force live incremental replanning.
"""

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from mawna.planner.astar_planner import (
    DynamicAStarPlanner,
    DynamicObstacle,
    PlanResult,
    evaluate_path_metrics,
)
from mawna.planner.compare_planners import (
    RegularDStarLitePlanner,
    build_synthetic_slalom_map,
)
from mawna.planner.dstar_planner import DynamicDStarLitePlanner

REPO_ROOT = Path(__file__).resolve().parent
ALGORITHMS: Tuple[str, ...] = (
    "Regular A*",
    "MAWNA A*",
    "Regular D* Lite",
    "MAWNA D* Lite",
)
MAPS: Tuple[str, ...] = ("Final_Map1", "Slalom Grid", "Map Builder")
VIEW_MODES: Tuple[str, ...] = ("Single", "Compare Split", "Compare Overlay")
RADII_PRESETS: Dict[str, Tuple[float, float]] = {
    "Small": (0.75, 1.6),
    "Medium": (1.15, 2.35),
    "Large": (1.6, 3.1),
}


@dataclass
class InteractiveObstacle:
    """Dynamic hazard placed by the user (stationary or patrolling)."""

    cx: float
    cy: float
    hard_radius_px: float
    safety_radius_px: float
    penalty_weight: float = 2800.0
    moving: bool = False
    vx: float = 0.0
    vy: float = 0.0
    label: str = "HAZARD"

    def to_planner_obstacle(self) -> DynamicObstacle:
        return DynamicObstacle(
            cx=self.cx,
            cy=self.cy,
            hard_radius_px=self.hard_radius_px,
            safety_radius_px=self.safety_radius_px,
            penalty_weight=self.penalty_weight,
            label=self.label,
        )


@dataclass
class PlannerRunSnapshot:
    """Stores latest plan result and quality/speed metrics for one algorithm."""

    algo_name: str
    planner: DynamicAStarPlanner
    result: PlanResult
    metrics: Dict[str, object]
    baseline: Optional[PlanResult] = None


@dataclass
class ComparisonVerdict:
    """Head-to-head speed and safety comparison between Algo A and Algo B."""

    speed_winner: str
    speed_detail: str
    safety_winner: str
    safety_detail: str


class MapBuilderGrid:
    """Editable 2D structural grid that exports standard MAWNA contour-ready images."""

    def __init__(self, rows: int = 16, cols: int = 24, cell_px: int = 44):
        self.rows = rows
        self.cols = cols
        self.cell_px = cell_px
        self.walls = np.zeros((rows, cols), dtype=bool)
        self.load_rooms_template()

    def clear(self) -> None:
        self.walls.fill(False)

    def load_rooms_template(self) -> None:
        self.walls.fill(False)
        # Clean indoor room dividers with wide doorways
        self.walls[2:7, 6] = True
        self.walls[9:14, 6] = True
        self.walls[5:11, 12:14] = True
        self.walls[1:6, 18] = True
        self.walls[8:15, 18] = True
        # Ensure corners remain open
        self.walls[0, 0] = False
        self.walls[self.rows - 1, self.cols - 1] = False

    def set_wall_at_pixel(self, px: float, py: float, blocked: bool) -> bool:
        c = int(px // self.cell_px)
        r = int(py // self.cell_px)
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        if bool(self.walls[r, c]) == blocked:
            return False
        self.walls[r, c] = blocked
        return True

    def render_map_image(self) -> np.ndarray:
        h = self.rows * self.cell_px
        w = self.cols * self.cell_px
        img = np.full((h, w, 3), 255, dtype=np.uint8)
        for r in range(self.rows):
            for c in range(self.cols):
                if self.walls[r, c]:
                    x0, y0 = c * self.cell_px, r * self.cell_px
                    cv2.rectangle(img, (x0, y0), (x0 + self.cell_px, y0 + self.cell_px), (0, 0, 0), -1)
        for r in range(self.rows + 1):
            y = min(h - 1, r * self.cell_px)
            cv2.line(img, (0, y), (w - 1, y), (0, 0, 0), 2)
        for c in range(self.cols + 1):
            x = min(w - 1, c * self.cell_px)
            cv2.line(img, (x, 0), (x, h - 1), (0, 0, 0), 2)
        return img


def build_planner_instance(algo_name: str, map_image: np.ndarray) -> DynamicAStarPlanner:
    """Instantiate one of the 4 supported planner variants on map_image."""
    if algo_name == "Regular A*":
        return DynamicAStarPlanner(
            map_image, weight=1.0, use_turn_penalty=False, use_collision_awareness=False
        )
    if algo_name == "MAWNA A*":
        return DynamicAStarPlanner(
            map_image, weight=1.5, use_turn_penalty=True, use_collision_awareness=True
        )
    if algo_name == "Regular D* Lite":
        return RegularDStarLitePlanner(map_image, weight=1.0)
    if algo_name == "MAWNA D* Lite":
        return DynamicDStarLitePlanner(map_image, weight=1.5)
    raise ValueError(f"Unknown planner algorithm: {algo_name}")


def compute_comparison_verdict(
    snap_a: PlannerRunSnapshot, snap_b: PlannerRunSnapshot
) -> ComparisonVerdict:
    """Determine Speed Winner and Safety Winner between two planner snapshots."""
    ma = snap_a.metrics
    mb = snap_b.metrics

    lat_a = max(0.001, float(ma["latency_ms"]))
    lat_b = max(0.001, float(mb["latency_ms"]))
    if abs(lat_a - lat_b) <= 0.05:
        if ma["expanded_nodes"] <= mb["expanded_nodes"]:
            speed_winner = snap_a.algo_name
            speed_detail = f"{lat_a:.2f}ms ({ma['expanded_nodes']} vs {mb['expanded_nodes']} exp)"
        else:
            speed_winner = snap_b.algo_name
            speed_detail = f"{lat_b:.2f}ms ({mb['expanded_nodes']} vs {ma['expanded_nodes']} exp)"
    elif lat_a < lat_b:
        ratio = lat_b / lat_a
        speed_winner = snap_a.algo_name
        speed_detail = f"{ratio:.2f}x faster ({lat_a:.2f}ms vs {lat_b:.2f}ms)"
    else:
        ratio = lat_a / lat_b
        speed_winner = snap_b.algo_name
        speed_detail = f"{ratio:.2f}x faster ({lat_b:.2f}ms vs {lat_a:.2f}ms)"

    # Safety score (lower risk = safer): prioritizes obstacle reachability, low wall hugging,
    # low hazard halo intrusion, and fewer sharp 90-deg turns.
    def _risk_score(snap: PlannerRunSnapshot) -> float:
        m = snap.metrics
        if int(m["path_len_cells"]) == 0:
            return 1e9
        wall = float(m["wall_adjacent_cells"])
        halo = float(m["collision_zone_cells"])
        turns = float(m["turns_90"])
        clr = m["min_hazard_clearance_px"]
        clr_bonus = float(clr) * 0.05 if clr is not None else 0.0
        return wall * 3.0 + halo * 2.0 + turns * 1.5 - clr_bonus

    ra = _risk_score(snap_a)
    rb = _risk_score(snap_b)
    if ra >= 1e8 and rb >= 1e8:
        safety_winner = "Tie (No Path)"
        safety_detail = "Both planners blocked"
    elif abs(ra - rb) < 0.25:
        safety_winner = "Tie"
        safety_detail = f"Wall:{ma['wall_adjacent_cells']} Turns:{ma['turns_90']}"
    elif ra < rb:
        safety_winner = snap_a.algo_name
        safety_detail = (
            f"Wall:{ma['wall_adjacent_cells']} vs {mb['wall_adjacent_cells']} | "
            f"Turns:{ma['turns_90']} vs {mb['turns_90']}"
        )
    else:
        safety_winner = snap_b.algo_name
        safety_detail = (
            f"Wall:{mb['wall_adjacent_cells']} vs {ma['wall_adjacent_cells']} | "
            f"Turns:{mb['turns_90']} vs {ma['turns_90']}"
        )

    return ComparisonVerdict(
        speed_winner=speed_winner,
        speed_detail=speed_detail,
        safety_winner=safety_winner,
        safety_detail=safety_detail,
    )


class PlannerStudioState:
    """Headless simulation state & planner manager powering PlannerStudioUI."""

    def __init__(
        self,
        map_key: str = "Final_Map1",
        custom_map_path: Optional[Path] = None,
        view_mode: str = "Compare Split",
        algo_a: str = "Regular A*",
        algo_b: str = "MAWNA D* Lite",
    ):
        self.custom_map_path = custom_map_path
        self.map_builder = MapBuilderGrid(rows=16, cols=24, cell_px=44)
        self.map_key = map_key if map_key in MAPS or custom_map_path else "Final_Map1"
        self.view_mode = view_mode if view_mode in VIEW_MODES else "Compare Split"
        self.algo_a = algo_a if algo_a in ALGORITHMS else "Regular A*"
        self.algo_b = algo_b if algo_b in ALGORITHMS else "MAWNA D* Lite"

        self.active_tool: str = "Hazard"
        self.radius_preset: str = "Medium"
        self.show_safety_field: bool = True
        self.sim_playing: bool = False

        self.map_image: np.ndarray = np.zeros((10, 10, 3), dtype=np.uint8)
        self.planner_a: Optional[DynamicAStarPlanner] = None
        self.planner_b: Optional[DynamicAStarPlanner] = None
        self.snap_a: Optional[PlannerRunSnapshot] = None
        self.snap_b: Optional[PlannerRunSnapshot] = None
        self.verdict: Optional[ComparisonVerdict] = None

        self.start_id: int = 0
        self.goal_id: int = 0
        self.robot_cell_id: int = 0
        self.obstacles: List[InteractiveObstacle] = []
        self.status_message: str = "Ready. Click map to place dynamic hazards."

        self.load_map(self.map_key)

    def _load_map_image(self, key: str) -> np.ndarray:
        if key == "Custom" and self.custom_map_path is not None:
            img = cv2.imread(str(self.custom_map_path))
            if img is None:
                raise FileNotFoundError(f"Custom map not found: {self.custom_map_path}")
            return img
        if key == "Slalom Grid":
            return build_synthetic_slalom_map(rows=18, cols=24, cell_px=40)
        if key == "Map Builder":
            return self.map_builder.render_map_image()
        default_path = REPO_ROOT / "Photos" / "Final_Map1.png"
        img = cv2.imread(str(default_path))
        if img is None:
            return build_synthetic_slalom_map(rows=18, cols=24, cell_px=40)
        return img

    def load_map(self, key: str, preserve_obstacles: bool = False) -> None:
        self.map_key = key
        self.map_image = self._load_map_image(key)
        self._rebuild_planners(reset_endpoints=not preserve_obstacles)
        if not preserve_obstacles:
            self.obstacles.clear()
        if key == "Map Builder" and self.active_tool not in ("Wall", "Carve", "Hazard", "Moving", "Start", "Goal", "Erase"):
            self.active_tool = "Wall"
        self.replan(incremental=False)

    def _rebuild_planners(self, reset_endpoints: bool = True) -> None:
        self.planner_a = build_planner_instance(self.algo_a, self.map_image)
        self.planner_b = build_planner_instance(self.algo_b, self.map_image)
        spots = self.planner_a.spots

        if reset_endpoints or self.start_id >= len(spots) or self.goal_id >= len(spots):
            if self.map_key == "Final_Map1" and self.planner_a.aruco_center is not None:
                self.start_id = self.planner_a.start_id
            else:
                self.start_id = min(
                    range(len(spots)), key=lambda i: spots[i].centre[0] + spots[i].centre[1]
                )
            self.goal_id = max(
                range(len(spots)), key=lambda i: spots[i].centre[0] + spots[i].centre[1]
            )
            self.robot_cell_id = self.start_id
        self.status_message = f"Loaded {self.map_key} ({len(spots)} traversable cells)."

    def set_algorithms(self, algo_a: Optional[str] = None, algo_b: Optional[str] = None) -> None:
        if algo_a and algo_a in ALGORITHMS and algo_a != self.algo_a:
            self.algo_a = algo_a
            self.planner_a = build_planner_instance(self.algo_a, self.map_image)
        if algo_b and algo_b in ALGORITHMS and algo_b != self.algo_b:
            self.algo_b = algo_b
            self.planner_b = build_planner_instance(self.algo_b, self.map_image)
        self.replan(incremental=False)

    def _run_one(
        self, planner: DynamicAStarPlanner, algo_name: str, incremental: bool
    ) -> PlannerRunSnapshot:
        dyn_obs = [o.to_planner_obstacle() for o in self.obstacles]
        t0 = time.perf_counter()
        if isinstance(planner, (RegularDStarLitePlanner, DynamicDStarLitePlanner)):
            res = planner.plan(
                goal_id=self.goal_id,
                start_id=self.robot_cell_id,
                obstacles=dyn_obs,
                incremental=incremental,
            )
        else:
            res = planner.plan(
                goal_id=self.goal_id,
                start_id=self.robot_cell_id,
                obstacles=dyn_obs,
            )
        ms = (time.perf_counter() - t0) * 1000.0
        metrics = evaluate_path_metrics(planner, res, latency_ms=ms, obstacles=dyn_obs)
        return PlannerRunSnapshot(algo_name=algo_name, planner=planner, result=res, metrics=metrics)

    def replan(self, incremental: bool = True) -> None:
        assert self.planner_a is not None and self.planner_b is not None
        self.snap_a = self._run_one(self.planner_a, self.algo_a, incremental=incremental)
        if self.view_mode != "Single":
            self.snap_b = self._run_one(self.planner_b, self.algo_b, incremental=incremental)
            self.verdict = compute_comparison_verdict(self.snap_a, self.snap_b)
        else:
            self.snap_b = None
            self.verdict = None

    def cell_at_pixel(self, px: float, py: float) -> Optional[int]:
        assert self.planner_a is not None
        for idx, spot in enumerate(self.planner_a.spots):
            if spot.x <= px <= spot.x + spot.w and spot.y <= py <= spot.y + spot.h:
                return idx
        return None

    def add_obstacle(self, px: float, py: float, moving: bool = False) -> None:
        assert self.planner_a is not None
        c_scale = max(self.planner_a.w_avg, self.planner_a.h_avg)
        h_mult, s_mult = RADII_PRESETS[self.radius_preset]
        speed = c_scale * 0.45 if moving else 0.0
        angle = (len(self.obstacles) * 1.15) % (2 * math.pi)
        self.obstacles.append(
            InteractiveObstacle(
                cx=float(px),
                cy=float(py),
                hard_radius_px=c_scale * h_mult,
                safety_radius_px=c_scale * s_mult,
                moving=moving,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                label="MOVING" if moving else "HAZARD",
            )
        )
        self.status_message = f"Added {'moving ' if moving else ''}hazard ({len(self.obstacles)} active)."
        self.replan(incremental=True)

    def remove_nearest_obstacle(self, px: float, py: float, max_dist_px: Optional[float] = None) -> bool:
        if not self.obstacles:
            return False
        assert self.planner_a is not None
        thresh = max_dist_px or max(self.planner_a.w_avg, self.planner_a.h_avg) * 2.5
        best_i = min(
            range(len(self.obstacles)),
            key=lambda i: math.hypot(self.obstacles[i].cx - px, self.obstacles[i].cy - py),
        )
        dist = math.hypot(self.obstacles[best_i].cx - px, self.obstacles[best_i].cy - py)
        if dist <= thresh:
            self.obstacles.pop(best_i)
            self.status_message = f"Removed hazard ({len(self.obstacles)} active)."
            self.replan(incremental=True)
            return True
        return False

    def clear_obstacles(self) -> None:
        self.obstacles.clear()
        self.status_message = "Cleared all dynamic hazards."
        self.replan(incremental=True)

    def inject_midpath_hazards(self) -> None:
        """Drop 2 realistic hazards onto the active path to showcase dynamic re-routing."""
        if not self.snap_a or len(self.snap_a.result.path_pixels) < 6:
            return
        pts = self.snap_a.result.path_pixels
        mid_x, mid_y = pts[len(pts) // 2]
        q3_x, q3_y = pts[(3 * len(pts)) // 4]
        assert self.planner_a is not None
        c_scale = max(self.planner_a.w_avg, self.planner_a.h_avg)
        self.obstacles.extend([
            InteractiveObstacle(
                float(mid_x), float(mid_y), c_scale * 1.15, c_scale * 2.4, 3000.0, label="PEDESTRIAN"
            ),
            InteractiveObstacle(
                float(q3_x), float(q3_y), c_scale * 1.0, c_scale * 2.1, 2400.0, label="STOP_HAZARD"
            ),
        ])
        self.status_message = "Injected mid-path PEDESTRIAN + STOP_HAZARD."
        self.replan(incremental=True)

    def reset_robot(self) -> None:
        self.robot_cell_id = self.start_id
        self.sim_playing = False
        self.status_message = "Robot reset to start."
        self.replan(incremental=False)

    def step_simulation(self) -> None:
        """Advance moving hazards and step robot 1 cell along Algo A's planned path."""
        h, w = self.map_image.shape[:2]
        moved_any = False
        for obs in self.obstacles:
            if not obs.moving:
                continue
            nx = obs.cx + obs.vx
            ny = obs.cy + obs.vy
            if nx < obs.hard_radius_px or nx > w - obs.hard_radius_px:
                obs.vx = -obs.vx
                nx = max(obs.hard_radius_px, min(w - obs.hard_radius_px, nx))
            if ny < obs.hard_radius_px or ny > h - obs.hard_radius_px:
                obs.vy = -obs.vy
                ny = max(obs.hard_radius_px, min(h - obs.hard_radius_px, ny))
            # Bounce off structural black walls
            cid = self.cell_at_pixel(nx, ny)
            if cid is None:
                obs.vx = -obs.vx
                obs.vy = -obs.vy
            else:
                obs.cx, obs.cy = nx, ny
            moved_any = True

        advanced_robot = False
        if self.snap_a and len(self.snap_a.result.path_ids) > 1 and self.robot_cell_id != self.goal_id:
            self.robot_cell_id = self.snap_a.result.path_ids[1]
            advanced_robot = True
            if self.robot_cell_id == self.goal_id:
                self.sim_playing = False
                self.status_message = "Robot reached goal!"

        if moved_any or advanced_robot:
            self.replan(incremental=True)

    def apply_builder_edit(self, px: float, py: float, blocked: bool) -> bool:
        """Edit structural walls in Map Builder mode and rebuild planner graphs."""
        if self.map_key != "Map Builder":
            return False
        if not self.map_builder.set_wall_at_pixel(px, py, blocked):
            return False
        self.map_image = self.map_builder.render_map_image()
        # Preserve valid endpoints where possible
        old_start = self.start_id
        old_goal = self.goal_id
        self.planner_a = build_planner_instance(self.algo_a, self.map_image)
        self.planner_b = build_planner_instance(self.algo_b, self.map_image)
        n = len(self.planner_a.spots)
        if n >= 2:
            self.start_id = min(old_start, n - 1)
            self.goal_id = min(old_goal, n - 1) if old_goal < n else n - 1
            self.robot_cell_id = min(self.robot_cell_id, n - 1)
        self.status_message = f"Map Builder: {'added' if blocked else 'removed'} structural wall ({n} cells)."
        self.replan(incremental=False)
        return True

    def save_custom_map(self, out_dir: Optional[Path] = None) -> Path:
        target_dir = out_dir or (REPO_ROOT / "outputs" / "custom_maps")
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"custom_map_{int(time.time())}.png"
        cv2.imwrite(str(out_path), self.map_image)
        self.status_message = f"Saved map PNG: {out_path.name}"
        return out_path


class PlannerStudioUI:
    """Professional dark-mode Pygame frontend for MAWNA Planner Studio."""

    BG = (13, 18, 26)
    PANEL = (21, 28, 39)
    PANEL_ALT = (28, 37, 52)
    BORDER = (44, 58, 80)
    TEXT = (232, 238, 248)
    MUTED = (148, 163, 184)
    CYAN = (56, 189, 248)
    AMBER = (245, 158, 11)
    GREEN = (16, 185, 129)
    RED = (239, 68, 68)
    MAGENTA = (217, 70, 239)

    def __init__(self, state: PlannerStudioState, width: int = 1520, height: int = 880):
        import pygame

        self.pg = pygame
        self.pg.init()
        self.state = state
        self.width = width
        self.height = height
        self.screen = self.pg.display.set_mode((width, height), self.pg.RESIZABLE)
        self.pg.display.set_caption("MAWNA Planner Studio — Interactive A* & D* Lite Showcase")
        self.clock = self.pg.time.Clock()

        self.font_title = self.pg.font.SysFont("Segoe UI", 18, bold=True)
        self.font_h2 = self.pg.font.SysFont("Segoe UI", 14, bold=True)
        self.font_body = self.pg.font.SysFont("Segoe UI", 13)
        self.font_small = self.pg.font.SysFont("Consolas", 12)

        self.buttons: List[Tuple[object, callable]] = []
        self.viewport_rects: List[Tuple[object, float, float, float, float]] = []
        self.hover_info: str = ""
        self.last_step_t = time.time()
        self.dragging_wall: Optional[bool] = None

    def _draw_pill(self, rect, label: str, active: bool = False, accent=None, on_click=None):
        pg = self.pg
        r = pg.Rect(rect)
        bg = (accent or self.CYAN) if active else self.PANEL_ALT
        fg = (12, 16, 24) if active else self.TEXT
        pg.draw.rect(self.screen, bg, r, border_radius=6)
        if not active:
            pg.draw.rect(self.screen, self.BORDER, r, width=1, border_radius=6)
        txt = self.font_body.render(label, True, fg)
        self.screen.blit(txt, txt.get_rect(center=r.center))
        if on_click is not None:
            self.buttons.append((r, on_click))
        return r

    def _map_surface(self, snap: Optional[PlannerRunSnapshot], overlay_b: Optional[PlannerRunSnapshot] = None) -> np.ndarray:
        """Render clean RGB map canvas with grid, safety field, paths, and dynamic hazards."""
        img = self.state.map_image.copy()
        planner = snap.planner if snap else self.state.planner_a
        assert planner is not None

        # Subtle dark-mode styling of static map cells
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        canvas = np.zeros_like(img)
        canvas[gray > 128] = (232, 238, 246)
        canvas[gray <= 128] = (24, 30, 42)

        # Safety field heatmap (wall/corner edge_score + dynamic halo)
        if self.state.show_safety_field:
            for s in planner.spots:
                if s.blocked:
                    cv2.rectangle(canvas, (s.x + 1, s.y + 1), (s.x + s.w - 1, s.y + s.h - 1), (65, 40, 155), -1)
                elif s.dynamic_penalty > 0:
                    cv2.rectangle(canvas, (s.x + 1, s.y + 1), (s.x + s.w - 1, s.y + s.h - 1), (110, 195, 250), -1)
                elif s.edge_score >= 900:
                    cv2.rectangle(canvas, (s.x + 1, s.y + 1), (s.x + s.w - 1, s.y + s.h - 1), (208, 218, 232), -1)
                elif s.edge_score >= 400:
                    cv2.rectangle(canvas, (s.x + 1, s.y + 1), (s.x + s.w - 1, s.y + s.h - 1), (218, 228, 240), -1)

        # Draw grid lines lightly
        for s in planner.spots:
            cv2.rectangle(canvas, (s.x, s.y), (s.x + s.w, s.y + s.h), (190, 200, 215), 1)

        def _draw_path(res: PlanResult, color_bgr: Tuple[int, int, int], offset: int = 0, thickness: int = 5):
            if len(res.path_pixels) < 2:
                return
            pts = np.array([(x + offset, y + offset) for x, y in res.path_pixels], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, color_bgr, thickness=thickness, lineType=cv2.LINE_AA)
            for p in pts[1:-1:2]:
                cv2.circle(canvas, tuple(p.tolist()), max(3, thickness // 2), (255, 255, 255), -1)

        if snap is not None:
            is_algo_b = (snap is self.state.snap_b)
            col_a = (11, 158, 245) if is_algo_b else (248, 189, 56)  # BGR: Amber vs Cyan
            _draw_path(snap.result, col_a, offset=(-3 if overlay_b else 0), thickness=6)

        if overlay_b is not None:
            _draw_path(overlay_b.result, (11, 158, 245), offset=3, thickness=5)

        # Start, Goal, and Robot markers
        sx, sy = planner.spots[self.state.start_id].centre
        gx, gy = planner.spots[self.state.goal_id].centre
        rx, ry = planner.spots[self.state.robot_cell_id].centre
        rad = max(8, int(min(planner.w_avg, planner.h_avg) * 0.36))
        cv2.circle(canvas, (int(sx), int(sy)), rad, (129, 185, 16), -1)
        cv2.circle(canvas, (int(sx), int(sy)), rad, (255, 255, 255), 2)
        cv2.circle(canvas, (int(gx), int(gy)), rad, (239, 70, 217), -1)
        cv2.circle(canvas, (int(gx), int(gy)), rad, (255, 255, 255), 2)
        if self.state.robot_cell_id != self.state.start_id:
            cv2.circle(canvas, (int(rx), int(ry)), rad, (248, 189, 56), -1)
            cv2.circle(canvas, (int(rx), int(ry)), rad + 2, (15, 23, 42), 2)

        # Dynamic Hazards
        for obs in self.state.obstacles:
            c_pt = (int(obs.cx), int(obs.cy))
            cv2.circle(canvas, c_pt, int(obs.safety_radius_px), (11, 158, 245), 2)
            cv2.circle(canvas, c_pt, int(obs.hard_radius_px), (68, 68, 239), 3)
            if obs.moving:
                tip = (int(obs.cx + obs.vx * 1.8), int(obs.cy + obs.vy * 1.8))
                cv2.arrowedLine(canvas, c_pt, tip, (68, 68, 239), 2, tipLength=0.35)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    def _blit_map_viewport(self, rect, rgb: np.ndarray, header: str, accent) -> None:
        pg = self.pg
        pg.draw.rect(self.screen, self.PANEL, rect, border_radius=8)
        pg.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=8)

        hdr_h = 30
        pg.draw.rect(self.screen, self.PANEL_ALT, (rect.x + 1, rect.y + 1, rect.w - 2, hdr_h), border_radius=6)
        pg.draw.circle(self.screen, accent, (rect.x + 14, rect.y + hdr_h // 2 + 1), 5)
        htxt = self.font_h2.render(header, True, self.TEXT)
        self.screen.blit(htxt, (rect.x + 26, rect.y + 6))

        avail_w = max(20, rect.w - 16)
        avail_h = max(20, rect.h - hdr_h - 14)
        ih, iw = rgb.shape[:2]
        scale = min(avail_w / iw, avail_h / ih)
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox = rect.x + (rect.w - dw) // 2
        oy = rect.y + hdr_h + 6 + (avail_h - dh) // 2

        surf = pg.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        scaled = pg.transform.smoothscale(surf, (dw, dh))
        self.screen.blit(scaled, (ox, oy))
        self.viewport_rects.append((pg.Rect(ox, oy, dw, dh), ox, oy, scale, (iw, ih)))

    def _screen_to_map_pixel(self, sx: int, sy: int) -> Optional[Tuple[float, float]]:
        for vr, ox, oy, scale, _ in self.viewport_rects:
            if vr.collidepoint(sx, sy):
                return ((sx - ox) / scale, (sy - oy) / scale)
        return None

    def render(self) -> None:
        pg = self.pg
        self.buttons.clear()
        self.viewport_rects.clear()
        self.screen.fill(self.BG)

        # --- Top Header Bar ---
        hdr_h = 54
        pg.draw.rect(self.screen, self.PANEL, (0, 0, self.width, hdr_h))
        pg.draw.line(self.screen, self.BORDER, (0, hdr_h), (self.width, hdr_h), 1)
        brand = self.font_title.render("MAWNA PLANNER STUDIO", True, self.CYAN)
        self.screen.blit(brand, (16, 15))

        x_cur = 268
        for mk in MAPS:
            w = 104 if mk != "Map Builder" else 112
            self._draw_pill(
                (x_cur, 11, w, 32),
                mk,
                active=(self.state.map_key == mk),
                accent=self.CYAN,
                on_click=lambda k=mk: self.state.load_map(k),
            )
            x_cur += w + 6

        x_cur += 14
        for vm in VIEW_MODES:
            w = 118 if "Compare" in vm else 78
            self._draw_pill(
                (x_cur, 11, w, 32),
                vm,
                active=(self.state.view_mode == vm),
                accent=self.AMBER if "Compare" in vm else self.CYAN,
                on_click=lambda m=vm: (setattr(self.state, "view_mode", m), self.state.replan(False)),
            )
            x_cur += w + 6

        # Sim action pills on right of header
        x_cur += 14
        self._draw_pill(
            (x_cur, 11, 86, 32),
            "Pause" if self.state.sim_playing else "Play",
            active=self.state.sim_playing,
            accent=self.GREEN,
            on_click=lambda: setattr(self.state, "sim_playing", not self.state.sim_playing),
        )
        self._draw_pill((x_cur + 92, 11, 64, 32), "Step", on_click=self.state.step_simulation)
        self._draw_pill((x_cur + 162, 11, 70, 32), "Reset", on_click=self.state.reset_robot)
        self._draw_pill((x_cur + 238, 11, 96, 32), "Save PNG", on_click=self._save_screenshot)

        # --- Layout Split: Viewport + Right Sidebar ---
        sidebar_w = 360
        pad = 12
        vp_x = pad
        vp_y = hdr_h + pad
        vp_w = max(320, self.width - sidebar_w - pad * 3)
        vp_h = max(300, self.height - hdr_h - pad * 2 - 28)

        if self.state.view_mode == "Compare Split" and self.state.snap_b is not None:
            half_w = (vp_w - pad) // 2
            rgb_a = self._map_surface(self.state.snap_a)
            rgb_b = self._map_surface(self.state.snap_b)
            self._blit_map_viewport(
                pg.Rect(vp_x, vp_y, half_w, vp_h),
                rgb_a,
                f"ALGO A: {self.state.algo_a}",
                self.CYAN,
            )
            self._blit_map_viewport(
                pg.Rect(vp_x + half_w + pad, vp_y, half_w, vp_h),
                rgb_b,
                f"ALGO B: {self.state.algo_b}",
                self.AMBER,
            )
        elif self.state.view_mode == "Compare Overlay" and self.state.snap_b is not None:
            rgb_ov = self._map_surface(self.state.snap_a, overlay_b=self.state.snap_b)
            self._blit_map_viewport(
                pg.Rect(vp_x, vp_y, vp_w, vp_h),
                rgb_ov,
                f"OVERLAY: {self.state.algo_a} (Cyan) vs {self.state.algo_b} (Amber)",
                self.GREEN,
            )
        else:
            rgb_s = self._map_surface(self.state.snap_a)
            self._blit_map_viewport(
                pg.Rect(vp_x, vp_y, vp_w, vp_h),
                rgb_s,
                f"SINGLE PLANNER: {self.state.algo_a}",
                self.CYAN,
            )

        # Bottom Status / Hover Bar
        bar_y = self.height - 26
        status = f"{self.state.status_message}   |   {self.hover_info}"
        st_surf = self.font_small.render(status, True, self.MUTED)
        self.screen.blit(st_surf, (pad, bar_y))

        # --- Right Sidebar ---
        sb_x = self.width - sidebar_w - pad
        sb_rect = pg.Rect(sb_x, vp_y, sidebar_w, self.height - vp_y - pad)
        pg.draw.rect(self.screen, self.PANEL, sb_rect, border_radius=8)
        pg.draw.rect(self.screen, self.BORDER, sb_rect, width=1, border_radius=8)

        sy = sb_rect.y + 12
        sx = sb_rect.x + 14
        inner_w = sidebar_w - 28

        # Section 1: Tools
        self.screen.blit(self.font_h2.render("INTERACTIVE TOOLS (Left-Click / Right-Click Erase)", True, self.MUTED), (sx, sy))
        sy += 22
        tools = ["Hazard", "Moving", "Start", "Goal", "Erase"]
        if self.state.map_key == "Map Builder":
            tools.extend(["Wall", "Carve"])
        tw = 76
        for idx, tl in enumerate(tools):
            row_i, col_i = divmod(idx, 4)
            bx = sx + col_i * (tw + 6)
            by = sy + row_i * 34
            self._draw_pill(
                (bx, by, tw, 28),
                tl,
                active=(self.state.active_tool == tl),
                accent=self.RED if tl in ("Hazard", "Moving") else self.CYAN,
                on_click=lambda t=tl: setattr(self.state, "active_tool", t),
            )
        sy += (1 if len(tools) <= 4 else 2) * 34 + 6

        # Hazard radius + Quick Presets
        rw = (inner_w - 12) // 3
        for idx, rp in enumerate(("Small", "Medium", "Large")):
            self._draw_pill(
                (sx + idx * (rw + 6), sy, rw, 26),
                f"Rad: {rp}",
                active=(self.state.radius_preset == rp),
                accent=self.AMBER,
                on_click=lambda r=rp: setattr(self.state, "radius_preset", r),
            )
        sy += 34

        hw = (inner_w - 6) // 2
        self._draw_pill((sx, sy, hw, 28), "Inject Mid-Path", on_click=self.state.inject_midpath_hazards)
        self._draw_pill((sx + hw + 6, sy, hw, 28), "Clear Hazards", on_click=self.state.clear_obstacles)
        sy += 34
        self._draw_pill(
            (sx, sy, inner_w, 26),
            f"Safety Field Overlay: {'ON' if self.state.show_safety_field else 'OFF'} (H)",
            active=self.state.show_safety_field,
            accent=self.GREEN,
            on_click=lambda: setattr(self.state, "show_safety_field", not self.state.show_safety_field),
        )
        sy += 34

        if self.state.map_key == "Map Builder":
            self.screen.blit(self.font_h2.render("MAP BUILDER ACTIONS", True, self.MUTED), (sx, sy))
            sy += 20
            bw = (inner_w - 12) // 3
            self._draw_pill((sx, sy, bw, 26), "Blank", on_click=lambda: (self.state.map_builder.clear(), self.state.load_map("Map Builder")))
            self._draw_pill((sx + bw + 6, sy, bw, 26), "Rooms", on_click=lambda: (self.state.map_builder.load_rooms_template(), self.state.load_map("Map Builder")))
            self._draw_pill((sx + 2 * (bw + 6), sy, bw, 26), "Export Map", on_click=lambda: self.state.save_custom_map())
            sy += 34

        # Section 2: Algorithm Selectors
        pg.draw.line(self.screen, self.BORDER, (sx, sy), (sx + inner_w, sy), 1)
        sy += 8
        self.screen.blit(self.font_h2.render("ALGORITHM A (Cyan)", True, self.CYAN), (sx, sy))
        sy += 20
        aw = (inner_w - 6) // 2
        for idx, alg in enumerate(ALGORITHMS):
            r_i, c_i = divmod(idx, 2)
            self._draw_pill(
                (sx + c_i * (aw + 6), sy + r_i * 30, aw, 25),
                alg,
                active=(self.state.algo_a == alg),
                accent=self.CYAN,
                on_click=lambda a=alg: self.state.set_algorithms(algo_a=a),
            )
        sy += 64

        if self.state.view_mode != "Single":
            self.screen.blit(self.font_h2.render("ALGORITHM B (Amber)", True, self.AMBER), (sx, sy))
            sy += 20
            for idx, alg in enumerate(ALGORITHMS):
                r_i, c_i = divmod(idx, 2)
                self._draw_pill(
                    (sx + c_i * (aw + 6), sy + r_i * 30, aw, 25),
                    alg,
                    active=(self.state.algo_b == alg),
                    accent=self.AMBER,
                    on_click=lambda b=alg: self.state.set_algorithms(algo_b=b),
                )
            sy += 64

        # Section 3: Live Telemetry & Scorecard
        pg.draw.line(self.screen, self.BORDER, (sx, sy), (sx + inner_w, sy), 1)
        sy += 8
        self.screen.blit(self.font_h2.render("LIVE SPEED & SAFETY SCORECARD", True, self.TEXT), (sx, sy))
        sy += 20
        self.screen.blit(self.font_small.render("Metric", True, self.MUTED), (sx, sy))
        self.screen.blit(self.font_small.render("ALGO A", True, self.CYAN), (sx + 165, sy))
        if self.state.snap_b is not None:
            self.screen.blit(self.font_small.render("ALGO B", True, self.AMBER), (sx + 250, sy))
        sy += 18

        if self.state.snap_a is not None:
            ma = self.state.snap_a.metrics
            mb = self.state.snap_b.metrics if self.state.snap_b else None
            rows_spec = [
                ("Latency (ms)", f"{ma['latency_ms']:.2f}", f"{mb['latency_ms']:.2f}" if mb else "—"),
                ("Expanded Nodes", f"{ma['expanded_nodes']}", f"{mb['expanded_nodes']}" if mb else "—"),
                ("Path Cells", f"{ma['path_len_cells']}", f"{mb['path_len_cells']}" if mb else "—"),
                ("90-Deg Turns", f"{ma['turns_90']}", f"{mb['turns_90']}" if mb else "—"),
                ("Wall-Adj Cells", f"{ma['wall_adjacent_cells']}", f"{mb['wall_adjacent_cells']}" if mb else "—"),
                ("Halo Exposure", f"{ma['collision_zone_cells']}", f"{mb['collision_zone_cells']}" if mb else "—"),
            ]
            for label, va, vb in rows_spec:
                self.screen.blit(self.font_small.render(label, True, self.MUTED), (sx, sy))
                self.screen.blit(self.font_small.render(va, True, self.CYAN), (sx + 165, sy))
                if mb is not None:
                    self.screen.blit(self.font_small.render(vb, True, self.AMBER), (sx + 250, sy))
                sy += 19

        if self.state.verdict is not None:
            sy += 6
            v = self.state.verdict
            box = pg.Rect(sx, sy, inner_w, 72)
            pg.draw.rect(self.screen, self.PANEL_ALT, box, border_radius=6)
            pg.draw.rect(self.screen, self.GREEN, box, width=1, border_radius=6)
            self.screen.blit(
                self.font_small.render(f"FASTER: {v.speed_winner}", True, self.GREEN),
                (sx + 8, sy + 6),
            )
            self.screen.blit(
                self.font_small.render(f"  {v.speed_detail}", True, self.TEXT),
                (sx + 8, sy + 22),
            )
            self.screen.blit(
                self.font_small.render(f"SAFER : {v.safety_winner}", True, self.CYAN),
                (sx + 8, sy + 40),
            )
            self.screen.blit(
                self.font_small.render(f"  {v.safety_detail}", True, self.TEXT),
                (sx + 8, sy + 55),
            )
            sy += 82

        # Compact legend at bottom of sidebar
        if sy + 36 < sb_rect.bottom:
            legend_items = [
                (self.GREEN, "Start"),
                (self.MAGENTA, "Goal"),
                (self.RED, "Hard Block"),
                (self.AMBER, "Safety Halo"),
            ]
            lx = sx
            for lcol, ltxt in legend_items:
                pg.draw.circle(self.screen, lcol, (lx + 5, sy + 7), 5)
                surf_l = self.font_small.render(ltxt, True, self.MUTED)
                self.screen.blit(surf_l, (lx + 14, sy))
                lx += surf_l.get_width() + 24

    def _save_screenshot(self, out_path: Optional[Path] = None) -> Path:
        out_dir = REPO_ROOT / "outputs" / "screenshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_path or (out_dir / f"planner_studio_{int(time.time())}.png")
        self.pg.image.save(self.screen, str(target))
        self.state.status_message = f"Saved screenshot: {target.name}"
        return target

    def _handle_canvas_click(self, pos: Tuple[int, int], button: int, is_drag: bool = False) -> None:
        pt = self._screen_to_map_pixel(pos[0], pos[1])
        if pt is None:
            return
        px, py = pt
        if button == 3:
            if self.state.map_key == "Map Builder" and self.state.active_tool in ("Wall", "Carve"):
                self.state.apply_builder_edit(px, py, blocked=False)
            elif not is_drag:
                self.state.remove_nearest_obstacle(px, py)
            return

        if button != 1:
            return
        tool = self.state.active_tool
        if tool == "Wall":
            self.state.apply_builder_edit(px, py, blocked=True)
        elif tool == "Carve":
            self.state.apply_builder_edit(px, py, blocked=False)
        elif tool == "Hazard" and not is_drag:
            self.state.add_obstacle(px, py, moving=False)
        elif tool == "Moving" and not is_drag:
            self.state.add_obstacle(px, py, moving=True)
        elif tool == "Erase":
            self.state.remove_nearest_obstacle(px, py)
        elif tool == "Start" and not is_drag:
            cid = self.state.cell_at_pixel(px, py)
            if cid is not None and cid != self.state.goal_id:
                self.state.start_id = cid
                self.state.robot_cell_id = cid
                self.state.replan(incremental=False)
        elif tool == "Goal" and not is_drag:
            cid = self.state.cell_at_pixel(px, py)
            if cid is not None and cid != self.state.start_id:
                self.state.goal_id = cid
                self.state.replan(incremental=False)

    def _update_hover(self, pos: Tuple[int, int]) -> None:
        pt = self._screen_to_map_pixel(pos[0], pos[1])
        if pt is None or self.state.planner_a is None:
            self.hover_info = ""
            return
        cid = self.state.cell_at_pixel(pt[0], pt[1])
        if cid is None:
            self.hover_info = f"Obstacle/Wall ({int(pt[0])}, {int(pt[1])})"
            return
        sp = self.state.planner_a.spots[cid]
        self.hover_info = (
            f"Cell #{cid} ({int(sp.centre[0])},{int(sp.centre[1])}) | "
            f"edge_score={sp.edge_score:.0f} dyn_pen={sp.dynamic_penalty:.0f}"
        )

    def run(self) -> None:
        pg = self.pg
        running = True
        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False
                elif event.type == pg.VIDEORESIZE:
                    self.width, self.height = max(1100, event.w), max(720, event.h)
                    self.screen = pg.display.set_mode((self.width, self.height), pg.RESIZABLE)
                elif event.type == pg.MOUSEBUTTONDOWN:
                    clicked_btn = False
                    if event.button == 1:
                        for rect, cb in self.buttons:
                            if rect.collidepoint(event.pos):
                                cb()
                                clicked_btn = True
                                break
                    if not clicked_btn:
                        self._handle_canvas_click(event.pos, event.button, is_drag=False)
                        if event.button in (1, 3):
                            self.dragging_wall = (event.button == 1)
                elif event.type == pg.MOUSEBUTTONUP:
                    self.dragging_wall = None
                elif event.type == pg.MOUSEMOTION:
                    self._update_hover(event.pos)
                    if self.dragging_wall is not None:
                        btn = 1 if self.dragging_wall else 3
                        self._handle_canvas_click(event.pos, btn, is_drag=True)
                elif event.type == pg.KEYDOWN:
                    if event.key in (pg.K_q, pg.K_ESCAPE):
                        running = False
                    elif event.key == pg.K_SPACE:
                        self.state.sim_playing = not self.state.sim_playing
                    elif event.key == pg.K_n:
                        self.state.step_simulation()
                    elif event.key == pg.K_h:
                        self.state.show_safety_field = not self.state.show_safety_field
                    elif event.key == pg.K_s:
                        self._save_screenshot()
                    elif event.key == pg.K_c:
                        self.state.clear_obstacles()
                    elif event.key == pg.K_1:
                        self.state.active_tool = "Hazard"
                    elif event.key == pg.K_2:
                        self.state.active_tool = "Moving"
                    elif event.key == pg.K_3:
                        self.state.active_tool = "Start"
                    elif event.key == pg.K_4:
                        self.state.active_tool = "Goal"
                    elif event.key == pg.K_5:
                        self.state.active_tool = "Erase"
                    elif event.key == pg.K_6 and self.state.map_key == "Map Builder":
                        self.state.active_tool = "Wall"
                    elif event.key == pg.K_7 and self.state.map_key == "Map Builder":
                        self.state.active_tool = "Carve"

            if self.state.sim_playing and time.time() - self.last_step_t >= 0.22:
                self.last_step_t = time.time()
                self.state.step_simulation()

            self.render()
            pg.display.flip()
            self.clock.tick(60)

        pg.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="MAWNA Interactive Path Planner Studio")
    parser.add_argument(
        "--map",
        type=str,
        default="Final_Map1",
        help="Map preset ('Final_Map1', 'Slalom Grid', 'Map Builder') or path to custom PNG.",
    )
    parser.add_argument(
        "--mode",
        choices=list(VIEW_MODES),
        default="Compare Split",
        help="Initial view mode.",
    )
    parser.add_argument("--algo-a", choices=list(ALGORITHMS), default="Regular A*")
    parser.add_argument("--algo-b", choices=list(ALGORITHMS), default="MAWNA D* Lite")
    args = parser.parse_args()

    custom_path: Optional[Path] = None
    map_key = args.map
    if map_key not in MAPS:
        p = Path(map_key)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        custom_path = p
        map_key = "Custom"

    state = PlannerStudioState(
        map_key=map_key,
        custom_map_path=custom_path,
        view_mode=args.mode,
        algo_a=args.algo_a,
        algo_b=args.algo_b,
    )
    ui = PlannerStudioUI(state)
    ui.run()


if __name__ == "__main__":
    main()
