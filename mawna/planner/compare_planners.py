"""Quantitative & visual 4-way comparative analysis: Regular vs. MAWNA path planners."""

import heapq
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mawna.planner.astar_planner import (
    DynamicAStarPlanner,
    DynamicObstacle,
    PlanResult,
    evaluate_path_metrics,
)
from mawna.planner.dstar_planner import DynamicDStarLitePlanner

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH_DIR = REPO_ROOT / "outputs" / "benchmarks"


class _CellPriorityQueue:
    """Lazy-deletion min-heap priority queue keyed by integer cell IDs."""

    def __init__(self) -> None:
        self._heap: List[Tuple[Tuple[float, float], int, int]] = []
        self._active: Dict[int, Tuple[float, float]] = {}
        self._counter = 0

    def _prune(self) -> None:
        while self._heap:
            k, _, item = self._heap[0]
            if item not in self._active or self._active[item] != k:
                heapq.heappop(self._heap)
            else:
                break

    def is_empty(self) -> bool:
        self._prune()
        return len(self._active) == 0

    def top_key(self) -> Tuple[float, float]:
        self._prune()
        return self._heap[0][0] if self._heap else (float("inf"), float("inf"))

    def top(self) -> int:
        self._prune()
        return self._heap[0][2]

    def insert(self, item: int, key: Tuple[float, float]) -> None:
        self._counter += 1
        self._active[item] = key
        heapq.heappush(self._heap, (key, self._counter, item))

    def remove(self, item: int) -> None:
        self._active.pop(item, None)


class RegularDStarLitePlanner(DynamicAStarPlanner):
    """Baseline unweighted cell-only D* Lite without turn penalties or edge collision awareness."""

    def __init__(self, map_image: np.ndarray, weight: float = 1.0, min_cell_area: float = 50.0):
        super().__init__(
            map_image=map_image,
            weight=weight,
            min_cell_area=min_cell_area,
            use_turn_penalty=False,
            use_collision_awareness=False,
        )
        self._max_w = float(max(s.w for s in self.spots))
        self._max_h = float(max(s.h for s in self.spots))
        self._incoming: List[List[int]] = [[] for _ in range(len(self.spots))]
        for u in self.spots:
            for v_id, _ in u.neighbors:
                self._incoming[v_id].append(u.id)

        self._g: Dict[int, float] = {}
        self._rhs: Dict[int, float] = {}
        self._U = _CellPriorityQueue()
        self._km: float = 0.0
        self._s_last: int = self.start_id
        self._s_start: int = self.start_id
        self._goal_id: Optional[int] = None
        self._initialized: bool = False

    def _heuristic(self, cell_a: int, cell_b: int) -> float:
        ax, ay = self.spots[cell_a].centre
        bx, by = self.spots[cell_b].centre
        dx = abs(ax - bx) / max(1.0, self._max_w)
        dy = abs(ay - by) / max(1.0, self._max_h)
        return (dx + dy) * 110.0 * self.weight

    def _get_g(self, cid: int) -> float:
        return self._g.get(cid, float("inf"))

    def _get_rhs(self, cid: int) -> float:
        return self._rhs.get(cid, float("inf"))

    def _calc_key(self, cid: int) -> Tuple[float, float]:
        m = min(self._get_g(cid), self._get_rhs(cid))
        return (round(m + self._heuristic(self._s_start, cid) + self._km, 6), round(m, 6))

    def _edge_cost(self, u_id: int, v_id: int) -> float:
        if self.spots[u_id].blocked or self.spots[v_id].blocked:
            return float("inf")
        return 116.0

    def _update_vertex(self, u_id: int) -> None:
        if u_id != self._goal_id:
            if self.spots[u_id].blocked:
                self._rhs[u_id] = float("inf")
            else:
                best = float("inf")
                for v_id, _ in self.spots[u_id].neighbors:
                    if self.spots[v_id].blocked:
                        continue
                    c_val = self._edge_cost(u_id, v_id) + self._get_g(v_id)
                    if c_val < best:
                        best = c_val
                self._rhs[u_id] = best

        self._U.remove(u_id)
        if self._get_g(u_id) != self._get_rhs(u_id):
            self._U.insert(u_id, self._calc_key(u_id))

    def _init_search(self, start_id: int, goal_id: int) -> None:
        self._g.clear()
        self._rhs.clear()
        self._U = _CellPriorityQueue()
        self._km = 0.0
        self._s_start = start_id
        self._s_last = start_id
        self._goal_id = goal_id
        self._rhs[goal_id] = 0.0
        self._g[goal_id] = float("inf")
        self._U.insert(goal_id, self._calc_key(goal_id))
        self._initialized = True

    def _compute_shortest_path(self, max_iters: int = 200000) -> int:
        expanded = 0
        while not self._U.is_empty():
            top_k = self._U.top_key()
            s_key = self._calc_key(self._s_start)
            if not (top_k < s_key or self._get_g(self._s_start) != self._get_rhs(self._s_start)):
                break
            if expanded >= max_iters:
                break

            u = self._U.top()
            k_old = top_k
            k_new = self._calc_key(u)
            expanded += 1

            if k_old < k_new:
                self._U.insert(u, k_new)
            elif self._get_g(u) > self._get_rhs(u):
                self._g[u] = self._get_rhs(u)
                self._U.remove(u)
                for pred in self._incoming[u]:
                    if not self.spots[pred].blocked:
                        self._update_vertex(pred)
            else:
                self._g[u] = float("inf")
                self._update_vertex(u)
                for pred in self._incoming[u]:
                    if not self.spots[pred].blocked:
                        self._update_vertex(pred)
        return expanded

    def _extract_path(self, start_id: int, goal_id: int) -> Tuple[List[int], float]:
        if math.isinf(self._get_g(start_id)) and math.isinf(self._get_rhs(start_id)):
            return [], float("inf")
        cur = start_id
        path_ids = [cur]
        visited = {cur}
        total_cost = 0.0
        while cur != goal_id:
            succs = [v_id for v_id, _ in self.spots[cur].neighbors if not self.spots[v_id].blocked]
            if not succs:
                return [], float("inf")
            nxt = min(succs, key=lambda v: self._edge_cost(cur, v) + self._get_g(v))
            step = self._edge_cost(cur, nxt)
            if math.isinf(step + self._get_g(nxt)) or nxt in visited:
                return [], float("inf")
            visited.add(nxt)
            total_cost += step
            path_ids.append(nxt)
            cur = nxt
            if len(path_ids) > len(self.spots):
                return [], float("inf")
        return path_ids, total_cost

    def plan(
        self,
        goal_id: int,
        start_id: Optional[int] = None,
        obstacles: Optional[Sequence[DynamicObstacle]] = None,
        incremental: bool = True,
    ) -> PlanResult:
        sid = self.start_id if start_id is None else start_id
        prev_blocked = [s.blocked for s in self.spots]
        if obstacles is not None:
            self.apply_dynamic_obstacles(obstacles)
            self.spots[goal_id].blocked = False
            self.spots[sid].blocked = False
        elif not self._initialized:
            self.clear_dynamic_obstacles()

        if not incremental or not self._initialized or self._goal_id != goal_id:
            self._init_search(sid, goal_id)
        else:
            if sid != self._s_last:
                self._km += self._heuristic(self._s_last, sid)
                self._s_last = sid
            self._s_start = sid
            to_update: Set[int] = set()
            for idx, spot in enumerate(self.spots):
                if spot.blocked != prev_blocked[idx]:
                    to_update.add(idx)
                    to_update.update(self._incoming[idx])
            for cid in to_update:
                self._update_vertex(cid)

        expanded = self._compute_shortest_path()
        path_ids, total_cost = self._extract_path(sid, goal_id)
        path_pixels = [
            (int(round(self.spots[idx].centre[0])), int(round(self.spots[idx].centre[1])))
            for idx in path_ids
        ]
        return PlanResult(
            path_ids=path_ids,
            path_pixels=path_pixels,
            expanded_nodes=expanded,
            total_cost=total_cost,
            start_id=sid,
            goal_id=goal_id,
            replanned_around_hazards=bool(obstacles),
        )


def build_synthetic_slalom_map(rows: int = 18, cols: int = 24, cell_px: int = 40) -> np.ndarray:
    """Create a synthetic wide-corridor grid map with staggered block obstacles."""
    h, w = rows * cell_px, cols * cell_px
    img = np.full((h, w, 3), 255, dtype=np.uint8)

    # Staggered obstacle blocks leaving wide multi-lane corridors
    blocked_boxes = [
        (3, 8, 5, 6),
        (9, 14, 10, 12),
        (2, 11, 16, 17),
    ]
    for r0, r1, c0, c1 in blocked_boxes:
        cv2.rectangle(img, (c0 * cell_px, r0 * cell_px), (c1 * cell_px, r1 * cell_px), (0, 0, 0), -1)

    for r in range(rows + 1):
        y = min(h - 1, r * cell_px)
        cv2.line(img, (0, y), (w - 1, y), (0, 0, 0), 2)
    for c in range(cols + 1):
        x = min(w - 1, c * cell_px)
        cv2.line(img, (x, 0), (x, h - 1), (0, 0, 0), 2)
    return img


def _make_planners(map_image: np.ndarray) -> Dict[str, DynamicAStarPlanner]:
    return {
        "Regular A*": DynamicAStarPlanner(
            map_image, weight=1.0, use_turn_penalty=False, use_collision_awareness=False
        ),
        "MAWNA A*": DynamicAStarPlanner(
            map_image, weight=1.5, use_turn_penalty=True, use_collision_awareness=True
        ),
        "Regular D* Lite": RegularDStarLitePlanner(map_image, weight=1.0),
        "MAWNA D* Lite": DynamicDStarLitePlanner(map_image, weight=1.5),
    }


def _bench_static_plan(
    planner: DynamicAStarPlanner, goal_id: int, start_id: Optional[int] = None, repeats: int = 5
) -> Tuple[PlanResult, float]:
    times: List[float] = []
    res: Optional[PlanResult] = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        if isinstance(planner, (RegularDStarLitePlanner, DynamicDStarLitePlanner)):
            res = planner.plan(goal_id=goal_id, start_id=start_id, incremental=False)
        else:
            res = planner.plan(goal_id=goal_id, start_id=start_id)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert res is not None
    return res, float(np.mean(times))


def _render_4way_grid(
    planners: Dict[str, DynamicAStarPlanner],
    results: Dict[str, PlanResult],
    metrics: Dict[str, Dict[str, Any]],
    out_path: Path,
    obstacles_by_name: Optional[Dict[str, Sequence[DynamicObstacle]]] = None,
    baselines_by_name: Optional[Dict[str, PlanResult]] = None,
) -> None:
    panels = []
    for name in ("Regular A*", "MAWNA A*", "Regular D* Lite", "MAWNA D* Lite"):
        m = metrics[name]
        title = (
            f"{name} | Cells:{m['path_len_cells']} Turns90:{m['turns_90']} "
            f"Wall:{m['wall_adjacent_cells']} Exp:{m['expanded_nodes']} {m['latency_ms']:.1f}ms"
        )
        obs = obstacles_by_name[name] if obstacles_by_name else None
        base = baselines_by_name[name] if baselines_by_name else None
        vis = planners[name].render_plan(
            results[name], obstacles=obs, baseline_result=base, title=title
        )
        panels.append(cv2.resize(vis, (960, 520)))

    top = np.hstack([panels[0], np.full((520, 12, 3), 25, dtype=np.uint8), panels[1]])
    bot = np.hstack([panels[2], np.full((520, 12, 3), 25, dtype=np.uint8), panels[3]])
    grid = np.vstack([top, np.full((12, top.shape[1], 3), 25, dtype=np.uint8), bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def _render_metrics_chart(
    static_metrics: Dict[str, Dict[str, Any]],
    dynamic_metrics: Dict[str, Dict[str, Any]],
    synth_metrics: Dict[str, Dict[str, Any]],
    out_path: Path,
) -> None:
    names = ["Regular A*", "MAWNA A*", "Regular D* Lite", "MAWNA D* Lite"]
    x = np.arange(len(names))
    w = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=140)
    fig.suptitle(
        "Regular vs. MAWNA Path Planners Across Scenarios A, B, and C",
        fontsize=14,
        fontweight="bold",
    )

    series_meta = [
        ("A: Static Map", static_metrics, "#457b9d"),
        ("B: Dynamic Replan", dynamic_metrics, "#f4a261"),
        ("C: Slalom Grid", synth_metrics, "#2a9d8f"),
    ]

    panels = [
        (axes[0, 0], "turns_90", "90-Degree Turns (Lower = Smoother Kinematics)", "%d"),
        (axes[0, 1], "wall_adjacent_cells", "Wall/Corner-Adjacent Cells (Lower = Safer Clearance)", "%d"),
        (axes[1, 0], "expanded_nodes", "Expanded Nodes", "%d"),
        (axes[1, 1], "latency_ms", "Planning Latency (ms)", "%.2f"),
    ]

    for ax, key, title, fmt in panels:
        for idx, (label, data, color) in enumerate(series_meta):
            vals = [data[n][key] for n in names]
            offset = (idx - 1) * w
            bars = ax.bar(x + offset, vals, width=w, label=label, color=color)
            ax.bar_label(bars, fmt=fmt, padding=2, fontsize=7.5)
        ax.set_title(title)
        ax.set_xticks(x, names, rotation=10)
        ax.legend(fontsize=8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path))
    plt.close(fig)


def run_planner_comparison(
    map_path: Optional[Path] = None,
    out_dir: Path = DEFAULT_BENCH_DIR,
) -> Dict[str, Any]:
    """Run all 3 comparison scenarios and save Markdown, JSON, and visual chart artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = map_path or (REPO_ROOT / "Photos" / "Final_Map1.png")
    map_img = cv2.imread(str(m_path))
    if map_img is None:
        raise FileNotFoundError(f"Map image not found: {m_path}")

    # --- Scenario A: Static Top-Down Map (Final_Map1.png) ---
    planners_a = _make_planners(map_img)
    ref = planners_a["MAWNA A*"]
    goal_id = max(range(len(ref.spots)), key=lambda i: ref.spots[i].centre[0] + ref.spots[i].centre[1])

    static_results: Dict[str, PlanResult] = {}
    static_metrics: Dict[str, Dict[str, Any]] = {}
    for name, pl in planners_a.items():
        res, ms = _bench_static_plan(pl, goal_id=goal_id, repeats=5)
        static_results[name] = res
        static_metrics[name] = evaluate_path_metrics(pl, res, latency_ms=ms)

    # --- Scenario B: Dynamic Mid-Path Hazard + Step-Advance Incremental Replan ---
    planners_b = _make_planners(map_img)
    dynamic_baselines: Dict[str, PlanResult] = {}
    dynamic_results: Dict[str, PlanResult] = {}
    dynamic_hazards: Dict[str, Sequence[DynamicObstacle]] = {}
    dynamic_metrics: Dict[str, Dict[str, Any]] = {}
    for name, pl in planners_b.items():
        if isinstance(pl, (RegularDStarLitePlanner, DynamicDStarLitePlanner)):
            base = pl.plan(goal_id=goal_id, incremental=False)
        else:
            base = pl.plan(goal_id=goal_id)

        step_idx = min(10, max(1, len(base.path_ids) // 5))
        adv_start = base.path_ids[step_idx]
        mid_idx = min(len(base.path_pixels) - 2, max(step_idx + 4, len(base.path_pixels) // 2))
        q3_idx = min(len(base.path_pixels) - 2, max(mid_idx + 3, (3 * len(base.path_pixels)) // 4))
        hx1, hy1 = base.path_pixels[mid_idx]
        hx2, hy2 = base.path_pixels[q3_idx]
        c_scale = max(pl.w_avg, pl.h_avg)
        hazards = [
            DynamicObstacle(float(hx1), float(hy1), c_scale * 1.15, c_scale * 2.4, 3000.0, "PEDESTRIAN"),
            DynamicObstacle(float(hx2), float(hy2), c_scale * 1.0, c_scale * 2.1, 2400.0, "STOP_HAZARD"),
        ]

        t0 = time.perf_counter()
        if isinstance(pl, (RegularDStarLitePlanner, DynamicDStarLitePlanner)):
            replan = pl.plan(goal_id=goal_id, start_id=adv_start, obstacles=hazards, incremental=True)
        else:
            replan = pl.plan(goal_id=goal_id, start_id=adv_start, obstacles=hazards)
        replan_ms = (time.perf_counter() - t0) * 1000.0
        dynamic_baselines[name] = base
        dynamic_results[name] = replan
        dynamic_hazards[name] = hazards
        dynamic_metrics[name] = evaluate_path_metrics(pl, replan, latency_ms=replan_ms, obstacles=hazards)

    # --- Scenario C: Synthetic Slalom Corridor Grid (18x24) ---
    synth_img = build_synthetic_slalom_map(rows=18, cols=24, cell_px=40)
    planners_c = _make_planners(synth_img)
    synth_ref = planners_c["MAWNA A*"]
    synth_start = min(range(len(synth_ref.spots)), key=lambda i: synth_ref.spots[i].centre[0] + synth_ref.spots[i].centre[1])
    synth_goal = max(range(len(synth_ref.spots)), key=lambda i: synth_ref.spots[i].centre[0] + synth_ref.spots[i].centre[1])
    synth_results: Dict[str, PlanResult] = {}
    synth_metrics: Dict[str, Dict[str, Any]] = {}
    for name, pl in planners_c.items():
        res, ms = _bench_static_plan(pl, goal_id=synth_goal, start_id=synth_start, repeats=5)
        synth_results[name] = res
        synth_metrics[name] = evaluate_path_metrics(pl, res, latency_ms=ms)

    # Save visual figures for all 3 scenarios + unified 3-scenario chart
    paths_img_a = out_dir / "planner_4way_paths.png"
    paths_img_a_alias = out_dir / "planner_4way_paths_scenario_a.png"
    paths_img_b = out_dir / "planner_4way_paths_scenario_b.png"
    paths_img_c = out_dir / "planner_4way_paths_scenario_c.png"
    chart_img = out_dir / "planner_metrics_chart.png"

    _render_4way_grid(planners_a, static_results, static_metrics, paths_img_a)
    _render_4way_grid(planners_a, static_results, static_metrics, paths_img_a_alias)
    _render_4way_grid(
        planners_b,
        dynamic_results,
        dynamic_metrics,
        paths_img_b,
        obstacles_by_name=dynamic_hazards,
        baselines_by_name=dynamic_baselines,
    )
    _render_4way_grid(planners_c, synth_results, synth_metrics, paths_img_c)
    _render_metrics_chart(static_metrics, dynamic_metrics, synth_metrics, chart_img)

    # Save JSON + Markdown report
    payload = {
        "scenario_a_static_final_map1": static_metrics,
        "scenario_b_dynamic_midpath_replan": dynamic_metrics,
        "scenario_c_synthetic_slalom": synth_metrics,
        "artifacts": {
            "paths_image": str(paths_img_a),
            "scenario_a_image": str(paths_img_a_alias),
            "scenario_b_image": str(paths_img_b),
            "scenario_c_image": str(paths_img_c),
            "chart_image": str(chart_img),
        },
    }
    (out_dir / "planner_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _table(title: str, data: Dict[str, Dict[str, Any]], include_clearance: bool = False) -> List[str]:
        cols_hdr = "| Planner | Path Cells | 90° Turns | Wall-Adj Cells | Collision Halo Cells | Expanded Nodes | Latency (ms) |"
        sep_hdr = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
        if include_clearance:
            cols_hdr += " Min Hazard Clearance (px) |"
            sep_hdr += " ---: |"
        lines = [f"## {title}", "", cols_hdr, sep_hdr]
        for n in ("Regular A*", "MAWNA A*", "Regular D* Lite", "MAWNA D* Lite"):
            m = data[n]
            row = (
                f"| {n} | {m['path_len_cells']} | {m['turns_90']} | {m['wall_adjacent_cells']} "
                f"| {m['collision_zone_cells']} | {m['expanded_nodes']} | {m['latency_ms']:.2f} |"
            )
            if include_clearance:
                clr = f"{m['min_hazard_clearance_px']:.1f}" if m["min_hazard_clearance_px"] is not None else "—"
                row += f" {clr} |"
            lines.append(row)
        lines.append("")
        return lines

    md_lines = [
        "# MAWNA Path Planner Comparative Analysis: Regular vs. MAWNA",
        "",
        "Compares standard unweighted implementations (**Regular A\\***, **Regular D\\* Lite**) against MAWNA's turn-penalized, collision-aware implementations (**MAWNA A\\***, **MAWNA D\\* Lite**).",
        "",
    ]
    md_lines.extend(_table("1. Scenario A: Static Top-Down Map (`Photos/Final_Map1.png`)", static_metrics))
    md_lines.append("![Scenario A 4-Way Paths](planner_4way_paths_scenario_a.png)\n")
    md_lines.extend(
        _table("2. Scenario B: Dynamic Mid-Path Hazard + Step-Advance Replan (`Final_Map1.png`)", dynamic_metrics, include_clearance=True)
    )
    md_lines.append("![Scenario B 4-Way Dynamic Replan Paths](planner_4way_paths_scenario_b.png)\n")
    md_lines.extend(_table("3. Scenario C: Synthetic Wide-Corridor Slalom Grid (`18x24`)", synth_metrics))
    md_lines.append("![Scenario C 4-Way Slalom Paths](planner_4way_paths_scenario_c.png)\n")
    md_lines.append("## 4. Unified Metrics Chart (Scenarios A, B, and C)\n")
    md_lines.append("![Planner Metrics Across All Scenarios](planner_metrics_chart.png)\n")

    md_path = out_dir / "planner_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return payload
