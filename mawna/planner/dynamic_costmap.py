"""Dynamic costmap projection and local BEV / top-down A* re-planning."""

import ctypes
import heapq
from pathlib import Path
import time
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from Get_world_coords import HomographyMapper
from mawna.planner.astar_planner import (
    DynamicAStarPlanner,
    DynamicObstacle,
    PlanResult,
    path_turn_cost,
)
from mawna.planner.dstar_planner import DynamicDStarLitePlanner, HEADINGS
from mawna.vision.detector import CppCoreBridge, Detection


class _CAStarNodeInput(ctypes.Structure):
    _fields_ = [
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
        ("edge_score", ctypes.c_float),
        ("dynamic_penalty", ctypes.c_float),
        ("blocked", ctypes.c_int32),
        ("neighbor_count", ctypes.c_int32),
        ("neighbor_ids", ctypes.c_int32 * 4),
        ("neighbor_dirs", ctypes.c_uint8 * 4),
    ]


def _plan_bev_dstar_lite(
    blocked_cells: np.ndarray,
    rows: int,
    cols: int,
    start_id: int,
    goal_id: int,
    x_left: int,
    y_top: int,
    cell_w: float,
    cell_h: float,
) -> List[Tuple[int, int]]:
    """State-augmented D* Lite on the local BEV grid with turn penalties & edge awareness."""
    neighbors: List[List[Tuple[int, str]]] = [[] for _ in range(rows * cols)]
    incoming: List[List[Tuple[int, str]]] = [[] for _ in range(rows * cols)]
    edge_scores = np.ones(rows * cols, dtype=np.float32)

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            if c == 0 or c == cols - 1:
                edge_scores[idx] = 400.0
            for dr, dc, dch in [(-1, 0, "F"), (1, 0, "B"), (0, -1, "L"), (0, 1, "R")]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    nb = nr * cols + nc
                    neighbors[idx].append((nb, dch))
                    incoming[nb].append((idx, dch))

    def h(a: int, b: int) -> float:
        ar, ac = divmod(a, cols)
        br, bc = divmod(b, cols)
        return float(abs(ar - br) + abs(ac - bc)) * 116.0

    g: dict = {}
    rhs: dict = {}
    heap: list = []
    active: dict = {}
    counter = 0

    def q_prune() -> None:
        while heap:
            k, _, it = heap[0]
            if it not in active or active[it] != k:
                heapq.heappop(heap)
            else:
                break

    def q_insert(it, k) -> None:
        nonlocal counter
        counter += 1
        active[it] = k
        heapq.heappush(heap, (k, counter, it))

    def q_remove(it) -> None:
        active.pop(it, None)

    for d in HEADINGS:
        gs = (goal_id, d)
        rhs[gs] = 0.0
        g[gs] = float("inf")
        q_insert(gs, (h(start_id, goal_id), 0.0))

    def edge_cost(u_st, v_st) -> float:
        vr, vc = divmod(v_st[0], cols)
        if blocked_cells[vr, vc]:
            return float("inf")
        return path_turn_cost(u_st[1], v_st[1]) + float(edge_scores[v_st[0]])

    def update_vertex(u_st) -> None:
        if u_st[0] != goal_id:
            ur, uc = divmod(u_st[0], cols)
            if blocked_cells[ur, uc]:
                rhs[u_st] = float("inf")
            else:
                best = float("inf")
                for nb_id, nb_dir in neighbors[u_st[0]]:
                    nr, nc = divmod(nb_id, cols)
                    if blocked_cells[nr, nc]:
                        continue
                    c_val = edge_cost(u_st, (nb_id, nb_dir))
                    g_val = g.get((nb_id, nb_dir), float("inf"))
                    if c_val + g_val < best:
                        best = c_val + g_val
                rhs[u_st] = best
        q_remove(u_st)
        if g.get(u_st, float("inf")) != rhs.get(u_st, float("inf")):
            m = min(g.get(u_st, float("inf")), rhs.get(u_st, float("inf")))
            q_insert(u_st, (round(m + h(start_id, u_st[0]), 6), round(m, 6)))

    while True:
        q_prune()
        if not heap:
            break
        top_k = heap[0][0]
        s_keys = [
            (
                round(min(g.get((start_id, d), float("inf")), rhs.get((start_id, d), float("inf"))), 6),
                round(min(g.get((start_id, d), float("inf")), rhs.get((start_id, d), float("inf"))), 6),
            )
            for d in HEADINGS
        ]
        consistent = all(g.get((start_id, d), float("inf")) == rhs.get((start_id, d), float("inf")) for d in HEADINGS)
        if not (top_k < min(s_keys) or not consistent):
            break
        u_st = heap[0][2]
        k_old = top_k
        m = min(g.get(u_st, float("inf")), rhs.get(u_st, float("inf")))
        k_new = (round(m + h(start_id, u_st[0]), 6), round(m, 6))
        if k_old < k_new:
            q_insert(u_st, k_new)
        elif g.get(u_st, float("inf")) > rhs.get(u_st, float("inf")):
            g[u_st] = rhs[u_st]
            q_remove(u_st)
            for pred_id, ed in incoming[u_st[0]]:
                if ed == u_st[1]:
                    for hd in HEADINGS:
                        update_vertex((pred_id, hd))
        else:
            g[u_st] = float("inf")
            update_vertex(u_st)
            for pred_id, ed in incoming[u_st[0]]:
                if ed == u_st[1]:
                    for hd in HEADINGS:
                        update_vertex((pred_id, hd))

    cur = min(
        ((start_id, d) for d in HEADINGS),
        key=lambda s: min(g.get(s, float("inf")), rhs.get(s, float("inf"))),
    )
    if np.isinf(g.get(cur, float("inf"))) and np.isinf(rhs.get(cur, float("inf"))):
        return []
    pts: List[Tuple[int, int]] = []
    visited = {start_id}
    r0, c0 = divmod(start_id, cols)
    pts.append((int(x_left + (c0 + 0.5) * cell_w), int(y_top + (r0 + 0.5) * cell_h)))
    while cur[0] != goal_id:
        succs = [(nb_id, nb_dir) for nb_id, nb_dir in neighbors[cur[0]] if not blocked_cells[nb_id // cols, nb_id % cols]]
        if not succs:
            return []
        nxt = min(succs, key=lambda s: edge_cost(cur, s) + g.get(s, float("inf")))
        if np.isinf(edge_cost(cur, nxt) + g.get(nxt, float("inf"))) or nxt[0] in visited:
            return []
        visited.add(nxt[0])
        nr, nc = divmod(nxt[0], cols)
        pts.append((int(x_left + (nc + 0.5) * cell_w), int(y_top + (nr + 0.5) * cell_h)))
        cur = nxt
    return pts


def plan_bev_local_corridor(
    frame_shape: Tuple[int, int, int],
    detections: Sequence[Detection],
    cols: int = 16,
    rows: int = 8,
    cpp_bridge: Optional[CppCoreBridge] = None,
    planner_type: str = "astar",
) -> List[Tuple[int, int]]:
    """Plan a collision-free local A* or D* Lite path in the lower forward camera corridor."""
    h, w = frame_shape[:2]
    y_top = int(0.52 * h)
    y_bot = h - 10
    x_left = int(0.15 * w)
    x_right = int(0.85 * w)

    cell_w = (x_right - x_left) / cols
    cell_h = (y_bot - y_top) / rows

    blocked_cells = np.zeros((rows, cols), dtype=bool)
    for det in detections:
        fx, fy = det.foot_point
        if fy < y_top or fx < x_left or fx > x_right:
            continue
        # Mark cells overlapping the lower footprint of the detected object
        c0 = max(0, int((det.x1 - x_left) / cell_w))
        c1 = min(cols - 1, int((det.x2 - x_left) / cell_w))
        r_foot = min(rows - 1, max(0, int((fy - y_top) / cell_h)))
        r0 = max(0, r_foot - 1)
        blocked_cells[r0 : r_foot + 1, c0 : c1 + 1] = True

    start_r, start_c = rows - 1, cols // 2
    goal_r, goal_c = 0, cols // 2
    blocked_cells[start_r, start_c] = False
    blocked_cells[goal_r, goal_c] = False

    n = rows * cols
    start_id = start_r * cols + start_c
    goal_id = goal_r * cols + goal_c

    if planner_type.lower() == "dstar":
        return _plan_bev_dstar_lite(
            blocked_cells, rows, cols, start_id, goal_id, x_left, y_top, cell_w, cell_h
        )

    if cpp_bridge is not None and hasattr(cpp_bridge.lib, "mawna_astar_plan"):
        cpp_bridge.lib.mawna_astar_plan.argtypes = [
            ctypes.POINTER(_CAStarNodeInput),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        cpp_bridge.lib.mawna_astar_plan.restype = ctypes.c_int32

        arr = (_CAStarNodeInput * n)()
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                node = arr[idx]
                node.cx = float(x_left + (c + 0.5) * cell_w)
                node.cy = float(y_top + (r + 0.5) * cell_h)
                node.edge_score = 400.0 if (c == 0 or c == cols - 1) else 1.0
                node.dynamic_penalty = 0.0
                node.blocked = 1 if blocked_cells[r, c] else 0
                nb_idx = 0
                for dr, dc, dch in [(-1, 0, "F"), (1, 0, "B"), (0, -1, "L"), (0, 1, "R")]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        node.neighbor_ids[nb_idx] = nr * cols + nc
                        node.neighbor_dirs[nb_idx] = ord(dch)
                        nb_idx += 1
                node.neighbor_count = nb_idx

        out_path = (ctypes.c_int32 * n)()
        expanded = ctypes.c_int32()
        total_cost = ctypes.c_float()
        plen = cpp_bridge.lib.mawna_astar_plan(
            arr, n, start_id, goal_id, 1.5, out_path, n, ctypes.byref(expanded), ctypes.byref(total_cost)
        )
        if plen > 0:
            return [
                (
                    int(x_left + ((out_path[i] % cols) + 0.5) * cell_w),
                    int(y_top + ((out_path[i] // cols) + 0.5) * cell_h),
                )
                for i in range(plen)
            ]

    # Pure-Python fallback
    from queue import PriorityQueue

    pq: PriorityQueue = PriorityQueue()
    pq.put((0.0, 0, start_id))
    came_from = {start_id: -1}
    g = {start_id: 0.0}
    while not pq.empty():
        _, _, cur = pq.get()
        if cur == goal_id:
            break
        cr, cc = divmod(cur, cols)
        for dr, dc in [(-1, 0), (0, -1), (0, 1), (1, 0)]:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or blocked_cells[nr, nc]:
                continue
            nid = nr * cols + nc
            ng = g[cur] + 1.0 + (0.2 if dc != 0 else 0.0)
            if ng < g.get(nid, float("inf")):
                g[nid] = ng
                came_from[nid] = cur
                h_val = abs(nr - goal_r) + abs(nc - goal_c)
                pq.put((ng + 1.5 * h_val, nid, nid))

    if goal_id not in came_from:
        return []
    pts: List[Tuple[int, int]] = []
    cur = goal_id
    while cur != -1:
        r, c = divmod(cur, cols)
        pts.append((int(x_left + (c + 0.5) * cell_w), int(y_top + (r + 0.5) * cell_h)))
        cur = came_from[cur]
    pts.reverse()
    return pts


def run_map_dynamic_reroute_demo(
    map_path: Path,
    out_image_path: Path,
    goal_id: Optional[int] = None,
    planner_type: str = "astar",
) -> dict:
    """Demonstrate baseline static planning vs vision-aware dynamic re-routing on Final_Map1.png."""
    algo = planner_type.lower()
    if algo == "dstar":
        planner = DynamicDStarLitePlanner.from_file(map_path, weight=1.5)
        algo_label = "D* Lite"
    else:
        planner = DynamicAStarPlanner.from_file(map_path, weight=1.5)
        algo_label = "A*"
    # Pick a far bottom-right cell if goal_id isn't specified
    if goal_id is None:
        goal_id = max(
            range(len(planner.spots)),
            key=lambda idx: planner.spots[idx].centre[0] + planner.spots[idx].centre[1],
        )

    t0 = time.perf_counter()
    baseline: PlanResult = planner.plan(goal_id=goal_id)
    base_ms = (time.perf_counter() - t0) * 1000.0

    # Place two dynamic vision-detected hazards along the baseline corridor
    mid_idx = len(baseline.path_pixels) // 2
    q3_idx = (3 * len(baseline.path_pixels)) // 4
    hx1, hy1 = baseline.path_pixels[mid_idx]
    hx2, hy2 = baseline.path_pixels[q3_idx]

    cell_scale = max(planner.w_avg, planner.h_avg)
    hazards = [
        DynamicObstacle(
            cx=float(hx1),
            cy=float(hy1),
            hard_radius_px=cell_scale * 1.15,
            safety_radius_px=cell_scale * 2.4,
            penalty_weight=3000.0,
            label="YOLO: PEDESTRIAN (0.91)",
        ),
        DynamicObstacle(
            cx=float(hx2),
            cy=float(hy2),
            hard_radius_px=cell_scale * 1.0,
            safety_radius_px=cell_scale * 2.1,
            penalty_weight=2400.0,
            label="CNN: STOP_HAZARD (0.88)",
        ),
    ]

    # Render baseline cleanly before applying penalties
    base_vis = planner.render_plan(
        baseline,
        title=f"Baseline Static {algo_label} | Cells: {len(baseline.path_ids)} | Expanded: {baseline.expanded_nodes} | {base_ms:.2f}ms",
    )

    t1 = time.perf_counter()
    rerouted: PlanResult = planner.plan(goal_id=goal_id, obstacles=hazards)
    reroute_ms = (time.perf_counter() - t1) * 1000.0

    reroute_vis = planner.render_plan(
        rerouted,
        obstacles=hazards,
        baseline_result=baseline,
        title=f"Vision-Aware {algo_label} Re-Route | Cells: {len(rerouted.path_ids)} | Expanded: {rerouted.expanded_nodes} | {reroute_ms:.2f}ms",
    )

    # Combine top & bottom into a single crisp showcase figure
    combined = np.vstack([
        cv2.resize(base_vis, (1400, 740)),
        np.full((16, 1400, 3), 30, dtype=np.uint8),
        cv2.resize(reroute_vis, (1400, 740)),
    ])
    out_image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_image_path), combined)

    mapper = HomographyMapper(
        pixel_points=np.array(
            [[0, 0], [planner.base_image.shape[1], 0], [planner.base_image.shape[1], planner.base_image.shape[0]], [0, planner.base_image.shape[0]]],
            dtype=np.float32,
        )
    )
    world_pts = mapper.pixels_to_world(rerouted.path_pixels)

    return {
        "planner": algo,
        "map_cells": len(planner.spots),
        "start_id": planner.start_id,
        "goal_id": goal_id,
        "baseline_path_len": len(baseline.path_ids),
        "baseline_expanded": baseline.expanded_nodes,
        "baseline_ms": round(base_ms, 3),
        "rerouted_path_len": len(rerouted.path_ids),
        "rerouted_expanded": rerouted.expanded_nodes,
        "rerouted_ms": round(reroute_ms, 3),
        "world_waypoints_cm": len(world_pts[0]),
        "output_image": str(out_image_path),
    }
