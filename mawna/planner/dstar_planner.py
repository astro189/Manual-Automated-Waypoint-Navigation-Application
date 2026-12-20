"""State-augmented D* Lite planner with MAWNA collision-awareness, reduced 90-degree turns, and AD* weighted keys."""

import heapq
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mawna.planner.astar_planner import (
    DynamicAStarPlanner,
    DynamicObstacle,
    PlanResult,
    path_turn_cost,
)

HEADINGS: Tuple[str, ...] = ("F", "B", "L", "R")
HEADING_TO_IDX: Dict[str, int] = {d: i for i, d in enumerate(HEADINGS)}
INF = float("inf")


class _LazyPriorityQueue:
    """Flat integer-keyed lazy-deletion min-heap priority queue."""

    def __init__(self, num_states: int) -> None:
        self._heap: List[Tuple[float, float, int, int]] = []
        self._k1: List[float] = [INF] * num_states
        self._k2: List[float] = [INF] * num_states
        self._in_queue: List[bool] = [False] * num_states
        self._counter = 0

    def _prune(self) -> None:
        heap = self._heap
        in_q = self._in_queue
        k1_arr = self._k1
        k2_arr = self._k2
        while heap:
            k1, k2, _, item = heap[0]
            if not in_q[item] or k1_arr[item] != k1 or k2_arr[item] != k2:
                heapq.heappop(heap)
            else:
                break

    def is_empty(self) -> bool:
        self._prune()
        return not self._heap

    def top_key(self) -> Tuple[float, float]:
        self._prune()
        if not self._heap:
            return (INF, INF)
        return (self._heap[0][0], self._heap[0][1])

    def top(self) -> int:
        self._prune()
        return self._heap[0][3]

    def insert(self, item: int, k1: float, k2: float) -> None:
        self._counter += 1
        self._k1[item] = k1
        self._k2[item] = k2
        self._in_queue[item] = True
        heapq.heappush(self._heap, (k1, k2, self._counter, item))

    def remove(self, item: int) -> None:
        self._in_queue[item] = False


class DynamicDStarLitePlanner(DynamicAStarPlanner):
    """Turn-penalized, collision-aware D* Lite using flat integer states and AD* dual-weight keys."""

    def __init__(
        self,
        map_image,
        weight: float = 1.5,
        min_cell_area: float = 50.0,
        use_turn_penalty: bool = True,
        use_collision_awareness: bool = True,
    ):
        super().__init__(
            map_image=map_image,
            weight=weight,
            min_cell_area=min_cell_area,
            use_turn_penalty=use_turn_penalty,
            use_collision_awareness=use_collision_awareness,
        )
        self._num_cells = len(self.spots)
        self._num_states = self._num_cells * 4
        self._max_w = float(max(s.w for s in self.spots))
        self._max_h = float(max(s.h for s in self.spots))
        self._cx = [s.centre[0] for s in self.spots]
        self._cy = [s.centre[1] for s in self.spots]
        self._edge_scores = [s.edge_score if use_collision_awareness else 0.0 for s in self.spots]

        # Precompute flat neighbor lists and incoming predecessor lists per cell
        self._succ_cells: List[List[Tuple[int, int]]] = [
            [(v_id, HEADING_TO_IDX[d]) for v_id, d in s.neighbors] for s in self.spots
        ]
        self._pred_cells: List[List[Tuple[int, int]]] = [[] for _ in range(self._num_cells)]
        for u_id, nbs in enumerate(self._succ_cells):
            for v_id, d_idx in nbs:
                self._pred_cells[v_id].append((u_id, d_idx))

        # Precompute 4x4 turn-cost table
        self._turn_table: List[List[float]] = [
            [
                path_turn_cost(HEADINGS[du], HEADINGS[dv]) if use_turn_penalty else 116.0
                for dv in range(4)
            ]
            for du in range(4)
        ]

        self._g: List[float] = [INF] * self._num_states
        self._rhs: List[float] = [INF] * self._num_states
        self._U = _LazyPriorityQueue(self._num_states)
        self._km: float = 0.0
        self._s_last: int = self.start_id
        self._s_start: int = self.start_id
        self._start_h_idx: int = 0
        self._goal_id: Optional[int] = None
        self._initialized: bool = False
        self._h_cache: List[float] = [0.0] * self._num_cells

    def _refresh_h_cache(self) -> None:
        sx = self._cx[self._s_start]
        sy = self._cy[self._s_start]
        inv_w = 1.0 / max(1.0, self._max_w)
        inv_h = 1.0 / max(1.0, self._max_h)
        cx = self._cx
        cy = self._cy
        h_arr = self._h_cache
        for cid in range(self._num_cells):
            dx = abs(sx - cx[cid]) * inv_w
            dy = abs(sy - cy[cid]) * inv_h
            base = (dx + dy) * 110.0
            if dx > 0.5 and dy > 0.5 and self.use_turn_penalty:
                base += 500.0
            h_arr[cid] = base

    def _heuristic(self, cell_a: int, cell_b: int) -> float:
        dx = abs(self._cx[cell_a] - self._cx[cell_b]) / max(1.0, self._max_w)
        dy = abs(self._cy[cell_a] - self._cy[cell_b]) / max(1.0, self._max_h)
        base = (dx + dy) * 110.0
        if dx > 0.5 and dy > 0.5 and self.use_turn_penalty:
            base += 500.0
        return base

    def _calc_key(self, state: int) -> Tuple[float, float]:
        g_val = self._g[state]
        rhs_val = self._rhs[state]
        h_val = self._h_cache[state >> 2]
        if g_val > rhs_val:
            # Overconsistent (Anytime Dynamic A* weighted pull toward start)
            return (round(rhs_val + self.weight * (h_val + self._km), 6), round(rhs_val, 6))
        # Underconsistent / consistent: admissible unweighted key guarantees cost-increase wave reaches start
        m = g_val if g_val < rhs_val else rhs_val
        return (round(m + h_val + self._km, 6), round(m, 6))

    def _update_vertex(self, state: int) -> None:
        u_id = state >> 2
        if u_id != self._goal_id:
            if self.spots[u_id].blocked:
                self._rhs[state] = INF
            else:
                u_dir = state & 3
                turn_row = self._turn_table[u_dir]
                g_arr = self._g
                spots = self.spots
                edge_arr = self._edge_scores
                use_col = self.use_collision_awareness
                best = INF
                for v_id, v_dir in self._succ_cells[u_id]:
                    sp_v = spots[v_id]
                    if sp_v.blocked:
                        continue
                    dyn = sp_v.dynamic_penalty if use_col else 0.0
                    cost = turn_row[v_dir] + dyn + edge_arr[v_id] + g_arr[(v_id << 2) | v_dir]
                    if cost < best:
                        best = cost
                self._rhs[state] = best

        if self._g[state] != self._rhs[state]:
            k1, k2 = self._calc_key(state)
            self._U.insert(state, k1, k2)
        else:
            self._U.remove(state)

    def _init_search(self, start_id: int, goal_id: int, start_heading: str = "F") -> None:
        n = self._num_states
        self._g = [INF] * n
        self._rhs = [INF] * n
        self._U = _LazyPriorityQueue(n)
        self._km = 0.0
        self._s_start = start_id
        self._s_last = start_id
        self._start_h_idx = HEADING_TO_IDX.get(start_heading, 0)
        self._goal_id = goal_id
        self._refresh_h_cache()
        for h_idx in range(4):
            gs = (goal_id << 2) | h_idx
            self._rhs[gs] = 0.0
            k1, k2 = self._calc_key(gs)
            self._U.insert(gs, k1, k2)
        self._initialized = True

    def _compute_shortest_path(self, max_iters: int = 250000) -> int:
        expanded = 0
        start_state = (self._s_start << 2) | self._start_h_idx
        U = self._U
        g_arr = self._g
        rhs_arr = self._rhs
        spots = self.spots
        pred_cells = self._pred_cells

        while not U.is_empty():
            top_k = U.top_key()
            start_key = self._calc_key(start_state)
            if not (top_k < start_key or g_arr[start_state] != rhs_arr[start_state]):
                break
            if expanded >= max_iters:
                break

            u = U.top()
            k_new = self._calc_key(u)
            if top_k < k_new:
                U.insert(u, k_new[0], k_new[1])
                continue

            expanded += 1
            u_id = u >> 2
            u_dir = u & 3
            if g_arr[u] > rhs_arr[u]:
                g_arr[u] = rhs_arr[u]
                U.remove(u)
                for p_id, edge_dir in pred_cells[u_id]:
                    if edge_dir == u_dir and not spots[p_id].blocked:
                        base_p = p_id << 2
                        for hd in range(4):
                            self._update_vertex(base_p | hd)
            else:
                g_arr[u] = INF
                self._update_vertex(u)
                for p_id, edge_dir in pred_cells[u_id]:
                    if edge_dir == u_dir and not spots[p_id].blocked:
                        base_p = p_id << 2
                        for hd in range(4):
                            self._update_vertex(base_p | hd)
        return expanded

    def _extract_path(self, start_id: int, goal_id: int) -> Tuple[List[int], float]:
        cur_state = (start_id << 2) | self._start_h_idx
        if math.isinf(self._g[cur_state]) and math.isinf(self._rhs[cur_state]):
            return [], INF

        path_ids = [start_id]
        visited = {start_id}
        total_cost = 0.0
        g_arr = self._g
        spots = self.spots
        edge_arr = self._edge_scores
        use_col = self.use_collision_awareness

        cur_id = start_id
        cur_dir = self._start_h_idx
        while cur_id != goal_id:
            turn_row = self._turn_table[cur_dir]
            best_v = -1
            best_vd = 0
            best_score = INF
            best_step = INF
            for v_id, v_dir in self._succ_cells[cur_id]:
                sp_v = spots[v_id]
                if sp_v.blocked:
                    continue
                dyn = sp_v.dynamic_penalty if use_col else 0.0
                step = turn_row[v_dir] + dyn + edge_arr[v_id]
                total = step + g_arr[(v_id << 2) | v_dir]
                if total < best_score:
                    best_score = total
                    best_step = step
                    best_v = v_id
                    best_vd = v_dir

            if best_v < 0 or math.isinf(best_score) or best_v in visited:
                return [], INF
            visited.add(best_v)
            total_cost += best_step
            path_ids.append(best_v)
            cur_id = best_v
            cur_dir = best_vd
            if len(path_ids) > self._num_cells:
                return [], INF
        return path_ids, total_cost

    def plan(
        self,
        goal_id: int,
        start_id: Optional[int] = None,
        obstacles: Optional[Sequence[DynamicObstacle]] = None,
        incremental: bool = True,
        start_heading: str = "F",
    ) -> PlanResult:
        """Run Turn-Penalized, Collision-Aware D* Lite (reusing prior search state when possible)."""
        sid = self.start_id if start_id is None else start_id

        prev_state = [(s.blocked, s.dynamic_penalty) for s in self.spots]
        if obstacles is not None:
            self.apply_dynamic_obstacles(obstacles)
            self.spots[goal_id].blocked = False
            self.spots[sid].blocked = False
        elif not self._initialized:
            self.clear_dynamic_obstacles()

        if not incremental or not self._initialized or self._goal_id != goal_id:
            self._init_search(sid, goal_id, start_heading=start_heading)
        else:
            if sid != self._s_last:
                self._km += self._heuristic(self._s_last, sid)
                self._s_last = sid
            self._s_start = sid
            self._start_h_idx = HEADING_TO_IDX.get(start_heading, 0)
            self._refresh_h_cache()

            to_update: Set[int] = set()
            for cid, spot in enumerate(self.spots):
                if (spot.blocked, spot.dynamic_penalty) != prev_state[cid]:
                    base_c = cid << 2
                    for hd in range(4):
                        to_update.add(base_c | hd)
                    for p_id, _ in self._pred_cells[cid]:
                        if not self.spots[p_id].blocked:
                            base_p = p_id << 2
                            for hd in range(4):
                                to_update.add(base_p | hd)
            for st in to_update:
                self._update_vertex(st)

        expanded = self._compute_shortest_path()
        path_ids, total_cost = self._extract_path(sid, goal_id)
        path_pixels = [
            (int(round(self._cx[idx])), int(round(self._cy[idx])))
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
