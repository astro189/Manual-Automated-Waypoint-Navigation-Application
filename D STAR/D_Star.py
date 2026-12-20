"""Fixed D* Lite implementation with MAWNA collision-awareness and reduced 90-degree turns."""

import math
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

try:
    from .priorityQueue import PriorityQueue
except ImportError:
    from priorityQueue import PriorityQueue

DIRS_8: Tuple[Tuple[int, int], ...] = (
    (-1, 0),   # N
    (-1, 1),   # NE
    (0, 1),    # E
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W
    (-1, -1),  # NW
)


def _turn_penalty(dir_a: int, dir_b: int, turn_weight: float = 1.2) -> float:
    """Penalize sharp 90-degree and 180-degree direction changes to reduce turns."""
    if dir_a < 0 or dir_a == dir_b:
        return 0.0
    diff = abs(dir_a - dir_b)
    diff = min(diff, 8 - diff)  # 1 = 45 deg, 2 = 90 deg, 3 = 135 deg, 4 = 180 deg
    if diff == 1:
        return 0.25 * turn_weight
    if diff == 2:
        return 1.0 * turn_weight
    if diff == 3:
        return 1.6 * turn_weight
    return 2.4 * turn_weight


class DStarLiteGrid:
    """Correct D* Lite on a 2D grid with collision-awareness and reduced 90-degree turns.

    State space is (row, col, heading_idx) so turn costs are exact and consistent
    with D* Lite's incremental priority-queue updates.
    """

    def __init__(
        self,
        rows: int,
        cols: int,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        obstacles: Optional[Sequence[Tuple[int, int]]] = None,
        turn_weight: float = 1.2,
        collision_weight: float = 1.5,
    ):
        self.rows = rows
        self.cols = cols
        self.start = start
        self.goal = goal
        self.turn_weight = turn_weight
        self.collision_weight = collision_weight

        self.obstacles: Set[Tuple[int, int]] = set(obstacles or [])
        self.obstacles.discard(start)
        self.obstacles.discard(goal)

        self.edge_scores: Dict[Tuple[int, int], float] = {}
        self._recompute_edge_scores()

        # D* Lite state tables keyed by (row, col, heading_dir)
        self.g: Dict[Tuple[int, int, int], float] = {}
        self.rhs: Dict[Tuple[int, int, int], float] = {}
        self.U = PriorityQueue()
        self.km: float = 0.0
        self.s_last: Tuple[int, int] = start
        self.expanded_nodes: int = 0

        # Initialize goal heading states with rhs=0
        for d in range(8):
            gs = (goal[0], goal[1], d)
            self.rhs[gs] = 0.0
            self.g[gs] = float("inf")
            self.U.insert(gs, self._calc_key(gs))

    def _recompute_edge_scores(self) -> None:
        """Compute wall/obstacle proximity penalty (collision-awareness)."""
        self.edge_scores.clear()
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in self.obstacles:
                    continue
                adj_blocked = 0
                for dr, dc in DIRS_8:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < self.rows and 0 <= nc < self.cols) or (nr, nc) in self.obstacles:
                        adj_blocked += 1
                if adj_blocked > 0:
                    self.edge_scores[(r, c)] = self.collision_weight * (adj_blocked / 8.0)
                else:
                    self.edge_scores[(r, c)] = 0.0

    def _get_g(self, state: Tuple[int, int, int]) -> float:
        return self.g.get(state, float("inf"))

    def _get_rhs(self, state: Tuple[int, int, int]) -> float:
        return self.rhs.get(state, float("inf"))

    def _heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _calc_key(self, state: Tuple[int, int, int]) -> List[float]:
        g_val = self._get_g(state)
        rhs_val = self._get_rhs(state)
        m = min(g_val, rhs_val)
        return [
            round(m + self._heuristic(self.start, (state[0], state[1])) + self.km, 6),
            round(m, 6),
        ]

    def _edge_cost(self, u: Tuple[int, int, int], v: Tuple[int, int, int]) -> float:
        vr, vc, vdir = v
        if (vr, vc) in self.obstacles or (u[0], u[1]) in self.obstacles:
            return float("inf")
        step = 1.41421356 if (u[0] != vr and u[1] != vc) else 1.0
        turn = _turn_penalty(u[2], vdir, self.turn_weight)
        prox = self.edge_scores.get((vr, vc), 0.0)
        return step + turn + prox

    def _successors(self, u: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
        r, c, _ = u
        succs: List[Tuple[int, int, int]] = []
        for d, (dr, dc) in enumerate(DIRS_8):
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in self.obstacles:
                succs.append((nr, nc, d))
        return succs

    def _predecessors(self, u: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
        r, c, d = u
        dr, dc = DIRS_8[d]
        pr, pc = r - dr, c - dc
        if not (0 <= pr < self.rows and 0 <= pc < self.cols) or (pr, pc) in self.obstacles:
            return []
        return [(pr, pc, pd) for pd in range(8)]

    def _update_vertex(self, u: Tuple[int, int, int]) -> None:
        if (u[0], u[1]) != self.goal:
            best = float("inf")
            for s_next in self._successors(u):
                c_val = self._edge_cost(u, s_next)
                g_next = self._get_g(s_next)
                if c_val + g_next < best:
                    best = c_val + g_next
            self.rhs[u] = best

        if u in self.U:
            self.U.remove(u)
        if self._get_g(u) != self._get_rhs(u):
            self.U.insert(u, self._calc_key(u))

    def _best_start_state(self) -> Tuple[int, int, int]:
        return min(
            ((self.start[0], self.start[1], d) for d in range(8)),
            key=lambda s: min(self._get_g(s), self._get_rhs(s)),
        )

    def _start_needs_update(self) -> bool:
        for d in range(8):
            s = (self.start[0], self.start[1], d)
            if self._get_g(s) != self._get_rhs(s):
                return True
        return False

    def compute_shortest_path(self, max_iters: int = 200000) -> int:
        """Run D* Lite ComputeShortestPath until start states are consistent."""
        expanded = 0
        while not self.U.is_empty():
            top_k = self.U.top_key()
            start_key = min(self._calc_key((self.start[0], self.start[1], d)) for d in range(8))
            if not (top_k < start_key or self._start_needs_update()):
                break
            if expanded >= max_iters:
                break

            u = self.U.top()
            k_old = top_k
            k_new = self._calc_key(u)
            expanded += 1

            if k_old < k_new:
                self.U.update(u, k_new)
            elif self._get_g(u) > self._get_rhs(u):
                self.g[u] = self._get_rhs(u)
                self.U.remove(u)
                for pred in self._predecessors(u):
                    self._update_vertex(pred)
            else:
                self.g[u] = float("inf")
                self._update_vertex(u)
                for pred in self._predecessors(u):
                    self._update_vertex(pred)

        self.expanded_nodes = expanded
        return expanded

    def extract_path(self) -> List[Tuple[int, int]]:
        """Extract cycle-free greedy path from current start to goal."""
        cur = self._best_start_state()
        if math.isinf(self._get_g(cur)) and math.isinf(self._get_rhs(cur)):
            return []

        path = [(cur[0], cur[1])]
        visited_cells = {(cur[0], cur[1])}
        while (cur[0], cur[1]) != self.goal:
            succs = self._successors(cur)
            if not succs:
                return []
            nxt = min(succs, key=lambda s: self._edge_cost(cur, s) + self._get_g(s))
            if math.isinf(self._edge_cost(cur, nxt) + self._get_g(nxt)):
                return []
            cell = (nxt[0], nxt[1])
            if cell in visited_cells:
                return []
            visited_cells.add(cell)
            path.append(cell)
            cur = nxt
            if len(path) > self.rows * self.cols:
                return []
        return path

    def toggle_obstacle(self, cell: Tuple[int, int]) -> bool:
        """Add or remove an obstacle at cell and incrementally update affected D* Lite vertices."""
        if cell == self.start or cell == self.goal:
            return False
        if not (0 <= cell[0] < self.rows and 0 <= cell[1] < self.cols):
            return False

        if cell in self.obstacles:
            self.obstacles.remove(cell)
        else:
            self.obstacles.add(cell)

        self._recompute_edge_scores()

        # Update km if start moved since last replan
        if self.start != self.s_last:
            self.km += self._heuristic(self.s_last, self.start)
            self.s_last = self.start

        # Update cell and its 1-ring + 2-ring neighbors (since edge_scores affect neighbors)
        affected: Set[Tuple[int, int]] = {cell}
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = cell[0] + dr, cell[1] + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    affected.add((nr, nc))

        for r, c in affected:
            for d in range(8):
                state = (r, c, d)
                if (r, c) in self.obstacles:
                    self.g[state] = float("inf")
                    self.rhs[state] = float("inf")
                    self.U.remove(state)
                else:
                    self._update_vertex(state)
        return True

    def step_to(self, next_cell: Tuple[int, int]) -> None:
        """Advance robot start position and accumulate km."""
        if next_cell != self.start:
            self.km += self._heuristic(self.s_last, next_cell)
            self.s_last = next_cell
            self.start = next_cell


def run_interactive_demo() -> None:
    """Launch the interactive Pygame D* Lite visualization."""
    import pygame

    pygame.init()
    WIDTH, HEIGHT = 1500, 800
    CELL_SIZE = 20
    GRID_WIDTH, GRID_HEIGHT = WIDTH // CELL_SIZE, HEIGHT // CELL_SIZE
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    GRAY = (200, 200, 200)

    start_node = (0, 0)
    goal_node = (35, 70)
    obstacles = set()
    while len(obstacles) < 400:
        r = random.randint(0, GRID_HEIGHT - 1)
        c = random.randint(0, GRID_WIDTH - 1)
        if (r, c) not in (start_node, goal_node, (1, 1), (34, 70)):
            obstacles.add((r, c))

    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("MAWNA D* Lite (Collision-Aware + Reduced 90-deg Turns)")

    planner = DStarLiteGrid(GRID_HEIGHT, GRID_WIDTH, start_node, goal_node, obstacles=list(obstacles))
    planner.compute_shortest_path()
    path = planner.extract_path()

    def redraw(cur_path: List[Tuple[int, int]]) -> None:
        for r in range(GRID_HEIGHT):
            for c in range(GRID_WIDTH):
                rect = (c * CELL_SIZE, r * CELL_SIZE, CELL_SIZE, CELL_SIZE)
                color = BLACK if (r, c) in planner.obstacles else WHITE
                pygame.draw.rect(screen, color, rect)
                pygame.draw.rect(screen, GRAY, rect, 1)
        for pr, pc in cur_path:
            pygame.draw.rect(screen, (0, 120, 255), (pc * CELL_SIZE, pr * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        pygame.draw.rect(screen, (255, 0, 0), (planner.start[1] * CELL_SIZE, planner.start[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        pygame.draw.rect(screen, (0, 255, 0), (goal_node[1] * CELL_SIZE, goal_node[0] * CELL_SIZE, CELL_SIZE, CELL_SIZE))
        pygame.display.flip()

    redraw(path)
    running = True
    step_timer = time.time()
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                cell = (my // CELL_SIZE, mx // CELL_SIZE)
                if planner.toggle_obstacle(cell):
                    planner.compute_shortest_path()
                    path = planner.extract_path()
                    redraw(path)

        if path and planner.start != goal_node and time.time() - step_timer >= 0.25:
            step_timer = time.time()
            if len(path) > 1:
                planner.step_to(path[1])
                planner.compute_shortest_path()
                path = planner.extract_path()
                redraw(path)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    run_interactive_demo()
