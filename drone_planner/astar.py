"""Grid-based A* path planning with the octile heuristic.

The world is a rectangular grid of cells. Movement is 8-connected:
orthogonal steps cost 1, diagonal steps cost ``sqrt(2)``. A diagonal step
is only allowed when both adjacent orthogonal cells are free, so the
planner can never cut a corner through a blocked cell.

Heuristic (octile distance) between cells ``(x1, y1)`` and ``(x2, y2)``,
with ``dx = |x1 - x2|``, ``dy = |y1 - y2|``::

    h = max(dx, dy) + (sqrt(2) - 1) * min(dx, dy)

This is exact for 8-connected movement on an empty grid (``min(dx, dy)``
diagonal steps plus the remaining orthogonal steps), so it is admissible
and consistent, and A* therefore returns an optimal (lowest-cost) path.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

from .obstacles import ObstacleMap, Point, rect_intersects_obstacle

SQRT2 = math.sqrt(2.0)


@dataclass
class GridMap:
    """Occupancy grid derived from an :class:`ObstacleMap` by rasterisation.

    Rasterisation is *conservative*: a cell is blocked when any part of
    its square is touched by an obstacle, not just its centre. That
    guarantees every A* path is also collision-free in continuous space
    — a segment between adjacent free cell centres stays inside the union
    of free cells (and the no-corner-cutting rule covers diagonals, whose
    segments pass through the four cells around the shared corner).
    """

    width: int
    height: int
    blocked: set[tuple[int, int]] = field(default_factory=set)

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_free(self, cell: tuple[int, int]) -> bool:
        return self.in_bounds(cell) and cell not in self.blocked

    @classmethod
    def from_obstacle_map(
        cls, obstacle_map: ObstacleMap, resolution: float = 1.0
    ) -> "GridMap":
        """Rasterise ``obstacle_map`` into a grid of ``resolution``-sized cells."""
        min_x, min_y, max_x, max_y = obstacle_map.bounds
        width = max(1, int(math.ceil((max_x - min_x) / resolution)))
        height = max(1, int(math.ceil((max_y - min_y) / resolution)))
        blocked: set[tuple[int, int]] = set()
        for gx in range(width):
            for gy in range(height):
                cell_rect = (
                    min_x + gx * resolution,
                    min_y + gy * resolution,
                    min_x + (gx + 1) * resolution,
                    min_y + (gy + 1) * resolution,
                )
                if any(
                    rect_intersects_obstacle(cell_rect, obs)
                    for obs in obstacle_map.obstacles
                ):
                    blocked.add((gx, gy))
        return cls(width=width, height=height, blocked=blocked)


def octile_heuristic(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Octile distance — exact cost of the cheapest 8-connected path on an
    empty grid, hence an admissible and consistent A* heuristic."""
    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)


# (dx, dy, step cost) for the 8 neighbours.
_NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
)


def astar(
    grid: GridMap,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[Point] | None:
    """A* search on ``grid`` from ``start`` to ``goal``.

    Returns the optimal path as a list of ``(x, y)`` cell-centre points
    (floats), or ``None`` when no path exists. Raises ``ValueError`` if the
    start or goal cell is blocked.
    """
    if not grid.is_free(start):
        raise ValueError(f"start cell {start} is blocked or out of bounds")
    if not grid.is_free(goal):
        raise ValueError(f"goal cell {goal} is blocked or out of bounds")
    if start == goal:
        return [(float(start[0]), float(start[1]))]

    open_heap: list[tuple[float, int, tuple[int, int]]] = []
    counter = 0  # tie-breaker so heap entries are never compared on cells
    heapq.heappush(open_heap, (octile_heuristic(start, goal), counter, start))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            path = [current]
            while path[-1] in came_from:
                path.append(came_from[path[-1]])
            path.reverse()
            return [(float(x), float(y)) for x, y in path]
        closed.add(current)

        for dx, dy, step_cost in _NEIGHBOURS:
            neighbour = (current[0] + dx, current[1] + dy)
            if not grid.is_free(neighbour):
                continue
            if dx != 0 and dy != 0:
                # No corner cutting: both adjacent orthogonal cells must be free.
                if not grid.is_free((current[0] + dx, current[1])) or not grid.is_free(
                    (current[0], current[1] + dy)
                ):
                    continue
            tentative_g = g_score[current] + step_cost
            if tentative_g < g_score.get(neighbour, math.inf):
                came_from[neighbour] = current
                g_score[neighbour] = tentative_g
                counter += 1
                heapq.heappush(
                    open_heap,
                    (tentative_g + octile_heuristic(neighbour, goal), counter, neighbour),
                )
    return None


def path_cost(path: list[Point]) -> float:
    """Total Euclidean length of a polyline path."""
    return sum(
        math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        for i in range(len(path) - 1)
    )
