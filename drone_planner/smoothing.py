"""Path smoothing by greedy line-of-sight shortcutting.

Grid A* paths zig-zag along cell edges and RRT paths wander; both are
longer than necessary. Shortcutting fixes that: starting at the first
waypoint, connect it straight to the *farthest* later waypoint whose
straight segment is collision-free, then repeat from that waypoint. The
result keeps the start and goal, never crosses an obstacle (every new
segment is verified with the map's collision check), and is always no
longer than the input path — each shortcut replaces a polyline by its
straight chord, and by the triangle inequality the chord is shorter.

This is the classic "string pulling" post-processor; it runs in
O(n^2) segment checks for an n-waypoint path, which is negligible for
the path sizes planners produce here.
"""

from __future__ import annotations

from .obstacles import ObstacleMap, Point


def shortcut_smooth(path: list[Point], obstacle_map: ObstacleMap) -> list[Point]:
    """Greedily shortcut ``path`` using line-of-sight checks.

    Returns a new path with the same start and goal. The input path must
    itself be collision-free; the output is guaranteed collision-free too,
    because every emitted segment passed :meth:`ObstacleMap.segment_free`.
    """
    if len(path) <= 2:
        return list(path)
    if not obstacle_map.path_free(path):
        raise ValueError("input path is not collision-free; cannot smooth it")

    smoothed: list[Point] = [path[0]]
    i = 0
    n = len(path)
    while i < n - 1:
        # Farthest waypoint reachable in a straight, collision-free line.
        j = n - 1
        while j > i + 1 and not obstacle_map.segment_free(path[i], path[j]):
            j -= 1
        smoothed.append(path[j])
        i = j
    return smoothed
