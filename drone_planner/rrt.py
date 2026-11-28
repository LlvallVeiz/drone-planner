"""Sampling-based RRT (Rapidly-exploring Random Tree) planner.

RRT grows a tree from the start by repeatedly sampling a random point in
free space, steering from the nearest tree node toward it by at most
``step_size``, and adding the new node when the steering segment is
collision-free. With a small goal bias (sampling the goal itself with
probability ``goal_bias``) the tree is pulled toward the goal; the search
stops when a node lands within ``goal_radius`` of the goal and the final
segment to the goal is free.

RRT is probabilistically complete: given enough iterations it finds a path
whenever one exists, and unlike grid A* it works directly in continuous
space, so it can thread narrow gaps between obstacles that a coarse grid
would miss. The path it returns is feasible but not optimal — run it
through :func:`drone_planner.smoothing.shortcut_smooth` afterwards.
"""

from __future__ import annotations

import math
import random

from .obstacles import ObstacleMap, Point


def _distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _steer(from_point: Point, to_point: Point, step_size: float) -> Point:
    """Move from ``from_point`` toward ``to_point`` by at most ``step_size``."""
    d = _distance(from_point, to_point)
    if d <= step_size or d == 0.0:
        return to_point
    ratio = step_size / d
    return (
        from_point[0] + (to_point[0] - from_point[0]) * ratio,
        from_point[1] + (to_point[1] - from_point[1]) * ratio,
    )


def rrt(
    obstacle_map: ObstacleMap,
    start: Point,
    goal: Point,
    step_size: float = 1.0,
    max_iterations: int = 5000,
    goal_bias: float = 0.10,
    goal_radius: float | None = None,
    seed: int | None = None,
) -> list[Point] | None:
    """Grow an RRT from ``start`` to ``goal``.

    Parameters
    ----------
    obstacle_map: world with bounds and obstacles.
    start, goal: free points inside the map bounds.
    step_size: maximum tree-edge length per iteration.
    max_iterations: iteration budget; ``None`` is returned when exhausted.
    goal_bias: probability of sampling the goal instead of a random point.
    goal_radius: how close a node must get to count as reaching the goal
        (defaults to ``step_size``).
    seed: random seed for reproducible runs.

    Returns the path from start to goal (inclusive), or ``None``.
    """
    if not obstacle_map.is_free(start):
        raise ValueError(f"start {start} is inside an obstacle or out of bounds")
    if not obstacle_map.is_free(goal):
        raise ValueError(f"goal {goal} is inside an obstacle or out of bounds")
    if goal_radius is None:
        goal_radius = step_size

    rng = random.Random(seed)
    min_x, min_y, max_x, max_y = obstacle_map.bounds

    nodes: list[Point] = [start]
    parents: dict[int, int] = {0: -1}  # node index -> parent index

    def sample() -> Point:
        if rng.random() < goal_bias:
            return goal
        return (
            rng.uniform(min_x, max_x),
            rng.uniform(min_y, max_y),
        )

    for _ in range(max_iterations):
        target = sample()
        # Nearest node (brute force is fine for the tree sizes used here).
        nearest_idx = min(range(len(nodes)), key=lambda i: _distance(nodes[i], target))
        nearest = nodes[nearest_idx]
        new_node = _steer(nearest, target, step_size)
        if not obstacle_map.segment_free(nearest, new_node):
            continue
        nodes.append(new_node)
        parents[len(nodes) - 1] = nearest_idx

        if _distance(new_node, goal) <= goal_radius and obstacle_map.segment_free(
            new_node, goal
        ):
            nodes.append(goal)
            parents[len(nodes) - 1] = len(nodes) - 2
            # Walk parents back to the root.
            path = [goal]
            idx = len(nodes) - 1
            while parents[idx] != -1:
                idx = parents[idx]
                path.append(nodes[idx])
            path.reverse()
            return path
    return None
