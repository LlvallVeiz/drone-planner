"""matplotlib visualisation of maps and paths.

Uses the non-interactive Agg backend so plots can be rendered headless
(e.g. in CI). Obstacles are drawn as filled shapes, the start/goal as
markers, and each path as a labelled polyline.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle as MplCircle
from matplotlib.patches import Polygon as MplPolygon

from .obstacles import Circle, ObstacleMap, Point, Polygon


def plot_map(
    obstacle_map: ObstacleMap,
    paths: dict[str, list[Point]] | None = None,
    start: Point | None = None,
    goal: Point | None = None,
    title: str = "Drone path plan",
    output: str | None = None,
) -> None:
    """Render the map (and optional paths) to ``output`` or show it.

    ``paths`` maps a label to a polyline; each is drawn in a distinct
    colour with a legend entry.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    min_x, min_y, max_x, max_y = obstacle_map.bounds
    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_y, max_y)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    for obs in obstacle_map.obstacles:
        if isinstance(obs, Circle):
            ax.add_patch(
                MplCircle(obs.center, obs.radius, color="crimson", alpha=0.55, label="obstacle")
            )
        elif isinstance(obs, Polygon):
            ax.add_patch(
                MplPolygon(list(obs.vertices), closed=True, color="darkorange", alpha=0.55, label="obstacle")
            )

    colors = ["#1f77b4", "#2ca02c", "#9467bd", "#d62728"]
    for i, (label, path) in enumerate((paths or {}).items()):
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        ax.plot(
            xs,
            ys,
            "-o",
            color=colors[i % len(colors)],
            markersize=3,
            linewidth=1.8,
            label=f"{label} ({len(path)} pts)",
        )

    if start is not None:
        ax.plot(start[0], start[1], "g*", markersize=16, label="start")
    if goal is not None:
        ax.plot(goal[0], goal[1], "r*", markersize=16, label="goal")

    # De-duplicate the "obstacle" legend entry.
    handles, labels = ax.get_legend_handles_labels()
    seen: dict[str, object] = {}
    for h, lab in zip(handles, labels):
        seen.setdefault(lab, h)
    if seen:
        ax.legend(seen.values(), seen.keys(), loc="upper left")

    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150)
    else:
        plt.show()
    plt.close(fig)
