"""Command-line interface for drone-planner.

Subcommands
-----------
plan      Grid A* from start to goal on a map (JSON or the built-in demo).
rrt       Sampling-based RRT planner on the same maps.
simulate  Plan with A*, smooth the path, time it with a trapezoidal
          velocity profile, and print the trajectory summary (optionally
          as CSV and/or a plot).
plot      Render a map (and optional paths from a JSON file) to a PNG.

Maps are JSON files with the shape produced by ``ObstacleMap.to_dict`` —
see ``examples/demo_map.json``. Start/goal are given as ``x,y``.
"""

from __future__ import annotations

import argparse
import json
import sys

from .astar import GridMap, astar, path_cost
from .obstacles import ObstacleMap, Point, demo_map
from .plotting import plot_map
from .rrt import rrt
from .smoothing import shortcut_smooth
from .trajectory import plan_trajectory


def _parse_point(text: str) -> Point:
    try:
        x_str, y_str = text.split(",")
        return (float(x_str), float(y_str))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a point as 'x,y', got {text!r}"
        ) from None


def _load_map(path: str | None) -> ObstacleMap:
    if path is None:
        return demo_map()
    with open(path, "r", encoding="utf-8") as fh:
        return ObstacleMap.from_dict(json.load(fh))


def _print_path(label: str, path: list[Point]) -> None:
    print(f"{label}: {len(path)} waypoints, length {path_cost(path):.2f} m")
    for x, y in path:
        print(f"  ({x:.2f}, {y:.2f})")


def _cmd_plan(args: argparse.Namespace) -> int:
    obstacle_map = _load_map(args.map)
    grid = GridMap.from_obstacle_map(obstacle_map, resolution=args.resolution)
    start_cell = (int(args.start[0]), int(args.start[1]))
    goal_cell = (int(args.goal[0]), int(args.goal[1]))
    try:
        path = astar(grid, start_cell, goal_cell)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if path is None:
        print("no path found")
        return 1
    if args.smooth:
        path = shortcut_smooth(path, obstacle_map)
        print("smoothed with line-of-sight shortcutting")
    _print_path("A* path", path)
    if args.output:
        plot_map(obstacle_map, {"A*": path}, args.start, args.goal,
                 title="A* path plan", output=args.output)
        print(f"plot saved to {args.output}")
    return 0


def _cmd_rrt(args: argparse.Namespace) -> int:
    obstacle_map = _load_map(args.map)
    try:
        path = rrt(
            obstacle_map,
            args.start,
            args.goal,
            step_size=args.step,
            max_iterations=args.max_iter,
            goal_bias=args.goal_bias,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if path is None:
        print(f"no path found within {args.max_iter} iterations")
        return 1
    if args.smooth:
        path = shortcut_smooth(path, obstacle_map)
        print("smoothed with line-of-sight shortcutting")
    _print_path("RRT path", path)
    if args.output:
        plot_map(obstacle_map, {"RRT": path}, args.start, args.goal,
                 title="RRT path plan", output=args.output)
        print(f"plot saved to {args.output}")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    obstacle_map = _load_map(args.map)
    grid = GridMap.from_obstacle_map(obstacle_map, resolution=args.resolution)
    start_cell = (int(args.start[0]), int(args.start[1]))
    goal_cell = (int(args.goal[0]), int(args.goal[1]))
    try:
        path = astar(grid, start_cell, goal_cell)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if path is None:
        print("no path found")
        return 1
    smoothed = shortcut_smooth(path, obstacle_map)
    traj = plan_trajectory(smoothed, v_max=args.vmax, a_max=args.amax, dt=args.dt)
    print(f"A* path: {len(path)} waypoints, {path_cost(path):.2f} m")
    print(f"smoothed: {len(smoothed)} waypoints, {path_cost(smoothed):.2f} m")
    print(f"trajectory: {traj.distance:.2f} m in {traj.duration:.2f} s, "
          f"peak velocity {traj.peak_velocity:.2f} m/s "
          f"(limits: v_max={args.vmax}, a_max={args.amax})")
    if args.csv:
        with open(args.csv, "w", encoding="utf-8") as fh:
            fh.write("t,x,y,v\n")
            for s in traj.samples:
                fh.write(f"{s.t:.3f},{s.x:.3f},{s.y:.3f},{s.v:.3f}\n")
        print(f"trajectory CSV saved to {args.csv}")
    if args.output:
        plot_map(obstacle_map, {"A*": path, "smoothed": smoothed},
                 args.start, args.goal, title="A* + smoothed path",
                 output=args.output)
        print(f"plot saved to {args.output}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    obstacle_map = _load_map(args.map)
    paths: dict[str, list[Point]] = {}
    if args.paths:
        with open(args.paths, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        for label, pts in raw.items():
            paths[label] = [tuple(p) for p in pts]
    plot_map(obstacle_map, paths or None, args.start, args.goal,
             title=args.title, output=args.output)
    print(f"plot saved to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drone-planner",
        description="2D drone path-planning toolkit: A*, RRT, smoothing, "
                    "trapezoidal trajectory timing, matplotlib plots.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_map_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--map", default=None,
                       help="JSON map file (default: built-in demo map)")

    def add_start_goal(p: argparse.ArgumentParser) -> None:
        p.add_argument("--start", type=_parse_point, default=(1.0, 1.0),
                       help="start point as 'x,y' (default 1,1)")
        p.add_argument("--goal", type=_parse_point, default=(19.0, 19.0),
                       help="goal point as 'x,y' (default 19,19)")

    plan = sub.add_parser("plan", help="plan a path with grid A*")
    add_map_arg(plan)
    add_start_goal(plan)
    plan.add_argument("--resolution", type=float, default=1.0,
                      help="grid cell size in metres (default 1.0)")
    plan.add_argument("--smooth", action="store_true",
                      help="shortcut-smooth the path")
    plan.add_argument("--output", default=None,
                      help="save the map+path plot to this PNG file")
    plan.set_defaults(func=_cmd_plan)

    rrt_p = sub.add_parser("rrt", help="plan a path with RRT")
    add_map_arg(rrt_p)
    add_start_goal(rrt_p)
    rrt_p.add_argument("--step", type=float, default=1.0,
                       help="RRT step size in metres (default 1.0)")
    rrt_p.add_argument("--max-iter", type=int, default=5000,
                       help="iteration budget (default 5000)")
    rrt_p.add_argument("--goal-bias", type=float, default=0.10,
                       help="probability of sampling the goal (default 0.10)")
    rrt_p.add_argument("--seed", type=int, default=None,
                       help="random seed for reproducibility")
    rrt_p.add_argument("--smooth", action="store_true",
                       help="shortcut-smooth the path")
    rrt_p.add_argument("--output", default=None,
                       help="save the map+path plot to this PNG file")
    rrt_p.set_defaults(func=_cmd_rrt)

    sim = sub.add_parser("simulate",
                         help="plan, smooth, and time a trajectory")
    add_map_arg(sim)
    add_start_goal(sim)
    sim.add_argument("--resolution", type=float, default=1.0,
                     help="grid cell size in metres (default 1.0)")
    sim.add_argument("--vmax", type=float, default=3.0,
                     help="max velocity in m/s (default 3.0)")
    sim.add_argument("--amax", type=float, default=2.0,
                     help="max acceleration in m/s^2 (default 2.0)")
    sim.add_argument("--dt", type=float, default=0.05,
                     help="trajectory sample interval in s (default 0.05)")
    sim.add_argument("--csv", default=None,
                     help="save trajectory samples to this CSV file")
    sim.add_argument("--output", default=None,
                     help="save the map+path plot to this PNG file")
    sim.set_defaults(func=_cmd_simulate)

    plot = sub.add_parser("plot", help="render a map to a PNG")
    add_map_arg(plot)
    add_start_goal(plot)
    plot.add_argument("--paths", default=None,
                      help="JSON file mapping labels to waypoint lists")
    plot.add_argument("--title", default="Drone map",
                      help="plot title")
    plot.add_argument("--output", required=True,
                      help="PNG file to write")
    plot.set_defaults(func=_cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
