# drone-planner

A 2D drone path-planning toolkit in Python: grid-based **A\***, sampling-based
**RRT**, circular and polygonal obstacle maps, line-of-sight **path smoothing**,
and **trapezoidal velocity-profile** trajectory timing — with matplotlib
visualisation and a CLI. Pure standard library plus `numpy`/`matplotlib`
(only used for plotting helpers; the planners themselves are stdlib-only).

## Features

| Feature | Module | What it does |
| --- | --- | --- |
| Grid A* | `drone_planner/astar.py` | 8-connected A* with the octile heuristic; optimal on the grid, no corner cutting |
| RRT | `drone_planner/rrt.py` | Rapidly-exploring Random Tree in continuous space, with goal bias |
| Obstacle maps | `drone_planner/obstacles.py` | Circles and polygons, point/segment collision checks, JSON maps |
| Path smoothing | `drone_planner/smoothing.py` | Greedy line-of-sight shortcutting ("string pulling") |
| Trajectory timing | `drone_planner/trajectory.py` | Trapezoidal (or triangular) velocity profile respecting `v_max` / `a_max` |
| Plotting | `drone_planner/plotting.py` | matplotlib map + path plots (Agg backend, headless-safe) |
| CLI | `drone_planner/cli.py` | `plan`, `rrt`, `simulate`, `plot` |

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or: pip install -e .
```

Requires Python ≥ 3.10, `numpy`, `matplotlib`.

## Quick start

```bash
# A* on the built-in demo map (1,1) -> (19,19), smoothed, with a plot
python3 -m drone_planner.cli plan --smooth --output plan.png

# RRT with a fixed seed
python3 -m drone_planner.cli rrt --seed 42 --smooth --output rrt.png

# Full pipeline: A* -> smooth -> trapezoidal trajectory (v_max=3 m/s, a_max=2 m/s^2)
python3 -m drone_planner.cli simulate --vmax 3 --amax 2 --csv traj.csv --output sim.png

# Render a custom map from JSON
python3 -m drone_planner.cli plot --map examples/demo_map.json --output map.png
```

Maps are JSON files in the shape of `ObstacleMap.to_dict()` — see
`examples/demo_map.json` (bounds plus `circle`/`polygon` obstacles).

## The math

### A* and the octile heuristic

Movement is 8-connected: orthogonal steps cost 1, diagonal steps cost
√2. A diagonal step is only allowed when both adjacent orthogonal cells
are free, so a path can never cut the corner of a blocked cell. The
heuristic between cells with `dx = |x1 - x2|`, `dy = |y1 - y2|` is the
**octile distance**

```
h = max(dx, dy) + (√2 − 1) · min(dx, dy)
```

i.e. `min(dx, dy)` diagonal steps plus the remaining orthogonal steps.
On an empty grid this is exactly the cheapest possible cost, so the
heuristic is admissible and consistent — A* returns a provably optimal
(lowest-cost) path on the grid. Rasterisation is conservative: a cell is
blocked when an obstacle touches *any part* of its square, not just its
centre, so a grid path is also collision-free in continuous space (a
segment between adjacent free cell centres never leaves free cells).

### RRT

From the start, RRT repeatedly samples a random point in free space (the
goal itself with probability `goal_bias`, default 0.10), steers from the
nearest tree node toward it by at most `step_size`, and adds the new node
when the steering segment is collision-free. It stops when a node lands
within `goal_radius` of the goal and the final segment is free. RRT is
**probabilistically complete** — given enough iterations it finds a path
whenever one exists — and works in continuous space, so it can thread gaps
a coarse grid would miss. The returned path is feasible but not optimal,
so smooth it afterwards.

### Collision checking

- **Circle:** a point is inside when `|p − c| ≤ r`; a segment is blocked
  when the distance from the centre to the segment is `≤ r`.
- **Polygon:** point-in-polygon by the even-odd ray-casting rule; a
  segment is blocked when an endpoint is inside or it intersects any
  edge (segment/segment intersection via the orientation / cross-product
  sign test).
- Anything outside the map bounds counts as blocked.

### Path smoothing (shortcutting)

Starting at the first waypoint, connect it straight to the *farthest*
later waypoint whose segment is collision-free, then repeat. Every new
segment is verified against the map, so the smoothed path is guaranteed
collision-free, keeps the same start and goal, and — by the triangle
inequality, each shortcut replacing a polyline by its chord — is never
longer than the input path.

### Trapezoidal velocity profile

For a path of total length `S`, velocity limit `v_max` and acceleration
limit `a_max`:

- time to reach `v_max`: `t_a = v_max / a_max`
- distance while accelerating: `d_a = v_max² / (2·a_max)`
- if `2·d_a ≤ S` the profile is **trapezoidal**: accelerate `t_a`,
  cruise at `v_max` for `t_c = (S − 2·d_a) / v_max`, decelerate `t_a`
  (total `T = 2·t_a + t_c`)
- if `2·d_a > S` the path is too short to reach `v_max`: the profile is
  **triangular**, peaking at `v_peak = √(a_max · S)` with `T = 2·v_peak / a_max`

Arc length along the path as a function of time:

```
accelerating (t < t_a):           s = a_max · t² / 2
cruising:                         s = d_a + v_peak · (t − t_a)
decelerating (τ = T − t):         s = S − a_max · τ² / 2
```

`s(t)` is then mapped back onto the polyline by linear interpolation
between waypoints. The result is the time-optimal motion under the two
limits: speed never exceeds `v_max`, acceleration never exceeds `a_max`.

## Project layout

```
drone-planner/
├── drone_planner/
│   ├── __init__.py       public API
│   ├── obstacles.py      Circle, Polygon, ObstacleMap, collision checks
│   ├── astar.py          GridMap, A* with octile heuristic
│   ├── rrt.py            RRT planner
│   ├── smoothing.py      line-of-sight shortcut smoothing
│   ├── trajectory.py     trapezoidal velocity-profile timing
│   ├── plotting.py       matplotlib visualisation
│   └── cli.py            plan / rrt / simulate / plot
├── examples/
│   └── demo_map.json     demo world: 2 no-fly circles + 1 building
├── tests/
│   └── test_drone_planner.py
├── requirements.txt
└── pyproject.toml
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

15 tests cover: A* optimality on a known grid (empty grid and a wall
with a gap, exact costs `4√2` and `2 + 4√2`), no-path and blocked
start/goal cases, the octile heuristic, RRT reaching the goal in open
space and around an obstacle, the smoother never cutting through an
obstacle and straightening an open path, the trajectory respecting
`v_max`/`a_max` (trapezoidal and triangular cases, exact durations
6 s and `2√2` s), circle/polygon collision checks, and CLI smoke tests
for `plan`, `rrt` and `simulate`.

## License

MIT.
