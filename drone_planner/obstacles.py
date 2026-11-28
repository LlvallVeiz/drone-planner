"""Obstacle geometry for 2D drone path planning.

Implements circular and polygonal obstacles plus a continuous-space map
with point and segment collision checks. All geometry is plain 2D math:

* Point in circle:  ``|p - c| <= r``.
* Segment vs circle: the closest point on the segment to the circle centre
  must be farther than ``r`` (with a small clearance epsilon).
* Point in polygon: ray-casting (even-odd) rule.
* Segment vs polygon: the segment is blocked if either endpoint is inside
  the polygon or the segment intersects any polygon edge. Segment/segment
  intersection uses the standard orientation (cross-product sign) test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

Point = tuple[float, float]

_EPS = 1e-9


def _sub(a: Point, b: Point) -> Point:
    return (a[0] - b[0], a[1] - b[1])


def _dot(a: Point, b: Point) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _cross(a: Point, b: Point) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _orientation(a: Point, b: Point, c: Point) -> float:
    """Signed area (2x) of triangle abc; >0 means counter-clockwise."""
    return _cross(_sub(b, a), _sub(c, a))


def _on_segment(a: Point, b: Point, c: Point) -> bool:
    """True if point b lies on segment a-c (collinear case)."""
    return (
        min(a[0], c[0]) - _EPS <= b[0] <= max(a[0], c[0]) + _EPS
        and min(a[1], c[1]) - _EPS <= b[1] <= max(a[1], c[1]) + _EPS
    )


def segments_intersect(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    """True if closed segments p1-p2 and p3-p4 intersect (incl. touching)."""
    o1 = _orientation(p1, p2, p3)
    o2 = _orientation(p1, p2, p4)
    o3 = _orientation(p3, p4, p1)
    o4 = _orientation(p3, p4, p2)

    if ((o1 > _EPS) != (o2 > _EPS) and (o3 > _EPS) != (o4 > _EPS)):
        return True
    # Collinear special cases.
    if abs(o1) <= _EPS and _on_segment(p1, p3, p2):
        return True
    if abs(o2) <= _EPS and _on_segment(p1, p4, p2):
        return True
    if abs(o3) <= _EPS and _on_segment(p3, p1, p4):
        return True
    if abs(o4) <= _EPS and _on_segment(p3, p2, p4):
        return True
    return False


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    """Shortest distance from point ``p`` to segment ``a``-``b``."""
    ab = _sub(b, a)
    length_sq = _dot(ab, ab)
    if length_sq <= _EPS:
        return _dist(p, a)
    t = max(0.0, min(1.0, _dot(_sub(p, a), ab) / length_sq))
    closest = (a[0] + t * ab[0], a[1] + t * ab[1])
    return _dist(p, closest)


Rect = tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)


def _point_in_rect(p: Point, rect: Rect) -> bool:
    min_x, min_y, max_x, max_y = rect
    return min_x - _EPS <= p[0] <= max_x + _EPS and min_y - _EPS <= p[1] <= max_y + _EPS


def _rect_edges(rect: Rect) -> list[tuple[Point, Point]]:
    min_x, min_y, max_x, max_y = rect
    corners = [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]
    return [(corners[i], corners[(i + 1) % 4]) for i in range(4)]


def rect_intersects_circle(rect: Rect, circle: "Circle") -> bool:
    """True if any part of the axis-aligned rectangle ``rect`` lies inside
    (or touches) the circle — i.e. the distance from the circle centre to
    the closest point of the rectangle is at most the radius."""
    min_x, min_y, max_x, max_y = rect
    cx = min(max(circle.center[0], min_x), max_x)
    cy = min(max(circle.center[1], min_y), max_y)
    return math.hypot(circle.center[0] - cx, circle.center[1] - cy) <= circle.radius + _EPS


def rect_intersects_polygon(rect: Rect, polygon: "Polygon") -> bool:
    """True if the rectangle and polygon overlap at all (vertex inside the
    rectangle, rectangle corner inside the polygon, or any edge crossing)."""
    if any(_point_in_rect(v, rect) for v in polygon.vertices):
        return True
    min_x, min_y, max_x, max_y = rect
    for corner in [(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)]:
        if polygon.contains(corner):
            return True
    rect_edges = _rect_edges(rect)
    for e1, e2 in polygon.edges():
        if any(segments_intersect(e1, e2, r1, r2) for r1, r2 in rect_edges):
            return True
    return False


def rect_intersects_obstacle(rect: Rect, obstacle: Obstacle) -> bool:
    """True if any part of ``rect`` lies inside the obstacle."""
    if isinstance(obstacle, Circle):
        return rect_intersects_circle(rect, obstacle)
    return rect_intersects_polygon(rect, obstacle)


@dataclass(frozen=True)
class Circle:
    """Circular obstacle (e.g. a no-fly zone or a tree canopy)."""

    center: Point
    radius: float

    def contains(self, p: Point) -> bool:
        return _dist(p, self.center) <= self.radius + _EPS

    def blocks_segment(self, a: Point, b: Point) -> bool:
        return point_segment_distance(self.center, a, b) <= self.radius + _EPS


@dataclass(frozen=True)
class Polygon:
    """Polygonal obstacle given by vertices in order (closed implicitly)."""

    vertices: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.vertices) < 3:
            raise ValueError("a polygon needs at least 3 vertices")

    def edges(self) -> list[tuple[Point, Point]]:
        vs = self.vertices
        return [(vs[i], vs[(i + 1) % len(vs)]) for i in range(len(vs))]

    def contains(self, p: Point) -> bool:
        """Even-odd ray-casting test; points on an edge count as inside."""
        x, y = p
        inside = False
        vs = self.vertices
        n = len(vs)
        for i in range(n):
            x1, y1 = vs[i]
            x2, y2 = vs[(i + 1) % n]
            # Point exactly on an edge -> inside.
            if abs(_orientation((x1, y1), (x2, y2), p)) <= _EPS and _on_segment(
                (x1, y1), p, (x2, y2)
            ):
                return True
            if (y1 > y) != (y2 > y):
                x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_int:
                    inside = not inside
        return inside

    def blocks_segment(self, a: Point, b: Point) -> bool:
        if self.contains(a) or self.contains(b):
            return True
        return any(segments_intersect(a, b, e1, e2) for e1, e2 in self.edges())


Obstacle = Circle | Polygon


@dataclass
class ObstacleMap:
    """Continuous 2D world: rectangular bounds plus circle/polygon obstacles.

    Bounds are ``(min_x, min_y, max_x, max_y)``. Anything outside the bounds
    is treated as blocked, so planners never leave the map.
    """

    bounds: tuple[float, float, float, float] = (0.0, 0.0, 20.0, 20.0)
    obstacles: list[Obstacle] = field(default_factory=list)

    def in_bounds(self, p: Point) -> bool:
        min_x, min_y, max_x, max_y = self.bounds
        return min_x <= p[0] <= max_x and min_y <= p[1] <= max_y

    def is_free(self, p: Point) -> bool:
        """True if ``p`` is inside the bounds and outside every obstacle."""
        if not self.in_bounds(p):
            return False
        return not any(obs.contains(p) for obs in self.obstacles)

    def segment_free(self, a: Point, b: Point) -> bool:
        """True if the straight segment ``a``-``b`` avoids every obstacle.

        Both endpoints must be free, and the segment must not cross any
        obstacle. This is the primitive used by RRT steering, path
        smoothing and collision checking alike.
        """
        if not self.is_free(a) or not self.is_free(b):
            return False
        return not any(obs.blocks_segment(a, b) for obs in self.obstacles)

    def path_free(self, path: list[Point]) -> bool:
        """True if every consecutive segment of ``path`` is collision-free."""
        return all(
            self.segment_free(path[i], path[i + 1]) for i in range(len(path) - 1)
        )

    def to_dict(self) -> dict:
        data: dict = {"bounds": list(self.bounds), "obstacles": []}
        for obs in self.obstacles:
            if isinstance(obs, Circle):
                data["obstacles"].append(
                    {"type": "circle", "center": list(obs.center), "radius": obs.radius}
                )
            else:
                data["obstacles"].append(
                    {"type": "polygon", "vertices": [list(v) for v in obs.vertices]}
                )
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ObstacleMap":
        obstacles: list[Obstacle] = []
        for item in data.get("obstacles", []):
            if item["type"] == "circle":
                obstacles.append(
                    Circle(center=tuple(item["center"]), radius=float(item["radius"]))
                )
            elif item["type"] == "polygon":
                obstacles.append(
                    Polygon(vertices=tuple(tuple(v) for v in item["vertices"]))
                )
            else:
                raise ValueError(f"unknown obstacle type: {item['type']!r}")
        return cls(bounds=tuple(data.get("bounds", (0.0, 0.0, 20.0, 20.0))), obstacles=obstacles)


def demo_map() -> ObstacleMap:
    """The built-in demo world: two no-fly circles and one building block."""
    return ObstacleMap(
        bounds=(0.0, 0.0, 20.0, 20.0),
        obstacles=[
            Circle(center=(6.0, 6.0), radius=2.5),
            Circle(center=(14.0, 13.0), radius=3.0),
            Polygon(
                vertices=((9.0, 2.0), (12.0, 2.0), (12.0, 6.0), (9.0, 6.0))
            ),
        ],
    )
