"""Trajectory timing with a trapezoidal velocity profile.

A geometric path is not yet flyable: a drone must accelerate up to speed,
cruise, then decelerate, without ever exceeding its velocity limit
``v_max`` or its acceleration limit ``a_max``. The trapezoidal profile is
the time-optimal 1-D motion law under those two limits.

Given the total path length ``S``:

* Time to accelerate from rest to ``v_max``: ``t_a = v_max / a_max``.
* Distance covered while accelerating: ``d_a = v_max^2 / (2 * a_max)``.
* If ``2 * d_a <= S`` the profile is trapezoidal: accelerate for ``t_a``,
  cruise at ``v_max`` for ``t_c = (S - 2 * d_a) / v_max``, decelerate for
  ``t_a``. Total time ``T = 2 * t_a + t_c``.
* If ``2 * d_a > S`` the path is too short to ever reach ``v_max``: the
  profile is triangular, peaking at ``v_peak = sqrt(a_max * S)`` with
  ``t_a = v_peak / a_max`` and ``T = 2 * t_a``.

The arc-length along the path as a function of time is then

* accelerating (``t < t_a``): ``s = a_max * t^2 / 2``,
* cruising: ``s = d_a + v_peak * (t - t_a)``,
* decelerating (``tau = T - t``): ``s = S - a_max * tau^2 / 2``,

and ``s(t)`` is mapped back onto the polyline by linear interpolation
between waypoints. Sampling is uniform at ``dt`` with the exact final
time ``T`` appended, so the last sample sits exactly on the goal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .obstacles import Point


@dataclass
class TrajectorySample:
    """One timed sample of the trajectory: time, position, speed."""

    t: float
    x: float
    y: float
    v: float  # speed along the path (m/s)


@dataclass
class Trajectory:
    """A timed trajectory: samples plus summary timing figures."""

    samples: list[TrajectorySample]
    duration: float
    peak_velocity: float
    distance: float

    @property
    def final_position(self) -> Point:
        last = self.samples[-1]
        return (last.x, last.y)


def _cumulative_lengths(path: list[Point]) -> list[float]:
    lengths = [0.0]
    for i in range(1, len(path)):
        lengths.append(
            lengths[-1] + math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        )
    return lengths


def _point_at_distance(path: list[Point], lengths: list[float], s: float) -> Point:
    """Interpolate the polyline ``path`` at arc-length ``s`` from the start."""
    s = max(0.0, min(lengths[-1], s))
    for i in range(1, len(path)):
        if s <= lengths[i]:
            seg_len = lengths[i] - lengths[i - 1]
            if seg_len <= 0.0:
                return path[i]
            ratio = (s - lengths[i - 1]) / seg_len
            return (
                path[i - 1][0] + (path[i][0] - path[i - 1][0]) * ratio,
                path[i - 1][1] + (path[i][1] - path[i - 1][1]) * ratio,
            )
    return path[-1]


def plan_trajectory(
    path: list[Point],
    v_max: float,
    a_max: float,
    dt: float = 0.05,
) -> Trajectory:
    """Time-parameterise ``path`` with a trapezoidal velocity profile.

    Parameters
    ----------
    path: at least two waypoints.
    v_max: velocity limit (m/s), must be > 0.
    a_max: acceleration limit (m/s^2), must be > 0.
    dt: sampling interval (s).

    Returns a :class:`Trajectory` whose speed never exceeds ``v_max`` and
    whose acceleration never exceeds ``a_max`` (up to floating-point
    rounding).
    """
    if len(path) < 2:
        raise ValueError("trajectory needs a path with at least 2 waypoints")
    if v_max <= 0 or a_max <= 0:
        raise ValueError("v_max and a_max must be positive")
    if dt <= 0:
        raise ValueError("dt must be positive")

    lengths = _cumulative_lengths(path)
    total = lengths[-1]
    if total <= 0.0:
        raise ValueError("path has zero length")

    # Triangular or trapezoidal?
    d_acc_full = v_max * v_max / (2.0 * a_max)
    if 2.0 * d_acc_full <= total:
        v_peak = v_max
    else:
        v_peak = math.sqrt(a_max * total)
    t_acc = v_peak / a_max
    d_acc = 0.5 * a_max * t_acc * t_acc
    t_cruise = (total - 2.0 * d_acc) / v_peak if v_peak > 0 else 0.0
    duration = 2.0 * t_acc + t_cruise

    def arc_length(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t < t_acc:
            return 0.5 * a_max * t * t
        if t < t_acc + t_cruise:
            return d_acc + v_peak * (t - t_acc)
        tau = duration - t
        if tau <= 0.0:
            return total
        return total - 0.5 * a_max * tau * tau

    def speed(t: float) -> float:
        if t <= 0.0 or t >= duration:
            return 0.0
        if t < t_acc:
            return a_max * t
        if t < t_acc + t_cruise:
            return v_peak
        return a_max * (duration - t)

    samples: list[TrajectorySample] = []
    t = 0.0
    while t < duration:
        s = arc_length(t)
        x, y = _point_at_distance(path, lengths, s)
        samples.append(TrajectorySample(t=t, x=x, y=y, v=speed(t)))
        t += dt
    # Exact final sample on the goal at t = duration.
    samples.append(
        TrajectorySample(t=duration, x=path[-1][0], y=path[-1][1], v=0.0)
    )
    return Trajectory(
        samples=samples,
        duration=duration,
        peak_velocity=v_peak,
        distance=total,
    )
