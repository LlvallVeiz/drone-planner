"""Tests for drone-planner.

Run with:  python3 -m unittest discover -s tests -v
"""

import math
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from drone_planner.astar import GridMap, astar, octile_heuristic, path_cost
from drone_planner.obstacles import Circle, ObstacleMap, Polygon
from drone_planner.rrt import rrt
from drone_planner.smoothing import shortcut_smooth
from drone_planner.trajectory import plan_trajectory

SQRT2 = math.sqrt(2.0)


class TestAStar(unittest.TestCase):
    def test_optimal_path_on_empty_grid(self):
        """On an empty 5x5 grid, (0,0)->(4,4) must be 4 diagonal steps."""
        grid = GridMap(width=5, height=5)
        path = astar(grid, (0, 0), (4, 4))
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0.0, 0.0))
        self.assertEqual(path[-1], (4.0, 4.0))
        self.assertAlmostEqual(path_cost(path), 4 * SQRT2, places=6)
        self.assertEqual(len(path), 5)  # start + 4 diagonal steps

    def test_optimal_path_around_wall(self):
        """Wall at x=3 (y=0..3) with a gap at y=4; optimal cost is known.

        Start (0,2) -> (3,4) costs 1 + 2*sqrt(2) and (3,4) -> (6,2) costs
        the same, so the optimal total is 2 + 4*sqrt(2). Diagonal moves
        may not cut the corner of the wall cell (3,3).
        """
        blocked = {(3, y) for y in range(4)}
        grid = GridMap(width=7, height=5, blocked=blocked)
        path = astar(grid, (0, 2), (6, 2))
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0.0, 2.0))
        self.assertEqual(path[-1], (6.0, 2.0))
        self.assertAlmostEqual(path_cost(path), 2 + 4 * SQRT2, places=6)
        for x, y in path:
            self.assertNotIn((int(x), int(y)), blocked)

    def test_no_path_when_goal_walled_off(self):
        blocked = {(x, 2) for x in range(5)}  # full horizontal wall
        grid = GridMap(width=5, height=5, blocked=blocked)
        self.assertIsNone(astar(grid, (0, 0), (4, 4)))

    def test_blocked_start_or_goal_raises(self):
        grid = GridMap(width=5, height=5, blocked={(0, 0), (4, 4)})
        with self.assertRaises(ValueError):
            astar(grid, (0, 0), (4, 4))
        with self.assertRaises(ValueError):
            astar(grid, (1, 1), (4, 4))

    def test_octile_heuristic_is_exact_on_empty_grid(self):
        self.assertAlmostEqual(octile_heuristic((0, 0), (4, 4)), 4 * SQRT2)
        # (3,1): 1 diagonal + 2 orthogonal = sqrt(2) + 2
        self.assertAlmostEqual(octile_heuristic((0, 0), (3, 1)), SQRT2 + 2)

    def test_astar_path_on_demo_map_is_continuously_collision_free(self):
        """A grid path must also be collision-free in continuous space:
        the conservative rasterisation guarantees every segment between
        adjacent free cell centres stays inside free cells."""
        from drone_planner.obstacles import demo_map

        world = demo_map()
        grid = GridMap.from_obstacle_map(world, resolution=1.0)
        path = astar(grid, (1, 1), (19, 19))
        self.assertIsNotNone(path)
        self.assertTrue(world.path_free(path))


class TestRRT(unittest.TestCase):
    def test_reaches_goal_in_open_space(self):
        """Seeded RRT in an empty 10x10 world must reach the goal."""
        world = ObstacleMap(bounds=(0.0, 0.0, 10.0, 10.0))
        path = rrt(world, (0.0, 0.0), (9.0, 9.0), step_size=1.0,
                   max_iterations=5000, seed=42)
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0.0, 0.0))
        self.assertEqual(path[-1], (9.0, 9.0))
        for x, y in path:
            self.assertTrue(0.0 <= x <= 10.0)
            self.assertTrue(0.0 <= y <= 10.0)
        # Every edge must be short (one steering step, or the final hop).
        for i in range(len(path) - 1):
            d = math.hypot(path[i + 1][0] - path[i][0],
                           path[i + 1][1] - path[i][1])
            self.assertLessEqual(d, 1.0 + 1e-9)

    def test_rrt_around_obstacle(self):
        world = ObstacleMap(
            bounds=(0.0, 0.0, 10.0, 10.0),
            obstacles=[Circle(center=(5.0, 5.0), radius=2.0)],
        )
        path = rrt(world, (1.0, 1.0), (9.0, 9.0), step_size=1.0,
                   max_iterations=5000, seed=7)
        self.assertIsNotNone(path)
        self.assertTrue(world.path_free(path))


class TestSmoothing(unittest.TestCase):
    def test_smoother_never_cuts_through_obstacle(self):
        """A jagged path over a circle must smooth to a collision-free one,
        keeping start and goal, and never get longer."""
        world = ObstacleMap(
            bounds=(0.0, 0.0, 12.0, 12.0),
            obstacles=[Circle(center=(5.0, 5.0), radius=2.0)],
        )
        jagged = [(0.0, 5.0), (2.0, 7.0), (4.0, 8.0),
                  (6.0, 8.0), (8.0, 7.0), (10.0, 5.0)]
        self.assertTrue(world.path_free(jagged))
        smoothed = shortcut_smooth(jagged, world)
        self.assertEqual(smoothed[0], jagged[0])
        self.assertEqual(smoothed[-1], jagged[-1])
        self.assertTrue(world.path_free(smoothed))
        self.assertLessEqual(path_cost(smoothed), path_cost(jagged) + 1e-9)
        self.assertLess(len(smoothed), len(jagged))

    def test_smoother_straightens_open_path(self):
        world = ObstacleMap(bounds=(0.0, 0.0, 10.0, 10.0))
        jagged = [(0.0, 0.0), (3.0, 1.0), (6.0, 0.0), (9.0, 1.0)]
        smoothed = shortcut_smooth(jagged, world)
        self.assertEqual(smoothed, [(0.0, 0.0), (9.0, 1.0)])


class TestTrajectory(unittest.TestCase):
    def test_trapezoidal_profile_respects_limits(self):
        """8 m path, v_max=2, a_max=1: analytic duration 6 s; sampled speed
        and acceleration must stay within the limits."""
        path = [(0.0, 0.0), (3.0, 4.0), (6.0, 4.0)]  # 5 m + 3 m = 8 m
        traj = plan_trajectory(path, v_max=2.0, a_max=1.0, dt=0.01)
        self.assertAlmostEqual(traj.duration, 6.0, places=6)
        self.assertAlmostEqual(traj.peak_velocity, 2.0, places=6)
        self.assertAlmostEqual(traj.distance, 8.0, places=6)
        self.assertEqual(traj.final_position, (6.0, 4.0))

        speeds = []
        for i in range(len(traj.samples)):
            s = traj.samples[i]
            speeds.append(s.v)
        self.assertLessEqual(max(speeds), 2.0 + 1e-9)

        # Numerical acceleration from central differences of sampled speed.
        accels = []
        for i in range(1, len(traj.samples) - 1):
            dt = traj.samples[i + 1].t - traj.samples[i - 1].t
            accels.append(
                (traj.samples[i + 1].v - traj.samples[i - 1].v) / dt
            )
        self.assertLessEqual(max(abs(a) for a in accels), 1.0 + 0.05)

    def test_triangular_profile_for_short_path(self):
        """2 m path can never reach v_max=2 with a_max=1: triangular profile,
        peak sqrt(a*S) = sqrt(2), duration 2*sqrt(2) s."""
        path = [(0.0, 0.0), (2.0, 0.0)]
        traj = plan_trajectory(path, v_max=2.0, a_max=1.0, dt=0.01)
        self.assertAlmostEqual(traj.peak_velocity, math.sqrt(2.0), places=6)
        self.assertAlmostEqual(traj.duration, 2 * math.sqrt(2.0), places=6)
        self.assertLessEqual(max(s.v for s in traj.samples), math.sqrt(2.0) + 1e-9)

    def test_invalid_limits_raise(self):
        with self.assertRaises(ValueError):
            plan_trajectory([(0.0, 0.0), (1.0, 0.0)], v_max=0.0, a_max=1.0)
        with self.assertRaises(ValueError):
            plan_trajectory([(0.0, 0.0)], v_max=1.0, a_max=1.0)


class TestCollisionChecking(unittest.TestCase):
    def test_circle_blocks_segment(self):
        world = ObstacleMap(
            bounds=(0.0, 0.0, 10.0, 10.0),
            obstacles=[Circle(center=(5.0, 5.0), radius=2.0)],
        )
        self.assertFalse(world.segment_free((0.0, 5.0), (10.0, 5.0)))
        self.assertTrue(world.segment_free((0.0, 0.0), (10.0, 0.0)))
        self.assertFalse(world.is_free((5.0, 5.0)))
        self.assertTrue(world.is_free((0.0, 0.0)))

    def test_polygon_blocks_segment(self):
        world = ObstacleMap(
            bounds=(0.0, 0.0, 10.0, 10.0),
            obstacles=[Polygon(vertices=((4.0, 4.0), (6.0, 4.0),
                                         (6.0, 6.0), (4.0, 6.0)))],
        )
        self.assertFalse(world.segment_free((0.0, 5.0), (10.0, 5.0)))
        self.assertTrue(world.segment_free((0.0, 0.0), (10.0, 0.0)))
        self.assertFalse(world.is_free((5.0, 5.0)))


class TestCLI(unittest.TestCase):
    def test_cli_plan_smoke(self):
        repo_root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, "-m", "drone_planner.cli", "plan",
             "--start", "1,1", "--goal", "19,19", "--smooth",
             "--output", str(repo_root / "examples" / "demo_plan.png")],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("A* path", result.stdout)
        self.assertTrue((repo_root / "examples" / "demo_plan.png").exists())
        (repo_root / "examples" / "demo_plan.png").unlink()

    def test_cli_simulate_smoke(self):
        repo_root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, "-m", "drone_planner.cli", "simulate",
             "--start", "1,1", "--goal", "19,19",
             "--vmax", "3", "--amax", "2"],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("trajectory:", result.stdout)

    def test_cli_rrt_smoke(self):
        repo_root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [sys.executable, "-m", "drone_planner.cli", "rrt",
             "--start", "1,1", "--goal", "19,19", "--seed", "42",
             "--output", str(repo_root / "examples" / "demo_rrt.png")],
            cwd=repo_root, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("RRT path", result.stdout)
        (repo_root / "examples" / "demo_rrt.png").unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
