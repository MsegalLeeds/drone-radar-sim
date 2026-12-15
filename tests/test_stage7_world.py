"""Stage 7 tests: a 3-D world.

Radar at the origin, x = east, y = north, z = up. As before, the docstrings
say what must hold; the hints show one way to check it.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import world
from radar_sim.scenario import run_scenario_3d

cfg = RadarConfig()


# ---- radar_view ------------------------------------------------------------

def test_range_is_distance_from_origin():
    """A target at (3, 4, 0) is 5 m away."""
    rng, _ = world.radar_view([3, 4, 0], [0, 0, 0])
    assert rng == pytest.approx(5.0)


def test_flying_straight_away_gives_full_speed():
    """Target on the x axis moving along +x at 10 m/s: v_r = +10."""
    _, v_r = world.radar_view([10, 0, 0], [10, 0, 0])
    assert v_r == pytest.approx(10.0)


def test_flying_straight_at_radar_gives_negative_speed():
    _, v_r = world.radar_view([10, 0, 0], [-10, 0, 0])
    assert v_r == pytest.approx(-10.0)


def test_crossing_target_has_zero_radial_velocity():
    """Target on the x axis moving along +y (across the line of sight): v_r = 0,
    however fast it's going."""
    for speed in [1, 10, 100]:
        _, v_r = world.radar_view([10, 0, 0], [0, speed, 0])
        assert v_r == pytest.approx(0.0)


def test_radial_velocity_matches_rate_of_change_of_range():
    """For any trajectory, v_r(t) ≈ (R(t+h) - R(t-h)) / 2h.
    This ties radar_view to the actual motion, so it catches sign errors."""
    traj = world.StraightLine([10, 5, 3], [2, -4, 1])
    t, h = 1.0, 1e-5
    R = lambda s: world.radar_view(traj.position(s), traj.velocity(s))[0]
    _, v_r = world.radar_view(traj.position(t), traj.velocity(t))
    assert v_r == pytest.approx((R(t + h) - R(t - h)) / (2 * h), rel=1e-6)

def test_target_at_radar_raises():
    """A target exactly at the origin has no defined direction, so radar_view refuses it."""
    with pytest.raises(ValueError):
        world.radar_view([0, 0, 0], [1, 0, 0])


# ---- trajectories ----------------------------------------------------------

def make_trajectories():
    """One of each, all inside 48 m."""
    return [
        world.StraightLine([10, 5, 3], [2, -4, 1]),
        world.Hover([15, -10, 5]),
        world.Circle(centre=[20, 10, 15], radius=8, speed=6),
        world.FigureEight(centre=[-15, 20, 10], a=10, b=5, omega=0.5),
    ]


def test_velocity_is_derivative_of_position():
    """For every trajectory and several times t:
    velocity(t) ≈ (position(t+h) - position(t-h)) / 2h.
    Catches mistakes in the hand-differentiated velocities."""
    h = 1e-5
    for traj in make_trajectories():
         for t in [0.0, 0.7, 3.1]:
             numeric = (traj.position(t + h) - traj.position(t - h)) / (2 * h)
             np.testing.assert_allclose(traj.velocity(t), numeric, atol=1e-5)


def test_hover_never_moves():
    """position is the same at t = 0 and t = 100, and velocity is zero."""
    traj = world.Hover([15, -10, 5])
    np.testing.assert_allclose(traj.position(100), traj.position(0))
    np.testing.assert_allclose(traj.velocity(0), np.zeros(3))


def test_circle_stays_on_its_circle():
    """Distance from the centre is always the radius, height never changes,
    and |velocity| always equals speed."""
    centre = np.array([20.0, 10.0, 15.0])
    traj = world.Circle(centre=centre, radius=8, speed=6)
    for t in [0.0, 1.3, 4.0, 10.0]:
        p = traj.position(t)
        v = traj.velocity(t)
        assert np.linalg.norm(p - centre) == pytest.approx(8)   # on the circle
        assert p[2] == pytest.approx(15.0)                         # same height
        assert np.linalg.norm(v) == pytest.approx(6)            # constant speed


def test_circle_round_the_radar_has_constant_range_and_zero_v_r():
    """A circle centred on the radar: range is constant and v_r is always 0.
    (A target the single radar can't tell from a wall, see the Stage 7 questions.)"""
    traj = world.Circle(centre=[0, 0, 0], radius=20, speed=10)
    for t in [0.0, 1.3, 4.0, 10.0]:
        rng, v_r = world.radar_view(traj.position(t), traj.velocity(t))
        assert rng == pytest.approx(20)
        assert v_r == pytest.approx(0)


def test_figure_eight_returns_to_start():
    """After one period T = 2π/ω the figure-eight is back where it started."""
    traj = world.FigureEight(centre=[-15, 20, 10], a=10, b=5, omega=0.5)
    T = 2 * np.pi / traj.omega
    np.testing.assert_allclose(traj.position(T), traj.position(0), atol=1e-9)


# ---- 3-D scenario ----------------------------------------------------------

def test_3d_scenario_tracks_a_drone_flying_away():
    """run_scenario_3d with one StraightLine drone moving roughly away from the radar:
    after the tracker has confirmed it, the tracked range is within one range bin
    of the true |p| and the tracked velocity within one velocity bin of the true v_r."""
    drone = world.StraightLine([10, 3, 2], [5, 1, 0])
    history = run_scenario_3d([(drone, 0.01)], cfg, n_frames=60, dt=0.05)
    last = history[-1]

    assert len(last["tracks"]) == 1           # one drone → one confirmed track
    _, r_track, v_track = last["tracks"][0]
    r_true, v_true = last["true_ranges"][0], last["true_velocities"][0]
    assert abs(r_track - r_true) <= cfg.range_resolution         # within one range bin
    assert abs(v_track - v_true) <= cfg.velocity_resolution         # within one velocity bin


def test_3d_scenario_records_true_positions():
    """Every history entry has the true 3-D position of every target."""
    drone = world.StraightLine([10, 3, 2], [5, 1, 0])
    history = run_scenario_3d([(drone, 0.01)], cfg, n_frames=5, dt=0.05)
    for frame in history:
        np.testing.assert_allclose(frame["true_positions"][0],
                                   drone.position(frame["t"]))