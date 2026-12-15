"""Stage 7 tests: a 3-D world.

Radar at the origin, x = east, y = north, z = up. As before, the docstrings
say what must hold; the hints show one way to check it.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import world

cfg = RadarConfig()


# ---- radar_view ------------------------------------------------------------

def test_range_is_distance_from_origin():
    """A target at (3, 4, 0) is 5 m away."""
    pytest.skip("TODO")


def test_flying_straight_away_gives_full_speed():
    """Target on the x axis moving along +x at 10 m/s: v_r = +10."""
    pytest.skip("TODO")


def test_flying_straight_at_radar_gives_negative_speed():
    """Same target moving along -x: v_r = -10 (approaching is negative)."""
    pytest.skip("TODO")


def test_crossing_target_has_zero_radial_velocity():
    """Target on the x axis moving along +y (across the line of sight): v_r = 0,
    however fast it's going."""
    pytest.skip("TODO")


def test_radial_velocity_matches_rate_of_change_of_range():
    """For any trajectory, v_r(t) ≈ (R(t+h) - R(t-h)) / 2h.
    This ties radar_view to the actual motion, so it catches sign errors."""
    pytest.skip("TODO")
    # traj = world.StraightLine([10, 5, 3], [2, -4, 1])
    # t, h = 1.0, 1e-5
    # R = lambda s: world.radar_view(traj.position(s), traj.velocity(s))[0]
    # _, v_r = world.radar_view(traj.position(t), traj.velocity(t))
    # assert v_r == pytest.approx(______, rel=1e-6)


# ---- trajectories ----------------------------------------------------------

def make_trajectories():
    """One of each, all inside 48 m. Fill these in when the classes exist."""
    return [
        # world.StraightLine(______, ______),
        # world.Hover(______),
        # world.Circle(centre=______, radius=______, speed=______),
        # world.FigureEight(centre=______, a=______, b=______, omega=______),
    ]


def test_velocity_is_derivative_of_position():
    """For every trajectory and several times t:
    velocity(t) ≈ (position(t+h) - position(t-h)) / 2h.
    Catches mistakes in the hand-differentiated velocities."""
    pytest.skip("TODO")
    # for traj in make_trajectories():
    #     for t in [0.0, 0.7, 3.1]:
    #         numeric = ______
    #         np.testing.assert_allclose(traj.velocity(t), numeric, atol=1e-5)


def test_hover_never_moves():
    """position is the same at t = 0 and t = 100, and velocity is zero."""
    pytest.skip("TODO")


def test_circle_stays_on_its_circle():
    """Distance from the centre is always the radius, height never changes,
    and |velocity| always equals speed."""
    pytest.skip("TODO")


def test_circle_round_the_radar_has_constant_range_and_zero_v_r():
    """A circle centred on the radar: range is constant and v_r is always 0.
    (A target the single radar can't tell from a wall, see the Stage 7 questions.)"""
    pytest.skip("TODO")


def test_figure_eight_returns_to_start():
    """After one period T = 2π/ω the figure-eight is back where it started."""
    pytest.skip("TODO")


# ---- 3-D scenario ----------------------------------------------------------

def test_3d_scenario_tracks_a_drone_flying_away():
    """run_scenario_3d with one StraightLine drone moving roughly away from the radar:
    after the tracker has confirmed it, the tracked range is within one range bin
    of the true |p| and the tracked velocity within one velocity bin of the true v_r."""
    pytest.skip("TODO")


def test_3d_scenario_records_true_positions():
    """Every history entry has the true 3-D position of every target."""
    pytest.skip("TODO")
