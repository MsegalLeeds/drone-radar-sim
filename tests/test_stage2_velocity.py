"""Stage 2 tests: many chirps -> velocity.

Functions are called through their module (signal.simulate_frame, ...) so this
file still runs before you've written them. Delete each skip line as you go.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import signal, processing

cfg = RadarConfig()


def test_velocity_values():
    """max_velocity ~ 97.3 m/s and velocity_resolution ~ 0.76 m/s."""
    assert cfg.max_velocity == pytest.approx(97.3, rel=1e-2)
    assert cfg.velocity_resolution == pytest.approx(0.76, rel=1e-2)


def test_frame_shape():
    """simulate_frame returns one row per chirp: (n_chirps, n_samples)."""
    pytest.skip("TODO")


def test_single_target_range_and_velocity():
    """A target at 20 m moving at +5 m/s: estimate_range_velocity gets both
    within one bin (range_resolution, velocity_resolution)."""
    pytest.skip("TODO")


def test_stationary_target_has_zero_velocity():
    """A target with v = 0 lands in the zero-velocity row of the map."""
    pytest.skip("TODO")


def test_approaching_target_has_negative_velocity():
    """With R = R0 + v*t, a target moving towards the radar (v < 0) must come
    out negative. Checks your fftshift and velocity axis are the right way round."""
    pytest.skip("TODO")


def test_same_range_different_velocities_separated():
    """Two targets both at 20 m, at +3 and -3 m/s, give two separate peaks
    along the velocity axis of the range-Doppler map."""
    pytest.skip("TODO")


def test_velocity_beyond_max_wraps():
    """A target faster than max_velocity wraps round to v - 2*max_velocity.
    Work out why it's 2*max_velocity, not max_velocity like range."""
    pytest.skip("TODO")
