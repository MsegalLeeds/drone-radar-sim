"""Stage 2 tests: many chirps -> velocity.

Functions are called through their module (signal.simulate_frame, ...) so this
file still runs before you've written them. Delete each skip line as you go.
"""
import numpy as np
import pytest
from scipy.signal import find_peaks

from radar_sim.config import RadarConfig
from radar_sim import signal, processing

cfg = RadarConfig()


def test_velocity_values():
    """max_velocity ~ 97.3 m/s and velocity_resolution ~ 0.76 m/s."""
    assert cfg.max_velocity == pytest.approx(97.3, rel=1e-2)
    assert cfg.velocity_resolution == pytest.approx(0.76, rel=1e-2)


def test_frame_shape():
    """simulate_frame returns one row per chirp: (n_chirps, n_samples)."""
    frame = signal.simulate_frame([20.0], [5.0], [1.0], cfg)
    assert frame.shape == (cfg.n_chirps, cfg.n_samples)


def test_single_target_range_and_velocity():
    """A target at 20 m moving at +5 m/s: both within one bin."""
    frame = signal.simulate_frame([20.0], [5.0], [1.0], cfg)
    r, v = processing.estimate_range_velocity(frame, cfg)
    assert abs(r - 20.0) <= cfg.range_resolution
    assert abs(v - 5.0) <= cfg.velocity_resolution


def test_stationary_target_has_zero_velocity():
    """A target with v = 0 lands in the zero-velocity row of the map."""
    frame = signal.simulate_frame([1.0], [0.0], [1.0], cfg)
    r, v = processing.estimate_range_velocity(frame, cfg)
    assert abs(r - 1) <= cfg.range_resolution
    assert abs(v) == 0.0


def test_approaching_target_has_negative_velocity():
    """With R = R0 + v*t, a target moving towards the radar (v < 0) must come
    out negative. Checks your fftshift and velocity axis are the right way round."""
    frame = signal.simulate_frame([20.0], [-5.0], [1.0], cfg)
    r, v = processing.estimate_range_velocity(frame, cfg)
    assert v < 0
    assert abs(v - (-5.0)) <= cfg.velocity_resolution


def test_same_range_different_velocities_separated():
    """Two targets both at 20 m, at +3 and -3 m/s, give two separate peaks
    along the velocity axis of the range-Doppler map."""
    # 1. set up: two targets, same range, opposite speeds
    frame = signal.simulate_frame([20.0, 20.0], [3.0, -3.0], [1.0, 1.0], cfg)

    # 2. run: build the map and pull out the column at 20 m
    rd = processing.range_doppler_map(frame)
    range_bin = round(20.0 / cfg.range_resolution)
    velocity_profile = rd[:, range_bin]

    # 3. assert: two peaks in that column
    peaks, _ = find_peaks(velocity_profile, height=0.5 * velocity_profile.max())
    velocities = (peaks - cfg.n_chirps // 2) * cfg.velocity_resolution
    assert velocities == pytest.approx([-3.0, 3.0], abs=cfg.velocity_resolution)



def test_velocity_beyond_max_wraps():
    """A target faster than max_velocity wraps round to v - 2*max_velocity:
    the velocity axis spans -v_max to +v_max, so its full width is 2*v_max."""
    # 1. set up: a target too fast for the radar
    frame = signal.simulate_frame([20.0], [120.0], [1.0], cfg)

    # 2. run
    r, v = processing.estimate_range_velocity(frame, cfg)

    # 3. assert: it appears wrapped round, within one bin
    expected = 120.0 - 2 * cfg.max_velocity
    assert abs(v - expected) <= cfg.velocity_resolution
