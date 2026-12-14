"""Stage 3 tests: noise, clutter and CFAR detection.

You'll design the function names for this stage yourself (the task is in
docs/stages.md once we get there), so each test only says what must be true.
Fill in the bodies when you start Stage 3.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import signal, processing

cfg = RadarConfig()


def test_noise_has_requested_power():
    """Noise added to a frame has (close to) the configured noise power."""
    rng = np.random.default_rng(0)
    zeros = np.zeros((cfg.n_chirps, cfg.n_samples), dtype=complex)
    noisy = signal.add_noise(zeros, cfg, rng)
    assert np.mean(np.abs(noisy) ** 2) == pytest.approx(cfg.noise_power, rel=0.02)


def test_amplitude_follows_radar_equation():
    """Doubling range cuts received power by 16x (R^4), so amplitude by 4x."""
    near = cfg.amplitude(1.0, 10.0)
    far = cfg.amplitude(1.0, 20.0)
    assert far == pytest.approx(near / 4)


def test_static_clutter_removed():
    """Strong stationary clutter (a wall) wins without clutter removal; after
    removal, a moving target at the same range is found."""
    rng = np.random.default_rng(0)
    wall = cfg.amplitude(10.0, 20.0)
    drone = cfg.amplitude(0.01, 20.0)
    frame = signal.add_noise(
        signal.simulate_frame([20.0, 20.0], [0.0, 5.0], [wall, drone], cfg), cfg, rng)

    _, v_before = processing.estimate_range_velocity(frame, cfg)
    _, v_after = processing.estimate_range_velocity(
        processing.remove_static_clutter(frame), cfg)

    assert v_before == 0.0
    assert abs(v_after - 5.0) <= cfg.velocity_resolution


def test_target_in_noise_is_detected():
    """A drone-sized target at 30 m in noise produces a detection at the right
    range and velocity."""
    pytest.skip("TODO")


def test_two_targets_give_two_detections():
    """Two targets far apart in range/velocity give exactly two detections
    after grouping neighbouring CFAR cells."""
    pytest.skip("TODO")
