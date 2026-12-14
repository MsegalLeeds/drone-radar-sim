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


def test_noise_only_gives_few_false_alarms():
    """CFAR on a noise-only frame flags roughly the expected fraction of cells
    (P_fa = 1e-3 over 32,768 cells, so about 33), not zero and not hundreds."""
    rng = np.random.default_rng(0)
    frame = signal.add_noise(np.zeros((cfg.n_chirps, cfg.n_samples), dtype=complex), cfg, rng)
    power = processing.range_doppler_map(processing.remove_static_clutter(frame), window=True) ** 2
    n_false = processing.cfar_2d(power, pfa=1e-3).sum()
    assert 10 <= n_false <= 80


def test_target_in_noise_is_detected():
    """A drone-sized target at 30 m in noise produces a detection at the right
    range and velocity."""
    rng = np.random.default_rng(0)
    frame = signal.simulate_frame([30.0], [8.0], [cfg.amplitude(0.01, 30)], cfg)
    frame = signal.add_noise(frame, cfg, rng)
    detections = processing.detect(frame, cfg)
    assert len(detections) == 1
    r, v = detections[0]
    assert abs(r - 30.0) <= cfg.range_resolution
    assert abs(v - 8.0) <= cfg.velocity_resolution


def test_two_targets_give_two_detections():
    """Two targets far apart in range/velocity give exactly two detections
    after grouping neighbouring CFAR cells."""
    rng = np.random.default_rng(0)
    frame = signal.simulate_frame([15.0, 30.0], [4.0, -6.0], [cfg.amplitude(0.01, 15.0), cfg.amplitude(0.01, 30.0)], cfg)
    frame = signal.add_noise(frame, cfg, rng)
    detections = sorted(processing.detect(frame, cfg))
    assert len(detections) == 2
    (r1, v1), (r2, v2) = detections
    assert abs(r1 - 15.0) <= cfg.range_resolution
    assert abs(v1 - 4.0) <= cfg.velocity_resolution
    assert abs(r2 - 30.0) <= cfg.range_resolution
    assert abs(v2 - (-6.0)) <= cfg.velocity_resolution
