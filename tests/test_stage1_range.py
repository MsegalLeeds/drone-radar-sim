"""Stage 1 tests. Write the body of each test, then delete its skip line.

Tip: write a test first, watch it fail, then make it pass.
"""
import numpy as np
import pytest
from scipy.signal import find_peaks

from radar_sim.config import RadarConfig, C
from radar_sim.signal import simulate_chirp
from radar_sim.processing import estimate_range, range_profile

cfg = RadarConfig()


def test_range_resolution_value():
    """range_resolution should be c / (2B), about 0.375 m."""
    assert cfg.range_resolution == pytest.approx(C / (2 * cfg.bandwidth))


def test_single_target_range_within_one_bin():
    """A target at 20 m is estimated to within one range bin."""
    samples = simulate_chirp(20.0, 1.0, cfg)
    estimate = estimate_range(samples, cfg)
    assert abs(estimate - 20.0) <= cfg.range_resolution


def test_two_targets_far_apart_give_two_peaks():
    """Targets 1.5 m apart produce two separate peaks in the range profile."""
    ranges = [20.0, 21.5]
    amplitudes = [1.0, 1.0]
    samples = simulate_chirp(ranges, amplitudes, cfg)
    profile = range_profile(samples)
    peaks, _ = find_peaks(profile, height=0.5 * profile.max())
    assert len(peaks) == 2


def test_two_targets_too_close_merge():
    """Targets 0.2 m apart can't be separated: one peak."""
    ranges = [20.0, 20.2]
    amplitudes = [1.0, 1.0]
    samples = simulate_chirp(ranges, amplitudes, cfg)
    profile = range_profile(samples)
    peaks, _ = find_peaks(profile, height=0.5 * profile.max())
    assert len(peaks) == 1


def test_target_beyond_max_range():
    """What happens to a target past max_range? """
    samples = simulate_chirp(55.0, 1.0, cfg)
    estimate = estimate_range(samples, cfg)
    expected = 55.0 - cfg.max_range  # where the wrapped target should appear
    assert abs(estimate - expected) <= cfg.range_resolution
