"""Stage 1 tests. Write the body of each test, then delete its skip line.

Tip: write a test first, watch it fail, then make it pass.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim.signal import simulate_chirp
from radar_sim.processing import estimate_range, range_profile

cfg = RadarConfig()


def test_range_resolution_value():
    """range_resolution should be c / (2B), about 0.375 m."""
    pytest.skip("TODO")


def test_single_target_range_within_one_bin():
    """A target at 20 m is estimated to within one range bin."""
    pytest.skip("TODO")


def test_two_targets_far_apart_give_two_peaks():
    """Targets 1.5 m apart produce two separate peaks in the range profile."""
    pytest.skip("TODO")


def test_two_targets_too_close_merge():
    """Targets 0.2 m apart can't be separated: one peak."""
    pytest.skip("TODO")


def test_target_beyond_max_range():
    """What happens to a target past max_range? Decide what to assert."""
    pytest.skip("TODO")
