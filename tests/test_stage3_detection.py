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
    pytest.skip("TODO")


def test_amplitude_follows_radar_equation():
    """Doubling range cuts received power by 16x (R^4) — i.e. amplitude by 4x."""
    pytest.skip("TODO")


def test_noise_only_gives_few_false_alarms():
    """CFAR on a noise-only frame flags roughly the expected fraction of cells
    (probability of false alarm), not zero and not hundreds."""
    pytest.skip("TODO")


def test_target_in_noise_is_detected():
    """A drone-sized target at 30 m in noise produces a detection at the right
    range and velocity."""
    pytest.skip("TODO")


def test_static_clutter_removed():
    """Strong stationary clutter (a wall) gives no detection after clutter
    removal, while a moving target at the same range still does."""
    pytest.skip("TODO")


def test_two_targets_give_two_detections():
    """Two targets far apart in range/velocity give exactly two detections
    after grouping neighbouring CFAR cells."""
    pytest.skip("TODO")
