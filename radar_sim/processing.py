"""Turning raw IF samples into detections."""
import numpy as np

from radar_sim.config import RadarConfig


def range_profile(samples: np.ndarray) -> np.ndarray:
    """Stage 1: magnitude of the FFT of one chirp (the 'range profile')."""
    raise NotImplementedError


def estimate_range(samples: np.ndarray, cfg: RadarConfig) -> float:
    """Stage 1: range (m) of the strongest target in one chirp."""
    raise NotImplementedError
