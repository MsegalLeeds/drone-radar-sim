"""Turning raw IF samples into detections."""
import numpy as np

from radar_sim.config import RadarConfig


def range_profile(samples: np.ndarray) -> np.ndarray:
    """Stage 1: magnitude of the FFT of one chirp (the 'range profile')."""
    spectrum = np.fft.fft(samples)   # complex: one value per frequency bin
    return np.abs(spectrum)          # keep only the strength of each bin


def estimate_range(samples: np.ndarray, cfg: RadarConfig) -> float:
    """Stage 1: range (m) of the strongest target in one chirp."""
    profile = range_profile(samples)   # 128 values, one per range bin
    k = np.argmax(profile)             # index of the biggest bin
    return float(k * cfg.range_resolution)   # bin number → metres
