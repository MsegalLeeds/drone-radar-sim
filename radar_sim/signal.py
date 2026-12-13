"""Simulating what the radar receives (the IF / beat signal)."""
import numpy as np

from radar_sim.config import RadarConfig, C


def simulate_chirp(ranges, amplitudes, cfg: RadarConfig) -> np.ndarray:
    """Stage 1: IF samples of ONE chirp for one or more stationary targets.

    Args:
        ranges: target ranges in metres (scalar or 1-D array).
        amplitudes: matching amplitudes.
        cfg: radar configuration.

    Returns:
        Complex array of shape (cfg.n_samples,).

    Each target adds  A * exp(j * (2*pi*f_b*n/fs + 4*pi*R/wavelength)).
    """
    ranges = np.atleast_1d(ranges)
    amplitudes = np.atleast_1d(amplitudes)

    n = np.arange(cfg.n_samples)
    signals = np.zeros(cfg.n_samples, dtype=complex)
    for R, A in zip(ranges, amplitudes):
        f_b = 2 * cfg.slope * R / C
        signals += A * np.exp(1j * (2 * np.pi * f_b * n / cfg.fs + 4 * np.pi * R / cfg.wavelength))
    return signals
