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

def simulate_frame(ranges, velocities, amplitudes, cfg: RadarConfig) -> np.ndarray:
    """Stage 2: IF samples for a whole frame of chirps, with moving targets.

    Args:
        ranges: starting range of each target in metres, at t = 0 (scalar or 1-D array).
        velocities: radial velocity of each target in m/s; positive = moving away.
        amplitudes: echo strength of each target.
        cfg: radar configuration.

    Returns:
        Complex array of shape (cfg.n_chirps, cfg.n_samples): row m is chirp m.
    """
    ranges = np.atleast_1d(ranges)
    velocities = np.atleast_1d(velocities)
    amplitudes = np.atleast_1d(amplitudes)

    frame = np.zeros((cfg.n_chirps, cfg.n_samples), dtype=complex)
    for m in range(cfg.n_chirps):
        ranges_m = ranges + velocities * m * cfg.chirp_period
        frame[m] = simulate_chirp(ranges_m, amplitudes, cfg)
    return frame

def add_noise(frame, cfg, rng):
    """Stage 3a: add complex Gaussian receiver noise with power cfg.noise_power."""
    real = rng.standard_normal(frame.shape)
    imag = rng.standard_normal(frame.shape)
    noise = np.sqrt(cfg.noise_power / 2) * (real + 1j * imag)
    return frame + noise

def simulate_chirps(range_fn, amplitudes, cfg: RadarConfig, n_chirps: int, t0: float = 0.0) -> np.ndarray:
    """Stage 5a: IF samples for n_chirps chirps, for scatterers whose ranges follow range_fn(t).

    range_fn: a function taking a time t (s) and returning an array of ranges (m), one per scatterer.
    amplitudes: one amplitude per scatterer.
    Returns complex array of shape (n_chirps, cfg.n_samples).
    """
    frame = np.zeros((n_chirps, cfg.n_samples), dtype=complex)
    for m in range(n_chirps):
        t = t0 + m * cfg.chirp_period                      # time of chirp m
        frame[m] = simulate_chirp(range_fn(t), amplitudes, cfg)
    return frame

