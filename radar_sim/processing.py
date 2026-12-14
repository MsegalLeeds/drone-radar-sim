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

def range_doppler_map(frame: np.ndarray) -> np.ndarray:
    """Stage 2: |range-Doppler map|. Rows = velocity (zero in the middle), columns = range."""
    range_fft = np.fft.fft(frame, axis=1)        # FFT each chirp → range
    rd = np.fft.fft(range_fft, axis=0)           # FFT across chirps → Doppler
    rd = np.fft.fftshift(rd, axes=0)             # zero velocity to the middle row
    return np.abs(rd)

def estimate_range_velocity(frame: np.ndarray, cfg: RadarConfig) -> tuple[float, float]:
    """Stage 2: (range m, velocity m/s) of the strongest target in a frame."""
    # 1. make the range-Doppler map
    rd = range_doppler_map(frame)

    # 2. find the row and column of the brightest cell
    row, col = np.unravel_index(np.argmax(rd), rd.shape)

    # 3. column → metres
    r = col * cfg.range_resolution

    # 4. row → m/s (subtract the middle row first, because that's zero speed)
    v = (row - (cfg.n_chirps // 2)) * cfg.velocity_resolution

    # 5. return both as plain floats
    return float(r), float(v)

def remove_static_clutter(frame: np.ndarray) -> np.ndarray:
    """Stage 3c: subtract the mean over chirps, removing zero-velocity echoes."""
    static = frame.mean(axis=0, keepdims=True)   # the part that's the same in every chirp
    return frame - static
