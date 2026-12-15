"""Turning raw IF samples into detections."""
import numpy as np
from scipy.ndimage import convolve

from radar_sim.config import RadarConfig
from scipy.ndimage import label
from scipy.signal import stft
from radar_sim.detection import Detection


def range_profile(samples: np.ndarray) -> np.ndarray:
    """Stage 1: magnitude of the FFT of one chirp (the 'range profile')."""
    spectrum = np.fft.fft(samples)   # complex: one value per frequency bin
    return np.abs(spectrum)          # keep only the strength of each bin


def estimate_range(samples: np.ndarray, cfg: RadarConfig) -> float:
    """Stage 1: range (m) of the strongest target in one chirp."""
    profile = range_profile(samples)   # 128 values, one per range bin
    k = np.argmax(profile)             # index of the biggest bin
    return float(k * cfg.range_resolution)   # bin number → metres

def range_doppler_map(frame: np.ndarray, window: bool = False) -> np.ndarray:
    """Stage 2: |range-Doppler map|. Rows = velocity (zero in the middle), columns = range."""
    if window:
        w = np.hanning(frame.shape[0])[:, None] * np.hanning(frame.shape[1])[None, :]
        frame = frame * w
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

def cfar_2d(power: np.ndarray, guard: int = 2, train: int = 8, pfa: float = 1e-6) -> np.ndarray:
    """Stage 3d: cell-averaging CFAR. Returns a boolean mask, True = detection."""
    # 1. build the kernel: 1 for training cells, 0 for guard cells and the CUT
    size = 2 * (guard + train) + 1
    kernel = np.ones((size, size))
    inner = slice(train, train + 2 * guard + 1)
    kernel[inner, inner] = 0

    # 2. local noise = average power of the training cells around each cell
    n_train = kernel.sum()
    noise = convolve(power, kernel, mode="wrap") / n_train

    # 3. threshold factor from the false-alarm probability
    alpha = n_train * (pfa ** (-1 / n_train) - 1)

    # 4. detection wherever the cell beats alpha × its local noise
    return power > alpha * noise

def radar_noise(cfg: RadarConfig) -> np.ndarray:
    """Stage 8: measurement noise covariance R of one radar detection, for z = [range, velocity].

    A detection snaps to the nearest bin, so the error is spread evenly over one bin
    width; a uniform distribution of width w has variance w^2 / 12.
    """
    return np.diag([(cfg.range_resolution / np.sqrt(12)) ** 2,
                    (cfg.velocity_resolution / np.sqrt(12)) ** 2])


def detect(frame: np.ndarray, cfg: RadarConfig, t: float = 0.0,
           pfa: float = 1e-6) -> list[Detection]:
    """Stage 3e/8: full detection pipeline. Returns one radar Detection per target,
    with z = [range m, radial velocity m/s], stamped with the frame time t."""
    # 0. measurement noise: the same for every radar detection, so work it out once
    R = radar_noise(cfg)

    # 1. clutter removal → windowed range-Doppler map → power
    power = range_doppler_map(remove_static_clutter(frame), window=True) ** 2

    # 2. CFAR mask
    mask = cfar_2d(power, pfa=pfa)

    # 3. number the blobs: labels is a grid like mask, but with 0 = nothing, 1 = first blob, 2 = second ...
    labels, n_blobs = label(mask)

    detections = []
    for blob in range(1, n_blobs + 1):
        # 4. the power of this blob's cells only (everything else zeroed)
        blob_power = np.where(labels == blob, power, 0)
        # 5. its brightest cell → row, col → (range, velocity), as in estimate_range_velocity
        row, col = np.unravel_index(np.argmax(blob_power), power.shape)
        r = col * cfg.range_resolution
        v = (row - (cfg.n_chirps // 2)) * cfg.velocity_resolution
        detections.append(Detection(t=t, sensor_id="radar", z=np.array([r, v]), R=R))
    return detections

def micro_doppler_spectrogram(chirps: np.ndarray, range_bin: int, cfg: RadarConfig,
                              nperseg: int = 64):
    """Stage 5b: velocity against time at one range bin.

    Returns (times s, velocities m/s, power_db) where power_db has shape
    (n_velocities, n_times).
    """
    # 1. range FFT of every chirp (windowed along samples, as before)
    range_fft = np.fft.fft(chirps * np.hanning(cfg.n_samples), axis=1)

    # 2. the slow-time signal: this range bin, across every chirp
    x = range_fft[:, range_bin]

    # 3. MTI: remove the stationary part (same idea as remove_static_clutter)
    x = x - x.mean()

    # 4. STFT: FFTs over sliding windows of nperseg chirps, overlapping by 3/4
    f, times, Z = stft(x, fs=1 / cfg.chirp_period, nperseg=nperseg, noverlap=3 * nperseg // 4,
                       return_onesided=False)

    # 5. zero velocity to the middle, Doppler frequency (Hz) → velocity (m/s)
    Z = np.fft.fftshift(Z, axes=0)
    f = np.fft.fftshift(f)
    velocities = f * cfg.wavelength / 2

    return times, velocities, 20 * np.log10(np.abs(Z) + 1e-12)