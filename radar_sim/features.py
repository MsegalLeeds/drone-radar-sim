"""Stage 6: micro-Doppler feature extraction."""

"""Stage 6b: micro-Doppler features."""
import numpy as np


def spectrogram_features(vels: np.ndarray, P_db: np.ndarray) -> np.ndarray:
    """Turn a micro-Doppler spectrogram into a few numbers a classifier can use.

    Returns [blade_db, spread, core, body_speed].
    """
    # 1. back to linear power, averaged over time → one value per velocity row
    lin = 10 ** (P_db / 10)
    profile = lin.mean(axis=1)          # average across time (the columns)

    # 2. the body is the strongest velocity; the noise floor is the typical cell
    v_body = vels[np.argmax(profile)]
    floor = np.median(lin)

    # 3. how far each velocity row is from the body
    dv = np.abs(vels - v_body)

    # 4. blade_db: average power more than 15 m/s from the body, relative to the noise floor, in dB
    blade_db = 10 * np.log10(profile[dv > 15.0].mean() / floor)

    # 5. spread: power-weighted RMS distance from the body (noise subtracted first)
    w = np.clip(profile - floor, 0, None)
    spread = np.sqrt((w * dv ** 2).sum() / w.sum())

    # 6. core: fraction of all power within ±2 m/s of the body
    core = profile[dv < 2.0].sum() / profile.sum()

    # 7. body speed: direction doesn't matter, only how fast
    body_speed = abs(v_body)

    return np.array([blade_db, spread, core, body_speed])