"""Stage 8: one measurement from one sensor."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Detection:
    t: float            # time of the measurement (s)
    sensor_id: str      # e.g. "radar", later "camera"
    z: np.ndarray       # the measurement; for radar: [range m, radial velocity m/s]
    R: np.ndarray       # its noise covariance, same size as z on each side