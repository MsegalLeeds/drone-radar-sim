"""Stage 4: Kalman tracker."""
import numpy as np
from radar_sim.config import RadarConfig


class KalmanFilter:
    """Stage 4a: constant-velocity Kalman filter on [range, radial velocity]."""

    def __init__(self, z0, cfg: RadarConfig, accel_std: float = 3.0):
        """Start a filter from a first detection z0 = (range, velocity)."""
        self.x = np.array(z0, dtype=float)                  # state [R, v]
        self.R = np.diag([(cfg.range_resolution / np.sqrt(12)) ** 2,
                          (cfg.velocity_resolution / np.sqrt(12)) ** 2])
        self.P = self.R.copy()                              # start as unsure as one measurement
        self.H = np.eye(2)
        self.accel_std = accel_std

    def predict(self, dt: float) -> None:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.accel_std ** 2 * np.array([[dt**4 / 4, dt**3 / 2],
                                            [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z) -> None:
        z = np.asarray(z, dtype=float)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P