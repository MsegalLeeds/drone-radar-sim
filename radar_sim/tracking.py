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

    def mahalanobis(self, z) -> float:
        """Squared Mahalanobis distance d² of measurement z from the prediction."""
        z = np.asarray(z, dtype=float)
        y = z - self.H @ self.x      # same as in update
        S = self.H @ self.P @ self.H.T + self.R      # same as in update
        return float(y @ np.linalg.inv(S) @ y)

class Track:
    """One drone being followed: a Kalman filter plus bookkeeping."""
    _next_id = 1

    def __init__(self, z, cfg: RadarConfig):
        self.kf = KalmanFilter(z, cfg)
        self.id = Track._next_id
        Track._next_id += 1
        self.hits = 1
        self.misses = 0
        self.confirmed = False


class Tracker:
    """Stage 4b: multi-target tracker with gating, greedy association and track management."""

    def __init__(self, cfg: RadarConfig, gate: float = 9.21,
                 confirm_hits: int = 3, max_misses: int = 5):
        self.cfg = cfg
        self.gate = gate
        self.confirm_hits = confirm_hits
        self.max_misses = max_misses
        self.tracks: list[Track] = []

    def step(self, detections, dt: float) -> list[Track]:
        """Process one frame of detections; return the confirmed tracks."""
        # 1. predict every track forward
        for t in self.tracks:
            t.kf.predict(dt)

        # 2. every (d², track index, detection index) pair inside the gate, smallest first
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, z in enumerate(detections):
                d2 = t.kf.mahalanobis(z)
                if d2 < self.gate:
                    pairs.append((d2, i, j))
        pairs.sort()

        # 3. greedy: take the closest pairs, never reusing a track or detection
        used_tracks, used_dets = set(), set()
        for d2, i, j in pairs:
            if i in used_tracks or j in used_dets:
                continue
            used_tracks.add(i); used_dets.add(j)
            t = self.tracks[i]
            t.kf.update(detections[j])
            t.hits += 1
            t.misses = 0
            if t.hits >= self.confirm_hits:
                t.confirmed = True

        # 4. tracks with no detection this frame: coast
        for i, t in enumerate(self.tracks):
            if i not in used_tracks:
                t.misses += 1

        # 5. delete dead tracks: tentative after 1 miss, confirmed after max_misses
        self.tracks = [t for t in self.tracks
                       if (t.confirmed and t.misses <= self.max_misses)
                       or (not t.confirmed and t.misses == 0)]

        # 6. unused detections start new tentative tracks
        for j, z in enumerate(detections):
            if j not in used_dets:
                self.tracks.append(Track(z, self.cfg))

        return [t for t in self.tracks if t.confirmed]