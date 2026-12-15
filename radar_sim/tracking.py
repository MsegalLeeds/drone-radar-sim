"""Stage 4: Kalman tracker. Stage 8: takes Detection objects, each carrying its own noise R."""
import numpy as np
from radar_sim.config import RadarConfig
from radar_sim.detection import Detection


class KalmanFilter:
    """Stage 4a: constant-velocity Kalman filter on [range, radial velocity]."""

    def __init__(self, det: Detection, accel_std: float = 3.0):
        """Start a filter from a first radar detection, z = [range, velocity]."""
        self._check(det)
        self.x = np.array(det.z, dtype=float)               # state [R, v]
        self.P = np.array(det.R, dtype=float)               # start as unsure as one measurement
        self.H = np.eye(2)                                   # radar measures the state directly
        self.accel_std = accel_std

    @staticmethod
    def _check(det: Detection) -> None:
        """This filter's state is [range, velocity], so it can only use radar detections."""
        if det.sensor_id != "radar":
            raise ValueError(f"1-D range/velocity filter can't use a {det.sensor_id!r} detection")

    def predict(self, dt: float) -> None:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.accel_std ** 2 * np.array([[dt**4 / 4, dt**3 / 2],
                                            [dt**3 / 2, dt**2]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, det: Detection) -> None:
        self._check(det)
        y = det.z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + det.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P

    def mahalanobis(self, det: Detection) -> float:
        """Squared Mahalanobis distance d² of a detection from the prediction."""
        self._check(det)
        y = det.z - self.H @ self.x                  # same as in update
        S = self.H @ self.P @ self.H.T + det.R       # same as in update
        return float(y @ np.linalg.inv(S) @ y)

class Track:
    """One drone being followed: a Kalman filter plus bookkeeping."""
    _next_id = 1

    def __init__(self, det: Detection):
        self.kf = KalmanFilter(det)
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

    def step(self, detections: list[Detection], dt: float) -> list[Track]:
        """Process one frame of detections; return the confirmed tracks."""
        # 1. predict every track forward
        for t in self.tracks:
            t.kf.predict(dt)

        # 2. every (d², track index, detection index) pair inside the gate, smallest first
        pairs = []
        for i, t in enumerate(self.tracks):
            for j, det in enumerate(detections):
                d2 = t.kf.mahalanobis(det)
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
        for j, det in enumerate(detections):
            if j not in used_dets:
                self.tracks.append(Track(det))

        return [t for t in self.tracks if t.confirmed]