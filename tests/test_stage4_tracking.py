"""Stage 4 tests: Kalman filter tracker.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import tracking
from radar_sim import scenario
from radar_sim.detection import Detection
from radar_sim.processing import radar_noise

cfg = RadarConfig()
DT = 0.05   # 20 frames per second

R = radar_noise(cfg)


def meas(r, v, t=0.0):
    """A radar Detection of range r and velocity v."""
    return Detection(t=t, sensor_id="radar", z=np.array([r, v], dtype=float), R=R)


def det(r0, v, k):
    """The detection a perfect radar would give for a target at frame k."""
    return meas(r0 + v * k * DT, v, k * DT)


# ---- single Kalman filter ------------------------------------------------

def test_predict_moves_state_by_velocity():
    """Predicting dt seconds ahead moves range by v*dt and leaves v unchanged."""
    kf = tracking.KalmanFilter(meas(20.0, 5.0))
    kf.predict(0.1)
    assert kf.x[0] == pytest.approx(20.5)
    assert kf.x[1] == pytest.approx(5.0)


def test_predict_increases_uncertainty():
    """Covariance grows after predict (process noise)."""
    kf = tracking.KalmanFilter(meas(20.0, 5.0))
    P_before = kf.P.copy()
    kf.predict(0.1)
    assert np.all(np.diag(kf.P) > np.diag(P_before))


def test_update_pulls_estimate_towards_measurement():
    """After an update the estimate lies between the prediction and the
    measurement, and the covariance shrinks."""
    kf = tracking.KalmanFilter(meas(20.0, 5.0))
    P_before = kf.P.copy()
    kf.update(meas(21.0, 5.0))
    assert 20.0 < kf.x[0] < 21.0
    assert np.all(np.diag(kf.P) < np.diag(P_before))


def test_converges_on_constant_velocity_target():
    """Fed noisy measurements of a target moving at constant speed, the
    estimate ends up closer to the truth than the raw measurements are."""
    rng = np.random.default_rng(0)
    dt, r0, v_true = 0.05, 20.0, 4.0
    meas_std = np.sqrt(np.diag(R))                                     # [σ_R, σ_v]

    kf = tracking.KalmanFilter(meas(r0, v_true))
    raw_errors, kf_errors = [], []
    for k in range(1, 60):
        true_r = r0 + v_true * k * dt
        z = np.array([true_r, v_true]) + rng.normal(0, meas_std)       # noisy measurement
        kf.predict(dt)
        kf.update(meas(*z, k * dt))
        if k > 20:                                                      # let it settle first
            raw_errors.append(abs(z[0] - true_r))
            kf_errors.append(abs(kf.x[0] - true_r))

    assert np.mean(kf_errors) < np.mean(raw_errors)


# ---- tracker (many filters) ----------------------------------------------

def test_new_track_needs_confirmation():
    """A single detection starts a tentative track; it is only confirmed after
    several hits in a row (so one-off false alarms don't become tracks)."""
    tracker = tracking.Tracker(cfg)
    assert tracker.step([det(20.0, 5.0, 0)], DT) == []      # frame 1: tentative
    assert tracker.step([det(20.0, 5.0, 1)], DT) == []      # frame 2: still tentative
    confirmed = tracker.step([det(20.0, 5.0, 2)], DT)       # frame 3: confirmed
    assert len(confirmed) == 1


def test_track_coasts_through_missed_detection():
    """If a confirmed track misses a frame it keeps predicting instead of
    being deleted straight away."""
    tracker = tracking.Tracker(cfg)
    for k in range(3):
        tracker.step([det(20.0, 5.0, k)], DT)
    r_before = tracker.tracks[0].kf.x[0]
    confirmed = tracker.step([], DT)                         # missed frame
    assert len(confirmed) == 1
    assert confirmed[0].kf.x[0] == pytest.approx(r_before + 5.0 * DT, abs=0.01)


def test_track_deleted_after_many_misses():
    """A track with no detections for several frames is removed."""
    tracker = tracking.Tracker(cfg)
    for k in range(3):
        tracker.step([det(20.0, 5.0, k)], DT)
    for _ in range(tracker.max_misses + 1):
        tracker.step([], DT)
    assert len(tracker.tracks) == 0


def test_two_targets_give_two_tracks():
    """Two drones at different ranges produce two separate tracks that each
    follow the right drone (no swapping)."""
    rng = np.random.default_rng(0)
    tracker = tracking.Tracker(cfg)
    for k in range(20):
        dets = [det(15.0, 4.0, k), det(30.0, -6.0, k)]
        dets = [meas(d.z[0] + rng.normal(0, 0.1), d.z[1] + rng.normal(0, 0.2), d.t) for d in dets]
        if k % 2:
            dets = dets[::-1]                 # reverse the order on odd frames
        confirmed = tracker.step(dets, DT)
        if k == 5:
            near_id = min(confirmed, key=lambda t: t.kf.x[0]).id   # id of the nearer drone's track

    assert len(confirmed) == 2
    near, far = sorted(confirmed, key=lambda t: t.kf.x[0])
    assert near.id == near_id                              # the same track is still on the near drone
    assert abs(near.kf.x[0] - det(15.0, 4.0, 19).z[0]) < 0.5
    assert abs(far.kf.x[0] - det(30.0, -6.0, 19).z[0]) < 0.5


def test_end_to_end_tracks_simulated_drone():
    """Full pipeline: simulate frames of a moving drone in noise and clutter,
    detect with CFAR, track — final range error under one range bin."""
    targets = [(10.0, 5.0, 0.01), (22.0, 0.0, 10.0)]
    history = scenario.run_scenario(targets, cfg)
    last = history[-1]
    assert len(last["tracks"]) == 1
    tid, r, v = last["tracks"][0]
    assert abs(r - last["true_ranges"][0]) <= cfg.range_resolution
