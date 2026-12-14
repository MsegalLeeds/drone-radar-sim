"""Stage 4 tests: Kalman filter tracker.

State is [range, radial velocity]; each frame's detections are measurements of
both. As with Stage 3, you'll choose the names — the tests say what must hold.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import tracking

cfg = RadarConfig()


# ---- single Kalman filter ------------------------------------------------

def test_predict_moves_state_by_velocity():
    """Predicting dt seconds ahead moves range by v*dt and leaves v unchanged."""
    kf = tracking.KalmanFilter((20.0, 5.0), cfg)
    kf.predict(0.1)
    assert kf.x[0] == pytest.approx(20.5)
    assert kf.x[1] == pytest.approx(5.0)


def test_predict_increases_uncertainty():
    """Covariance grows after predict (process noise)."""
    kf = tracking.KalmanFilter((20.0, 5.0), cfg)
    P_before = kf.P.copy()
    kf.predict(0.1)
    assert np.all(np.diag(kf.P) > np.diag(P_before))


def test_update_pulls_estimate_towards_measurement():
    """After an update the estimate lies between the prediction and the
    measurement, and the covariance shrinks."""
    kf = tracking.KalmanFilter((20.0, 5.0), cfg)
    P_before = kf.P.copy()
    kf.update((21.0, 5.0))
    assert 20.0 < kf.x[0] < 21.0
    assert np.all(np.diag(kf.P) < np.diag(P_before))


def test_converges_on_constant_velocity_target():
    """Fed noisy measurements of a target moving at constant speed, the
    estimate ends up closer to the truth than the raw measurements are."""
    rng = np.random.default_rng(0)
    dt, r0, v_true = 0.05, 20.0, 4.0
    meas_std = np.sqrt(np.diag(tracking.KalmanFilter((0, 0), cfg).R))   # [σ_R, σ_v]

    kf = tracking.KalmanFilter((r0, v_true), cfg)
    raw_errors, kf_errors = [], []
    for k in range(1, 60):
        true_r = r0 + v_true * k * dt
        z = np.array([true_r, v_true]) + rng.normal(0, meas_std)       # noisy measurement
        kf.predict(dt)
        kf.update(z)
        if k > 20:                                                      # let it settle first
            raw_errors.append(abs(z[0] - true_r))
            kf_errors.append(abs(kf.x[0] - true_r))

    assert np.mean(kf_errors) < np.mean(raw_errors)


# ---- tracker (many filters) ----------------------------------------------

def test_new_track_needs_confirmation():
    """A single detection starts a tentative track; it is only confirmed after
    several hits in a row (so one-off false alarms don't become tracks)."""
    pytest.skip("TODO")


def test_track_coasts_through_missed_detection():
    """If a confirmed track misses a frame it keeps predicting instead of
    being deleted straight away."""
    pytest.skip("TODO")


def test_track_deleted_after_many_misses():
    """A track with no detections for several frames is removed."""
    pytest.skip("TODO")


def test_two_targets_give_two_tracks():
    """Two drones at different ranges produce two separate tracks that each
    follow the right drone (no swapping)."""
    pytest.skip("TODO")


def test_end_to_end_tracks_simulated_drone():
    """Full pipeline: simulate frames of a moving drone in noise and clutter,
    detect with CFAR, track — final range error under one range bin."""
    pytest.skip("TODO")
