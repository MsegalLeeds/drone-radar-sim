"""Stage 8 tests: Detection objects.

Every sensor reports Detection(t, sensor_id, z, R): what it measured, when, and
how accurately. The tracker takes the noise from the detection instead of
assuming the radar's.
"""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import signal, processing, tracking, scenario
from radar_sim.detection import Detection

cfg = RadarConfig()


def one_target_frame(seed=0):
    rng = np.random.default_rng(seed)
    frame = signal.simulate_frame([30.0], [8.0], [cfg.amplitude(0.01, 30)], cfg)
    return signal.add_noise(frame, cfg, rng)


def test_detect_returns_radar_detections_stamped_with_time():
    """detect gives Detection objects from the radar, carrying the frame time it was given."""
    dets = processing.detect(one_target_frame(), cfg, t=1.25)
    assert len(dets) == 1
    d = dets[0]
    assert isinstance(d, Detection)
    assert d.sensor_id == "radar"
    assert d.t == 1.25
    assert d.z.shape == (2,)


def test_radar_noise_is_one_bin_uniform_error():
    """R is diagonal, with variance (bin width)^2 / 12 for range and for velocity."""
    R = processing.radar_noise(cfg)
    assert R.shape == (2, 2)
    assert R[0, 1] == 0 and R[1, 0] == 0
    assert R[0, 0] == pytest.approx(cfg.range_resolution ** 2 / 12)
    assert R[1, 1] == pytest.approx(cfg.velocity_resolution ** 2 / 12)


def test_detections_carry_radar_noise():
    """Every radar detection carries the radar's R."""
    d = processing.detect(one_target_frame(), cfg)[0]
    np.testing.assert_allclose(d.R, processing.radar_noise(cfg))


def test_noisier_detection_moves_the_estimate_less():
    """The filter weighs each detection by its own R: the same measurement with
    10x the variance pulls the estimate less far."""
    R = processing.radar_noise(cfg)
    start = Detection(0.0, "radar", np.array([20.0, 5.0]), R)
    precise = Detection(0.05, "radar", np.array([21.0, 5.0]), R)
    noisy = Detection(0.05, "radar", np.array([21.0, 5.0]), 10 * R)

    kf_a, kf_b = tracking.KalmanFilter(start), tracking.KalmanFilter(start)
    kf_a.update(precise)
    kf_b.update(noisy)
    assert abs(kf_b.x[0] - 20.0) < abs(kf_a.x[0] - 20.0)


def test_range_velocity_filter_refuses_other_sensors():
    """The 1-D [range, velocity] filter can't use, say, a camera's pixel measurement."""
    R = processing.radar_noise(cfg)
    kf = tracking.KalmanFilter(Detection(0.0, "radar", np.array([20.0, 5.0]), R))
    camera = Detection(0.05, "camera", np.array([320.0, 240.0]), np.eye(2))
    with pytest.raises(ValueError):
        kf.update(camera)


def test_scenario_detections_are_stamped_with_frame_time():
    """In run_scenario every detection's t matches its frame's time."""
    history = scenario.run_scenario([(10.0, 5.0, 0.01)], cfg, n_frames=5, dt=0.05)
    for frame in history:
        for d in frame["detections"]:
            assert d.t == frame["t"]
