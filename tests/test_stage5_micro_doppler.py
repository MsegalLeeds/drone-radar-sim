"""Stage 5 tests: micro-Doppler."""
import numpy as np
import pytest

from radar_sim.config import RadarConfig
from radar_sim import signal, processing, targets

cfg = RadarConfig()


def test_simulate_chirps_matches_simulate_frame():
    """A constant-velocity range_fn gives exactly the same frame as simulate_frame."""
    a = signal.simulate_frame([20.0], [5.0], [1.0], cfg)
    b = signal.simulate_chirps(lambda t: np.array([20.0 + 5.0 * t]), [1.0], cfg, cfg.n_chirps)
    assert np.allclose(a, b)

def test_spinning_point_peak_velocity_is_tip_speed():
    """A point on a spinning blade sweeps a sine in velocity peaking at r * 2*pi*f."""
    r, f_rot = 0.12, 100.0
    spin = lambda t: np.array([20.0 + r * np.cos(2 * np.pi * f_rot * t)])
    chirps = signal.simulate_chirps(spin, [1.0], cfg, 3000)
    times, vels, P = processing.micro_doppler_spectrogram(
        chirps, round(20.0 / cfg.range_resolution), cfg)

    peak_v = vels[np.argmax(P, axis=0)]          # strongest velocity in each time column
    tip_speed = r * 2 * np.pi * f_rot
    assert peak_v.max() == pytest.approx(tip_speed, abs=5.0)
    assert peak_v.min() == pytest.approx(-tip_speed, abs=5.0)

def test_drone_has_expected_number_of_scatterers():
    """1 body + rotors x blades x points along each blade."""
    range_fn, amps = targets.drone(20.0, 0.0, cfg)
    assert len(amps) == 1 + 4 * 2 * 5
    assert len(range_fn(0.0)) == len(amps)


def test_hovering_drone_visible_through_blades():
    """MTI removes a hovering drone's body, but its blades still put energy far
    from zero velocity. A blade-less hovering target leaves only noise there."""
    rng = np.random.default_rng(0)
    rbin = round(20.0 / cfg.range_resolution)

    range_fn, amps = targets.drone(20.0, 0.0, cfg)
    chirps = signal.add_noise(signal.simulate_chirps(range_fn, amps, cfg, 10000), cfg, rng)
    _, vels, P_drone = processing.micro_doppler_spectrogram(chirps, rbin, cfg)

    point = lambda t: np.array([20.0])
    chirps = signal.add_noise(
        signal.simulate_chirps(point, [cfg.amplitude(0.01, 20.0)], cfg, 10000), cfg, rng)
    _, _, P_point = processing.micro_doppler_spectrogram(chirps, rbin, cfg)

    blade_band = np.abs(vels) > 15.0                 # well away from the body's zero line
    assert P_drone[blade_band].mean() > P_point[blade_band].mean() + 6.0