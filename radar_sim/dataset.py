"""Stage 6c: random labelled examples for the classifier."""
import numpy as np

from radar_sim.config import RadarConfig
from radar_sim.signal import simulate_chirps, add_noise
from radar_sim.processing import micro_doppler_spectrogram
from radar_sim.features import spectrogram_features
from radar_sim import targets

CLASSES = ["drone", "bird", "balloon"]


def random_target(kind: str, cfg: RadarConfig, rng: np.random.Generator):
    """A random drone, bird or balloon. Returns (range_fn, amplitudes, start_range)."""
    r = rng.uniform(5.0, 40.0)                       # anywhere inside the radar's range

    if kind == "drone":
        range_fn, amps = targets.drone(
            r, rng.uniform(-10, 10), cfg,
            n_rotors=int(rng.choice([4, 6])),
            blade_length=rng.uniform(0.06, 0.16),
            rotor_hz=rng.uniform(70, 140),
            body_rcs=10 ** rng.uniform(-2.5, -1),        # 0.003 – 0.1 m²
            blade_rcs=10 ** rng.uniform(-3, -1.7))
    elif kind == "bird":
        speed = rng.uniform(3, 14) * rng.choice([-1, 1])  # birds fly; random direction
        range_fn, amps = targets.bird(
            r, speed, cfg,
            flap_hz=rng.uniform(3, 10),      # small birds flap faster
            wingspan=rng.uniform(0.2, 1.0),
            flap_deg=rng.uniform(25, 60),
            los=rng.uniform(0.2, 1.0),
            body_rcs=10 ** rng.uniform(-2.5, -1.2),
            wing_rcs=10 ** rng.uniform(-3, -1.8))
    else:   # balloon
        range_fn, amps = targets.balloon(
            r, rng.uniform(-3, 3), cfg,      # drifts slowly, either direction
            sway=rng.uniform(0.02, 0.4),
            sway_hz=rng.uniform(0.2, 1.5),
            rcs=10 ** rng.uniform(-2.5, -1))                                  # 0.003 – 0.1 m², like the drone body

    return range_fn, amps, r


def make_dataset(n_per_class: int, cfg: RadarConfig, seed: int = 0, n_chirps: int = 4096):
    """Simulate n_per_class examples of each class. Returns (X features, y labels)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label, kind in enumerate(CLASSES):
        for _ in range(n_per_class):
            range_fn, amps, r = random_target(kind, cfg, rng)
            chirps = add_noise(simulate_chirps(range_fn, amps, cfg, n_chirps), cfg, rng)                                      # simulate, then add noise
            vels_P = micro_doppler_spectrogram(chirps, round(r / cfg.range_resolution), cfg)
            _, vels, P = vels_P
            X.append(spectrogram_features(vels, P))
            y.append(label)
    return np.array(X), np.array(y)