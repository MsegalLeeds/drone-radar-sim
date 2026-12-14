"""Stage 5–6: drone, bird and balloon models."""

"""Stage 5c: target models with moving parts."""
import numpy as np

from radar_sim.config import RadarConfig


def drone(r_body: float, v_body: float, cfg: RadarConfig,
          n_rotors: int = 4, blades_per_rotor: int = 2,
          blade_length: float = 0.12, rotor_hz: float = 100.0,
          arm_length: float = 0.17, points_per_blade: int = 5,
          body_rcs: float = 0.01, blade_rcs: float = 0.004):
    """A multirotor drone: returns (range_fn, amplitudes) for simulate_chirps.

    Scatterer 0 is the body; the rest are points along every blade.
    """
    radii = np.linspace(0.3, 1.0, points_per_blade) * blade_length   # points along a blade

    def range_fn(t):
        body = r_body + v_body * t
        ranges = [body]
        for i in range(n_rotors):
            # each rotor hub sits on an arm, so it's slightly nearer or further than the body
            hub = body + arm_length * np.cos(2 * np.pi * (i + 0.5) / n_rotors)
            spin = 1 if i % 2 == 0 else -1               # neighbouring rotors spin opposite ways
            for b in range(blades_per_rotor):
                angle = spin * 2 * np.pi * rotor_hz * t + 2 * np.pi * b / blades_per_rotor + i
                for r in radii:
                    ranges.append(hub + r * np.cos(angle))             # like `spin` in your test, but from the hub
        return np.array(ranges)

    n_blade_points = n_rotors * blades_per_rotor * points_per_blade
    body_amp = cfg.amplitude(body_rcs, r_body)
    point_amp = cfg.amplitude(blade_rcs, r_body) / points_per_blade
    amplitudes = np.concatenate([[body_amp], np.full(n_blade_points, point_amp)])
    return range_fn, amplitudes