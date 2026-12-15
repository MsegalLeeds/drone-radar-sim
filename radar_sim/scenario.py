"""Stages 4c, 7 and 8: run the whole radar over many frames, in 1-D or 3-D."""
import numpy as np

from radar_sim.config import RadarConfig
from radar_sim.signal import simulate_frame, add_noise
from radar_sim.processing import detect
from radar_sim.tracking import Tracker
from radar_sim.world import radar_view


def run_scenario(targets, cfg: RadarConfig, n_frames: int = 60,
                 dt: float = 0.05, seed: int = 0) -> list[dict]:
    """Simulate, detect and track for n_frames.

    targets: list of (start_range m, velocity m/s, rcs m^2); use velocity 0 for walls.
    Returns one dict per frame: time, true ranges, detections (Detection objects), confirmed tracks.
    """
    rng = np.random.default_rng(seed)
    tracker = Tracker(cfg)
    history = []

    for k in range(n_frames):
        t = k * dt
        # 1. where is every target at this frame?
        ranges = [r0 + v * t for r0, v, rcs in targets]
        velocities = [v for r0, v, rcs in targets]
        amplitudes = [cfg.amplitude(rcs, r) for (r0, v, rcs), r in zip(targets, ranges)]

        # 2. radar: simulate → noise → detect
        frame = add_noise(simulate_frame(ranges, velocities, amplitudes, cfg), cfg, rng)
        detections = detect(frame, cfg, t)

        # 3. tracker
        confirmed = tracker.step(detections, dt)

        # 4. record what happened this frame
        history.append({
            "t": t,
            "true_ranges": ranges,
            "detections": detections,
            "tracks": [(trk.id, trk.kf.x[0], trk.kf.x[1]) for trk in confirmed],
        })
    return history

def run_scenario_3d(targets, cfg: RadarConfig, n_frames: int = 60,
                    dt: float = 0.05, seed: int = 0) -> list[dict]:
    """Like run_scenario, but targets is a list of (trajectory, rcs m^2)."""
    rng = np.random.default_rng(seed)
    tracker = Tracker(cfg)
    history = []

    for k in range(n_frames):
        t = k * dt
        # 1. true 3-D state of every target, and what the radar sees of it
        positions = [traj.position(t) for traj, rcs in targets]
        views = [radar_view(p, traj.velocity(t)) for (traj, rcs), p in zip(targets, positions)]
        ranges = [r for r, v_r in views]
        velocities = [v_r for r, v_r in views]
        amplitudes = [cfg.amplitude(rcs, r) for (traj, rcs), r in zip(targets, ranges)]

        frame = add_noise(simulate_frame(ranges, velocities, amplitudes, cfg), cfg, rng)
        detections = detect(frame, cfg, t)
        confirmed = tracker.step(detections, dt)

        # 2. record, now with the true 3-D positions too
        history.append({
            "t": t,
            "true_positions": positions,
            "true_ranges": ranges,
            "true_velocities": velocities,
            "detections": detections,
            "tracks": [(trk.id, trk.kf.x[0], trk.kf.x[1]) for trk in confirmed],
        })
    return history