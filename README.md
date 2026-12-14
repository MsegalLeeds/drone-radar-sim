# Drone Radar Simulator

A 77 GHz FMCW radar that detects and tracks drones, simulated end to end in Python
and built from first principles: chirp physics, range-Doppler processing, clutter
removal, CFAR detection and multi-target Kalman tracking. Every stage is covered by tests.

![Two drones crossing in range, tracked through a wall 1,000x stronger than either](docs/tracks.png)

*Two 0.01 m² drones fly past each other in range, next to a 10 m² wall. Black dots
are raw CFAR detections; the lines are confirmed Kalman tracks. The wall is removed by
clutter suppression, stray false alarms never become tracks, and the tracks don't swap
when the drones reach the same range (around 2.45 s). The velocity in the filter state
tells them apart.*

## How it works

```
targets ──► simulate_frame ──► add_noise ──► remove_static_clutter ──► range_doppler_map
                                                                              │
          confirmed tracks ◄── Tracker.step ◄── detect (CFAR + grouping) ◄────┘
```

| Stage | What it does | Where |
|---|---|---|
| **1. Range** | A target at range R gives a beat tone f_b = 2SR/c, and an FFT over one chirp turns it into a range profile | `signal.simulate_chirp`, `processing.range_profile` |
| **2. Velocity** | Motion changes the echo phase 4πR/λ from chirp to chirp, and a second FFT across 256 chirps gives the range-Doppler map | `signal.simulate_frame`, `processing.range_doppler_map` |
| **3. Detection** | Complex Gaussian noise, radar-equation echo strengths (σ/R⁴), MTI clutter removal, a 2-D Hann window, cell-averaging CFAR, and connected-component grouping into one detection per target | `signal.add_noise`, `RadarConfig.amplitude`, `processing.detect` |
| **4. Tracking** | Constant-velocity Kalman filter on [range, radial velocity]; Mahalanobis gating, greedy nearest-neighbour association, and track confirmation, coasting and deletion | `tracking.KalmanFilter`, `tracking.Tracker` |

## Radar parameters

Loosely modelled on a single-chip 77 GHz automotive radar. All are set in `radar_sim/config.py`.

| Parameter | Value |
|---|---|
| Carrier frequency | 77 GHz (λ ≈ 3.9 mm) |
| Sweep bandwidth | 400 MHz |
| Samples per chirp / chirps per frame | 128 / 256 |
| Range resolution | 0.375 m |
| Maximum range | 48 m |
| Velocity resolution | 0.76 m/s |
| Maximum velocity | ±97 m/s |
| CFAR false-alarm probability | 10⁻⁶ per cell |

## Quick start

```bash
git clone https://github.com/MsegalLeeds/drone-radar-sim.git
cd drone-radar-sim
uv sync --extra dev          # or: python -m venv .venv && pip install -e ".[dev]"
uv run pytest                # 27 tests
```

Run a scenario from Python:

```python
from radar_sim.config import RadarConfig
from radar_sim.scenario import run_scenario

cfg = RadarConfig()
targets = [(10.0, 5.0, 0.01),    # (start range m, velocity m/s, RCS m²): drone moving away
           (35.0, -5.0, 0.01),   # drone approaching
           (22.0, 0.0, 10.0)]    # stationary wall
history = run_scenario(targets, cfg, n_frames=60, dt=0.05)

print(history[-1]["tracks"])     # [(track id, range m, velocity m/s), ...]
```

`notebooks/plot_tracks.py` produces the plot above.

## Project layout

```
radar_sim/
  config.py       radar parameters, derived resolutions/limits, radar equation
  signal.py       IF signal simulation: chirps, frames, receiver noise
  processing.py   range/Doppler FFTs, clutter removal, CFAR, detection
  tracking.py     Kalman filter and multi-target tracker
  scenario.py     frame-by-frame loop: simulate → detect → track
tests/            one test file per stage
notebooks/        plots and experiments
docs/stages.md    the build log: concepts and equations for each stage
```

## Limitations

- **Stop-and-hop model:** target motion within a single chirp is ignored (each chirp sees a fixed range).
- **One receive channel:** no angle measurement, so tracks are in range and radial velocity only.
- **Bin-level estimates:** detections snap to the nearest range/Doppler bin; there's no peak interpolation.
- **Hovering drones are invisible:** MTI removes anything with zero radial velocity, including a drone's body.
- **Point targets:** drones are single scatterers; their rotor blades aren't modelled yet.

## Roadmap

- **Stage 5: micro-Doppler.** Model spinning rotor blades, whose Doppler signature makes even a hovering drone detectable.
- **Stage 6: classification.** Extract micro-Doppler features and train a classifier to tell drones from birds and balloons.
