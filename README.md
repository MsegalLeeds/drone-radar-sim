# Drone Radar Simulator

A 77 GHz FMCW radar that detects, tracks and classifies drones, simulated end to end
in Python and built from first principles: chirp physics, range-Doppler processing,
clutter removal, CFAR detection, multi-target Kalman tracking, rotor-blade micro-Doppler
and a drone/bird/balloon classifier. Every stage is covered by tests (53 in total).

![Animation: two drones crossing in range, detected and tracked through a wall 1,000x stronger than either](docs/tracking.gif)

*Two 0.01 m² drones fly past each other in range, next to a 10 m² wall. Left: the
range-Doppler map each frame, with CFAR detections (circles) and confirmed tracks. Right:
raw detections (dots) and Kalman tracks building up over time. The wall is removed by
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
| **5. Micro-Doppler** | Targets with moving parts (any `range_fn(t)`); a drone model with rotors and blades; a short-time Fourier transform at the target's range bin gives velocity against time | `signal.simulate_chirps`, `targets.drone`, `processing.micro_doppler_spectrogram` |
| **6. Classification** | Bird and balloon models; four spectrogram features; random-forest classifier trained on randomly generated examples | `targets.bird/balloon`, `features.spectrogram_features`, `dataset.make_dataset`, `classifier.train_and_evaluate` |

## Micro-Doppler: seeing the propellers

Range-Doppler maps average over a 2.56 ms frame, a quarter of a rotor revolution, so
they can't show a blade's motion. A spectrogram (velocity against time, using 64-chirp
windows) can.

![A single blade tip traces a sine wave in velocity](docs/blade_tip.png)

*One point on a 12 cm blade spinning at 100 rev/s. Its radial velocity sweeps ±75 m/s
(tip speed = r·2π·f = 0.12 × 2π × 100) every 10 ms, so blade length and rotor speed can
be read straight off the plot.*

![Hovering drone: body removed by clutter suppression, blades remain](docs/hovering_drone.png)

*A **hovering** drone (4 rotors × 2 blades). Its body isn't moving, so clutter removal
erases it along with walls and ground, the dark band at 0 m/s. The blades are always
moving, so their energy out to ±75 m/s survives: the drone gives itself away through its
propellers. The horizontal stripes come from modelling each blade as 5 points; a
continuous blade would fill them in. Compared with a blade-less hovering target, the
energy more than 15 m/s from the body is about 10 dB higher.*

## Classification: drone, bird or balloon?

![Spectrograms of a drone, a bird and a balloon](docs/drone_bird_balloon.png)

*Left to right: a drone (blade energy across ±75 m/s), a bird (a slightly thicker,
flickering body line from its wings) and a balloon (a single clean line at walking pace).*

Each spectrogram is reduced to four features:

| Feature | Measures | Importance |
|---|---|---|
| `spread` | power-weighted spread of velocity around the body line | 0.29 |
| `body_speed` | speed of the strongest velocity line | 0.29 |
| `blade_db` | power more than 15 m/s from the body, in dB above the noise | 0.24 |
| `core` | fraction of power within ±2 m/s of the body | 0.18 |

A random forest (200 trees) was trained on 300 randomly generated examples (100 per class,
with random range, speed, size, rotor or flap rate and aspect) and tested on a held-out 30%:

| True ↓ / Predicted → | drone | bird | balloon |
|---|---|---|---|
| **drone** | **29** | 0 | 1 |
| **bird** | 0 | **26** | 4 |
| **balloon** | 0 | 2 | **28** |

- **Overall accuracy: 92.2%**
- **Drone vs not-drone: 98.9%.** No bird or balloon was classified as a drone.
- Almost all errors are bird ↔ balloon. In a 41 ms look a bird completes only a fraction
  of a wingbeat, and the spectrogram's velocity bins are 3 m/s wide, which blurs the
  speed difference between a slow bird and a drifting balloon.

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
uv run pytest                # 53 tests
uv run python scripts/train_classifier.py   # generates the dataset (~2 min, cached), trains and evaluates
uv run python scripts/animate_tracking.py   # renders docs/tracking.gif (~15 s)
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
  detection.py    Detection: one measurement (time, sensor, z, noise R) from any sensor
  tracking.py     Kalman filter and multi-target tracker
  scenario.py     frame-by-frame loop: simulate → detect → track (1-D and 3-D)
  world.py        3-D trajectories and what the radar sees of them
  targets.py      drone (rotors + blades), bird (flapping wings) and balloon models
  features.py     micro-Doppler spectrogram features
  dataset.py      random labelled examples for training
  classifier.py   random-forest training and evaluation
scripts/
  train_classifier.py   reproduces the classification results
  animate_tracking.py   renders the tracking animation
tests/            one test file per stage
notebooks/        plots and experiments
docs/stages.md    the build log: concepts and equations for each stage
```

## Limitations

- **Stop-and-hop model:** target motion within a single chirp is ignored (each chirp sees a fixed range).
- **One receive channel:** no angle measurement, so tracks are in range and radial velocity only.
- **Bin-level estimates:** detections snap to the nearest range/Doppler bin; there's no peak interpolation.
- **Hovering drones in the detection pipeline:** MTI removes a hovering drone's body, so CFAR detection and tracking (stages 3–4) miss it. The micro-Doppler spectrogram (stage 5) still sees its blades, but that isn't yet fed back into detection.
- **1-D geometry:** blade and wing motion is projected onto the line of sight only; there's no full 3-D attitude or aspect-dependent RCS.
- **Synthetic data:** the classifier is trained and tested on simulated targets drawn from the same random models, so 92% is an upper bound, not a field result.

## Possible extensions

- Take `body_speed` from the range-Doppler map (0.76 m/s resolution) instead of the spectrogram (3 m/s) to separate birds from balloons.
- Longer observation windows to capture a bird's full wingbeat cadence.
- Use blade energy to detect hovering drones in the main detection pipeline.
- Train a CNN directly on spectrogram images instead of hand-made features.
- Multiple receive antennas for angle measurement, and tracking in 2-D.
