# Drone Radar Simulator

A fully simulated 77 GHz FMCW radar that detects, tracks and classifies drones,
built from first principles in Python, one stage at a time.

## Setup (PyCharm)

1. **Clone:** in PyCharm, *File → New → Project from Version Control*, then paste the repo URL.
2. **Interpreter:** *Settings → Project → Python Interpreter → Add Interpreter →
   Add Local Interpreter → Virtualenv → New*, with base Python 3.11 or newer, location `.venv`.
3. **Install dependencies:** open PyCharm's terminal (it activates `.venv`) and run:
   ```bash
   pip install -e ".[dev]"
   ```
4. **Test runner:** *Settings → Tools → Python Integrated Tools → Default test runner: pytest*.
5. **Check:** run `pytest`. At first the Stage 1 tests should show as **skipped**, because the
   functions aren't written yet. Remove the `skip` marker once you start a stage.

From the command line instead:
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## Layout

```
radar_sim/
  config.py       radar parameters (you add the derived quantities)
  signal.py       Stage 1–2: simulate the radar's IF signal
  processing.py   Stage 1–3: FFTs, range-Doppler map, CFAR
  targets.py      Stage 5–6: drone / bird / balloon models
  features.py     Stage 6:   micro-Doppler features
  tracking.py     Stage 4:   Kalman tracker
tests/            one test file per stage
notebooks/        scratch space for plotting and experimenting
docs/stages.md    the task for each stage
```

## Roadmap

| Stage | Topic | You'll learn |
|---|---|---|
| 1 | One target, one chirp | Beat frequency, range FFT, range resolution |
| 2 | Many chirps | Phase across chirps → velocity, range-Doppler map |
| 3 | Noise & clutter | SNR, the radar equation, MTI, CFAR detection |
| 4 | Tracking | Kalman filter across frames, data association |
| 5 | Spinning blades | Micro-Doppler, spectrograms (STFT) |
| 6 | Drone vs bird vs balloon | Feature extraction, classifier, evaluation |

Each stage's task is in [`docs/stages.md`](docs/stages.md).
