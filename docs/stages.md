# Stages

## Stage 1: one target, one chirp

**Idea.** The radar sends a *chirp*, a tone whose frequency rises linearly at
slope S (Hz/s). The echo comes back delayed by τ = 2R/c. Mixing the transmitted
and received signals gives a steady tone at the **beat frequency**

    f_b = S · τ = 2·S·R / c

so distance becomes frequency, and an FFT of one chirp shows a peak for each target.

**Parameters** (see `radar_sim/config.py`): fc = 77 GHz, B = 400 MHz,
N = 128 complex samples at fs = 20 MHz.

**Signal model.** One chirp from a target at range R with amplitude A:

    s[n] = A · exp( j·(2π·f_b·n/fs + 4π·R/λ) ),   n = 0 … N−1

Several targets add together.

**Tasks**
1. Fill in the Stage 1 properties in `config.py`. Derive why one FFT bin
   equals c/(2B) metres.
2. `signal.simulate_chirp`
3. `processing.range_profile` and `processing.estimate_range`
4. Write the tests in `tests/test_stage1_range.py`.

**Questions to answer (in your own notes)**
- What is the maximum range, and what happens to a target beyond it?
- Plot a range profile for a target at 20.1 m. Why isn't it a single spike?
- Multiply the samples by a Hann window (`np.hanning`) before the FFT. What
  changes in the plot, and what's the trade-off?

## Stage 2: many chirps → velocity

**Idea.** If the target moves between chirps, the phase term 4πR/λ changes.
With λ ≈ 3.9 mm, 2 mm of movement is a full turn of phase, so the rate the phase
turns from chirp to chirp gives the speed.

**Equations.** Target at R(t) = R₀ + v·t; chirp m fires at t = m·T_c.

    R_m      = R₀ + v·m·T_c
    Δφ       = 4π·v·T_c / λ          (phase step per chirp)
    v_max    = λ / (4·T_c)           (≈ ±97 m/s: keep |Δφ| < π)
    Δv       = λ / (2·M·T_c)         (≈ 0.76 m/s: one extra turn over the frame)

Sign convention: positive v = moving **away** from the radar.

**Tasks**
1. `config.py`: `max_velocity`, `velocity_resolution`
2. `signal.simulate_frame(ranges, velocities, amplitudes, cfg)` → shape `(n_chirps, n_samples)`
3. `processing.range_doppler_map(frame)`: FFT along samples (axis 1) for range,
   FFT along chirps (axis 0) for Doppler, `fftshift` on axis 0, magnitude
4. `processing.estimate_range_velocity(frame, cfg)` → `(range_m, velocity_mps)`
5. Tests in `tests/test_stage2_velocity.py`

## Stages 3–6
Done: noise, radar equation, clutter removal and CFAR (3); Kalman tracking (4);
micro-Doppler (5); drone/bird/balloon classifier (6). See the README for what
each one does and `tests/` for what each one guarantees.

## Stage 7: a 3-D world

**Idea.** Until now every target has lived on a line: a start range and a
radial velocity. Real drones fly in 3-D, and the camera coming in Stage 9
measures *direction*, which only means something in 3-D. So give every target
a 3-D trajectory, and work out what the radar sees from it.

The radar doesn't change. It still measures only range and radial velocity,
so Stages 1–6 keep working untouched. Only the line that feeds the radar
changes: it now *derives* range and velocity from a 3-D position instead of
being handed them.

**Coordinates.** The radar sits at the origin. x is east, y is north, z is up
(metres). A trajectory is anything with

    position(t) → p = [x, y, z]
    velocity(t) → v = [vx, vy, vz]     (must equal dp/dt)

**What the radar sees.**

    R   = |p|                          (range)
    v_r = (p · v) / |p|                (radial velocity: v projected onto the line of sight)

Same sign convention as Stage 2: positive v_r = moving **away**.

Notice what's lost: the component of v *across* the line of sight. A drone
crossing in front of the radar at 15 m/s can have v_r = 0, which makes it look
like a wall, so MTI will remove it. That isn't a bug in your code. It's a real
blind spot of a single radar, and a reason to add a second sensor.

**Trajectories to build** (keep them within 48 m of the origin):

| Class | Motion | Velocity |
|---|---|---|
| `StraightLine(p0, v)` | p0 + v·t | v |
| `Hover(p)` | fixed at p | 0 |
| `Circle(centre, radius, speed, phase=0)` | horizontal circle at the centre's height, angle θ(t) = phase + (speed/radius)·t | derivative of the position, tangent to the circle |
| `FigureEight(centre, a, b, omega)` | x = a·sin(ωt), y = b·sin(2ωt), offset by the centre | derivative of the position |

Work out the velocity for `Circle` and `FigureEight` on paper first by
differentiating the position.

**Tasks**
1. `world.radar_view(p, v)` → `(R, v_r)`
2. The four trajectory classes in `world.py`
3. `scenario.run_scenario_3d(targets, cfg, n_frames, dt, seed)`: the same loop
   as `run_scenario`, but `targets` is a list of `(trajectory, rcs)` and each
   frame's ranges and velocities come from `radar_view`. Also store the true
   3-D positions in `history`, because Stage 11 will need them.
4. Tests in `tests/test_stage7_world.py`

**Questions to answer (in your own notes)**
- A drone circles the radar at a constant 20 m. What do range and v_r look
  like over time, and what will CFAR and the tracker do with it?
- A drone flies a straight line that passes 10 m from the radar at 15 m/s.
  Sketch v_r against time. Where does it cross zero, and how long is the
  drone inside the zero-velocity bin (±0.38 m/s), where MTI erases it?
- Why can't the Stage 4 tracker tell two drones apart if they are the same
  range from the radar but in different directions?

## Next stages
- Stage 8: a `Detection` dataclass (time, sensor, measurement, noise covariance)
- Stage 9: simulated camera: pinhole projection, field of view, noise, missed detections
- Stage 10: 3-D EKF tracker fusing radar and camera
- Stage 11: evaluation: position RMSE for radar only, camera only and fused
- Stage 12: ML trajectory prediction against a constant-velocity baseline
