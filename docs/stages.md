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

## Stage 3: noise, clutter and CFAR detection
Tests: `tests/test_stage3_detection.py`. Task written when Stage 2 is done.

## Stage 4: Kalman filter tracking
Tests: `tests/test_stage4_tracking.py`. Task written when Stage 3 is done.

## Later
- Stage 5: spinning blades and micro-Doppler
- Stage 6: drone vs bird vs balloon classifier
