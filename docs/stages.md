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
*Unlocked after Stage 1 review.*

## Stage 3: noise, clutter and CFAR
## Stage 4: spinning blades and micro-Doppler
## Stage 5: drone vs bird vs balloon classifier
## Stage 6: tracking
