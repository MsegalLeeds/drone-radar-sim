"""Radar parameters.

The raw settings are given. Filling in the derived quantities is part of
Stage 1 (and Stage 2 for the velocity ones). Work each one out on paper first.
"""
from dataclasses import dataclass

C = 299_792_458.0  # speed of light (m/s)


@dataclass(frozen=True)
class RadarConfig:
    fc: float = 77e9            # carrier frequency (Hz)
    bandwidth: float = 400e6    # bandwidth swept while the ADC samples (Hz)
    fs: float = 20e6            # complex ADC sample rate (Hz)
    n_samples: int = 128        # ADC samples per chirp ("fast time")
    chirp_period: float = 10e-6 # time from one chirp to the next (s)
    n_chirps: int = 256         # chirps per frame ("slow time")

    # ---- Stage 1 -------------------------------------------------------
    @property
    def wavelength(self) -> float:
        return C / self.fc

    @property
    def sample_time(self) -> float:
        """How long the ADC samples for during one chirp (s)."""
        return self.n_samples / self.fs

    @property
    def slope(self) -> float:
        """Chirp slope S (Hz/s)."""
        return self.bandwidth / self.sample_time

    @property
    def range_resolution(self) -> float:
        """Metres per FFT bin."""
        return C / (2 * self.bandwidth)

    @property
    def max_range(self) -> float:
        return self.n_samples * self.range_resolution

    # ---- Stage 2 -------------------------------------------------------
    @property
    def max_velocity(self) -> float:
        return self.wavelength / (4 * self.chirp_period)

    @property
    def velocity_resolution(self) -> float:
        return self.wavelength / (2 * self.n_chirps * self.chirp_period)
