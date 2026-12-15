"""Stage 7: a 3-D world.

The radar sits at the origin. x = east, y = north, z = up (metres).
Every trajectory has position(t) and velocity(t), each returning a 3-vector.
"""
import numpy as np


def radar_view(p, v) -> tuple[float, float]:
    """What the radar at the origin sees of a target at position p moving at v.

    Returns (range m, radial velocity m/s); positive radial velocity = moving away.
    """
    p = np.asarray(p, dtype=float)
    v = np.asarray(v, dtype=float)
    # 1. range is the length of p
    # rng = ______
    # 2. unit vector from the radar towards the target
    # u = ______
    # 3. radial velocity is v projected onto u
    # v_r = ______
    raise NotImplementedError("Stage 7")


class StraightLine:
    """Constant velocity: p(t) = p0 + v * t."""

    def __init__(self, p0, v):
        self.p0 = np.asarray(p0, dtype=float)
        self.v = np.asarray(v, dtype=float)

    def position(self, t: float) -> np.ndarray:
        raise NotImplementedError("Stage 7")

    def velocity(self, t: float) -> np.ndarray:
        raise NotImplementedError("Stage 7")


class Hover:
    """Stays at p forever."""

    def __init__(self, p):
        self.p = np.asarray(p, dtype=float)

    def position(self, t: float) -> np.ndarray:
        raise NotImplementedError("Stage 7")

    def velocity(self, t: float) -> np.ndarray:
        raise NotImplementedError("Stage 7")


class Circle:
    """Horizontal circle at the centre's height.

    The angle is theta(t) = phase + (speed / radius) * t, measured from the +x axis.
    """

    def __init__(self, centre, radius: float, speed: float, phase: float = 0.0):
        self.centre = np.asarray(centre, dtype=float)
        self.radius = radius
        self.speed = speed
        self.phase = phase

    def position(self, t: float) -> np.ndarray:
        # theta = ______
        # offset = radius * [cos θ, sin θ, 0]
        raise NotImplementedError("Stage 7")

    def velocity(self, t: float) -> np.ndarray:
        # differentiate position by hand: d/dt cos θ = -sin θ · dθ/dt
        raise NotImplementedError("Stage 7")


class FigureEight:
    """x = a·sin(ωt), y = b·sin(2ωt), offset by the centre; height stays the centre's z."""

    def __init__(self, centre, a: float, b: float, omega: float):
        self.centre = np.asarray(centre, dtype=float)
        self.a = a
        self.b = b
        self.omega = omega

    def position(self, t: float) -> np.ndarray:
        raise NotImplementedError("Stage 7")

    def velocity(self, t: float) -> np.ndarray:
        # careful with the chain rule on sin(2ωt)
        raise NotImplementedError("Stage 7")
