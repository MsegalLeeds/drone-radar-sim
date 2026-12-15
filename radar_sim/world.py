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
    rng = np.linalg.norm(p)
    if rng == 0:
        raise ValueError("target is at the radar's position; range is zero")
    u = p / rng
    # 2. unit vector from the radar towards the target
    u = p / rng
    # 3. radial velocity is v projected onto u
    v_r = v @ u
    return float(rng), float(v_r)


class StraightLine:
    """Constant velocity: p(t) = p0 + v * t."""

    def __init__(self, p0, v):
        self.p0 = np.asarray(p0, dtype=float)
        self.v = np.asarray(v, dtype=float)

    def position(self, t: float) -> np.ndarray:
        return self.p0.copy() + self.v * t

    def velocity(self, t: float) -> np.ndarray:
        return self.v.copy()


class Hover:
    """Stays at p forever."""

    def __init__(self, p):
        self.p = np.asarray(p, dtype=float)

    def position(self, t: float) -> np.ndarray:
        return self.p.copy()

    def velocity(self, t: float) -> np.ndarray:
        return np.zeros(3)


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
        theta = self.phase + (self.speed / self.radius) * t
        offset = self.radius * np.array([np.cos(theta), np.sin(theta), 0.0])
        return self.centre + offset

    def velocity(self, t: float) -> np.ndarray:
        omega = self.speed / self.radius
        theta = self.phase + omega * t
        return omega * self.radius * np.array([-np.sin(theta), np.cos(theta), 0.0])


class FigureEight:
    """x = a·sin(ωt), y = b·sin(2ωt), offset by the centre; height stays the centre's z."""

    def __init__(self, centre, a: float, b: float, omega: float):
        self.centre = np.asarray(centre, dtype=float)
        self.a = a
        self.b = b
        self.omega = omega

    def position(self, t: float) -> np.ndarray:
        w = self.omega
        offset = np.array([self.a * np.sin(w * t),
                           self.b * np.sin(2 * w * t),
                           0.0])
        return self.centre + offset

    def velocity(self, t: float) -> np.ndarray:
        w = self.omega
        return np.array([self.a * w * np.cos(w * t),
                         2 * self.b * w * np.cos(2 * w * t),
                         0.0])
