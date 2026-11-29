"""Synthetic CoM tracks for the kink tests and the golden-data generator (numpy only, deterministic).

A hop: the CoM moves at constant velocity in x while on the ground, takes off at ``T_TAKEOFF``, follows a parabola
(ballistic, acceleration (0, 0, -g)) and lands at ``T_LAND``. On the ground the vertical velocity continues
unchanged, so the only acceleration step is the 9.81 m/s^2 one at take-off and landing.
"""
import numpy as np

from physanim.spline import spline_eval, spline_second_derivatives

G = 9.81
RATE = 600
KEY_RATE = 30                     # the clip key grid the 600 Hz track is a spline of
T_TAKEOFF, T_LAND = 0.2, 0.6      # seconds; both are key times (6 / 30, 18 / 30)
VZ = G * (T_LAND - T_TAKEOFF) / 2


def truth(t):
    """Analytic hop CoM at times ``t`` (n,), shape (n, 3)."""
    t = np.asarray(t, float)
    u = t - T_TAKEOFF
    z_air = 0.9 + VZ * u - 0.5 * G * u * u
    v_land = VZ - G * (T_LAND - T_TAKEOFF)
    z = np.where(t < T_TAKEOFF, 0.9 + VZ * u, np.where(t < T_LAND, z_air, 0.9 + v_land * (t - T_LAND)))
    return np.stack([0.5 * t, np.zeros_like(t), z], axis=1)


def grid(duration):
    n = int(round(duration * RATE)) + 1
    return np.arange(n) / RATE


def flags_for(n, feet=2):
    """Stance flags (True = foot down) with the flight between take-off and landing."""
    f = np.ones((n, feet), bool)
    f[int(round(T_TAKEOFF * RATE)):int(round(T_LAND * RATE)), :] = False
    return f


def through_spline(duration, key_shift=None, end="not-a-knot"):
    """The hop sampled at 30 fps keys and re-splined to 600 Hz (what a clip -> reference conversion does).

    ``key_shift`` = ``(key_index, dx_metres)`` moves one key in x before the spline.
    """
    tq = grid(duration)
    kt = np.arange(int(round(duration * KEY_RATE)) + 1) / KEY_RATE
    Y = truth(kt)
    if key_shift is not None:
        Y[key_shift[0], 0] += key_shift[1]
    M = spline_second_derivatives(kt, Y, end)
    out = spline_eval(kt, Y, M, tq)
    return np.asarray(out[0] if isinstance(out, tuple) else out)


def slip_bump(duration, key_index, dx, end="not-a-knot"):
    """Only the response of the spline to a key shift (zero elsewhere), at 600 Hz, to add to any clean track."""
    tq = grid(duration)
    kt = np.arange(int(round(duration * KEY_RATE)) + 1) / KEY_RATE
    Y = np.zeros((len(kt), 3))
    Y[key_index, 0] = dx
    M = spline_second_derivatives(kt, Y, end)
    out = spline_eval(kt, Y, M, tq)
    return np.asarray(out[0] if isinstance(out, tuple) else out)
