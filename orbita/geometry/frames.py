import numpy as np
import math


EARTH_ROTATION_RATE = 7.2921150E-5      #rad/s


def ecef_to_eci(
        position_ecef: tuple[float, float, float],
        elapsed_time_s: float
) -> tuple[float, float, float]:
    """Transform ECEF position to idealized ECI coordinates
    
    Assumes constant Earth rotation and aligned frames at t=0.
    All distances in kilometers.
    """
    x_ecef, y_ecef, z_ecef = position_ecef

    theta = 0 + EARTH_ROTATION_RATE*elapsed_time_s

    x_eci = x_ecef*np.cos(theta) - y_ecef*np.sin(theta)
    y_eci = x_ecef*np.sin(theta) + y_ecef*np.cos(theta)
    z_eci = z_ecef

    return x_eci, y_eci, z_eci

