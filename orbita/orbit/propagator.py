"""
SCOPE:
    - Represent or accept an initial orbital state.
    - Propagate that state to a requested time.
    - Define the reference frame, time convention, and units explicitly.
    - Return a result that can be checked against an independent reference.

Implements two-body Keplerian propagation for elliptical orbits.

Conventions:
- distance:        km
- time:            s
- velocity:        km/s
- angles:          radians
- reference frame: Earth-centered inertial (ECI)
"""

import numpy as np
from dataclasses import dataclass


EARTH_MU_KM3_S2 = 398600.4418


@dataclass(frozen=True)
class OrbitalElements:
    """Classical orbital elements describing a satellite orbit"""

    semi_major_axis: float
    eccentricity: float
    inclination_rad: float
    raan_rad: float
    arg_periapsis_rad: float
    mean_anomaly_rad: float

    def __post_init__(self):
        """Validate orbital elements after initialization"""
        if self.semi_major_axis <= 0:
            raise ValueError(
                "Semi-major axis must be greater than zero."
            )
        
        if not 0 <= self.eccentricity < 1:
            raise ValueError(
                "Eccentricity must satisfy 0<=e<1"
            )
        
        if not 0 <= self.inclination_rad <= np.pi:
            raise ValueError(
                "Inclination must be between 0 and pi radians."
            )



def mean_motion(
        semi_major_axis_km,
        mu_km3_s2=EARTH_MU_KM3_S2,
):
    """Calculate orbital mean motion in rad/s"""
    if semi_major_axis_km <= 0:
        raise ValueError("Semi-major axis must be greater than zero")

    if mu_km3_s2 <= 0:
            raise ValueError("Gravitational parameter must be greater than zero")

    return np.sqrt(mu_km3_s2/semi_major_axis_km**3)


def orbital_period(
          semi_major_axis_km,
          mu_km3_s2=EARTH_MU_KM3_S2,
):
     """Calculate orbital period in seconds"""
     n = mean_motion(semi_major_axis_km, mu_km3_s2)
     return 2*np.pi / n


def eccentric_anomaly(
          mean_anomaly_rad,
          eccentricity,
          tolerance=1e-10,
          max_iteration=100
):
     """Calculate eccentric anomaly in rad from Kepler's equation"""
     #initial estimate
     E = mean_anomaly_rad

     #newton raphson
     for _ in range(max_iteration):
          f = E - eccentricity*np.sin(E) - mean_anomaly_rad
          df = 1 - eccentricity*np.cos(E)

          correction = f/df
          E -= correction

          if abs(correction) < tolerance:
               return E

     raise RuntimeError("Kepler's equation did not converge")


def position_in_orbital_plane(
          semi_major_axis_km,
          eccentricity,
          eccentric_anomaly_rad
):
     """Calculate position of satellite in orbital plan"""
     x = semi_major_axis_km*(np.cos(eccentric_anomaly_rad) - eccentricity)
     y = semi_major_axis_km*np.sqrt(1-eccentricity**2)*np.sin(eccentric_anomaly_rad)

     return np.array([x, y])