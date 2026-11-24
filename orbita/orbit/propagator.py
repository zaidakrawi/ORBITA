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

Assumptions/limitations
- Gravity model: Two-body Keplerian motion using constant Earth gravitational parameter
- Supported orbits: Elliptical orbits with 0<=e<1
- Perturbations: Atmospheric drag, J2 etc. are neglected
- Time: Propagation uses elapsed seconds relative to the initial orbital elements
- Reference frame: Positions are expressed in an idealized Earth-centered inertial frame. A precise realization and epoch have not yet been established.
- Numerical limitations: Newton-Raphson convergence and interpolated crossing times have limitations in accordance with above
"""

import numpy as np
from dataclasses import dataclass
import math


EARTH_MU_KM3_S2 = 398600.4418

@dataclass(frozen=True)
class PositionVector:
     """Position vector with explicitly identified reference frame"""

     x_km: float
     y_km: float
     z_km: float
     frame: str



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
        if not math.isfinite(self.semi_major_axis) or self.semi_major_axis <= 0:
            raise ValueError(
                "Semi-major axis must be finite and greater than zero."
            )
        
        if not 0 <= self.eccentricity < 1:
            raise ValueError(
                "Eccentricity must satisfy 0<=e<1"
            )
        
        if not 0 <= self.inclination_rad <= np.pi:
            raise ValueError(
                "Inclination must be between 0 and pi radians."
            )
        
        if not math.isfinite(self.raan_rad):
          raise ValueError(
               "RAAN must be finite."
          )
        
        if not math.isfinite(self.arg_periapsis_rad):
          raise ValueError(
               "Argument of periapsis must be finite."
          )

        if not math.isfinite(self.mean_anomaly_rad):
          raise ValueError(
               "Mean anomaly must be finite."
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

     return PositionVector(
          x_km=float(x),
          y_km=float(y),
          z_km=0.0,      #in orbital plane z=0,
          frame="ORBITAL_PLANE"
     )


def perifocal_to_eci(
          position: PositionVector,
          orbit: OrbitalElements
):
     """Transform position from perifocal frame to ECI"""
     if position.frame is not "ORBITAL_PLANE":
          raise ValueError("Input position must be in ORBITAL_PLANE frame")
     
     Omega = orbit.raan_rad
     i = orbit.inclination_rad
     omega = orbit.arg_periapsis_rad

     c0 = np.cos(Omega)
     s0 = np.sin(Omega)
     ci = np.cos(i)
     si = np.sin(i)
     cw = np.cos(omega)
     sw = np.sin(omega)

     transformation = np.array([
          [
            c0*cw - s0*sw*ci,
            -c0*sw - s0*cw*ci,
            s0*si
          ],
          [
             s0*cw + c0*sw*ci,
            -s0*sw + c0*cw*ci,
            -c0*si
          ],
          [
               sw*si,
               cw*si,
               ci
          ]    
     ])

     r_pqw = np.array([
          position.x_km,
          position.y_km,
          position.z_km
     ])

     r_eci = transformation@r_pqw

     return PositionVector(
          x_km=r_eci[0],
          y_km=r_eci[1],
          z_km=r_eci[2],
          frame="ECI"
     )


def mean_anomaly_at_time(
          initial_mean_anomaly_rad,
          mean_motion_rad_s,
          elapsed_time_s
):
     """Calculate mean anomaly at a given time"""
     return initial_mean_anomaly_rad + mean_motion_rad_s*elapsed_time_s



def propagate_position(
          orbit: OrbitalElements,
          elapsed_time_s: float,
) -> PositionVector:
     """Propogate orbit, returns the satellite's position in ECI"""

     #mean motion
     n = mean_motion(orbit.semi_major_axis)

     #mean anomaly
     M = mean_anomaly_at_time(orbit.mean_anomaly_rad, n, elapsed_time_s)

     #solve Kepler's equation
     E = eccentric_anomaly(M, orbit.eccentricity)

     #calculate position in orbital plane
     position_pqw = position_in_orbital_plane(orbit.semi_major_axis, orbit.eccentricity, E)

     #transform into ECI coord
     position_eci = perifocal_to_eci(position_pqw, orbit)

     return position_eci



def propagate_trajectory(
          orbit: OrbitalElements,
          elapsed_time_s: list[float]
) -> list[PositionVector]:
     """Calculate position of satellite at each timestep given through a list in elapsed_time_s"""
     positions = [propagate_position(orbit, t) for t in elapsed_time_s]
     return positions



def find_equatorial_crossings(
          trajectory: list[PositionVector],
          elapsed_time_s: list[float]
) -> list[tuple[float, str]]:
     """Identify when satellite crosses Earth's equatorial plane"""
     if len(trajectory) != len(elapsed_time_s):
          raise ValueError("Trajectory and time arrays must have equal lengths")

     crossings = []

     for i in range(len(trajectory) - 1):
          t1 = elapsed_time_s[i]
          t2 = elapsed_time_s[i+1]

          z1 = trajectory[i].z_km
          z2 = trajectory[i+1].z_km

          if z1<0 and z2>=0:
               crossing_time = t1 - (z1/(z2-z1))*(t2-t1)
               crossings.append((crossing_time, "ascending"))
          elif z1>0 and z2<=0:
               crossing_time = t1 - (z1/(z2-z1))*(t2-t1)
               crossings.append((crossing_time, "descending"))
    
     return crossings
        
        