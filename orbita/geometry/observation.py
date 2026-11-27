"""
Satellite to ground calculations: slant range, elevation, azimuth
"""

import numpy as np

from orbita.orbit.propagator import PositionVector


def slant_range(
        satellite_eci: PositionVector,
        ground_eci: tuple[float, float, float]
) -> float:
    """Calculate satellite-to-ground distance in kilometers"""
    if satellite_eci.frame != "ECI":
        raise ValueError("Satellite position must be expressed in ECI frame")

    x_sat = satellite_eci.x_km
    y_sat = satellite_eci.y_km
    z_sat = satellite_eci.z_km

    x_g, y_g, z_g = ground_eci

    d = np.sqrt((x_sat-x_g)**2 + (y_sat-y_g)**2 + (z_sat-z_g)**2)

    return d


def elevation_angle(
        satellite_eci: PositionVector,
        ground_eci: tuple[float, float, float]
) -> float:
    """Calculate satellite elevation angle in radians based on ground station"""
    if satellite_eci.frame != "ECI":
        raise ValueError("The satellite's reference frame must be ECI")
    
    position_sat_eci = np.array([satellite_eci.x_km, satellite_eci.y_km, satellite_eci.z_km])

    x_g, y_g, z_g = ground_eci
    position_g_eci = np.array([x_g, y_g, z_g])

    rho = position_sat_eci - position_g_eci

    if np.linalg.norm(rho) == 0:
        raise ValueError("Satellite and ground station cannot share same position")

    u_hat = position_g_eci / np.linalg.norm(position_g_eci)
    
    sin_elevation = np.dot(rho, u_hat) / np.linalg.norm(rho)
    sin_elevation = np.clip(sin_elevation, -1.0, 1.0)               # protect against floating point rounding
    elevation = np.arcsin(sin_elevation)

    return elevation


def is_visible(
        satellite_eci: PositionVector,
        ground_eci: tuple[float, float, float],
        min_elevation_rad: float = 0.0,
) -> bool:
    """Determine whether a satellite is above the geometric horizon based
    on a given minimum elevation (initialized at 0 radians/degrees)
    """
    elevation = elevation_angle(satellite_eci, ground_eci)

    return elevation > min_elevation_rad