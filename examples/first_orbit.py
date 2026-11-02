import numpy as np
from orbita.orbit.propagator import (
    OrbitalElements,
    mean_motion,
    orbital_period,
    eccentric_anomaly,
    position_in_orbital_plane
)

orbit = OrbitalElements(
    semi_major_axis=6878,
    eccentricity=0.001,
    inclination_rad=np.deg2rad(52),
    raan_rad=0.0,
    arg_periapsis_rad=0.0,
    mean_anomaly_rad=np.deg2rad(45.0)
    )


n = mean_motion(orbit.semi_major_axis)

print(f"Mean motion: {n} rad/s")
print(f"Mean motion: {n*60} rad/min")
print(f"Orbital period: {2*np.pi/n/60} minutes")

period_s = orbital_period(orbit.semi_major_axis)
print(f"Orbital period: {period_s/60} minutes")

E = eccentric_anomaly(
    mean_anomaly_rad=orbit.mean_anomaly_rad,
    eccentricity=orbit.eccentricity
)

print(f"Eccentric anomaly: {E} rad")


position = position_in_orbital_plane(
    orbit.semi_major_axis,
    orbit.eccentricity,
    E
)

print(f"Position in orbital plane: {position} km")