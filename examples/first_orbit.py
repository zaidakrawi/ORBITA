import numpy as np
from orbita.orbit.propagator import (
    OrbitalElements,
    mean_motion,
    orbital_period,
    eccentric_anomaly,
    position_in_orbital_plane,
    perifocal_to_eci,
    mean_anomaly_at_time,
    propagate_position
)

orbit = OrbitalElements(
    semi_major_axis=6878,
    eccentricity=0.001,
    inclination_rad=np.deg2rad(52),
    raan_rad=np.deg2rad(90.0),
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

#print(f"Position in orbital plane: {position} km")

print("Position:", position)
print("X:", position.x_km, "km")
print("Y:", position.y_km, "km")
print("Z:", position.z_km, "km")
print("Frame:", position.frame)


#reference frame change
position_eci = perifocal_to_eci(position, orbit)

print("\nECI position:")
print(f"X: {position_eci.x_km:} km")
print(f"Y: {position_eci.y_km:} km")
print(f"Z: {position_eci.z_km:} km")
print(f"Frame: {position_eci.frame}")


radius_pqw = np.linalg.norm([
    position.x_km,
    position.y_km,
    position.z_km,
])

radius_eci = np.linalg.norm([
    position_eci.x_km,
    position_eci.y_km,
    position_eci.z_km,
])

print(f"\nRadius in PQW: {radius_pqw:.6f} km")
print(f"Radius in ECI: {radius_eci:.6f} km")

#=========================

n = mean_motion(orbit.semi_major_axis)

elapsed_time_s = 600 #10min

M_new = mean_anomaly_at_time(orbit.mean_anomaly_rad, n, elapsed_time_s)

print(f"\nElapsed time: {elapsed_time_s} seconds")
print(f"Initial mean anomaly: {orbit.mean_anomaly_rad:.6f} rad")
print(f"New mean anomaly: {M_new:.6f} rad")


position_600 = propagate_position(orbit, 600)
print(f"\nSatellite position after 600 seconds: {position_600}")