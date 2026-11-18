import numpy as np
import matplotlib.pyplot as plt
from orbita.orbit.propagator import (
    OrbitalElements,
    mean_motion,
    orbital_period,
    eccentric_anomaly,
    position_in_orbital_plane,
    perifocal_to_eci,
    mean_anomaly_at_time,
    propagate_position,
    propagate_trajectory,
    find_equatorial_crossings
)

EARTH_RADIUS_KM = 6371.0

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


radius_600 = np.linalg.norm([
    position_600.x_km,
    position_600.y_km,
    position_600.z_km,
])

print(f"\nRadius after 600 seconds: {radius_600:.6f} km")

r_min = orbit.semi_major_axis * (1 - orbit.eccentricity)
r_max = orbit.semi_major_axis * (1 + orbit.eccentricity)

print(f"Minimum orbital radius: {r_min:.6f} km")
print(f"Maximum orbital radius: {r_max:.6f} km")

assert r_min <= radius_600 <= r_max

print("Orbital radius validation passed!")


#===========================================
# GENERATE FIRST VISUALISATION

# times = [0, 60, 120, 180, 240, 300]
# trajectory = propagate_trajectory(orbit, times)


# for t, position in zip(times, trajectory):
#     print(f"Time: {t} s and position: {position}")


period_s = orbital_period(orbit.semi_major_axis)
times = np.arange(0, period_s, 60)

trajectory = propagate_trajectory(orbit, times.tolist())

print(f"Orbital period: {period_s} seconds")
print(f"Number of trajectory points: {len(trajectory)}")

x = [position.x_km for position in trajectory]
y = [position.y_km for position in trajectory]
z = [position.z_km for position in trajectory]

crossings = find_equatorial_crossings(
    trajectory,
    times.tolist(),
)

for crossing_time, direction in crossings:
    position = propagate_position(orbit, crossing_time)

    print(
        f"{direction.capitalize()} node at "
        f"t = {crossing_time:.2f} s"
        f"x = {position.x_km:.2f} km"
        f"y = {position.y_km:.2f} km"
        f"z = {position.z_km:.2f} km"
    )

#generate Earth sphere
u = np.linspace(0, 2*np.pi, 50)
v = np.linspace(0, np.pi, 50)

earth_x = EARTH_RADIUS_KM*np.outer(np.cos(u), np.sin(v))
earth_y = EARTH_RADIUS_KM*np.outer(np.sin(u), np.sin(v))
earth_z = EARTH_RADIUS_KM*np.outer(np.ones_like(u), np.cos(v))

#generate Earth equatorial plane
r = np.linspace(0, EARTH_RADIUS_KM, 30)
theta = np.linspace(0, 2*np.pi, 60)

R, Theta = np.meshgrid(r, theta)

plane_x = R*np.cos(Theta)
plane_y = R*np.sin(Theta)
plane_z = np.zeros_like(plane_x)

#add 3d plot
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(
    earth_x,
    earth_y,
    earth_z,
    alpha=0.5
)
ax.plot_surface(
    plane_x,
    plane_y,
    plane_z,
    alpha=0.2
)
ax.plot(x,y,z, label="Satellite orbit")

##crossings
for crossing_time, direction in crossings:
    node_position = propagate_position(orbit, crossing_time)

    marker = "^" if direction == "ascending" else "v"

    ax.scatter(
        node_position.x_km,
        node_position.y_km,
        node_position.z_km,
        marker=marker,
        s=80,
        label=f"{direction.capitalize()} node",
    )

ax.scatter(x[0], y[0], z[0], label="Initial Position")
ax.scatter(x[-1], y[-1], z[-1], label="Final Position")

ax.set_xlabel("X (km)")
ax.set_ylabel("Y (km)")
ax.set_zlabel("Z (km)")

ax.set_title("ORBITA - Satellite Orbit (ECI)")
ax.set_box_aspect([1, 1, 1])
limit = max(
    max(abs(np.array(x))),
    max(abs(np.array(y))),
    max(abs(np.array(z))),
    EARTH_RADIUS_KM
) * 1.1

ax.set_xlim(-limit, limit)
ax.set_ylim(-limit, limit)
ax.set_zlim(-limit, limit)

ax.legend()

plt.show()

#================================

crossings = find_equatorial_crossings(
    trajectory,
    times.tolist(),
)

