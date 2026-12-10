"""
Example satellite interference scenario.

Assumptions: when the satellite is below geometric horizon, the direct free-space interference model
is not applicable.
"""

import numpy as np
import matplotlib.pyplot as plt

from orbita.orbit.propagator import (
    OrbitalElements,
    propagate_position
)
from orbita.geometry.ground_station import (
    GroundStation,
    geographic_to_ecef
)
from orbita.geometry.frames import ecef_to_eci
from orbita.geometry.observation import (
    slant_range,
    is_visible,
    elevation_angle
)

from orbita.rf.propagation import (
    free_space_path_loss,
    received_power_dbw,
    thermal_noise_dbw,
    interference_to_noise_db
)

#### RF parameter setup
f = 1e9
P_t = 0         #satellite transmit power dBW
G_t = 0         #satellite transmit antenna gain dBi
G_r = 0         #ground receiver antenna gain dBi

noise_temp = 290
noise_BW = 1e6



### Geometry
orbit = OrbitalElements(
    semi_major_axis=6871,
    eccentricity=0,
    inclination_rad=0,
    raan_rad=0,
    arg_periapsis_rad=0,
    mean_anomaly_rad=0
)

station = GroundStation(
    latitude_rad=0,
    longitude_rad=0,
    altitude_km=0
)


times = np.arange(0, 901, 10)

inr_values = []
off_axis_deg_values = []

position_g_ecef = geographic_to_ecef(station)
noise_dbw = thermal_noise_dbw(noise_temp, noise_BW)

for t in times:
    position_sat_eci = propagate_position(orbit, t)
    position_g_eci = ecef_to_eci(position_g_ecef, t)

    visible = is_visible(position_sat_eci, position_g_eci)

    if not visible:
        inr_values.append(np.nan)   #filter out of reach instead of returning 0
        off_axis_deg_values.append(np.nan)
        continue

    elevation_rad = elevation_angle(position_sat_eci, position_g_eci)
    off_axis_rad = np.pi/2 - elevation_rad
    off_axis_deg_values.append(np.rad2deg(off_axis_rad))

    d = slant_range(position_sat_eci, position_g_eci)
    d_m = d*1000

    fspl = free_space_path_loss(f, d_m)

    P_int = received_power_dbw(P_t, G_t, G_r, fspl)
    inr_values.append(interference_to_noise_db(P_int, noise_dbw))

# Plot 1: I/N
fig1, ax1 = plt.subplots(figsize=(10, 5))

ax1.plot(times, inr_values, label="I/N")
ax1.set_xlim(times[0], times[-1])        # extend x-axis to full 900 seconds, including nan values
ax1.set_xlabel("Time, s")
ax1.set_ylabel("Interference-to-noise ratio, dB")
ax1.set_title("ORBITA - Satellite interference-to-noise ratio")

ax1.legend()
ax1.grid(True)


# Plot 2: Off axis angle
fig2, ax2 = plt.subplots(figsize=(10, 5))

ax2.plot(times, off_axis_deg_values, label="Off-axis angle")
ax2.set_xlim(times[0], times[-1])        # extend x-axis to full 900 seconds, including nan values
ax2.set_xlabel("Time, s")
ax2.set_ylabel("Off-axis angle, degrees")
ax2.set_title("ORBITA - Ground antenna off-axis angle")

ax2.legend()
ax2.grid(True)


plt.show()
