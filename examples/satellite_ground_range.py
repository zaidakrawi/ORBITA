"""
First example of connecting geometric components for an integrated satellite to ground calculation
Beginning with a circular equatorial orbit with an altitude of 500 km and a ground station located at
the equator and prime meridian.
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
    elevation_angle,
    is_visible,
    azimuth_angle
)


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
)       # prime meridian
position_g_ecef = geographic_to_ecef(station)

elapsed_time_s = [0, 120, 240, 360, 600]

times = np.arange(0, 901, 10)

ranges_km = []
elevations_deg = []

for t in times:
    # transform positions through different frames
    position_sat = propagate_position(orbit, t)
    position_g_eci = ecef_to_eci(position_g_ecef, t)

    #slant range
    d = slant_range(position_sat, position_g_eci)
    ranges_km.append(d)

    #elevation
    elevation_rad = elevation_angle(position_sat, position_g_eci)
    elevation_deg = np.rad2deg(elevation_rad)
    elevations_deg.append(elevation_deg)

    #visibility
    visible = is_visible(position_sat, position_g_eci)

    try:
        azimuth_rad = azimuth_angle(position_sat, station, t)
        azimuth_deg = np.rad2deg(azimuth_rad)
        azimuth_text = f"{azimuth_deg:.2f} deg"

    except ValueError:
        azimuth_text = "Undefined"

    print(
        f"Time: {t} s | "
        f"Range: {d} km | "
        f"Elevation: {elevation_deg} deg | "
        f"Azimuth: {azimuth_text} | "
        f"Visible: {visible} "
    )

####### VISUALISATION ###########
    
fig, (ax1, ax2) = plt.subplots(
    2,1 ,
    figsize=(10, 7),
    sharex=True
)

#slant range
ax1.plot(times, ranges_km)
ax1.set_ylabel("Slant range (km)")
ax1.set_title("ORBITA - Satellite Ground Observation")
ax1.grid(True)

#elevation
ax2.plot(times, elevations_deg)
ax2.axhline(0, linestyle="--", label="Geometric horizon")
ax2.set_xlabel("Elapsed time (s)")
ax2.set_ylabel("Elevation (deg)")
ax2.legend()
ax2.grid(True)

plt.tight_layout
plt.show()

