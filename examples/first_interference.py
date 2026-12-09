import numpy as np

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
    is_visible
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

elapsed_time_s = 0

position_sat_eci = propagate_position(orbit, elapsed_time_s)
position_g_ecef = geographic_to_ecef(station)
position_g_eci = ecef_to_eci(position_g_ecef, elapsed_time_s)

visible = is_visible(position_sat_eci, position_g_eci)
d = slant_range(position_sat_eci, position_g_eci)

d_m = d*1000

fspl = free_space_path_loss(f, d_m)

P_int = received_power_dbw(P_t, G_t, G_r, fspl)
thermal_noise = thermal_noise_dbw(noise_temp, noise_BW)
I_N = interference_to_noise_db(P_int, thermal_noise)


print(f"Satellite visiblity: {visible}")
print(f"Slant range: {d} km.")
print(f"Free space path loss: {fspl} dB")

print(f"Received interference power: {P_int} dBW")
print(f"Thermal noise power: {thermal_noise} dBW")
print(f"Interference-to-noise ratio: {I_N} dB")



times = np.arange(0, 901, 10)

inr_values = []

position_g_ecef = geographic_to_ecef(station)
noise_dbw = thermal_noise_dbw(noise_temp, noise_BW)

for t in times:
    position_sat_eci = propagate_position(orbit, t)
    position_g_eci = ecef_to_eci(position_g_ecef, t)

    visible = is_visible(position_sat_eci, position_g_eci)

    if not visible:
        inr_values.append(np.nan)
        continue

    d = slant_range(position_sat_eci, position_g_eci)
    d_m = d*1000

    fspl = free_space_path_loss(f, d_m)

    P_int = received_power_dbw(P_t, G_t, G_r, fspl)
    inr_values.append(interference_to_noise_db(P_int, thermal_noise))