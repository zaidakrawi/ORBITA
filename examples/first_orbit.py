import numpy as np
from orbita.orbit.propagator import EARTH_MU_KM3_S2
from orbita.orbit.propagator import OrbitalElements

print(f"Earth's gravitaitonal parameter: {EARTH_MU_KM3_S2}")

orbit = OrbitalElements(
    semi_major_axis=6878,
    eccentricity=0.001,
    inclination_rad=np.deg2rad(52),
    raan_rad=0.0,
    arg_periapsis_rad=0.0,
    mean_anomaly_rad=0.0
    )

print(orbit)