import numpy as np
import unittest

from orbita.orbit.propagator import (
    OrbitalElements,
    orbital_period,
    propagate_position
)


class TestPropagator(unittest.TestCase):

    def test_circular_orbit_radius(self):
        """Circular orbit radius must remain constant"""

        orbit = OrbitalElements(
            semi_major_axis=6878,
            eccentricity=0,
            inclination_rad=np.deg2rad(52),
            raan_rad=np.deg2rad(90),
            arg_periapsis_rad=0,
            mean_anomaly_rad=0
        )
        
        elapsed_time_s = [0, 600, 1200, 1600, 2400]

        for t in elapsed_time_s:
            position = propagate_position(orbit, t)

            radius = np.sqrt(position.x_km**2 + position.y_km**2 + position.z_km**2)

            self.assertAlmostEqual(
                radius,
                orbit.semi_major_axis,
                delta=1e-6
            )

    
    def test_elliptical_orbit_radius(self):
        """Elliptical orbit radius must remain within defined bounds"""

        orbit = OrbitalElements(
            semi_major_axis=6878,
            eccentricity=0.1,
            inclination_rad=np.deg2rad(52),
            raan_rad=np.deg2rad(90),
            arg_periapsis_rad=0,
            mean_anomaly_rad=0
        )

        r_min = orbit.semi_major_axis * (1 - orbit.eccentricity)
        r_max = orbit.semi_major_axis * (1 + orbit.eccentricity)

        period = orbital_period(orbit.semi_major_axis)

        elapsed_time_s = [0, 600, 1200, period/2, period]

        for t in elapsed_time_s:
            position = propagate_position(orbit, t)

            radius = np.sqrt(position.x_km**2 + position.y_km**2 + position.z_km**2)

            tolerance = 1e-6
            self.assertGreaterEqual(radius, r_min - tolerance)
            self.assertLessEqual(radius, r_max + tolerance)
        
        position_at_apoapsis = propagate_position(orbit, period/2)
        radius = np.sqrt(position_at_apoapsis.x_km**2 + position_at_apoapsis.y_km**2 + position_at_apoapsis.z_km**2)
        self.assertAlmostEqual(
            radius,
            r_max,
            delta=1e-6
        )

        position_at_periapsis = propagate_position(orbit, 0)
        radius = np.sqrt(position_at_periapsis.x_km**2 + position_at_periapsis.y_km**2 + position_at_periapsis.z_km**2)
        self.assertAlmostEqual(
            radius,
            r_min,
            delta=1e-6
        )
            