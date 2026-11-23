import numpy as np
import unittest

from orbita.orbit.propagator import (
    OrbitalElements,
    PositionVector,
    orbital_period,
    propagate_position,
    eccentric_anomaly,
    perifocal_to_eci,
    propagate_trajectory,
    find_equatorial_crossings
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

    
    def test_kepler_equation(self):
        """Test computed eccentric anomaly satisfies Kepler's equation"""
        mean_anomaly_rad = 1.0
        eccentricity = 0.1

        E = eccentric_anomaly(
            mean_anomaly_rad,
            eccentricity
        )
        
        residual = E - eccentricity*np.sin(E) - mean_anomaly_rad

        self.assertAlmostEqual(
            residual,
            0.0,
            delta=1e-10
        )


    def test_coord_transformation_preserves_radius(self):
        """Coordinate transformation PQW-ECI must preserve vector magnitude"""

        orbit = OrbitalElements(
            semi_major_axis=6878,
            eccentricity=0.1,
            inclination_rad=np.deg2rad(52),
            raan_rad=np.deg2rad(90),
            arg_periapsis_rad=0,
            mean_anomaly_rad=0
        )

        position_pqw = PositionVector(
            x_km=5000,
            y_km=4000,
            z_km=0.0,
            frame="ORBITAL_PLANE"
        )
        position_eci = perifocal_to_eci(position_pqw, orbit)

        magnitude_pqw = np.sqrt(position_pqw.x_km**2 + position_pqw.y_km**2 + position_pqw.z_km**2)
        magnitude_eci = np.sqrt(position_eci.x_km**2 + position_eci.y_km**2 + position_eci.z_km**2)

        self.assertAlmostEqual(
            magnitude_pqw,
            magnitude_eci,
            delta=1e-6
        )


    def test_coord_transformation_known_orientation(self):
        """PQW-ECI must match known orientiation"""
        orbit = OrbitalElements(
            semi_major_axis=6878,
            eccentricity=0,
            inclination_rad=np.deg2rad(90),
            raan_rad=np.deg2rad(90),
            arg_periapsis_rad=0,
            mean_anomaly_rad=0
        )

        position_pqw = PositionVector(
            x_km=5000,
            y_km=4000,
            z_km=0.0,
            frame="ORBITAL_PLANE"
        )

        position_eci = perifocal_to_eci(position_pqw, orbit)

        self.assertAlmostEqual(
            position_eci.x_km,
            0.0,
            delta=1e-6
        )

        self.assertAlmostEqual(
            position_eci.y_km,
            5000,
            delta=1e-6
        )

        self.assertAlmostEqual(
            position_eci.z_km,
            4000,
            delta=1e-6
        )


    def test_orbital_periodicity(self):
        """Satellite must return to its initial positoin after one orbit"""
        orbit = OrbitalElements(
            semi_major_axis=6878,
            eccentricity=0.1,
            inclination_rad=np.deg2rad(52),
            raan_rad=np.deg2rad(90),
            arg_periapsis_rad=np.deg2rad(30),
            mean_anomaly_rad=np.deg2rad(45)
        )

        period = orbital_period(orbit.semi_major_axis)

        position_initial = propagate_position(orbit, 0)
        position_final = propagate_position(orbit, period)

        self.assertAlmostEqual(
            position_initial.x_km,
            position_final.x_km,
            delta=1e-6
        )

        self.assertAlmostEqual(
            position_initial.y_km,
            position_final.y_km,
            delta=1e-6
        )

        self.assertAlmostEqual(
            position_initial.z_km,
            position_final.z_km,
            delta=1e-6
        )


    def test_equatorial_crossings(self):
        """Detect ascending and descending equatorial crossings"""
        orbit = OrbitalElements(
            semi_major_axis=6878,
            eccentricity=0.001,
            inclination_rad=np.deg2rad(52),
            raan_rad=np.deg2rad(90),
            arg_periapsis_rad=0,
            mean_anomaly_rad=np.deg2rad(45)
        )

        period = orbital_period(orbit.semi_major_axis)

        times = np.linspace(0, period, 101).tolist()

        trajectory = propagate_trajectory(orbit, times)

        crossings = find_equatorial_crossings(
            trajectory,
            times
        )

        self.assertEqual(len(crossings), 2)

        directions = [direction for _, direction in crossings]
        self.assertIn("ascending", directions)
        self.assertIn("descending", directions)

        for crossing_time, direction in crossings:
            position = propagate_position(orbit, crossing_time)

            self.assertAlmostEqual(
                position.z_km,
                0.0,
                delta=0.1
            )


    def test_invalid_semi_major_axis(self):
        """Non-positive semi-major axis must raise ValueError"""
        with self.assertRaises(ValueError):
            OrbitalElements(
                semi_major_axis=-100,
                eccentricity=0.1,
                inclination_rad=np.deg2rad(52),
                raan_rad=0,
                arg_periapsis_rad=0,
                mean_anomaly_rad=0
            )

    def test_invalid_eccentricity(self):
        """Eccentricity outside [0,1) must raise ValueError"""
        with self.assertRaises(ValueError):
            OrbitalElements(
                semi_major_axis=6878,
                eccentricity=-0.1,
                inclination_rad=np.deg2rad(52),
                raan_rad=0,
                arg_periapsis_rad=0,
                mean_anomaly_rad=0
            )

        with self.assertRaises(ValueError):
            OrbitalElements(
                semi_major_axis=6878,
                eccentricity=1.0,
                inclination_rad=np.deg2rad(52),
                raan_rad=0,
                arg_periapsis_rad=0,
                mean_anomaly_rad=0
            )

    def test_invalid_inclination(self):
        """Inclination must stay within [0, pi]"""
        with self.assertRaises(ValueError):
            OrbitalElements(
                semi_major_axis=6878,
                eccentricity=0.1,
                inclination_rad=np.deg2rad(-10),
                raan_rad=0,
                arg_periapsis_rad=0,
                mean_anomaly_rad=0
            )

        with self.assertRaises(ValueError):
            OrbitalElements(
                semi_major_axis=6878,
                eccentricity=0.1,
                inclination_rad=np.deg2rad(200),
                raan_rad=0,
                arg_periapsis_rad=0,
                mean_anomaly_rad=0
            )
        