import numpy as np
import unittest

from orbita.geometry.ground_station import(
    GroundStation,
    geographic_to_ecef
)


class TestGroundStation(unittest.TestCase):

    def test_valid_ground_station(self):
        """Valid coordinates are accepted"""

        gs = GroundStation(
            latitude_rad=np.deg2rad(59.33),
            longitude_rad=np.deg2rad(18.05),
            altitude_km=-0.1
        )

        self.assertAlmostEqual(
            gs.latitude_rad,
            np.deg2rad(59.33),
            delta=1e-10
        )

        self.assertAlmostEqual(
            gs.longitude_rad,
            np.deg2rad(18.05),
            delta=1e-10
        )

        self.assertAlmostEqual(
            gs.altitude_km,
            -0.1,
            delta=1e-10
        )


    def test_geographic_to_ecef_equator(self):
        """Verify ECEF coordinates at equator and prime meridian"""

        station = GroundStation(
            latitude_rad=0.0,
            longitude_rad=0.0,
            altitude_km=0.0
        )

        x, y, z = geographic_to_ecef(station)

        self.assertAlmostEqual(x, 6371, delta=1e-6)
        self.assertAlmostEqual(y, 0, delta=1e-6)
        self.assertAlmostEqual(z, 0, delta=1e-6)


    def test_geographic_to_ecef_longitude(self):
        """Verify ECEF coordinates at 90 degress east longitude"""

        station = GroundStation(
            latitude_rad=0.0,
            longitude_rad=np.deg2rad(90),
            altitude_km=0.0
        )

        x, y, z = geographic_to_ecef(station)

        self.assertAlmostEqual(x, 0, delta=1e-6)
        self.assertAlmostEqual(y, 6371, delta=1e-6)
        self.assertAlmostEqual(z, 0, delta=1e-6)
