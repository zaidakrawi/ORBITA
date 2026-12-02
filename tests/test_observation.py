import numpy as np
import unittest

from orbita.orbit.propagator import PositionVector
from orbita.geometry.observation import (
    slant_range,
    elevation_angle,
    is_visible,
    azimuth_angle
)
from orbita.geometry.ground_station import GroundStation



class TestObservation(unittest.TestCase):

    def test_slant_range_overhead(self):
        """For an overhead satellite, slant range should equal to altitude"""
        satellite = PositionVector(
            x_km=6871,
            y_km=0,
            z_km=0,
            frame="ECI"
        )

        ground = (6371, 0, 0)

        d = slant_range(satellite_eci=satellite, ground_eci=ground)

        self.assertAlmostEqual(d, 500, delta=1e-6)


    def test_elevation_overhead(self):
        """Overhead satellite must have 90 degree elevation"""

        satellite = PositionVector(
            x_km=6871,
            y_km=0,
            z_km=0,
            frame="ECI"
        )

        ground = (6371, 0, 0)

        elevation = elevation_angle(satellite, ground)

        self.assertAlmostEqual(elevation, np.pi/2, delta=1e-10)

    
    def test_elevation_horizon(self):
        """Satellite at horizon must have 0 degree elevation"""
        satellite = PositionVector(
            x_km=6371,
            y_km=500,
            z_km=0,
            frame="ECI"
        )

        ground = (6371, 0, 0)

        elevation = elevation_angle(satellite, ground)

        self.assertAlmostEqual(elevation, 0, delta=1e-10)


    def test_satellite_visibility(self):
        """Verify satellite visibility above/below geometric horizon"""
        visible_satellite = PositionVector(
            x_km=6871,
            y_km=0,
            z_km=0,
            frame="ECI"
        )

        hidden_satellite = PositionVector(
            x_km=-6871,         #opposite side of Earth
            y_km=0,
            z_km=0,
            frame="ECI"
        )

        ground_station = (6371, 0, 0)

        self.assertTrue(is_visible(visible_satellite, ground_station))
        self.assertFalse(is_visible(hidden_satellite, ground_station))


    def test_visibility_with_elevation_mask(self):
        """Verify visibility given a minimum elevation angle"""
        satellite = PositionVector(x_km=6471, y_km=1000, z_km=0, frame="ECI")
        
        ground = (6371, 0, 0)

        self.assertTrue(is_visible(satellite, ground))
        self.assertFalse(is_visible(satellite, ground, np.deg2rad(10)))


    def test_azimuth_east(self):
        """Satellite due east must have azimuth of 90 degrees"""
        station = GroundStation(0, 0, 0)

        satellite = PositionVector(6371, 1000, 0, frame="ECI")

        azimuth = azimuth_angle(satellite, station, elapsed_time_s=0)

        self.assertAlmostEqual(azimuth, np.pi/2, delta=1e-10)


    def test_azimuth_north(self):
        """Satellite due north must have azimuth of 0 degrees"""
        station = GroundStation(0, 0, 0)

        satellite = PositionVector(6371, 0, 1000, frame="ECI")

        azimuth = azimuth_angle(satellite, station, elapsed_time_s=0)

        self.assertAlmostEqual(azimuth, 0, delta=1e-10)

    
    def test_azimuth_zenith(self):
        """Azimuth must be undefined for a satellite directly overhead"""
        satellite = PositionVector(6871, 0, 0, frame="ECI")
        station = GroundStation(0, 0, 0)

        with self.assertRaises(ValueError):
            azimuth_angle(satellite, station, elapsed_time_s=0)
