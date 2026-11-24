import numpy as np
import unittest


from orbita.geometry.frames import ecef_to_eci, EARTH_ROTATION_RATE


class TestFrames(unittest.TestCase):

    def test_ecef_to_eci_initial_alignment(self):
        """ECEF and ECI must be aligned at t=0"""

        position_ecef = (6371, 0, 0)

        position_eci = ecef_to_eci(position_ecef, elapsed_time_s=0)

        self.assertAlmostEqual(position_ecef[0], position_eci[0], delta=1e-6)
        self.assertAlmostEqual(position_ecef[1], position_eci[1], delta=1e-6)
        self.assertAlmostEqual(position_ecef[2], position_eci[2], delta=1e-6)


    def test_ecef_to_eci_quarter_rotation(self):
        """ECEF to ECI must rotate correctly by 90 degrees"""
        position = (6371, 0, 0)

        quarter_rotation_time = (np.pi/2) / EARTH_ROTATION_RATE

        position_eci = ecef_to_eci(position, quarter_rotation_time)

        self.assertAlmostEqual(position_eci[0], 0, delta=1e-6)
        self.assertAlmostEqual(position_eci[1], 6371, delta=1e-6)
        self.assertAlmostEqual(position_eci[2], 0, delta=1e-6)