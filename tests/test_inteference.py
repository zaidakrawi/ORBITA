import numpy as np
import unittest

from orbita.orbit.propagator import (
    OrbitalElements,
    propagate_position
)

from orbita.geometry.ground_station import (
    GroundStation,
    geographic_to_ecef,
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


class TestInterference(unittest.TestCase):

    def test_overhead_interference(self):
        """Validate I/N for an overhead satellite"""

        orbit = OrbitalElements(
            semi_major_axis=6871,
            eccentricity=0,
            inclination_rad=0,
            raan_rad=0,
            arg_periapsis_rad=0,
            mean_anomaly_rad=0
        )

        station = GroundStation(0, 0, 0)

        #### RF parameter setup
        f = 1e9
        P_t = 0         #satellite transmit power dBW
        G_t = 0         #satellite transmit antenna gain dBi
        G_r = 0         #ground receiver antenna gain dBi

        noise_temp = 290
        noise_BW = 1e6

        t = 0

        position_sat_eci = propagate_position(orbit, t)
        position_g_ecef = geographic_to_ecef(station)
        position_g_eci = ecef_to_eci(position_g_ecef, t)

        d_m = 1000*slant_range(position_sat_eci, position_g_eci)

        fspl = free_space_path_loss(f, d_m)

        P_int = received_power_dbw(P_t, G_t, G_r, fspl)

        noise_dbw = thermal_noise_dbw(noise_temp, noise_BW)

        inr = interference_to_noise_db(P_int, noise_dbw)

        self.assertAlmostEqual(inr, -2.45199611437, delta=1e-3)
        

    def test_interference_over_time(self):
        """Verify interference decreases and visibility changes over time"""
        orbit = OrbitalElements(
            semi_major_axis=6871,
            eccentricity=0,
            inclination_rad=0,
            raan_rad=0,
            arg_periapsis_rad=0,
            mean_anomaly_rad=0
        )

        station = GroundStation(0, 0, 0)

        #### RF parameter setup
        f = 1e9
        P_t = 0         #satellite transmit power dBW
        G_t = 0         #satellite transmit antenna gain dBi
        G_r = 0         #ground receiver antenna gain dBi

        noise_temp = 290
        noise_BW = 1e6

        ### For t=0
        t = 0

        position_sat_eci = propagate_position(orbit, t)
        position_g_ecef = geographic_to_ecef(station)
        position_g_eci = ecef_to_eci(position_g_ecef, t)

        d_m = 1000*slant_range(position_sat_eci, position_g_eci)

        fspl = free_space_path_loss(f, d_m)

        P_int = received_power_dbw(P_t, G_t, G_r, fspl)

        noise_dbw = thermal_noise_dbw(noise_temp, noise_BW)

        inr = interference_to_noise_db(P_int, noise_dbw)

        ### For t=120
        t = 120

        position_sat_eci = propagate_position(orbit, t)
        position_g_eci = ecef_to_eci(position_g_ecef, t)

        d_m = 1000*slant_range(position_sat_eci, position_g_eci)

        fspl = free_space_path_loss(f, d_m)

        P_int = received_power_dbw(P_t, G_t, G_r, fspl)

        inr_120 = interference_to_noise_db(P_int, noise_dbw)


        self.assertLess(inr_120, inr)

        ### For t=600 sat should not be visible
        t = 600

        position_sat_eci = propagate_position(orbit, t)
        position_g_eci = ecef_to_eci(position_g_ecef, t)

        self.assertFalse(is_visible(position_sat_eci, position_g_eci))