"""
Basic RF calculations 
"""

import numpy as np


c = 299792458 #m/s
k_B = 1.380649e-23 #J/K


def wavelength(f_hz: float) -> float:
    """Calculate wavelength in meters from frequency in Hz"""
    if not np.isfinite(f_hz) or f_hz <= 0:
        raise ValueError("Frequency must be positive and finite")
    return c/f_hz


def free_space_path_loss(f_hz: float, d_m: float) -> float:
    """Calculate FSPL (propagation loss) in dB.
    
    Assume free-space propagation without atmospheric attenuation, rain losses etc.
    """
    if not np.isfinite(d_m) or d_m <= 0:
        raise ValueError("Distance must be positive and finite")
    
    wavelength_m = wavelength(f_hz)

    return 20*np.log10(4*np.pi*d_m/wavelength_m)


def received_power_dbw(
        transmit_power_dbw: float,
        transmit_gain_dbi: float,
        received_gain_dbi: float,
        path_loss_db: float
):
    """Calculate received power in dBW using basic link budget"""
    return transmit_power_dbw + transmit_gain_dbi + received_gain_dbi - path_loss_db


def thermal_noise(T_k:float, BW_hz: float) -> float:
    """Calculate receiver thermal noise power in watts.
    T_k is receiver system noise temp in kelvin, BW is receiver noise bandwidth in Hz.
    """
    if not np.isfinite(T_k) or T_k <= 0:
        raise ValueError("Noise temperature must be positive and finite")

    if not np.isfinite(BW_hz) or BW_hz <= 0:
        raise ValueError("Noise bandwidth must be positive and finite")
    
    return k_B*T_k*BW_hz