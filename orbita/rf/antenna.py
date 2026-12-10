import numpy as np
import matplotlib.pyplot as plt


def main_lobe_gain_dbi(
        off_axis_rad: float,
        peak_gain_dbi: float,
        beamwidth_rad: float
) -> float:
    """Calculate directional antenna gain using quadratic main-lobe approximation.
    Valid only within the half-power region (0 to HPBW/2).
    """
    if not np.isfinite(off_axis_rad) or off_axis_rad < 0:
        raise ValueError("Off-axis angle must be finite and nonnegative")
    
    if not np.isfinite(beamwidth_rad) or beamwidth_rad <= 0:
        raise ValueError("HPBW must be finite and strictly positive")

    return peak_gain_dbi - 12*(off_axis_rad/beamwidth_rad)**2
