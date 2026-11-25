"""
SCOPE: Relate a satellite's orbital position to an observer on Earth

Ground stations and observation geometry. The goal is a reusable observation geometry
and an example satellite pass. This module should include geometry functions that 
pass analytical/reference cases, example that produces physically sensible and reproducible visiblity
results.
"""

import numpy as np
from dataclasses import dataclass
import math


EARTH_RADIUS = 6371


@dataclass(frozen=True)
class GroundStation:
    """Ground station defined by gepgraphic coordinates"""

    latitude_rad: float
    longitude_rad: float
    altitude_km: float = 0.0

    def __post_init__(self):
        """Validate ground station coordinates"""

        if not math.isfinite(self.latitude_rad) or not -np.pi/2 <= self.latitude_rad <= np.pi/2:
            raise ValueError(
                "Latitude must be finite stay in the range [-pi/2, pi/2]"
            )
        
        if not math.isfinite(self.longitude_rad) or not -np.pi <= self.longitude_rad <= np.pi:
            raise ValueError(
                "Longitude must be finite and stay in the range [-pi, pi]"
            )
        
        if not math.isfinite(self.altitude_km):
            raise ValueError(
                "Ground station altitude must be finite"
            )
        

def geographic_to_ecef(station: GroundStation) -> tuple[float, float, float]:
    """Convert geographic coordinates to ECEF using spherical Earth"""
    
    r = EARTH_RADIUS + station.altitude_km

    x = r*np.cos(station.latitude_rad)*np.cos(station.longitude_rad)
    y = r*np.cos(station.latitude_rad)*np.sin(station.longitude_rad)
    z = r*np.sin(station.latitude_rad)

    return x, y, z
