# Radio-Optical Overlay
# Copyright (C) 2024 Yogesh Wadadekar
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Coordinate utilities for astronomical visualization.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from astropy.coordinates import SkyCoord, Angle
from astropy.wcs import WCS
import astropy.units as u
from typing import Tuple, Optional, List


class CoordinateHelper:
    """Helper class for coordinate transformations and formatting."""
    
    @staticmethod
    def format_ra(ra_deg: float, precision: int = 2) -> str:
        """
        Format RA in hours:minutes:seconds.
        
        Parameters
        ----------
        ra_deg : float
            Right Ascension in degrees
        precision : int
            Decimal places for seconds
            
        Returns
        -------
        str
            Formatted RA string
        """
        angle = Angle(ra_deg, unit=u.deg)
        return angle.to_string(unit=u.hour, sep=':', precision=precision)
    
    @staticmethod
    def format_dec(dec_deg: float, precision: int = 1) -> str:
        """
        Format Dec in degrees:arcmin:arcsec.
        
        Parameters
        ----------
        dec_deg : float
            Declination in degrees
        precision : int
            Decimal places for arcseconds
            
        Returns
        -------
        str
            Formatted Dec string
        """
        angle = Angle(dec_deg, unit=u.deg)
        return angle.to_string(unit=u.deg, sep=':', precision=precision, alwayssign=True)
    
    @staticmethod
    def format_coord(coord: SkyCoord) -> str:
        """Format SkyCoord as RA, Dec string."""
        ra_str = CoordinateHelper.format_ra(coord.ra.deg)
        dec_str = CoordinateHelper.format_dec(coord.dec.deg)
        return f"RA: {ra_str}  Dec: {dec_str}"
    
    @staticmethod
    def parse_coordinate(coord_str: str) -> SkyCoord:
        """
        Parse a coordinate string into SkyCoord.
        
        Accepts various formats:
        - "12:30:45.2 +45:20:30"
        - "12h30m45.2s +45d20m30s"
        - "187.688 45.342"
        
        Parameters
        ----------
        coord_str : str
            Coordinate string
            
        Returns
        -------
        SkyCoord
        """
        try:
            # Try space-separated
            parts = coord_str.strip().split()
            if len(parts) >= 2:
                ra_str = parts[0]
                dec_str = ' '.join(parts[1:])
                
                # Try sexagesimal
                if ':' in ra_str or 'h' in ra_str.lower():
                    return SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg))
                else:
                    # Decimal degrees
                    return SkyCoord(float(ra_str), float(dec_str), unit=u.deg)
            else:
                return SkyCoord(coord_str)
        except Exception as e:
            raise ValueError(f"Could not parse coordinate: {coord_str}") from e
    
    @staticmethod
    def calculate_angular_separation(
        coord1: SkyCoord,
        coord2: SkyCoord
    ) -> float:
        """Calculate angular separation in degrees."""
        return coord1.separation(coord2).deg
    
    @staticmethod
    def calculate_pixel_scale(wcs: WCS) -> Tuple[float, float]:
        """
        Calculate pixel scale from WCS.
        
        Returns
        -------
        Tuple[float, float]
            Pixel scale in arcsec/pixel (x, y)
        """
        scales = wcs.proj_plane_pixel_scales()
        return (scales[0] * 3600, scales[1] * 3600)
    
    @staticmethod
    def calculate_fov(wcs: WCS, shape: Tuple[int, int]) -> Tuple[float, float]:
        """
        Calculate field of view from WCS and image shape.
        
        Parameters
        ----------
        wcs : WCS
        shape : Tuple[int, int]
            Image shape (ny, nx)
            
        Returns
        -------
        Tuple[float, float]
            FOV in degrees (width, height)
        """
        ny, nx = shape
        scales = wcs.proj_plane_pixel_scales()
        return (nx * scales[0], ny * scales[1])
    
    @staticmethod
    def get_grid_spacing(fov_deg: float) -> float:
        """
        Calculate appropriate grid spacing for coordinate overlay.
        
        Parameters
        ----------
        fov_deg : float
            Field of view in degrees
            
        Returns
        -------
        float
            Recommended grid spacing in degrees
        """
        # Nice grid spacings in arcmin/arcsec
        spacings = [
            30/60,    # 30 arcmin
            15/60,    # 15 arcmin
            10/60,    # 10 arcmin
            5/60,     # 5 arcmin
            2/60,     # 2 arcmin
            1/60,     # 1 arcmin
            30/3600,  # 30 arcsec
            15/3600,  # 15 arcsec
            10/3600,  # 10 arcsec
            5/3600,   # 5 arcsec
        ]
        
        # Aim for 3-8 grid lines
        target_lines = 5
        optimal_spacing = fov_deg / target_lines
        
        # Find closest nice spacing
        return min(spacings, key=lambda x: abs(x - optimal_spacing))
    
    @staticmethod
    def generate_grid_lines(
        wcs: WCS,
        shape: Tuple[int, int],
        spacing: Optional[float] = None
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], List[float]]:
        """
        Generate coordinate grid lines for overlay.
        
        Parameters
        ----------
        wcs : WCS
        shape : Tuple[int, int]
            Image shape (ny, nx)
        spacing : float, optional
            Grid spacing in degrees. Auto-calculated if None.
            
        Returns
        -------
        Tuple containing:
            - List of RA grid lines (each as array of pixel coords)
            - List of Dec grid lines
            - List of RA values (degrees)
            - List of Dec values (degrees)
        """
        ny, nx = shape
        
        # Get corner coordinates
        corners = np.array([
            [0, 0],
            [nx-1, 0],
            [0, ny-1],
            [nx-1, ny-1]
        ])
        
        corner_coords = wcs.pixel_to_world(corners[:, 0], corners[:, 1])
        
        ra_min = min(corner_coords.ra.deg)
        ra_max = max(corner_coords.ra.deg)
        dec_min = min(corner_coords.dec.deg)
        dec_max = max(corner_coords.dec.deg)
        
        # Handle RA wrap-around
        if ra_max - ra_min > 180:
            ra_min, ra_max = ra_max - 360, ra_min
        
        fov = max(ra_max - ra_min, dec_max - dec_min)
        
        if spacing is None:
            spacing = CoordinateHelper.get_grid_spacing(fov)
        
        # Generate RA grid lines
        ra_start = np.floor(ra_min / spacing) * spacing
        ra_values = np.arange(ra_start, ra_max + spacing, spacing)
        
        ra_lines = []
        for ra in ra_values:
            dec_range = np.linspace(dec_min, dec_max, 100)
            ra_arr = np.full_like(dec_range, ra)
            coords = SkyCoord(ra=ra_arr*u.deg, dec=dec_range*u.deg)
            x, y = wcs.world_to_pixel(coords)
            ra_lines.append(np.column_stack([x, y]))
        
        # Generate Dec grid lines
        dec_start = np.floor(dec_min / spacing) * spacing
        dec_values = np.arange(dec_start, dec_max + spacing, spacing)
        
        dec_lines = []
        for dec in dec_values:
            ra_range = np.linspace(ra_min, ra_max, 100)
            dec_arr = np.full_like(ra_range, dec)
            coords = SkyCoord(ra=ra_range*u.deg, dec=dec_arr*u.deg)
            x, y = wcs.world_to_pixel(coords)
            dec_lines.append(np.column_stack([x, y]))
        
        return ra_lines, dec_lines, ra_values.tolist(), dec_values.tolist()
    
    @staticmethod
    def calculate_scalebar_size(fov_deg: float) -> float:
        """
        Calculate appropriate scalebar size in arcseconds.
        
        Parameters
        ----------
        fov_deg : float
            Field of view in degrees
            
        Returns
        -------
        float
            Recommended scalebar size in arcseconds
        """
        fov_arcsec = fov_deg * 3600
        
        # Nice scalebar sizes
        nice_sizes = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 1800, 3600]
        
        # Aim for scalebar to be ~10-20% of FOV
        target = fov_arcsec * 0.15
        
        return min(nice_sizes, key=lambda x: abs(x - target))
    
    @staticmethod
    def format_angular_size(arcsec: float) -> str:
        """
        Format angular size as human-readable string.
        
        Parameters
        ----------
        arcsec : float
            Size in arcseconds
            
        Returns
        -------
        str
            Formatted string (e.g., "30'", '45"', "1°")
        """
        if arcsec >= 3600:
            deg = arcsec / 3600
            if deg == int(deg):
                return f"{int(deg)}°"
            return f"{deg:.1f}°"
        elif arcsec >= 60:
            arcmin = arcsec / 60
            if arcmin == int(arcmin):
                return f"{int(arcmin)}'"
            return f"{arcmin:.1f}'"
        else:
            if arcsec == int(arcsec):
                return f'{int(arcsec)}"'
            return f'{arcsec:.1f}"'
