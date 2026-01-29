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
FITS file handler for radio astronomy images.

Handles loading FITS files, extracting WCS information, and managing
radio image data with proper coordinate systems.

Supports 2D, 3D (RA, Dec, Freq/Stokes), and 4D (RA, Dec, Freq, Stokes) 
radio continuum images commonly produced by interferometers.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from dataclasses import dataclass
from typing import Optional, Tuple
import warnings
import re


@dataclass
class RadioImageData:
    """Container for radio image data and metadata."""
    data: np.ndarray
    wcs: WCS
    header: fits.Header
    center_coord: SkyCoord
    fov_deg: Tuple[float, float]
    beam_major: Optional[float] = None  # arcsec
    beam_minor: Optional[float] = None  # arcsec
    beam_pa: Optional[float] = None     # degrees
    rms: Optional[float] = None
    unit: str = "Jy/beam"
    filename: str = ""
    frequency: Optional[float] = None   # Hz
    stokes: Optional[str] = None        # Stokes parameter (I, Q, U, V)


class FITSHandler:
    """Handle FITS file I/O and WCS operations for radio images."""
    
    def __init__(self):
        self.current_image: Optional[RadioImageData] = None
    
    def load_fits(self, filepath: str) -> RadioImageData:
        """
        Load a FITS file and extract radio image data.
        
        Handles 2D, 3D, and 4D FITS cubes commonly used in radio astronomy.
        For 4D cubes (RA, Dec, Freq, Stokes), extracts the first frequency
        and Stokes channel.
        
        Parameters
        ----------
        filepath : str
            Path to the FITS file
            
        Returns
        -------
        RadioImageData
            Container with image data and metadata
        """
        with fits.open(filepath) as hdul:
            # Find the image HDU (usually primary or first image extension)
            image_hdu = None
            for hdu in hdul:
                if hdu.data is not None and len(hdu.data.shape) >= 2:
                    image_hdu = hdu
                    break
            
            if image_hdu is None:
                raise ValueError(f"No image data found in {filepath}")
            
            header = image_hdu.header.copy()
            data = image_hdu.data.copy()
        
        # Store original dimensionality info
        original_shape = data.shape
        original_ndim = data.ndim
        
        # Extract frequency and Stokes info before collapsing
        frequency = self._extract_frequency(header, original_ndim)
        stokes = self._extract_stokes(header, original_ndim)
        
        # Handle multi-dimensional data (e.g., freq, stokes axes)
        # Radio FITS cubes are typically ordered as (Stokes, Freq, Dec, RA)
        data, header_2d = self._squeeze_to_2d(data, header)
        
        # Extract WCS (2D celestial only)
        wcs = self._extract_celestial_wcs(header)
        
        # Calculate center and FOV
        center_coord, fov_deg = self._calculate_fov(wcs, data.shape)
        
        # Extract beam information
        beam_major, beam_minor, beam_pa = self._extract_beam_info(header)
        
        # Estimate RMS from image corners
        rms = self._estimate_rms(data)
        
        # Get units
        unit = header.get('BUNIT', 'Jy/beam')
        
        self.current_image = RadioImageData(
            data=data,
            wcs=wcs,
            header=header,
            center_coord=center_coord,
            fov_deg=fov_deg,
            beam_major=beam_major,
            beam_minor=beam_minor,
            beam_pa=beam_pa,
            rms=rms,
            unit=unit,
            filename=filepath,
            frequency=frequency,
            stokes=stokes
        )
        
        return self.current_image
    
    def _squeeze_to_2d(self, data: np.ndarray, header: fits.Header) -> Tuple[np.ndarray, fits.Header]:
        """
        Reduce data to 2D by collapsing extra dimensions.
        
        For radio continuum images, extra dimensions (Freq, Stokes) typically
        have length 1 and can be safely squeezed. For cubes with multiple
        channels, takes the first slice.
        
        Parameters
        ----------
        data : np.ndarray
            Input data array (can be 2D, 3D, or 4D)
        header : fits.Header
            FITS header
            
        Returns
        -------
        Tuple[np.ndarray, fits.Header]
            2D data array and updated header
        """
        if data.ndim == 2:
            return np.nan_to_num(data.astype(np.float64), nan=0.0), header
        
        # For 3D and 4D arrays, we need to extract the 2D image
        # Radio FITS convention: (Stokes, Freq, Dec, RA) or (Freq, Dec, RA)
        original_shape = data.shape
        
        # First, try numpy squeeze to remove dimensions of length 1
        squeezed = np.squeeze(data)
        
        if squeezed.ndim == 2:
            return np.nan_to_num(squeezed.astype(np.float64), nan=0.0), header
        
        # If still > 2D, take first slice along extra dimensions
        while squeezed.ndim > 2:
            squeezed = squeezed[0]
        
        # Ensure float64 and handle NaN
        result = np.nan_to_num(squeezed.astype(np.float64), nan=0.0)
        
        return result, header
    
    def _extract_frequency(self, header: fits.Header, ndim: int) -> Optional[float]:
        """Extract frequency from header."""
        # Try RESTFRQ first (rest frequency)
        freq = header.get('RESTFRQ') or header.get('RESTFREQ')
        if freq:
            return float(freq)
        
        # Try CRVAL for frequency axis
        for i in range(1, ndim + 1):
            ctype = header.get(f'CTYPE{i}', '')
            if 'FREQ' in ctype.upper():
                return float(header.get(f'CRVAL{i}', 0))
        
        return None
    
    def _extract_stokes(self, header: fits.Header, ndim: int) -> Optional[str]:
        """Extract Stokes parameter from header."""
        stokes_map = {1: 'I', 2: 'Q', 3: 'U', 4: 'V', 
                      -1: 'RR', -2: 'LL', -3: 'RL', -4: 'LR'}
        
        for i in range(1, ndim + 1):
            ctype = header.get(f'CTYPE{i}', '')
            if 'STOKES' in ctype.upper():
                crval = int(header.get(f'CRVAL{i}', 1))
                return stokes_map.get(crval, 'I')
        
        return 'I'  # Default to Stokes I
    
    def _extract_celestial_wcs(self, header: fits.Header) -> WCS:
        """Extract 2D celestial WCS from header."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            wcs = WCS(header, naxis=2)
        
        # Validate WCS
        if not wcs.has_celestial:
            raise ValueError("FITS file does not contain valid celestial WCS")
        
        return wcs
    
    def _calculate_fov(self, wcs: WCS, shape: Tuple[int, int]) -> Tuple[SkyCoord, Tuple[float, float]]:
        """Calculate center coordinates and field of view."""
        ny, nx = shape
        
        # Center pixel
        center_sky = wcs.pixel_to_world(nx/2, ny/2)
        
        # Get pixel scale - handle both Quantity and plain float returns
        try:
            pixel_scales = wcs.proj_plane_pixel_scales()
            # Convert to plain floats if they are Quantity objects
            if hasattr(pixel_scales[0], 'value'):
                pixel_scale_x = float(pixel_scales[0].value)
                pixel_scale_y = float(pixel_scales[1].value)
            else:
                pixel_scale_x = float(pixel_scales[0])
                pixel_scale_y = float(pixel_scales[1])
        except Exception:
            # Fallback: calculate from CDELT or CD matrix
            cdelt1 = abs(float(wcs.wcs.cdelt[0])) if wcs.wcs.cdelt[0] != 0 else 0.001
            cdelt2 = abs(float(wcs.wcs.cdelt[1])) if wcs.wcs.cdelt[1] != 0 else 0.001
            pixel_scale_x = cdelt1
            pixel_scale_y = cdelt2
        
        # Calculate FOV in degrees
        fov_x = nx * pixel_scale_x
        fov_y = ny * pixel_scale_y
        
        return center_sky, (float(fov_x), float(fov_y))
    
    def _extract_beam_info(self, header: fits.Header) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """Extract beam parameters from header."""
        # Try standard keywords
        bmaj = header.get('BMAJ')
        bmin = header.get('BMIN')
        bpa = header.get('BPA', 0.0)
        
        if bmaj is not None:
            # Convert from degrees to arcsec
            bmaj = bmaj * 3600
            bmin = bmin * 3600 if bmin else bmaj
            return bmaj, bmin, bpa
        
        # Try AIPS-style history keywords
        for key in header.keys():
            if 'HISTORY' in key or 'COMMENT' in key:
                val = str(header[key])
                if 'BMAJ' in val.upper():
                    # Parse AIPS-style beam info
                    pass
        
        return None, None, None
    
    def _estimate_rms(self, data: np.ndarray, corner_fraction: float = 0.1) -> float:
        """Estimate RMS noise from image corners."""
        ny, nx = data.shape
        cx = int(nx * corner_fraction)
        cy = int(ny * corner_fraction)
        
        # Collect corner pixels
        corners = np.concatenate([
            data[:cy, :cx].ravel(),
            data[:cy, -cx:].ravel(),
            data[-cy:, :cx].ravel(),
            data[-cy:, -cx:].ravel()
        ])
        
        # Use median absolute deviation for robust RMS
        median = np.median(corners)
        mad = np.median(np.abs(corners - median))
        rms = mad * 1.4826  # Convert MAD to std dev
        
        return float(rms)
    
    def get_pixel_coords(self, ra: float, dec: float) -> Tuple[float, float]:
        """Convert RA/Dec to pixel coordinates."""
        if self.current_image is None:
            raise ValueError("No image loaded")
        
        coord = SkyCoord(ra=ra*u.deg, dec=dec*u.deg)
        x, y = self.current_image.wcs.world_to_pixel(coord)
        return float(x), float(y)
    
    def get_sky_coords(self, x: float, y: float) -> SkyCoord:
        """Convert pixel coordinates to RA/Dec."""
        if self.current_image is None:
            raise ValueError("No image loaded")
        
        return self.current_image.wcs.pixel_to_world(x, y)
    
    def get_value_at_pixel(self, x: int, y: int) -> float:
        """Get image value at pixel coordinates."""
        if self.current_image is None:
            raise ValueError("No image loaded")
        
        ny, nx = self.current_image.data.shape
        if 0 <= x < nx and 0 <= y < ny:
            return float(self.current_image.data[y, x])
        return np.nan
    
    def create_output_header(self, wcs: WCS, shape: Tuple[int, int]) -> fits.Header:
        """Create a FITS header for export with WCS information."""
        header = wcs.to_header()
        header['NAXIS'] = 2
        header['NAXIS1'] = shape[1]
        header['NAXIS2'] = shape[0]
        
        if self.current_image:
            # Copy beam info if available
            if self.current_image.beam_major:
                header['BMAJ'] = self.current_image.beam_major / 3600
                header['BMIN'] = self.current_image.beam_minor / 3600
                header['BPA'] = self.current_image.beam_pa
            header['BUNIT'] = self.current_image.unit
        
        return header
