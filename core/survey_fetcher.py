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
Survey data fetcher for optical/IR background images.

Uses direct HTTP requests to SkyView for faster downloads with disk caching.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs import WCS
from astropy.io import fits
import astropy.units as u
from typing import Optional, Tuple, Dict, List, Callable
from dataclasses import dataclass
import tempfile
import os
import hashlib
import urllib.request
import urllib.parse
import io
import gzip
import threading
from pathlib import Path
import warnings
import time


@dataclass
class SurveyImage:
    """Container for survey image data."""
    data: np.ndarray
    wcs: WCS
    header: fits.Header
    survey: str
    band: str


@dataclass  
class ColorCompositeData:
    """Container for multi-band data for color composite."""
    red: np.ndarray
    green: np.ndarray
    blue: np.ndarray
    wcs: WCS
    survey: str
    bands: Tuple[str, str, str]


class SurveyFetcher:
    """Fetch optical/IR survey data for background images using direct HTTP."""
    
    # SkyView base URL
    SKYVIEW_URL = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"
    
    # Survey configurations with SkyView survey names
    SURVEY_CONFIGS = {
        'SDSS': {
            'bands': {'g': 'SDSSg', 'r': 'SDSSr', 'i': 'SDSSi', 'u': 'SDSSu', 'z': 'SDSSz'},
            'rgb_bands': ('i', 'r', 'g'),
            'description': 'Sloan Digital Sky Survey (optical)'
        },
        '2MASS': {
            'bands': {'J': '2MASS-J', 'H': '2MASS-H', 'K': '2MASS-K'},
            'rgb_bands': ('K', 'H', 'J'),
            'description': 'Two Micron All Sky Survey (near-IR, full-sky)'
        },
        'PanSTARRS': {
            'bands': {'g': 'PS1-g', 'r': 'PS1-r', 'i': 'PS1-i', 'z': 'PS1-z', 'y': 'PS1-y'},
            'rgb_bands': ('i', 'r', 'g'),
            'description': 'Pan-STARRS1 (optical, 3π survey)'
        },
        'DSS': {
            'bands': {'DSS1': 'DSS', 'DSS2-R': 'DSS2 Red', 'DSS2-B': 'DSS2 Blue', 'DSS2-IR': 'DSS2 IR'},
            'rgb_bands': ('DSS2-R', 'DSS1', 'DSS1'),  # Use DSS1 twice for missing B
            'description': 'Digitized Sky Survey (optical, full-sky)'
        },
        'DSS2': {
            'bands': {'R': 'DSS2 Red', 'B': 'DSS2 Blue', 'IR': 'DSS2 IR'},
            'rgb_bands': ('IR', 'R', 'B'),
            'description': 'DSS2 color composite'
        },
        'WISE': {
            'bands': {'W1': 'WISE 3.4', 'W2': 'WISE 4.6', 'W3': 'WISE 12', 'W4': 'WISE 22'},
            'rgb_bands': ('W3', 'W2', 'W1'),
            'description': 'Wide-field Infrared Survey Explorer (mid-IR, full-sky)'
        }
    }
    
    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize SurveyFetcher with optional persistent cache directory.
        
        Parameters
        ----------
        cache_dir : str, optional
            Directory for caching downloaded images. If None, uses ~/.cache/radio_overlay
        """
        if cache_dir is None:
            cache_dir = os.path.expanduser("~/.cache/radio_overlay")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: Dict[str, SurveyImage] = {}
        self._cancel_flag = threading.Event()
        self._progress_callback: Optional[Callable[[str, int, int], None]] = None
    
    @classmethod
    def get_available_surveys(cls) -> List[str]:
        """Return list of available surveys."""
        return list(cls.SURVEY_CONFIGS.keys())
    
    @classmethod
    def get_survey_info(cls, survey: str) -> Dict:
        """Get information about a survey."""
        return cls.SURVEY_CONFIGS.get(survey, {})
    
    def set_progress_callback(self, callback: Optional[Callable[[str, int, int], None]]):
        """Set callback for progress updates: callback(message, current, total)."""
        self._progress_callback = callback
    
    def cancel(self):
        """Cancel any ongoing fetch operation."""
        self._cancel_flag.set()
    
    def reset_cancel(self):
        """Reset cancel flag for new operations."""
        self._cancel_flag.clear()
    
    def _get_cache_key(self, center: SkyCoord, fov: Tuple[float, float], 
                       survey: str, band: str, pixels: Tuple[int, int]) -> str:
        """Generate cache key for disk caching."""
        key_str = f"{survey}_{band}_{center.ra.deg:.4f}_{center.dec.deg:.4f}_{fov[0]:.4f}_{fov[1]:.4f}_{pixels[0]}x{pixels[1]}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get disk cache file path."""
        return self.cache_dir / f"{cache_key}.fits"
    
    def _load_from_disk_cache(self, cache_key: str, survey: str, band: str) -> Optional[SurveyImage]:
        """Load image from disk cache if available."""
        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            try:
                with fits.open(cache_path) as hdul:
                    data = np.squeeze(hdul[0].data).astype(np.float64)
                    header = hdul[0].header
                    try:
                        wcs = WCS(header, naxis=2)
                    except Exception:
                        wcs = WCS(naxis=2)  # Fallback
                    return SurveyImage(
                        data=np.nan_to_num(data, nan=0.0),
                        wcs=wcs,
                        header=header,
                        survey=survey,
                        band=band
                    )
            except Exception:
                cache_path.unlink(missing_ok=True)
        return None
    
    def _save_to_disk_cache(self, cache_key: str, fits_data: bytes):
        """Save FITS data to disk cache."""
        cache_path = self._get_cache_path(cache_key)
        try:
            cache_path.write_bytes(fits_data)
        except Exception:
            pass  # Ignore cache write errors
    
    def _fetch_from_skyview_direct(
        self,
        center: SkyCoord,
        fov: Tuple[float, float],
        skyview_survey: str,
        pixels: Tuple[int, int],
        timeout: int = 60
    ) -> bytes:
        """
        Fetch FITS data directly from SkyView using HTTP.
        Much faster than astroquery.
        """
        # Build request parameters
        params = {
            'Position': f"{center.ra.deg},{center.dec.deg}",
            'Survey': skyview_survey,
            'Size': f"{fov[0]},{fov[1]}",
            'Pixels': f"{pixels[0]},{pixels[1]}",
            'Coordinates': 'J2000',
            'Return': 'FITS',
            'Sampler': 'LI',  # Linear interpolation (fastest)
            'projection': 'Tan'
        }
        
        url = f"{self.SKYVIEW_URL}?{urllib.parse.urlencode(params)}"
        
        # Create request with timeout
        request = urllib.request.Request(
            url,
            headers={'User-Agent': 'RadioOpticalOverlay/1.0'}
        )
        
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get('Content-Type', '')
                data = response.read()
                
                # Check if cancelled
                if self._cancel_flag.is_set():
                    raise RuntimeError("Download cancelled")
                
                # Handle gzip compression
                if data[:2] == b'\x1f\x8b':
                    data = gzip.decompress(data)
                
                # Check for error response (HTML instead of FITS)
                if b'<html' in data[:1000].lower() or b'<!doctype' in data[:1000].lower():
                    raise RuntimeError(f"No data available for {skyview_survey} at this location")
                
                return data
        except urllib.error.URLError as e:
            raise RuntimeError(f"Network error fetching {skyview_survey}: {e}")
        except TimeoutError:
            raise RuntimeError(f"Timeout fetching {skyview_survey}")
    
    def fetch_band(
        self,
        center: SkyCoord,
        fov: Tuple[float, float],
        survey: str,
        band: str,
        pixels: Tuple[int, int] = (512, 512),
        timeout: int = 60
    ) -> SurveyImage:
        """
        Fetch a single band from a survey.
        
        Parameters
        ----------
        center : SkyCoord
            Center coordinates
        fov : Tuple[float, float]
            Field of view in degrees (width, height)
        survey : str
            Survey name (e.g., 'SDSS', '2MASS', 'PanSTARRS')
        band : str
            Band name (e.g., 'g', 'r', 'i' for SDSS)
        pixels : Tuple[int, int]
            Output image size in pixels
        timeout : int
            Timeout in seconds for the request
            
        Returns
        -------
        SurveyImage
            Image data with WCS
        """
        # Check for cancellation
        if self._cancel_flag.is_set():
            raise RuntimeError("Operation cancelled")
        
        config = self.SURVEY_CONFIGS.get(survey)
        if not config:
            raise ValueError(f"Unknown survey: {survey}. Available: {list(self.SURVEY_CONFIGS.keys())}")
        
        skyview_survey = config['bands'].get(band)
        if not skyview_survey:
            raise ValueError(f"Unknown band '{band}' for {survey}. Available: {list(config['bands'].keys())}")
        
        # Generate cache key
        cache_key = self._get_cache_key(center, fov, survey, band, pixels)
        
        # Check memory cache first
        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]
        
        # Check disk cache
        cached = self._load_from_disk_cache(cache_key, survey, band)
        if cached is not None:
            self._memory_cache[cache_key] = cached
            return cached
        
        # Fetch from SkyView
        fits_bytes = self._fetch_from_skyview_direct(center, fov, skyview_survey, pixels, timeout)
        
        # Save to disk cache
        self._save_to_disk_cache(cache_key, fits_bytes)
        
        # Parse FITS
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with fits.open(io.BytesIO(fits_bytes)) as hdul:
                data = hdul[0].data
                if data is None:
                    raise RuntimeError(f"No data in FITS response for {survey} {band}")
                
                # Squeeze extra dimensions (some surveys return 3D/4D)
                data = np.squeeze(data).astype(np.float64)
                
                # Check if we got valid 2D data (not a placeholder 1D array)
                if data.ndim < 2:
                    raise RuntimeError(f"No valid image data for {survey} {band} at this location (survey may not cover this area)")
                
                header = hdul[0].header.copy()
                
                # Create 2D WCS
                try:
                    naxis = header.get('NAXIS', 2)
                    if naxis >= 2:
                        wcs = WCS(header, naxis=2)
                    else:
                        raise ValueError("Need 2D WCS")
                except Exception:
                    # Create WCS from header or center coords
                    wcs = WCS(naxis=2)
                    wcs.wcs.crpix = [header.get('CRPIX1', data.shape[1]/2), 
                                     header.get('CRPIX2', data.shape[0]/2)]
                    wcs.wcs.cdelt = [header.get('CDELT1', -fov[0]/data.shape[1]), 
                                     header.get('CDELT2', fov[1]/data.shape[0])]
                    wcs.wcs.crval = [header.get('CRVAL1', center.ra.deg), 
                                     header.get('CRVAL2', center.dec.deg)]
                    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        
        result = SurveyImage(
            data=np.nan_to_num(data, nan=0.0),
            wcs=wcs,
            header=header,
            survey=survey,
            band=band
        )
        
        self._memory_cache[cache_key] = result
        return result
    
    def fetch_rgb_bands(
        self,
        center: SkyCoord,
        fov: Tuple[float, float],
        survey: str,
        pixels: Tuple[int, int] = (512, 512),
        bands: Optional[Tuple[str, str, str]] = None,
        timeout: int = 60
    ) -> ColorCompositeData:
        """
        Fetch RGB bands for color composite creation.
        
        Parameters
        ----------
        center : SkyCoord
            Center coordinates
        fov : Tuple[float, float]
            Field of view in degrees
        survey : str
            Survey name
        pixels : Tuple[int, int]
            Output image size
        bands : Optional[Tuple[str, str, str]]
            Custom band mapping (red, green, blue). If None, use defaults.
        timeout : int
            Timeout in seconds for each band fetch
            
        Returns
        -------
        ColorCompositeData
            RGB data for composite creation
        """
        config = self.SURVEY_CONFIGS.get(survey)
        if not config:
            raise ValueError(f"Unknown survey: {survey}")
        
        if bands is None:
            bands = config['rgb_bands']
        
        results = {}
        band_names = {'red': bands[0], 'green': bands[1], 'blue': bands[2]}
        
        # Fetch bands sequentially for better progress reporting and cancellation
        for i, (key, band) in enumerate(band_names.items()):
            if self._cancel_flag.is_set():
                raise RuntimeError("Operation cancelled")
            
            if self._progress_callback:
                self._progress_callback(f"Fetching {survey} {band} band...", i, 3)
            
            try:
                results[key] = self.fetch_band(center, fov, survey, band, pixels, timeout)
            except Exception as e:
                raise RuntimeError(f"Error fetching {key} ({band}) band from {survey}: {e}")
        
        if self._progress_callback:
            self._progress_callback("Processing image...", 3, 3)
        
        return ColorCompositeData(
            red=results['red'].data,
            green=results['green'].data,
            blue=results['blue'].data,
            wcs=results['red'].wcs,
            survey=survey,
            bands=bands
        )
    
    def fetch_with_fallback(
        self,
        center: SkyCoord,
        fov: Tuple[float, float],
        preferred_surveys: List[str] = None,
        pixels: Tuple[int, int] = (512, 512),
        timeout: int = 60
    ) -> ColorCompositeData:
        """
        Fetch RGB data with fallback to alternative surveys.
        
        Tries preferred surveys in order, falling back if data unavailable.
        """
        if preferred_surveys is None:
            preferred_surveys = ['DSS', 'SDSS', 'PanSTARRS', '2MASS']
        
        last_error = None
        for survey in preferred_surveys:
            if self._cancel_flag.is_set():
                raise RuntimeError("Operation cancelled")
            try:
                return self.fetch_rgb_bands(center, fov, survey, pixels, timeout=timeout)
            except Exception as e:
                last_error = e
                continue
        
        raise RuntimeError(f"Failed to fetch data from any survey. Last error: {last_error}")
    
    def clear_cache(self):
        """Clear the memory cache."""
        self._memory_cache.clear()
    
    def clear_disk_cache(self):
        """Clear all cached files from disk."""
        for f in self.cache_dir.glob("*.fits"):
            f.unlink(missing_ok=True)
        self._memory_cache.clear()
    
    def get_cache_size(self) -> int:
        """Get total size of disk cache in bytes."""
        return sum(f.stat().st_size for f in self.cache_dir.glob("*.fits"))
