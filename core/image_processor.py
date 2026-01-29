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
Image processing for astronomical images.

Includes stretching algorithms, color compositing (Lupton method),
and WCS reprojection.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from scipy import ndimage
from astropy.visualization import (
    AsinhStretch, LogStretch, SqrtStretch, LinearStretch,
    HistEqStretch, PowerStretch, MinMaxInterval, ZScaleInterval,
    PercentileInterval, AsymmetricPercentileInterval
)
from astropy.wcs import WCS
from reproject import reproject_interp, reproject_adaptive
from typing import Tuple, Optional, Callable
from enum import Enum
from dataclasses import dataclass


class StretchType(Enum):
    """Available image stretch types."""
    LINEAR = "linear"
    LOG = "log"
    SQRT = "sqrt"
    ASINH = "asinh"
    POWER = "power"
    HISTEQ = "histogram"


class IntervalType(Enum):
    """Available interval types for scaling."""
    MINMAX = "minmax"
    ZSCALE = "zscale"
    PERCENTILE = "percentile"


@dataclass
class StretchParams:
    """Parameters for image stretching."""
    stretch_type: StretchType = StretchType.ASINH
    interval_type: IntervalType = IntervalType.PERCENTILE
    percentile_low: float = 0.5
    percentile_high: float = 99.5
    asinh_a: float = 0.1
    power_a: float = 2.0
    bias: float = 0.5
    contrast: float = 1.0


class ImageProcessor:
    """Process astronomical images for display."""
    
    def __init__(self):
        self.stretch_params = StretchParams()
    
    def stretch_image(
        self,
        data: np.ndarray,
        params: Optional[StretchParams] = None
    ) -> np.ndarray:
        """
        Apply stretch and interval to image data.
        
        Parameters
        ----------
        data : np.ndarray
            Input image data
        params : StretchParams, optional
            Stretch parameters
            
        Returns
        -------
        np.ndarray
            Stretched image normalized to [0, 1]
        """
        if params is None:
            params = self.stretch_params
        
        # Get interval
        interval = self._get_interval(params)
        vmin, vmax = interval.get_limits(data)
        
        # Normalize to interval
        normalized = (data - vmin) / (vmax - vmin + 1e-10)
        normalized = np.clip(normalized, 0, 1)
        
        # Apply stretch
        stretch = self._get_stretch(params)
        stretched = stretch(normalized)
        
        # Apply bias and contrast
        if params.bias != 0.5 or params.contrast != 1.0:
            stretched = self._apply_bias_contrast(stretched, params.bias, params.contrast)
        
        return np.clip(stretched, 0, 1)
    
    def _get_stretch(self, params: StretchParams):
        """Get stretch transform based on type."""
        if params.stretch_type == StretchType.LINEAR:
            return LinearStretch()
        elif params.stretch_type == StretchType.LOG:
            return LogStretch()
        elif params.stretch_type == StretchType.SQRT:
            return SqrtStretch()
        elif params.stretch_type == StretchType.ASINH:
            return AsinhStretch(a=params.asinh_a)
        elif params.stretch_type == StretchType.POWER:
            return PowerStretch(a=params.power_a)
        elif params.stretch_type == StretchType.HISTEQ:
            return HistEqStretch(None)  # Will be applied differently
        else:
            return LinearStretch()
    
    def _get_interval(self, params: StretchParams):
        """Get interval based on type."""
        if params.interval_type == IntervalType.MINMAX:
            return MinMaxInterval()
        elif params.interval_type == IntervalType.ZSCALE:
            return ZScaleInterval()
        elif params.interval_type == IntervalType.PERCENTILE:
            return AsymmetricPercentileInterval(
                params.percentile_low,
                params.percentile_high
            )
        else:
            return MinMaxInterval()
    
    def _apply_bias_contrast(
        self,
        data: np.ndarray,
        bias: float,
        contrast: float
    ) -> np.ndarray:
        """Apply bias and contrast adjustment."""
        result = (data - 0.5) * contrast + bias
        return result
    
    def create_lupton_rgb(
        self,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        stretch: float = 5.0,
        Q: float = 8.0,
        minimum: float = 0.0
    ) -> np.ndarray:
        """
        Create color composite using Lupton et al. (2004) algorithm.
        
        This produces aesthetically pleasing astronomical color images
        while preserving color information across a wide dynamic range.
        
        Parameters
        ----------
        r, g, b : np.ndarray
            Red, green, blue channel data
        stretch : float
            Linear stretch factor (softening parameter)
        Q : float
            Asinh softening parameter (higher = more stretch at faint end)
        minimum : float
            Minimum value (black level)
            
        Returns
        -------
        np.ndarray
            RGB image with shape (ny, nx, 3), values in [0, 1]
        """
        # Subtract minimum
        r = r - minimum
        g = g - minimum
        b = b - minimum
        
        # Compute intensity
        I = (r + g + b) / 3.0
        
        # Avoid division by zero
        I = np.maximum(I, 1e-10)
        
        # Lupton asinh stretch
        f_I = np.arcsinh(Q * I / stretch) / (Q * np.arcsinh(Q / stretch))
        
        # Scale each channel
        r_out = r * f_I / I
        g_out = g * f_I / I
        b_out = b * f_I / I
        
        # Stack and clip
        rgb = np.stack([r_out, g_out, b_out], axis=-1)
        rgb = np.clip(rgb, 0, 1)
        
        return rgb
    
    def create_simple_rgb(
        self,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        params: Optional[StretchParams] = None
    ) -> np.ndarray:
        """
        Create RGB composite with individual channel stretching.
        
        Parameters
        ----------
        r, g, b : np.ndarray
            Red, green, blue channel data
        params : StretchParams, optional
            Stretch parameters applied to each channel
            
        Returns
        -------
        np.ndarray
            RGB image with shape (ny, nx, 3)
        """
        r_stretched = self.stretch_image(r, params)
        g_stretched = self.stretch_image(g, params)
        b_stretched = self.stretch_image(b, params)
        
        return np.stack([r_stretched, g_stretched, b_stretched], axis=-1)
    
    def create_zscale_rgb(
        self,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        contrast: float = 0.25,
        stretch_type: str = 'asinh',
        asinh_a: float = 0.02,
        black_point_sigma: float = 1.0
    ) -> np.ndarray:
        """
        Create RGB composite using zscale for each channel with background subtraction.
        
        Better contrast than Lupton for most survey data.
        
        Parameters
        ----------
        r, g, b : np.ndarray
            Red, green, blue channel data
        contrast : float
            ZScale contrast parameter (lower = more contrast)
        stretch_type : str
            'linear', 'asinh', 'sqrt', 'log'
        asinh_a : float
            Asinh stretch parameter (smaller = more aggressive)
        black_point_sigma : float
            Set black point at median - black_point_sigma * std
            
        Returns
        -------
        np.ndarray
            RGB image with shape (ny, nx, 3), values in [0, 1]
        """
        from astropy.visualization import ZScaleInterval
        
        def process_channel(data):
            # Use ZScale to find good limits
            interval = ZScaleInterval(contrast=contrast)
            vmin, vmax = interval.get_limits(data)
            
            # Subtract background (set black point slightly below median)
            median = np.nanmedian(data)
            std = np.nanstd(data)
            black_point = median - black_point_sigma * std
            
            # Use black_point or vmin, whichever is lower
            vmin = min(vmin, black_point)
            
            # Normalize
            normalized = (data - vmin) / (vmax - vmin + 1e-10)
            normalized = np.clip(normalized, 0, 1)
            
            # Apply stretch
            if stretch_type == 'asinh':
                stretched = np.arcsinh(normalized / asinh_a) / np.arcsinh(1 / asinh_a)
            elif stretch_type == 'sqrt':
                stretched = np.sqrt(normalized)
            elif stretch_type == 'log':
                stretched = np.log10(1 + normalized * 9) / np.log10(10)
            else:
                stretched = normalized
            
            return np.clip(stretched, 0, 1)
        
        r_out = process_channel(r)
        g_out = process_channel(g)
        b_out = process_channel(b)
        
        return np.stack([r_out, g_out, b_out], axis=-1)
    
    def create_balanced_rgb(
        self,
        r: np.ndarray,
        g: np.ndarray,
        b: np.ndarray,
        percentile_low: float = 1.0,
        percentile_high: float = 99.5,
        stretch_type: str = 'asinh',
        asinh_a: float = 0.05
    ) -> np.ndarray:
        """
        Create RGB composite with percentile-based limits and proper black point.
        
        Designed to give good contrast while keeping blank sky black.
        Default method for best visual results.
        
        Parameters
        ----------
        r, g, b : np.ndarray
            Red, green, blue channel data
        percentile_low : float
            Lower percentile for black point (default 1%)
        percentile_high : float
            Upper percentile for white point (default 99.5%)
        stretch_type : str
            'linear', 'asinh', 'sqrt', 'log'
        asinh_a : float
            Asinh stretch parameter
            
        Returns
        -------
        np.ndarray
            RGB image with shape (ny, nx, 3), values in [0, 1]
        """
        def process_channel(data):
            # Get percentile limits
            vmin = np.nanpercentile(data, percentile_low)
            vmax = np.nanpercentile(data, percentile_high)
            
            # Normalize
            normalized = (data - vmin) / (vmax - vmin + 1e-10)
            normalized = np.clip(normalized, 0, 1)
            
            # Apply stretch
            if stretch_type == 'asinh':
                stretched = np.arcsinh(normalized / asinh_a) / np.arcsinh(1 / asinh_a)
            elif stretch_type == 'sqrt':
                stretched = np.sqrt(normalized)
            elif stretch_type == 'log':
                stretched = np.log10(1 + normalized * 9) / np.log10(10)
            else:
                stretched = normalized
            
            return np.clip(stretched, 0, 1)
        
        r_out = process_channel(r)
        g_out = process_channel(g)
        b_out = process_channel(b)
        
        return np.stack([r_out, g_out, b_out], axis=-1)
    
    def reproject_to_target(
        self,
        data: np.ndarray,
        input_wcs: WCS,
        target_wcs: WCS,
        target_shape: Tuple[int, int],
        order: str = 'bilinear'
    ) -> np.ndarray:
        """
        Reproject image data to target WCS.
        
        Parameters
        ----------
        data : np.ndarray
            Input image data
        input_wcs : WCS
            Input WCS
        target_wcs : WCS
            Target WCS to reproject to
        target_shape : Tuple[int, int]
            Output shape (ny, nx)
        order : str
            Interpolation order ('nearest', 'bilinear', 'biquadratic', 'bicubic')
            
        Returns
        -------
        np.ndarray
            Reprojected image
        """
        input_hdu = (data, input_wcs)
        
        reprojected, footprint = reproject_interp(
            input_hdu,
            target_wcs,
            shape_out=target_shape,
            order=order
        )
        
        # Replace NaN with 0 outside footprint
        reprojected = np.nan_to_num(reprojected, nan=0.0)
        
        return reprojected
    
    def smooth_image(
        self,
        data: np.ndarray,
        sigma: float = 1.0
    ) -> np.ndarray:
        """Apply Gaussian smoothing."""
        return ndimage.gaussian_filter(data, sigma=sigma)
    
    def normalize_to_uint8(self, data: np.ndarray) -> np.ndarray:
        """Convert [0,1] float image to uint8."""
        return (np.clip(data, 0, 1) * 255).astype(np.uint8)
    
    def rgb_to_qimage(self, rgb: np.ndarray):
        """
        Convert RGB numpy array to QImage.
        
        Parameters
        ----------
        rgb : np.ndarray
            RGB image, shape (ny, nx, 3), values in [0, 1] or [0, 255]
            
        Returns
        -------
        QImage
            Qt image object
        """
        from PyQt6.QtGui import QImage
        
        # Ensure uint8
        if rgb.dtype != np.uint8:
            if rgb.max() <= 1.0:
                rgb = (rgb * 255).astype(np.uint8)
            else:
                rgb = rgb.astype(np.uint8)
        
        # Ensure contiguous
        rgb = np.ascontiguousarray(rgb)
        
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        
        if ch == 3:
            qimage = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        elif ch == 4:
            qimage = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGBA8888)
        else:
            raise ValueError(f"Unsupported number of channels: {ch}")
        
        # Make a copy since rgb data may be garbage collected
        return qimage.copy()
