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
Overlay engine for radio contours and heatmaps.

Creates contour plots and semi-transparent heatmap overlays
of radio data on optical backgrounds.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from typing import Optional, List, Tuple, Dict
from dataclasses import dataclass, field
from enum import Enum


class ContourStyle(Enum):
    """Contour line styles."""
    SOLID = '-'
    DASHED = '--'
    DOTTED = ':'
    DASHDOT = '-.'


@dataclass
class ContourSettings:
    """Settings for contour overlay."""
    enabled: bool = True
    levels: Optional[List[float]] = None
    sigma_levels: List[float] = field(default_factory=lambda: [3, 5, 10, 20, 50, 100])
    color: str = 'cyan'
    negative_color: str = 'magenta'
    linewidth: float = 1.0
    positive_style: ContourStyle = ContourStyle.SOLID
    negative_style: ContourStyle = ContourStyle.DASHED
    smooth_sigma: float = 0.0
    show_negative: bool = True


@dataclass
class HeatmapSettings:
    """Settings for heatmap overlay."""
    enabled: bool = True
    colormap: str = 'hot'
    alpha: float = 0.6
    vmin_sigma: float = 3.0      # Minimum level in sigma units
    vmax_sigma: float = 100.0    # Maximum level in sigma units (0 = auto percentile)
    vmax_percentile: float = 99.5  # Used when vmax_sigma=0
    stretch: str = 'sqrt'        # 'linear', 'sqrt', 'log', 'asinh', 'power'
    asinh_a: float = 0.1         # Asinh stretch parameter
    power_a: float = 0.5         # Power law exponent
    smooth_sigma: float = 0.0


class OverlayEngine:
    """Create radio overlays on optical backgrounds."""
    
    def __init__(self):
        self.contour_settings = ContourSettings()
        self.heatmap_settings = HeatmapSettings()
    
    def create_contours_overlay(
        self,
        radio_data: np.ndarray,
        rms: float,
        background_rgb: np.ndarray,
        settings: Optional[ContourSettings] = None
    ) -> np.ndarray:
        """
        Create contour overlay on background image.
        
        Parameters
        ----------
        radio_data : np.ndarray
            Radio image data (should be reprojected to match background)
        rms : float
            RMS noise level for sigma-based contours
        background_rgb : np.ndarray
            Background RGB image, shape (ny, nx, 3)
        settings : ContourSettings, optional
            Contour settings
            
        Returns
        -------
        np.ndarray
            RGB image with contours overlaid
        """
        if settings is None:
            settings = self.contour_settings
        
        if not settings.enabled:
            return background_rgb.copy()
        
        # Smooth if requested
        data = radio_data
        if settings.smooth_sigma > 0:
            data = ndimage.gaussian_filter(data, sigma=settings.smooth_sigma)
        
        # Calculate contour levels
        if settings.levels is not None:
            pos_levels = [l for l in settings.levels if l > 0]
            neg_levels = [l for l in settings.levels if l < 0]
        else:
            pos_levels = [s * rms for s in settings.sigma_levels]
            neg_levels = [-s * rms for s in settings.sigma_levels] if settings.show_negative else []
        
        # Create figure matching background size
        h, w = background_rgb.shape[:2]
        dpi = 100
        fig = Figure(figsize=(w/dpi, h/dpi), dpi=dpi)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis('off')
        
        # Show background with origin='lower' for proper astronomical orientation
        ax.imshow(background_rgb, origin='lower', aspect='equal')
        
        # Set axis limits to match image dimensions
        ax.set_xlim(-0.5, w - 0.5)
        ax.set_ylim(-0.5, h - 0.5)
        
        # Draw positive contours - use extent to match image coordinates
        extent = [-0.5, w - 0.5, -0.5, h - 0.5]
        if pos_levels:
            ax.contour(
                data, 
                levels=sorted(pos_levels),
                colors=settings.color,
                linewidths=settings.linewidth,
                linestyles=settings.positive_style.value,
                origin='lower',
                extent=extent
            )
        
        # Draw negative contours
        if neg_levels and settings.show_negative:
            ax.contour(
                data,
                levels=sorted(neg_levels),
                colors=settings.negative_color,
                linewidths=settings.linewidth,
                linestyles=settings.negative_style.value,
                origin='lower',
                extent=extent
            )
        
        # Render to array
        canvas.draw()
        result = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
        result = result.reshape((h, w, 4))[:, :, :3]  # Drop alpha
        
        # Flip vertically to convert from matplotlib's origin='lower' to array convention
        result = np.flipud(result)
        
        plt.close(fig)
        
        # Convert back to float [0, 1] to match input format
        return result.astype(np.float64) / 255.0
    
    def create_heatmap_overlay(
        self,
        radio_data: np.ndarray,
        rms: float,
        background_rgb: np.ndarray,
        settings: Optional[HeatmapSettings] = None
    ) -> np.ndarray:
        """
        Create heatmap overlay on background image.
        
        Parameters
        ----------
        radio_data : np.ndarray
            Radio image data
        rms : float
            RMS noise level
        background_rgb : np.ndarray
            Background RGB image, shape (ny, nx, 3), values in [0, 1]
        settings : HeatmapSettings, optional
            Heatmap settings
            
        Returns
        -------
        np.ndarray
            RGB image with heatmap overlaid
        """
        if settings is None:
            settings = self.heatmap_settings
        
        if not settings.enabled:
            return background_rgb.copy()
        
        # Smooth if requested
        data = radio_data
        if settings.smooth_sigma > 0:
            data = ndimage.gaussian_filter(data, sigma=settings.smooth_sigma)
        
        # Calculate min/max levels
        vmin = settings.vmin_sigma * rms
        
        if settings.vmax_sigma > 0:
            # Use sigma-based max
            vmax = settings.vmax_sigma * rms
        else:
            # Use percentile-based max
            valid_data = data[data > vmin]
            if len(valid_data) > 0:
                vmax = np.percentile(valid_data, settings.vmax_percentile)
            else:
                vmax = data.max()
        
        # Normalize to [0, 1]
        normalized = (data - vmin) / (vmax - vmin + 1e-10)
        normalized = np.clip(normalized, 0, 1)
        
        # Apply stretch
        if settings.stretch == 'sqrt':
            stretched = np.sqrt(normalized)
        elif settings.stretch == 'log':
            stretched = np.log10(1 + normalized * 9) / np.log10(10)
        elif settings.stretch == 'asinh':
            a = settings.asinh_a
            stretched = np.arcsinh(normalized / a) / np.arcsinh(1 / a)
        elif settings.stretch == 'power':
            stretched = np.power(normalized, settings.power_a)
        else:  # linear
            stretched = normalized
        
        stretched = np.clip(stretched, 0, 1)
        
        # Apply colormap
        cmap = plt.get_cmap(settings.colormap)
        heatmap_rgba = cmap(stretched)
        
        # Create alpha channel - transparent where data is below threshold
        alpha = stretched.copy()
        alpha[stretched < 0.01] = 0  # Fully transparent below threshold
        alpha = alpha * settings.alpha
        
        # Composite using alpha blending
        # Ensure background is float [0, 1]
        if background_rgb.max() > 1.0:
            bg = background_rgb / 255.0
        else:
            bg = background_rgb.copy()
        
        # Alpha composite: result = fg * alpha + bg * (1 - alpha)
        alpha = alpha[:, :, np.newaxis]
        result = heatmap_rgba[:, :, :3] * alpha + bg * (1 - alpha)
        
        return np.clip(result, 0, 1)
    
    def create_combined_overlay(
        self,
        radio_data: np.ndarray,
        rms: float,
        background_rgb: np.ndarray,
        contour_settings: Optional[ContourSettings] = None,
        heatmap_settings: Optional[HeatmapSettings] = None
    ) -> np.ndarray:
        """
        Create combined heatmap and contour overlay.
        
        Parameters
        ----------
        radio_data : np.ndarray
            Radio image data
        rms : float
            RMS noise level
        background_rgb : np.ndarray
            Background RGB image
        contour_settings : ContourSettings, optional
        heatmap_settings : HeatmapSettings, optional
            
        Returns
        -------
        np.ndarray
            RGB image with both overlays
        """
        # First apply heatmap
        result = self.create_heatmap_overlay(
            radio_data, rms, background_rgb, heatmap_settings
        )
        
        # Then apply contours on top
        result = self.create_contours_overlay(
            radio_data, rms, result, contour_settings
        )
        
        return result
    
    def calculate_sigma_levels(
        self,
        rms: float,
        sigma_values: List[float] = None
    ) -> List[float]:
        """Calculate contour levels from sigma values."""
        if sigma_values is None:
            sigma_values = [3, 5, 10, 20, 50, 100, 200]
        
        return [s * rms for s in sigma_values]
    
    def suggest_contour_levels(
        self,
        data: np.ndarray,
        rms: float,
        n_levels: int = 6
    ) -> List[float]:
        """
        Suggest optimal contour levels for the data.
        
        Uses logarithmic spacing between 3σ and peak.
        """
        peak = np.nanmax(data)
        min_level = 3 * rms
        
        if peak <= min_level:
            return [min_level]
        
        # Logarithmic spacing
        levels = np.geomspace(min_level, peak * 0.9, n_levels)
        return levels.tolist()
    
    def get_available_colormaps(self) -> Dict[str, List[str]]:
        """Return available colormaps organized by category."""
        return {
            'Sequential': ['hot', 'inferno', 'plasma', 'magma', 'viridis', 'cividis'],
            'Radio': ['hot', 'afmhot', 'gist_heat', 'YlOrRd', 'Oranges'],
            'Diverging': ['RdBu_r', 'coolwarm', 'seismic'],
            'Custom': ['radio_transparent']  # Will be defined in colormaps.py
        }
