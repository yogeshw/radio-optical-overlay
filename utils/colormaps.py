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
Custom colormaps for radio astronomy visualization.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Optional


# Define custom colormaps for radio data
RADIO_COLORMAPS = {
    'radio_hot': {
        'colors': ['#000000', '#ff0000', '#ffff00', '#ffffff'],
        'description': 'Hot colormap optimized for radio'
    },
    'radio_cool': {
        'colors': ['#000000', '#0000ff', '#00ffff', '#ffffff'],
        'description': 'Cool colormap for radio'
    },
    'radio_jet': {
        'colors': ['#000080', '#0000ff', '#00ffff', '#00ff00', '#ffff00', '#ff0000', '#800000'],
        'description': 'Jet-like colormap for radio'
    },
    'radio_transparent': {
        'colors': [(0, 0, 0, 0), (1, 0.5, 0, 0.5), (1, 0.8, 0, 0.8), (1, 1, 0.5, 1)],
        'description': 'Transparent to yellow-orange for overlays'
    }
}


def create_transparent_colormap(
    base_cmap: str = 'hot',
    alpha_min: float = 0.0,
    alpha_max: float = 1.0,
    n_colors: int = 256
) -> mcolors.LinearSegmentedColormap:
    """
    Create a colormap with transparency gradient.
    
    Parameters
    ----------
    base_cmap : str
        Base colormap name
    alpha_min : float
        Minimum alpha (at low values)
    alpha_max : float
        Maximum alpha (at high values)
    n_colors : int
        Number of color levels
        
    Returns
    -------
    LinearSegmentedColormap
        Colormap with alpha channel
    """
    base = plt.get_cmap(base_cmap)
    colors = base(np.linspace(0, 1, n_colors))
    
    # Apply alpha gradient
    alphas = np.linspace(alpha_min, alpha_max, n_colors)
    colors[:, 3] = alphas
    
    return mcolors.LinearSegmentedColormap.from_list(
        f'{base_cmap}_transparent',
        colors
    )


def create_radio_colormap(
    name: str = 'radio_hot'
) -> mcolors.LinearSegmentedColormap:
    """
    Create a custom radio colormap.
    
    Parameters
    ----------
    name : str
        Colormap name from RADIO_COLORMAPS
        
    Returns
    -------
    LinearSegmentedColormap
    """
    if name not in RADIO_COLORMAPS:
        raise ValueError(f"Unknown colormap: {name}. Available: {list(RADIO_COLORMAPS.keys())}")
    
    config = RADIO_COLORMAPS[name]
    colors = config['colors']
    
    return mcolors.LinearSegmentedColormap.from_list(name, colors)


def get_colormap(name: str) -> mcolors.Colormap:
    """
    Get a colormap by name.
    
    Checks custom radio colormaps first, then falls back to matplotlib.
    
    Parameters
    ----------
    name : str
        Colormap name
        
    Returns
    -------
    Colormap
    """
    # Check if it's a custom radio colormap
    if name in RADIO_COLORMAPS:
        return create_radio_colormap(name)
    
    # Check for transparent variant
    if name.endswith('_transparent'):
        base_name = name.replace('_transparent', '')
        return create_transparent_colormap(base_name)
    
    # Fall back to matplotlib
    try:
        return plt.get_cmap(name)
    except ValueError:
        raise ValueError(f"Unknown colormap: {name}")


def register_custom_colormaps():
    """Register custom colormaps with matplotlib."""
    for name in RADIO_COLORMAPS:
        try:
            cmap = create_radio_colormap(name)
            plt.colormaps.register(cmap=cmap, name=name)
        except ValueError:
            pass  # Already registered


# Register on import
register_custom_colormaps()


# Color utility functions
def hex_to_rgb(hex_color: str) -> tuple:
    """Convert hex color to RGB tuple."""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255 for i in (0, 2, 4))


def rgb_to_hex(rgb: tuple) -> str:
    """Convert RGB tuple to hex color."""
    return '#{:02x}{:02x}{:02x}'.format(
        int(rgb[0] * 255),
        int(rgb[1] * 255),
        int(rgb[2] * 255)
    )


def get_contrasting_color(background_rgb: tuple) -> str:
    """Get a contrasting color for annotations."""
    luminance = 0.299 * background_rgb[0] + 0.587 * background_rgb[1] + 0.114 * background_rgb[2]
    return '#ffffff' if luminance < 0.5 else '#000000'


def generate_colormap_preview(cmap_name: str, width: int = 256, height: int = 20) -> np.ndarray:
    """
    Generate a preview image of a colormap.
    
    Parameters
    ----------
    cmap_name : str
        Colormap name
    width : int
        Preview width in pixels
    height : int
        Preview height in pixels
        
    Returns
    -------
    np.ndarray
        RGB image of colormap, shape (height, width, 3)
    """
    cmap = get_colormap(cmap_name)
    gradient = np.linspace(0, 1, width)
    gradient = np.vstack([gradient] * height)
    
    rgba = cmap(gradient)
    return (rgba[:, :, :3] * 255).astype(np.uint8)
