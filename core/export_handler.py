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
Export handler for saving images in multiple formats.

Supports PNG, JPEG, PDF, and FITS with WCS preservation.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_agg import FigureCanvasAgg
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExportSettings:
    """Settings for image export."""
    dpi: int = 150
    quality: int = 95  # JPEG quality
    include_colorbar: bool = False
    include_title: str = ""
    include_scalebar: bool = True
    include_beam: bool = True
    include_grid: bool = False
    border_width: int = 0
    border_color: str = 'white'


class ExportHandler:
    """Handle export of overlay images in multiple formats."""
    
    def __init__(self):
        self.settings = ExportSettings()
    
    def export_png(
        self,
        image: np.ndarray,
        filepath: str,
        dpi: int = 150,
        **kwargs
    ) -> str:
        """
        Export image as PNG.
        
        Parameters
        ----------
        image : np.ndarray
            RGB image, shape (ny, nx, 3)
        filepath : str
            Output file path
        dpi : int
            Resolution in dots per inch
            
        Returns
        -------
        str
            Path to saved file
        """
        filepath = self._ensure_extension(filepath, '.png')
        
        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = np.clip(image, 0, 255).astype(np.uint8)
        
        pil_image = Image.fromarray(image)
        pil_image.save(filepath, 'PNG', dpi=(dpi, dpi))
        
        return filepath
    
    def export_jpeg(
        self,
        image: np.ndarray,
        filepath: str,
        quality: int = 95,
        dpi: int = 150,
        **kwargs
    ) -> str:
        """
        Export image as JPEG.
        
        Parameters
        ----------
        image : np.ndarray
            RGB image
        filepath : str
            Output file path
        quality : int
            JPEG quality (1-100)
        dpi : int
            Resolution
            
        Returns
        -------
        str
            Path to saved file
        """
        filepath = self._ensure_extension(filepath, '.jpg')
        
        # Convert to uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = np.clip(image, 0, 255).astype(np.uint8)
        
        pil_image = Image.fromarray(image)
        pil_image.save(filepath, 'JPEG', quality=quality, dpi=(dpi, dpi))
        
        return filepath
    
    def export_pdf(
        self,
        image: np.ndarray,
        filepath: str,
        wcs: Optional[WCS] = None,
        title: str = "",
        annotations: Optional[Dict[str, Any]] = None,
        figsize: Tuple[float, float] = (10, 10),
        dpi: int = 150,
        **kwargs
    ) -> str:
        """
        Export image as PDF with optional WCS axes.
        
        Parameters
        ----------
        image : np.ndarray
            RGB image
        filepath : str
            Output file path
        wcs : WCS, optional
            WCS for coordinate axes
        title : str
            Figure title
        annotations : dict, optional
            Annotations to include
        figsize : tuple
            Figure size in inches
        dpi : int
            Resolution
            
        Returns
        -------
        str
            Path to saved file
        """
        filepath = self._ensure_extension(filepath, '.pdf')
        
        # Create figure with WCS projection if available
        if wcs is not None:
            fig = Figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111, projection=wcs)
            ax.imshow(image, origin='lower')
            
            # Configure coordinate axes
            ax.coords.grid(color='white', alpha=0.3, linestyle='--')
            ax.coords[0].set_axislabel('Right Ascension (J2000)')
            ax.coords[1].set_axislabel('Declination (J2000)')
        else:
            fig = Figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111)
            ax.imshow(image, origin='lower')
            ax.axis('off')
        
        if title:
            ax.set_title(title, fontsize=14)
        
        # Add annotations if provided
        if annotations:
            self._add_annotations(ax, annotations, wcs)
        
        fig.tight_layout()
        fig.savefig(filepath, format='pdf', dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        
        return filepath
    
    def export_fits(
        self,
        image: np.ndarray,
        filepath: str,
        wcs: WCS,
        header_extras: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """
        Export image as FITS with WCS.
        
        Parameters
        ----------
        image : np.ndarray
            Image data (can be RGB or single channel)
        filepath : str
            Output file path
        wcs : WCS
            WCS information
        header_extras : dict, optional
            Additional header keywords
            
        Returns
        -------
        str
            Path to saved file
        """
        filepath = self._ensure_extension(filepath, '.fits')
        
        # Create header from WCS
        header = wcs.to_header()
        
        # Handle RGB vs single-channel
        if image.ndim == 3:
            # For RGB, save as multi-extension FITS
            hdu_list = fits.HDUList()
            
            # Primary HDU with header
            primary = fits.PrimaryHDU()
            primary.header.update(header)
            if header_extras:
                for key, value in header_extras.items():
                    primary.header[key] = value
            hdu_list.append(primary)
            
            # Image extensions for each channel
            for i, name in enumerate(['RED', 'GREEN', 'BLUE']):
                channel_data = image[:, :, i]
                if channel_data.max() <= 1.0:
                    channel_data = (channel_data * 255).astype(np.uint8)
                hdu = fits.ImageHDU(channel_data, name=name)
                hdu.header.update(wcs.to_header())
                hdu_list.append(hdu)
            
            hdu_list.writeto(filepath, overwrite=True)
        else:
            # Single channel
            hdu = fits.PrimaryHDU(image, header=header)
            if header_extras:
                for key, value in header_extras.items():
                    hdu.header[key] = value
            hdu.writeto(filepath, overwrite=True)
        
        return filepath
    
    def export_publication(
        self,
        image: np.ndarray,
        filepath: str,
        wcs: WCS,
        radio_data: Optional[np.ndarray] = None,
        rms: Optional[float] = None,
        beam: Optional[Tuple[float, float, float]] = None,
        scalebar_arcsec: Optional[float] = None,
        title: str = "",
        figsize: Tuple[float, float] = (10, 10),
        dpi: int = 300,
        **kwargs
    ) -> str:
        """
        Export publication-quality figure with all annotations.
        
        Parameters
        ----------
        image : np.ndarray
            RGB overlay image
        filepath : str
            Output path (determines format from extension)
        wcs : WCS
            WCS for coordinates
        radio_data : np.ndarray, optional
            Radio data for colorbar
        rms : float, optional
            RMS for colorbar labels
        beam : tuple, optional
            Beam (major_arcsec, minor_arcsec, pa_deg)
        scalebar_arcsec : float, optional
            Scalebar size in arcseconds
        title : str
            Figure title
        figsize : tuple
            Figure size
        dpi : int
            Resolution
            
        Returns
        -------
        str
            Path to saved file
        """
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        from matplotlib.patches import Ellipse
        from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
        import matplotlib.font_manager as fm
        
        fig = Figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection=wcs)
        
        # Display image
        ax.imshow(image, origin='lower')
        
        # Configure axes
        ax.coords.grid(color='white', alpha=0.2, linestyle='-', linewidth=0.5)
        ax.coords[0].set_axislabel('Right Ascension (J2000)', fontsize=12)
        ax.coords[1].set_axislabel('Declination (J2000)', fontsize=12)
        
        # Add beam ellipse
        if beam:
            bmaj, bmin, bpa = beam
            pixel_scale = wcs.proj_plane_pixel_scales()[0] * 3600  # arcsec/pixel
            
            # Position in lower left
            ny, nx = image.shape[:2]
            beam_x = nx * 0.1
            beam_y = ny * 0.1
            
            ellipse = Ellipse(
                (beam_x, beam_y),
                width=bmin / pixel_scale,
                height=bmaj / pixel_scale,
                angle=bpa,
                facecolor='white',
                edgecolor='black',
                linewidth=1
            )
            ax.add_patch(ellipse)
        
        # Add scalebar
        if scalebar_arcsec:
            pixel_scale = wcs.proj_plane_pixel_scales()[0] * 3600
            scalebar_pix = scalebar_arcsec / pixel_scale
            
            if scalebar_arcsec >= 60:
                label = f"{scalebar_arcsec/60:.0f}'"
            else:
                label = f'{scalebar_arcsec:.0f}"'
            
            fontprops = fm.FontProperties(size=12)
            scalebar = AnchoredSizeBar(
                ax.transData,
                scalebar_pix,
                label,
                'lower right',
                pad=0.5,
                color='white',
                frameon=False,
                size_vertical=scalebar_pix * 0.03,
                fontproperties=fontprops
            )
            ax.add_artist(scalebar)
        
        if title:
            ax.set_title(title, fontsize=14)
        
        fig.tight_layout()
        
        # Determine format from extension
        suffix = Path(filepath).suffix.lower()
        if suffix == '.pdf':
            fig.savefig(filepath, format='pdf', dpi=dpi, bbox_inches='tight')
        elif suffix in ['.png', '.jpg', '.jpeg']:
            fig.savefig(filepath, format=suffix[1:], dpi=dpi, bbox_inches='tight')
        else:
            filepath = self._ensure_extension(filepath, '.png')
            fig.savefig(filepath, format='png', dpi=dpi, bbox_inches='tight')
        
        plt.close(fig)
        return filepath
    
    def _ensure_extension(self, filepath: str, extension: str) -> str:
        """Ensure filepath has correct extension."""
        path = Path(filepath)
        if path.suffix.lower() != extension.lower():
            return str(path.with_suffix(extension))
        return filepath
    
    def _add_annotations(self, ax, annotations: Dict[str, Any], wcs: Optional[WCS] = None):
        """Add annotations to axes."""
        for ann_type, ann_list in annotations.items():
            if ann_type == 'text':
                for ann in ann_list:
                    ax.text(
                        ann['x'], ann['y'], ann['text'],
                        color=ann.get('color', 'white'),
                        fontsize=ann.get('fontsize', 12),
                        transform=ax.transData if not ann.get('use_wcs') else ax.get_transform('world')
                    )
            elif ann_type == 'circles':
                from matplotlib.patches import Circle
                for ann in ann_list:
                    circle = Circle(
                        (ann['x'], ann['y']),
                        ann['radius'],
                        fill=False,
                        color=ann.get('color', 'cyan'),
                        linewidth=ann.get('linewidth', 1.5)
                    )
                    ax.add_patch(circle)
            elif ann_type == 'arrows':
                for ann in ann_list:
                    ax.annotate(
                        '',
                        xy=(ann['x2'], ann['y2']),
                        xytext=(ann['x1'], ann['y1']),
                        arrowprops=dict(
                            arrowstyle='->',
                            color=ann.get('color', 'white'),
                            lw=ann.get('linewidth', 1.5)
                        )
                    )
