#!/usr/bin/env python3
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
Example script demonstrating programmatic usage of the radio-optical overlay library.

This script shows how to:
1. Load a radio FITS image
2. Fetch optical background from a survey
3. Create contour and heatmap overlays
4. Export to various formats

Author: Yogesh Wadadekar
License: GPL-3.0

Usage:
    python examples/basic_overlay.py radio_image.fits output.png
"""

import sys
import os
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from core.fits_handler import FITSHandler
from core.survey_fetcher import SurveyFetcher
from core.image_processor import ImageProcessor
from core.overlay_engine import OverlayEngine, ContourSettings, HeatmapSettings
from core.export_handler import ExportHandler
from utils.coordinates import CoordinateHelper


def create_overlay(
    fits_path: str,
    output_path: str,
    survey: str = 'SDSS',
    show_contours: bool = True,
    show_heatmap: bool = False,
    contour_color: str = 'cyan',
    dpi: int = 150
):
    """
    Create a radio-optical overlay image.
    
    Parameters
    ----------
    fits_path : str
        Path to input radio FITS file
    output_path : str
        Path for output image
    survey : str
        Survey to use for background ('SDSS', '2MASS', 'PanSTARRS', 'DSS')
    show_contours : bool
        Whether to show contour overlay
    show_heatmap : bool
        Whether to show heatmap overlay
    contour_color : str
        Color for contour lines
    dpi : int
        Output resolution
    """
    print(f"Loading radio image: {fits_path}")
    
    # Load radio FITS
    fits_handler = FITSHandler()
    radio = fits_handler.load_fits(fits_path)
    
    print(f"  Center: RA={radio.center_coord.ra.deg:.4f}°, "
          f"Dec={radio.center_coord.dec.deg:.4f}°")
    print(f"  FOV: {radio.fov_deg[0]:.3f}° × {radio.fov_deg[1]:.3f}°")
    print(f"  RMS: {radio.rms:.2e} {radio.unit}")
    
    if radio.beam_major:
        print(f"  Beam: {radio.beam_major:.1f}\" × {radio.beam_minor:.1f}\" "
              f"@ {radio.beam_pa:.1f}°")
    
    # Fetch optical background
    print(f"\nFetching {survey} background...")
    fetcher = SurveyFetcher()
    
    try:
        optical = fetcher.fetch_rgb_bands(
            radio.center_coord,
            radio.fov_deg,
            survey,
            pixels=(1024, 1024)
        )
        print(f"  Bands: {optical.bands}")
    except Exception as e:
        print(f"  Failed to fetch {survey}, trying DSS as fallback...")
        optical = fetcher.fetch_rgb_bands(
            radio.center_coord,
            radio.fov_deg,
            'DSS',
            pixels=(1024, 1024)
        )
    
    # Create color composite
    print("\nCreating color composite...")
    processor = ImageProcessor()
    optical_rgb = processor.create_lupton_rgb(
        optical.red,
        optical.green,
        optical.blue,
        stretch=5.0,
        Q=8.0
    )
    print(f"  Output size: {optical_rgb.shape[1]}×{optical_rgb.shape[0]} pixels")
    
    # Reproject radio to optical WCS
    print("Reprojecting radio data...")
    radio_reproj = processor.reproject_to_target(
        radio.data,
        radio.wcs,
        optical.wcs,
        optical_rgb.shape[:2]
    )
    
    # Create overlay
    print("Creating overlay...")
    overlay_engine = OverlayEngine()
    
    contour_settings = ContourSettings(
        enabled=show_contours,
        color=contour_color,
        sigma_levels=[3, 5, 10, 20, 50, 100],
        linewidth=1.5
    )
    
    heatmap_settings = HeatmapSettings(
        enabled=show_heatmap,
        colormap='hot',
        alpha=0.6
    )
    
    if show_contours and show_heatmap:
        overlay = overlay_engine.create_combined_overlay(
            radio_reproj, radio.rms, optical_rgb,
            contour_settings, heatmap_settings
        )
    elif show_contours:
        overlay = overlay_engine.create_contours_overlay(
            radio_reproj, radio.rms, optical_rgb, contour_settings
        )
    elif show_heatmap:
        overlay = overlay_engine.create_heatmap_overlay(
            radio_reproj, radio.rms, optical_rgb, heatmap_settings
        )
    else:
        overlay = optical_rgb
    
    # Export
    print(f"\nExporting to: {output_path}")
    exporter = ExportHandler()
    
    ext = os.path.splitext(output_path)[1].lower()
    
    if ext == '.pdf':
        # Publication-quality PDF with WCS axes
        beam = None
        if radio.beam_major:
            beam = (radio.beam_major, radio.beam_minor, radio.beam_pa)
        
        scalebar = CoordinateHelper.calculate_scalebar_size(radio.fov_deg[0])
        
        exporter.export_publication(
            overlay,
            output_path,
            optical.wcs,
            beam=beam,
            scalebar_arcsec=scalebar,
            dpi=dpi
        )
    elif ext == '.fits':
        exporter.export_fits(overlay, output_path, optical.wcs)
    elif ext in ['.jpg', '.jpeg']:
        exporter.export_jpeg(overlay, output_path, dpi=dpi)
    else:
        exporter.export_png(overlay, output_path, dpi=dpi)
    
    print("Done!")


def main():
    parser = argparse.ArgumentParser(
        description='Create radio-optical overlay images'
    )
    parser.add_argument('fits_file', help='Input radio FITS file')
    parser.add_argument('output', help='Output image file')
    parser.add_argument('--survey', default='SDSS',
                        choices=['SDSS', '2MASS', 'PanSTARRS', 'DSS', 'WISE'],
                        help='Background survey (default: SDSS)')
    parser.add_argument('--contours', action='store_true', default=True,
                        help='Show contour overlay (default)')
    parser.add_argument('--no-contours', action='store_false', dest='contours',
                        help='Disable contour overlay')
    parser.add_argument('--heatmap', action='store_true',
                        help='Show heatmap overlay')
    parser.add_argument('--color', default='cyan',
                        help='Contour color (default: cyan)')
    parser.add_argument('--dpi', type=int, default=150,
                        help='Output DPI (default: 150)')
    
    args = parser.parse_args()
    
    create_overlay(
        args.fits_file,
        args.output,
        survey=args.survey,
        show_contours=args.contours,
        show_heatmap=args.heatmap,
        contour_color=args.color,
        dpi=args.dpi
    )


if __name__ == '__main__':
    main()
