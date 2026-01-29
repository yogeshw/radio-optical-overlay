# Radio-Optical Overlay

A PyQt6-based desktop application for creating beautiful overlays of radio astronomy images on optical/infrared survey backgrounds. Designed for public outreach while maintaining scientific accuracy.

**Author:** Yogesh Wadadekar  
**License:** GNU General Public License v3.0 (GPL-3.0)

![Screenshot](docs/screenshot.png)

## Features

- **Load radio FITS images** with automatic WCS extraction
- **Fetch optical backgrounds** from SDSS, 2MASS, PanSTARRS, DSS, or WISE
- **Custom RGB backgrounds**: Load your own three-channel images as optical background
- **Overlay modes**:
  - Contour lines with customizable levels (sigma-based)
  - Semi-transparent heatmap with various colormaps (default)
  - Combined contour + heatmap
- **Interactive viewer**:
  - Zoom and pan
  - Real-time coordinate display (RA/Dec)
  - Customizable contour levels and colors
- **Annotations**:
  - Coordinate grid overlay with RA/Dec labels
  - Scalebar (auto-sized)
  - Beam ellipse display
  - N-E compass direction marker
  - Text labels, circles, arrows
- **Export formats**:
  - PNG/JPEG with DPI control
  - PDF with WCS axes
  - FITS with WCS preservation

## Installation

### Requirements

- Python 3.9+
- PyQt6

### Install dependencies

```bash
cd radio-optical-overlay
pip install -r requirements.txt
```

### Dependencies

- PyQt6 (UI framework)
- numpy, scipy (numerical processing)
- astropy (FITS I/O, WCS, coordinates)
- astroquery (survey data fetching)
- Pillow (image export)
- matplotlib (contours, PDF export)
- reproject (WCS reprojection)
- photutils (photometry utilities)

## Usage

### Launch the application

```bash
python main.py
```

### Basic workflow

1. **Load a radio FITS image** (File → Open or click 📂)
2. **Select a survey** (SDSS, 2MASS, PanSTARRS, etc.)
3. **Fetch the optical background** (click 🌐 Fetch)
4. **Adjust overlay settings**:
   - Enable/disable contours and heatmap
   - Customize colors, opacity, contour levels
   - Toggle grid, scalebar, beam display
   - Enable N-E compass marker
5. **Export** (PNG, PDF, or FITS)

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| Ctrl+O | Open FITS file |
| Ctrl+E | Export image |
| Ctrl+0 | Fit to window |
| Ctrl+R | Reset view |
| G | Toggle grid |
| F5 | Refresh overlay |
| +/- | Zoom in/out |
| 0 | Reset zoom |

## Command-line usage

```bash
# Open with a FITS file
python main.py /path/to/radio_image.fits
```

## Programmatic usage

```python
from core.fits_handler import FITSHandler
from core.survey_fetcher import SurveyFetcher
from core.image_processor import ImageProcessor
from core.overlay_engine import OverlayEngine, ContourSettings, HeatmapSettings
from core.export_handler import ExportHandler

# Load radio image
fits_handler = FITSHandler()
radio = fits_handler.load_fits('radio.fits')

# Fetch optical background
fetcher = SurveyFetcher()
optical = fetcher.fetch_rgb_bands(
    radio.center_coord,
    radio.fov_deg,
    '2MASS'  # Default survey with full-sky coverage
)

# Create color composite
processor = ImageProcessor()
optical_rgb = processor.create_balanced_rgb(
    optical.red, optical.green, optical.blue,
    percentile_low=1.0,
    percentile_high=99.5,
    stretch_type='asinh'
)

# Reproject radio to optical WCS
radio_reproj = processor.reproject_to_target(
    radio.data, radio.wcs,
    optical.wcs, optical_rgb.shape[:2]
)

# Create heatmap overlay (default mode)
overlay_engine = OverlayEngine()
heatmap_settings = HeatmapSettings(
    enabled=True,
    colormap='hot',
    alpha=0.6,
    vmin_sigma=0.3,
    vmax_sigma=5.0
)
overlay = overlay_engine.create_heatmap_overlay(
    radio_reproj, radio.rms, optical_rgb, heatmap_settings
)

# Export
exporter = ExportHandler()
exporter.export_png(overlay, 'output.png', dpi=150)
```

## Survey coverage

| Survey | Bands | Coverage | Best for |
|--------|-------|----------|----------|
| 2MASS | J, H, K | Full sky | Near-infrared (default) |
| WISE | W1-W4 | Full sky | Mid-infrared |
| DSS | Blue, Red | Full sky | Historical |
| SDSS | u, g, r, i, z | ~14,000 sq deg (N) | Deep optical |
| PanSTARRS | g, r, i, z, y | 3π (Dec > -30°) | Wide optical |

## Technical notes

### Color compositing

Supports multiple RGB compositing methods:
- **Balanced** (default): Percentile-based with asinh stretch for best contrast
- **ZScale**: DS9-style scaling
- **Lupton**: Lupton et al. (2004) algorithm for true-color images

### Heatmap settings

- Minimum sigma: 0.3σ (adjustable)
- Maximum sigma: 0.5σ to 10σ (must be greater than minimum)
- Multiple stretch functions: linear, sqrt, log, asinh, power

### Contour levels

Default sigma-based levels: 3σ, 5σ, 10σ, 20σ, 50σ, 100σ

RMS is automatically estimated from image corners using robust statistics (median absolute deviation).

### Coordinate grid

- Customizable line style (solid, dashed, dotted, dash-dot)
- Adjustable line width and color
- RA/Dec labels along axes

### WCS handling

- Uses astropy.wcs for all coordinate transformations
- Uses reproject package for aligning radio to optical
- Preserves WCS in exported FITS files

## License

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

See the [LICENSE](LICENSE) file for the full license text.

## Author

Yogesh Wadadekar

## Acknowledgments

- Data from SDSS, 2MASS, Pan-STARRS, and other surveys
- Built with astropy, astroquery, and PyQt6
