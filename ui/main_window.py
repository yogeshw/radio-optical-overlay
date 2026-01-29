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
Main application window for Radio-Optical Overlay.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import sys
import os
import numpy as np
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QMenuBar, QMenu, QToolBar, QStatusBar, QFileDialog,
    QMessageBox, QSplitter, QApplication, QLabel
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSettings
from PyQt6.QtGui import QAction, QIcon, QKeySequence
from astropy.coordinates import SkyCoord
import astropy.units as u
from typing import Optional

from .image_viewer import ImageViewer
from .control_panel import ControlPanel, OverlaySettings
from .dialogs import ExportDialog, AboutDialog, PreferencesDialog, CustomRGBDialog

# Import core modules
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.fits_handler import FITSHandler, RadioImageData
from core.survey_fetcher import SurveyFetcher, ColorCompositeData
from core.image_processor import ImageProcessor, StretchParams, StretchType
from core.overlay_engine import OverlayEngine, ContourSettings, HeatmapSettings
from core.export_handler import ExportHandler
from utils.coordinates import CoordinateHelper


class FetchThread(QThread):
    """Background thread for fetching survey data."""
    
    finished = pyqtSignal(object)  # ColorCompositeData or Exception
    progress = pyqtSignal(str, int, int)  # message, current, total
    
    def __init__(self, fetcher: SurveyFetcher, center: SkyCoord, 
                 fov: tuple, survey: str, pixels: tuple):
        super().__init__()
        self.fetcher = fetcher
        self.center = center
        self.fov = fov
        self.survey = survey
        self.pixels = pixels
    
    def run(self):
        try:
            self.fetcher.reset_cancel()
            self.fetcher.set_progress_callback(self._on_progress)
            result = self.fetcher.fetch_rgb_bands(
                self.center, self.fov, self.survey, self.pixels
            )
            self.finished.emit(result)
        except Exception as e:
            self.finished.emit(e)
        finally:
            self.fetcher.set_progress_callback(None)
    
    def _on_progress(self, message: str, current: int, total: int):
        self.progress.emit(message, current, total)
    
    def cancel(self):
        """Cancel the fetch operation."""
        self.fetcher.cancel()


class MainWindow(QMainWindow):
    """Main application window."""
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("Radio-Optical Overlay")
        self.setMinimumSize(1200, 800)
        
        # Initialize components
        self.fits_handler = FITSHandler()
        self.survey_fetcher = SurveyFetcher()
        self.image_processor = ImageProcessor()
        self.overlay_engine = OverlayEngine()
        self.export_handler = ExportHandler()
        
        # State
        self.radio_data: Optional[RadioImageData] = None
        self.optical_data: Optional[ColorCompositeData] = None
        self.optical_rgb: Optional[np.ndarray] = None
        self.overlay_image: Optional[np.ndarray] = None
        self.reprojected_radio: Optional[np.ndarray] = None
        self.fetch_thread: Optional[FetchThread] = None
        
        self._setup_ui()
        self._setup_menus()
        self._setup_toolbar()
        self._connect_signals()
        
        # Load settings
        self.settings = QSettings('RadioOpticalOverlay', 'MainWindow')
        self._restore_geometry()
        
        self.statusBar().showMessage("Ready - Load a radio FITS image to begin")
    
    def _setup_ui(self):
        """Setup the main UI layout."""
        central = QWidget()
        self.setCentralWidget(central)
        
        layout = QHBoxLayout(central)
        layout.setContentsMargins(5, 5, 5, 5)
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Image viewer (main area)
        self.viewer = ImageViewer()
        splitter.addWidget(self.viewer)
        
        # Control panel (sidebar)
        self.control_panel = ControlPanel()
        splitter.addWidget(self.control_panel)
        
        # Set initial sizes (70% viewer, 30% controls)
        splitter.setSizes([700, 300])
        
        layout.addWidget(splitter)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
    
    def _setup_menus(self):
        """Setup application menus."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        open_action = QAction("&Open Radio FITS...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._on_open_fits)
        file_menu.addAction(open_action)
        
        file_menu.addSeparator()
        
        export_action = QAction("&Export Image...", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self._on_export)
        file_menu.addAction(export_action)
        
        export_quick_menu = file_menu.addMenu("Quick Export")
        for fmt in ['PNG', 'PDF', 'FITS']:
            action = QAction(fmt, self)
            action.triggered.connect(lambda checked, f=fmt: self._on_quick_export(f))
            export_quick_menu.addAction(action)
        
        file_menu.addSeparator()
        
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        
        prefs_action = QAction("&Preferences...", self)
        prefs_action.triggered.connect(self._on_preferences)
        edit_menu.addAction(prefs_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        fit_action = QAction("&Fit to Window", self)
        fit_action.setShortcut(QKeySequence("Ctrl+0"))
        fit_action.triggered.connect(self.viewer.fit_to_window)
        view_menu.addAction(fit_action)
        
        reset_action = QAction("&Reset View", self)
        reset_action.setShortcut(QKeySequence("Ctrl+R"))
        reset_action.triggered.connect(self.viewer.reset_view)
        view_menu.addAction(reset_action)
        
        view_menu.addSeparator()
        
        self.grid_action = QAction("Show &Grid", self)
        self.grid_action.setCheckable(True)
        self.grid_action.setShortcut(QKeySequence("G"))
        self.grid_action.triggered.connect(self._on_toggle_grid)
        view_menu.addAction(self.grid_action)
        
        self.scalebar_action = QAction("Show &Scalebar", self)
        self.scalebar_action.setCheckable(True)
        self.scalebar_action.setChecked(True)
        self.scalebar_action.triggered.connect(self._on_toggle_scalebar)
        view_menu.addAction(self.scalebar_action)
        
        self.beam_action = QAction("Show &Beam", self)
        self.beam_action.setCheckable(True)
        self.beam_action.setChecked(True)
        self.beam_action.triggered.connect(self._on_toggle_beam)
        view_menu.addAction(self.beam_action)
        
        # Overlay menu
        overlay_menu = menubar.addMenu("&Overlay")
        
        refresh_action = QAction("&Refresh Overlay", self)
        refresh_action.setShortcut(QKeySequence("F5"))
        refresh_action.triggered.connect(self._update_overlay)
        overlay_menu.addAction(refresh_action)
        
        overlay_menu.addSeparator()
        
        contour_action = QAction("Edit &Contour Levels...", self)
        contour_action.triggered.connect(self.control_panel._on_edit_levels)
        overlay_menu.addAction(contour_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QAction("&About", self)
        about_action.triggered.connect(self._on_about)
        help_menu.addAction(about_action)
    
    def _setup_toolbar(self):
        """Setup the toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        
        # Open button
        open_btn = QAction("📂 Open", self)
        open_btn.setToolTip("Open Radio FITS Image")
        open_btn.triggered.connect(self._on_open_fits)
        toolbar.addAction(open_btn)
        
        # Fetch button
        self.fetch_action = QAction("🌐 Fetch", self)
        self.fetch_action.setToolTip("Fetch Optical Background")
        self.fetch_action.triggered.connect(self._on_fetch_optical)
        toolbar.addAction(self.fetch_action)
        
        # Cancel button (hidden by default)
        self.cancel_action = QAction("❌ Cancel", self)
        self.cancel_action.setToolTip("Cancel Fetch")
        self.cancel_action.triggered.connect(self._on_cancel_fetch)
        self.cancel_action.setVisible(False)
        toolbar.addAction(self.cancel_action)
        
        toolbar.addSeparator()
        
        # Zoom buttons
        zoom_in_btn = QAction("🔍+", self)
        zoom_in_btn.setToolTip("Zoom In")
        zoom_in_btn.triggered.connect(self.viewer.canvas.zoom_in)
        toolbar.addAction(zoom_in_btn)
        
        zoom_out_btn = QAction("🔍-", self)
        zoom_out_btn.setToolTip("Zoom Out")
        zoom_out_btn.triggered.connect(self.viewer.canvas.zoom_out)
        toolbar.addAction(zoom_out_btn)
        
        fit_btn = QAction("⬜", self)
        fit_btn.setToolTip("Fit to Window")
        fit_btn.triggered.connect(self.viewer.fit_to_window)
        toolbar.addAction(fit_btn)
        
        toolbar.addSeparator()
        
        # Export button
        export_btn = QAction("💾 Export", self)
        export_btn.setToolTip("Export Image")
        export_btn.triggered.connect(self._on_export)
        toolbar.addAction(export_btn)
        
        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(
            spacer.sizePolicy().horizontalPolicy(),
            spacer.sizePolicy().verticalPolicy()
        )
        toolbar.addWidget(spacer)
        
        # Zoom indicator
        self.zoom_label = QLabel("100%")
        toolbar.addWidget(self.zoom_label)
    
    def _connect_signals(self):
        """Connect UI signals."""
        # Control panel signals
        self.control_panel.load_radio_clicked.connect(self._on_open_fits)
        self.control_panel.fetch_optical_clicked.connect(self._on_fetch_optical)
        self.control_panel.settings_changed.connect(self._on_settings_changed)
        self.control_panel.export_clicked.connect(self._on_quick_export)
        self.control_panel.load_custom_rgb_clicked.connect(self._on_load_custom_rgb)
        
        # Viewer signals
        self.viewer.zoom_changed.connect(self._on_zoom_changed)
    
    def _on_open_fits(self):
        """Open a FITS file."""
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Open Radio FITS Image",
            "",
            "FITS Files (*.fits *.fit *.fts);;All Files (*)"
        )
        
        if not filepath:
            return
        
        try:
            self.radio_data = self.fits_handler.load_fits(filepath)
            
            # Update control panel info
            self.control_panel.update_radio_info(
                filepath,
                self.radio_data.center_coord.ra.deg,
                self.radio_data.center_coord.dec.deg,
                self.radio_data.fov_deg[0],
                self.radio_data.fov_deg[1],
                self.radio_data.rms,
                self.radio_data.unit
            )
            
            # Display radio image as grayscale initially
            stretched = self.image_processor.stretch_image(self.radio_data.data)
            rgb = np.stack([stretched, stretched, stretched], axis=-1)
            
            self.viewer.set_image(rgb, self.radio_data.wcs)
            
            # Set beam and scalebar
            if self.radio_data.beam_major:
                self.viewer.set_beam(
                    self.radio_data.beam_major,
                    self.radio_data.beam_minor,
                    self.radio_data.beam_pa
                )
            
            # Calculate appropriate scalebar
            fov_arcsec = self.radio_data.fov_deg[0] * 3600
            scalebar_size = CoordinateHelper.calculate_scalebar_size(self.radio_data.fov_deg[0])
            self.viewer.set_scalebar(scalebar_size)
            
            self.viewer.fit_to_window()
            self.statusBar().showMessage(f"Loaded: {os.path.basename(filepath)}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load FITS file:\n{e}")
    
    def _on_fetch_optical(self):
        """Fetch optical background data."""
        if self.radio_data is None:
            QMessageBox.warning(self, "Warning", "Please load a radio image first.")
            return
        
        survey = self.control_panel.settings.survey
        
        # Show cancel button, hide fetch button
        self.fetch_action.setVisible(False)
        self.cancel_action.setVisible(True)
        
        # Start fetch in background thread
        self.control_panel.show_fetch_progress(True)
        self.statusBar().showMessage(f"Fetching {survey} data...")
        
        # Use high resolution now that caching is in place
        pixels = (1024, 1024)
        
        self.fetch_thread = FetchThread(
            self.survey_fetcher,
            self.radio_data.center_coord,
            self.radio_data.fov_deg,
            survey,
            pixels
        )
        self.fetch_thread.finished.connect(self._on_fetch_complete)
        self.fetch_thread.progress.connect(self._on_fetch_progress)
        self.fetch_thread.start()
    
    def _on_cancel_fetch(self):
        """Cancel the ongoing fetch operation."""
        if self.fetch_thread is not None and self.fetch_thread.isRunning():
            self.fetch_thread.cancel()
            self.statusBar().showMessage("Cancelling...")
    
    def _on_fetch_progress(self, message: str, current: int, total: int):
        """Handle fetch progress updates."""
        self.statusBar().showMessage(f"{message} ({current+1}/{total})")
    
    def _on_fetch_complete(self, result):
        """Handle fetch completion."""
        # Restore buttons
        self.fetch_action.setVisible(True)
        self.cancel_action.setVisible(False)
        self.control_panel.show_fetch_progress(False)
        
        if isinstance(result, Exception):
            QMessageBox.critical(self, "Error", f"Failed to fetch optical data:\n{result}")
            self.statusBar().showMessage("Fetch failed")
            return
        
        self.optical_data = result
        
        # Create color composite using selected method
        self._create_optical_rgb()
        
        # Reproject radio to optical WCS
        self.reprojected_radio = self.image_processor.reproject_to_target(
            self.radio_data.data,
            self.radio_data.wcs,
            self.optical_data.wcs,
            self.optical_rgb.shape[:2]
        )
        
        # Update overlay
        self._update_overlay()
        
        self.statusBar().showMessage(f"Fetched {self.optical_data.survey} background")
    
    def _on_load_custom_rgb(self):
        """
        Handle loading custom RGB images for optical background.
        
        Opens a dialog for the user to select three images (R, G, B channels)
        and loads them as the optical background.
        """
        if self.radio_data is None:
            QMessageBox.warning(
                self, "No Radio Image",
                "Please load a radio FITS file first."
            )
            return
        
        dialog = CustomRGBDialog(self)
        if dialog.exec() != CustomRGBDialog.DialogCode.Accepted:
            return
        
        r_file, g_file, b_file = dialog.get_files()
        
        try:
            self.statusBar().showMessage("Loading custom RGB images...")
            QApplication.processEvents()
            
            # Load the images
            r_data, r_wcs = self._load_image_channel(r_file)
            g_data, g_wcs = self._load_image_channel(g_file)
            b_data, b_wcs = self._load_image_channel(b_file)
            
            # Use WCS from first file that has it, or fall back to radio WCS
            wcs = r_wcs or g_wcs or b_wcs or self.radio_data.wcs
            
            # Ensure all images have same shape - resize to match first image
            target_shape = r_data.shape
            if g_data.shape != target_shape:
                g_data = self._resize_array(g_data, target_shape)
            if b_data.shape != target_shape:
                b_data = self._resize_array(b_data, target_shape)
            
            # Create ColorCompositeData
            self.optical_data = ColorCompositeData(
                red=r_data,
                green=g_data,
                blue=b_data,
                wcs=wcs,
                survey="Custom RGB",
                bands=("R", "G", "B")
            )
            
            # Create RGB composite
            self._create_optical_rgb()
            
            # Reproject radio to optical WCS
            self.reprojected_radio = self.image_processor.reproject_to_target(
                self.radio_data.data,
                self.radio_data.wcs,
                self.optical_data.wcs,
                self.optical_rgb.shape[:2]
            )
            
            # Update overlay
            self._update_overlay()
            
            # Update control panel label
            self.control_panel.update_custom_rgb_info(r_file, g_file, b_file)
            
            self.statusBar().showMessage("Loaded custom RGB background")
            
        except Exception as e:
            QMessageBox.critical(
                self, "Error",
                f"Failed to load custom RGB images:\n{e}"
            )
            self.statusBar().showMessage("Custom RGB load failed")
    
    def _load_image_channel(self, filepath: str):
        """
        Load a single image channel from file.
        
        Parameters
        ----------
        filepath : str
            Path to the image file
            
        Returns
        -------
        tuple
            (data array, WCS or None)
        """
        from astropy.io import fits
        from astropy.wcs import WCS
        from PIL import Image
        
        ext = os.path.splitext(filepath)[1].lower()
        
        if ext in ['.fits', '.fit', '.fts']:
            # Load FITS file
            with fits.open(filepath) as hdul:
                # Find data HDU
                for hdu in hdul:
                    if hdu.data is not None and len(hdu.data.shape) >= 2:
                        data = np.squeeze(hdu.data).astype(np.float64)
                        # Handle 2D slicing for 3D/4D cubes
                        while len(data.shape) > 2:
                            data = data[0]
                        try:
                            wcs = WCS(hdu.header, naxis=2)
                            if not wcs.has_celestial:
                                wcs = None
                        except:
                            wcs = None
                        return data, wcs
            raise ValueError(f"No valid image data found in {filepath}")
        else:
            # Load regular image (PNG, JPEG, TIFF)
            img = Image.open(filepath)
            # Convert to grayscale if needed
            if img.mode in ['RGB', 'RGBA']:
                img = img.convert('L')
            data = np.array(img, dtype=np.float64)
            return data, None
    
    def _resize_array(self, arr: np.ndarray, target_shape: tuple) -> np.ndarray:
        """
        Resize an array to match target shape.
        
        Parameters
        ----------
        arr : np.ndarray
            Input array
        target_shape : tuple
            Target (height, width)
            
        Returns
        -------
        np.ndarray
            Resized array
        """
        from scipy.ndimage import zoom
        
        zoom_factors = (target_shape[0] / arr.shape[0], 
                       target_shape[1] / arr.shape[1])
        return zoom(arr, zoom_factors, order=1)

    def _create_optical_rgb(self):
        """Create optical RGB composite using current settings."""
        if self.optical_data is None:
            return
        
        settings = self.control_panel.settings
        
        if settings.rgb_method == 'lupton':
            self.optical_rgb = self.image_processor.create_lupton_rgb(
                self.optical_data.red,
                self.optical_data.green,
                self.optical_data.blue,
                stretch=settings.stretch_scale,
                Q=settings.stretch_q
            )
        elif settings.rgb_method == 'zscale':
            self.optical_rgb = self.image_processor.create_zscale_rgb(
                self.optical_data.red,
                self.optical_data.green,
                self.optical_data.blue,
                stretch_type=settings.stretch_type,
                asinh_a=settings.asinh_a,
                black_point_sigma=1.0
            )
        else:  # 'balanced' (default)
            self.optical_rgb = self.image_processor.create_balanced_rgb(
                self.optical_data.red,
                self.optical_data.green,
                self.optical_data.blue,
                percentile_low=settings.percentile_low,
                percentile_high=settings.percentile_high,
                stretch_type=settings.stretch_type,
                asinh_a=settings.asinh_a
            )
    
    def _on_settings_changed(self, settings: OverlaySettings):
        """Handle settings changes."""
        # Update optical RGB if stretch changed
        if self.optical_data is not None:
            self._create_optical_rgb()
        
        # Update annotation overlays visibility and style (always)
        self.viewer.canvas._show_grid = settings.show_grid
        self.viewer.canvas._grid_color = settings.grid_color
        self.viewer.canvas._grid_linewidth = settings.grid_linewidth
        self.viewer.canvas._grid_linestyle = settings.grid_linestyle
        self.viewer.canvas._show_scalebar = settings.show_scalebar
        self.viewer.canvas._show_beam = settings.show_beam
        self.viewer.canvas._show_compass = getattr(settings, 'show_compass', False)
        self.viewer.canvas._compass_color = getattr(settings, 'compass_color', '#ffffff')
        
        # Update overlay if data available
        self._update_overlay()
        
        # Force canvas repaint for annotation changes
        self.viewer.canvas.update()
    
    def _update_overlay(self):
        """Update the overlay image."""
        if self.optical_rgb is None or self.reprojected_radio is None:
            return
        
        settings = self.control_panel.settings
        
        # Create contour settings
        contour_settings = ContourSettings(
            enabled=settings.contours_enabled,
            sigma_levels=settings.contour_levels_sigma,
            color=settings.contour_color,
            negative_color=settings.negative_color,
            linewidth=settings.contour_linewidth,
            smooth_sigma=settings.contour_smooth,
            show_negative=settings.show_negative
        )
        
        # Create heatmap settings
        heatmap_settings = HeatmapSettings(
            enabled=settings.heatmap_enabled,
            colormap=settings.heatmap_cmap,
            alpha=settings.heatmap_alpha,
            vmin_sigma=settings.heatmap_vmin_sigma,
            vmax_sigma=settings.heatmap_vmax_sigma,
            stretch=settings.heatmap_stretch,
            smooth_sigma=settings.contour_smooth
        )
        
        # Create overlay
        if settings.contours_enabled and settings.heatmap_enabled:
            self.overlay_image = self.overlay_engine.create_combined_overlay(
                self.reprojected_radio,
                self.radio_data.rms,
                self.optical_rgb,
                contour_settings,
                heatmap_settings
            )
        elif settings.contours_enabled:
            self.overlay_image = self.overlay_engine.create_contours_overlay(
                self.reprojected_radio,
                self.radio_data.rms,
                self.optical_rgb,
                contour_settings
            )
        elif settings.heatmap_enabled:
            self.overlay_image = self.overlay_engine.create_heatmap_overlay(
                self.reprojected_radio,
                self.radio_data.rms,
                self.optical_rgb,
                heatmap_settings
            )
        else:
            self.overlay_image = self.optical_rgb.copy()
        
        # Update display
        self.viewer.set_image(self.overlay_image, self.optical_data.wcs)
    
    def _on_export(self):
        """Open export dialog."""
        if self.overlay_image is None:
            QMessageBox.warning(self, "Warning", "No image to export.")
            return
        
        dialog = ExportDialog(self)
        if dialog.exec():
            export_settings = dialog.get_settings()
            self._do_export(export_settings)
    
    def _on_quick_export(self, format: str):
        """Quick export in specified format."""
        if self.overlay_image is None:
            QMessageBox.warning(self, "Warning", "No image to export.")
            return
        
        format = format.lower()
        ext_map = {'png': '*.png', 'pdf': '*.pdf', 'fits': '*.fits', 'jpeg': '*.jpg'}
        
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            f"Export as {format.upper()}",
            f"overlay.{format}",
            f"{format.upper()} Files ({ext_map.get(format, '*.*')})"
        )
        
        if not filepath:
            return
        
        try:
            dpi = self.control_panel.get_dpi()
            wcs = self.optical_data.wcs if self.optical_data else None
            
            if format == 'png':
                self.export_handler.export_png(self.overlay_image, filepath, dpi)
            elif format == 'pdf':
                self.export_handler.export_pdf(self.overlay_image, filepath, wcs, dpi=dpi)
            elif format == 'fits':
                if wcs:
                    self.export_handler.export_fits(self.overlay_image, filepath, wcs)
                else:
                    QMessageBox.warning(self, "Warning", "No WCS available for FITS export.")
                    return
            elif format == 'jpeg':
                self.export_handler.export_jpeg(self.overlay_image, filepath, dpi=dpi)
            
            self.statusBar().showMessage(f"Exported: {filepath}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed:\n{e}")
    
    def _do_export(self, settings: dict):
        """Perform export with settings."""
        format = settings['format']
        ext_map = {'png': '.png', 'pdf': '.pdf', 'fits': '.fits', 'jpeg': '.jpg'}
        
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            f"Export as {format.upper()}",
            f"overlay{ext_map.get(format, '.png')}",
            f"{format.upper()} Files (*{ext_map.get(format, '.*')})"
        )
        
        if not filepath:
            return
        
        try:
            wcs = self.optical_data.wcs if self.optical_data else None
            
            # Build beam tuple
            beam = None
            if self.radio_data and self.radio_data.beam_major:
                beam = (
                    self.radio_data.beam_major,
                    self.radio_data.beam_minor,
                    self.radio_data.beam_pa
                )
            
            # Calculate scalebar
            scalebar = None
            if settings.get('include_scalebar') and self.radio_data:
                scalebar = CoordinateHelper.calculate_scalebar_size(
                    self.radio_data.fov_deg[0]
                )
            
            if format == 'pdf' and wcs:
                self.export_handler.export_publication(
                    self.overlay_image,
                    filepath,
                    wcs,
                    beam=beam if settings.get('include_beam') else None,
                    scalebar_arcsec=scalebar,
                    title=settings.get('title', ''),
                    dpi=settings['dpi']
                )
            elif format == 'fits' and wcs:
                self.export_handler.export_fits(self.overlay_image, filepath, wcs)
            elif format == 'png':
                self.export_handler.export_png(
                    self.overlay_image, filepath, settings['dpi']
                )
            elif format == 'jpeg':
                self.export_handler.export_jpeg(
                    self.overlay_image, filepath,
                    quality=settings.get('quality', 95),
                    dpi=settings['dpi']
                )
            
            self.statusBar().showMessage(f"Exported: {filepath}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed:\n{e}")
    
    def _on_zoom_changed(self, zoom: float):
        """Update zoom label."""
        self.zoom_label.setText(f"{int(zoom * 100)}%")
    
    def _on_toggle_grid(self):
        """Toggle coordinate grid."""
        self.viewer.canvas.toggle_grid()
    
    def _on_toggle_scalebar(self):
        """Toggle scalebar."""
        self.viewer.canvas.toggle_scalebar()
    
    def _on_toggle_beam(self):
        """Toggle beam display."""
        self.viewer.canvas.toggle_beam()
    
    def _on_preferences(self):
        """Open preferences dialog."""
        dialog = PreferencesDialog(self)
        if dialog.exec():
            prefs = dialog.get_preferences()
            # Apply preferences...
    
    def _on_about(self):
        """Show about dialog."""
        dialog = AboutDialog(self)
        dialog.exec()
    
    def _restore_geometry(self):
        """Restore window geometry from settings."""
        geometry = self.settings.value('geometry')
        if geometry:
            self.restoreGeometry(geometry)
    
    def closeEvent(self, event):
        """Handle window close."""
        self.settings.setValue('geometry', self.saveGeometry())
        event.accept()


def main():
    """Application entry point."""
    app = QApplication(sys.argv)
    app.setApplicationName("Radio-Optical Overlay")
    app.setOrganizationName("Astronomy Tools")
    
    # Set application style
    app.setStyle('Fusion')
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
