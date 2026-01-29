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
Interactive image viewer widget with zoom/pan and coordinate display.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

import numpy as np
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QScrollArea,
    QSizePolicy, QRubberBand, QApplication
)
from PyQt6.QtCore import Qt, QPoint, QSize, QRect, pyqtSignal, QPointF
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QColor, QWheelEvent,
    QMouseEvent, QPaintEvent, QResizeEvent, QKeyEvent, QCursor
)
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from typing import Optional, Tuple, List, Callable
from dataclasses import dataclass


@dataclass
class Annotation:
    """Base class for annotations."""
    x: float
    y: float
    color: str = 'cyan'
    visible: bool = True


@dataclass
class TextAnnotation(Annotation):
    """Text annotation."""
    text: str = ""
    fontsize: int = 12


@dataclass
class CircleAnnotation(Annotation):
    """Circle annotation."""
    radius: float = 10
    linewidth: float = 2


@dataclass
class ArrowAnnotation(Annotation):
    """Arrow annotation."""
    x2: float = 0
    y2: float = 0
    linewidth: float = 2


class ImageCanvas(QWidget):
    """Canvas widget for displaying and interacting with astronomical images."""
    
    # Signals
    mouse_moved = pyqtSignal(float, float)  # x, y in image coords
    mouse_clicked = pyqtSignal(float, float, int)  # x, y, button
    zoom_changed = pyqtSignal(float)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self._image: Optional[np.ndarray] = None
        self._pixmap: Optional[QPixmap] = None
        self._wcs: Optional[WCS] = None
        
        # View state
        self._zoom = 1.0
        self._pan_offset = QPointF(0, 0)
        self._is_panning = False
        self._pan_start = QPoint()
        
        # Interaction mode
        self._mode = 'pan'  # 'pan', 'zoom', 'annotate'
        
        # Overlays
        self._show_grid = False
        self._show_scalebar = True
        self._show_beam = True
        self._show_compass = False
        self._grid_lines: List = []
        self._annotations: List[Annotation] = []
        
        # Grid style
        self._grid_color = '#ffffff'
        self._grid_linewidth = 0.5
        self._grid_linestyle = '-'
        
        # Compass style
        self._compass_color = '#ffffff'
        
        # Beam info
        self._beam: Optional[Tuple[float, float, float]] = None
        self._scalebar_arcsec: Optional[float] = None
        
        # Contour data
        self._contour_image: Optional[np.ndarray] = None
        
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(400, 400)
        
    def set_image(self, image: np.ndarray, wcs: Optional[WCS] = None):
        """
        Set the image to display.
        
        Parameters
        ----------
        image : np.ndarray
            RGB image, shape (ny, nx, 3), values in [0, 1] or [0, 255]
        wcs : WCS, optional
            WCS for coordinate display
        """
        self._image = image.copy()
        self._wcs = wcs
        self._update_pixmap()
        self.update()
    
    def set_wcs(self, wcs: WCS):
        """Set WCS for coordinate transformations."""
        self._wcs = wcs
    
    def set_beam(self, major: float, minor: float, pa: float):
        """Set beam parameters (arcsec, arcsec, degrees)."""
        self._beam = (major, minor, pa)
        self.update()
    
    def set_scalebar(self, arcsec: float):
        """Set scalebar size in arcseconds."""
        self._scalebar_arcsec = arcsec
        self.update()
    
    def _update_pixmap(self):
        """Convert numpy array to QPixmap."""
        if self._image is None:
            return
        
        img = self._image
        
        # Ensure uint8
        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)
        
        # Ensure contiguous
        img = np.ascontiguousarray(img)
        
        h, w = img.shape[:2]
        if img.ndim == 3:
            bytes_per_line = 3 * w
            qimage = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        else:
            bytes_per_line = w
            qimage = QImage(img.data, w, h, bytes_per_line, QImage.Format.Format_Grayscale8)
        
        self._pixmap = QPixmap.fromImage(qimage.copy())
    
    def paintEvent(self, event: QPaintEvent):
        """Paint the image and overlays."""
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            
            # Fill background
            painter.fillRect(self.rect(), QColor(30, 30, 30))
            
            if self._pixmap is None:
                # Show placeholder text
                painter.setPen(QColor(150, 150, 150))
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                               "Load a radio image to begin")
                return
            
            # Calculate scaled size and position
            scaled_size = self._pixmap.size() * self._zoom
            
            # Center the image
            x = (self.width() - scaled_size.width()) / 2 + self._pan_offset.x()
            y = (self.height() - scaled_size.height()) / 2 + self._pan_offset.y()
            
            # Draw image
            target_rect = QRect(int(x), int(y), int(scaled_size.width()), int(scaled_size.height()))
            painter.drawPixmap(target_rect, self._pixmap)
            
            # Draw overlays
            if self._show_grid and self._wcs:
                self._draw_grid(painter, x, y, scaled_size)
            
            if self._show_scalebar and self._scalebar_arcsec and self._wcs:
                self._draw_scalebar(painter, x, y, scaled_size)
            
            if self._show_beam and self._beam and self._wcs:
                self._draw_beam(painter, x, y, scaled_size)
            
            if self._show_compass and self._wcs:
                self._draw_compass(painter, x, y, scaled_size)
            
            # Draw annotations
            for ann in self._annotations:
                if ann.visible:
                    self._draw_annotation(painter, ann, x, y, scaled_size)
        finally:
            painter.end()
    
    def _draw_grid(self, painter: QPainter, x: float, y: float, size: QSize):
        """
        Draw coordinate grid overlay with axis labels.
        
        Draws a WCS-based coordinate grid on the image with RA/Dec labels
        along the axes.
        """
        color = QColor(self._grid_color)
        color.setAlpha(128)
        pen = QPen(color)
        pen.setWidthF(self._grid_linewidth)
        
        # Map line style
        style_map = {
            '-': Qt.PenStyle.SolidLine,
            '--': Qt.PenStyle.DashLine,
            ':': Qt.PenStyle.DotLine,
            '-.': Qt.PenStyle.DashDotLine
        }
        pen.setStyle(style_map.get(self._grid_linestyle, Qt.PenStyle.SolidLine))
        painter.setPen(pen)
        
        if self._image is None:
            return
        
        h, w = self._image.shape[:2]
        scale = self._zoom
        
        # Set up font for labels
        label_color = QColor(self._grid_color)
        label_pen = QPen(label_color)
        font = painter.font()
        font.setPointSize(9)
        painter.setFont(font)
        
        n_grid = 5  # Number of grid divisions
        
        # Draw grid lines and labels
        for i in range(1, n_grid):
            # Vertical lines
            gx = x + (w * i / n_grid) * scale
            painter.setPen(pen)
            painter.drawLine(int(gx), int(y), int(gx), int(y + h * scale))
            
            # Horizontal lines
            gy = y + (h * i / n_grid) * scale
            painter.drawLine(int(x), int(gy), int(x + w * scale), int(gy))
            
            # Add coordinate labels if WCS is available
            if self._wcs is not None:
                painter.setPen(label_pen)
                
                # Label for vertical line (RA) - at bottom
                img_x = w * i / n_grid
                img_y = h / 2
                try:
                    coord = self._wcs.pixel_to_world(img_x, img_y)
                    if coord is not None:
                        ra_str = coord.ra.to_string(unit=u.hour, sep='h', precision=0)
                        # Remove last part if too long
                        if len(ra_str) > 8:
                            ra_str = coord.ra.to_string(unit=u.hour, sep=':', precision=0)
                        painter.drawText(int(gx - 25), int(y + h * scale + 15), ra_str)
                except Exception:
                    pass
                
                # Label for horizontal line (Dec) - at left
                img_x = w / 2
                img_y = h - (h * i / n_grid)  # Flip for astronomical convention
                try:
                    coord = self._wcs.pixel_to_world(img_x, img_y)
                    if coord is not None:
                        dec_str = coord.dec.to_string(unit=u.deg, sep='°', precision=0, alwayssign=True)
                        if len(dec_str) > 8:
                            dec_str = coord.dec.to_string(unit=u.deg, sep=':', precision=0, alwayssign=True)
                        painter.drawText(int(x - 50), int(gy + 4), dec_str)
                except Exception:
                    pass
    
    def _draw_scalebar(self, painter: QPainter, x: float, y: float, size: QSize):
        """Draw scale bar."""
        if self._image is None or self._wcs is None:
            return
        
        # Get pixel scale, handling Quantity objects
        try:
            pixel_scales = self._wcs.proj_plane_pixel_scales()
            if hasattr(pixel_scales[0], 'value'):
                pixel_scale = float(pixel_scales[0].value) * 3600  # deg to arcsec
            else:
                pixel_scale = float(pixel_scales[0]) * 3600
        except Exception:
            pixel_scale = 1.0
        
        if pixel_scale <= 0:
            return
            
        scalebar_pixels = self._scalebar_arcsec / pixel_scale
        
        # Scale for zoom
        scalebar_display = scalebar_pixels * self._zoom
        
        # Position in lower right
        h, w = self._image.shape[:2]
        bar_x = x + w * self._zoom - scalebar_display - 20
        bar_y = y + h * self._zoom - 30
        
        # Draw bar
        pen = QPen(QColor(255, 255, 255))
        pen.setWidth(3)
        painter.setPen(pen)
        painter.drawLine(int(bar_x), int(bar_y), int(bar_x + scalebar_display), int(bar_y))
        
        # Draw label
        if self._scalebar_arcsec >= 60:
            label = f"{self._scalebar_arcsec/60:.0f}'"
        else:
            label = f'{self._scalebar_arcsec:.0f}"'
        
        painter.drawText(int(bar_x + scalebar_display/2 - 15), int(bar_y - 5), label)
    
    def _draw_beam(self, painter: QPainter, x: float, y: float, size: QSize):
        """Draw beam ellipse."""
        if self._image is None or self._wcs is None or self._beam is None:
            return
        
        bmaj, bmin, bpa = self._beam
        
        # Get pixel scale, handling Quantity objects
        try:
            pixel_scales = self._wcs.proj_plane_pixel_scales()
            if hasattr(pixel_scales[0], 'value'):
                pixel_scale = float(pixel_scales[0].value) * 3600  # deg to arcsec
            else:
                pixel_scale = float(pixel_scales[0]) * 3600
        except Exception:
            # Fallback
            pixel_scale = 1.0
        
        if pixel_scale <= 0:
            return
        
        # Convert beam size to pixels
        bmaj_pix = bmaj / pixel_scale * self._zoom
        bmin_pix = bmin / pixel_scale * self._zoom
        
        # Position in lower left
        h, w = self._image.shape[:2]
        beam_x = x + bmaj_pix + 20
        beam_y = y + h * self._zoom - bmaj_pix - 20
        
        # Draw filled ellipse
        painter.save()
        painter.translate(beam_x, beam_y)
        painter.rotate(-bpa)  # Matplotlib convention
        
        painter.setPen(QPen(QColor(0, 0, 0)))
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(QPointF(0, 0), bmin_pix/2, bmaj_pix/2)
        
        painter.restore()
    
    def _draw_compass(self, painter: QPainter, x: float, y: float, size: QSize):
        """Draw N-E direction compass marker."""
        if self._image is None or self._wcs is None:
            return
        
        # Arrow length in display pixels
        arrow_length = 40
        
        # Position in upper right corner
        h, w = self._image.shape[:2]
        center_x = x + w * self._zoom - 50
        center_y = y + 50
        
        # Draw compass arrows
        color = QColor(self._compass_color)
        pen = QPen(color)
        pen.setWidth(2)
        painter.setPen(pen)
        
        # North arrow (pointing up in display)
        n_end_x = center_x
        n_end_y = center_y - arrow_length
        painter.drawLine(int(center_x), int(center_y), int(n_end_x), int(n_end_y))
        # Arrow head for N
        painter.drawLine(int(n_end_x), int(n_end_y), int(n_end_x - 5), int(n_end_y + 8))
        painter.drawLine(int(n_end_x), int(n_end_y), int(n_end_x + 5), int(n_end_y + 8))
        
        # East arrow (pointing left in display - astronomical convention)
        e_end_x = center_x - arrow_length
        e_end_y = center_y
        painter.drawLine(int(center_x), int(center_y), int(e_end_x), int(e_end_y))
        # Arrow head for E
        painter.drawLine(int(e_end_x), int(e_end_y), int(e_end_x + 8), int(e_end_y - 5))
        painter.drawLine(int(e_end_x), int(e_end_y), int(e_end_x + 8), int(e_end_y + 5))
        
        # Labels
        font = painter.font()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(int(n_end_x - 4), int(n_end_y - 5), "N")
        painter.drawText(int(e_end_x - 12), int(e_end_y + 4), "E")
    
    def _draw_annotation(self, painter: QPainter, ann: Annotation, 
                         x: float, y: float, size: QSize):
        """Draw an annotation."""
        # Convert image coords to display coords
        ax = x + ann.x * self._zoom
        ay = y + (self._image.shape[0] - ann.y) * self._zoom  # Flip Y
        
        color = QColor(ann.color)
        pen = QPen(color)
        
        if isinstance(ann, TextAnnotation):
            painter.setPen(pen)
            font = painter.font()
            font.setPointSize(ann.fontsize)
            painter.setFont(font)
            painter.drawText(int(ax), int(ay), ann.text)
            
        elif isinstance(ann, CircleAnnotation):
            pen.setWidth(int(ann.linewidth))
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            radius = ann.radius * self._zoom
            painter.drawEllipse(QPointF(ax, ay), radius, radius)
            
        elif isinstance(ann, ArrowAnnotation):
            pen.setWidth(int(ann.linewidth))
            painter.setPen(pen)
            ax2 = x + ann.x2 * self._zoom
            ay2 = y + (self._image.shape[0] - ann.y2) * self._zoom
            painter.drawLine(int(ax), int(ay), int(ax2), int(ay2))
    
    def wheelEvent(self, event: QWheelEvent):
        """Handle mouse wheel for zooming."""
        delta = event.angleDelta().y()
        
        # Get mouse position relative to image center
        mouse_pos = event.position()
        
        if delta > 0:
            zoom_factor = 1.1
        else:
            zoom_factor = 0.9
        
        new_zoom = self._zoom * zoom_factor
        new_zoom = max(0.1, min(10.0, new_zoom))  # Clamp zoom
        
        # Adjust pan to zoom toward mouse position
        if self._image is not None:
            h, w = self._image.shape[:2]
            center_x = self.width() / 2 + self._pan_offset.x()
            center_y = self.height() / 2 + self._pan_offset.y()
            
            # Vector from center to mouse
            dx = mouse_pos.x() - center_x
            dy = mouse_pos.y() - center_y
            
            # Adjust pan offset
            scale_change = new_zoom / self._zoom - 1
            self._pan_offset -= QPointF(dx * scale_change, dy * scale_change)
        
        self._zoom = new_zoom
        self.zoom_changed.emit(self._zoom)
        self.update()
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse press."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._mode == 'pan':
                self._is_panning = True
                self._pan_start = event.pos()
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            else:
                # Emit click for annotation placement
                img_coords = self._display_to_image(event.pos())
                if img_coords:
                    self.mouse_clicked.emit(img_coords[0], img_coords[1], 1)
    
    def mouseReleaseEvent(self, event: QMouseEvent):
        """Handle mouse release."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._is_panning = False
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
    
    def mouseMoveEvent(self, event: QMouseEvent):
        """Handle mouse movement."""
        if self._is_panning:
            delta = event.pos() - self._pan_start
            self._pan_offset += QPointF(delta.x(), delta.y())
            self._pan_start = event.pos()
            self.update()
        
        # Emit image coordinates
        img_coords = self._display_to_image(event.pos())
        if img_coords:
            self.mouse_moved.emit(img_coords[0], img_coords[1])
    
    def keyPressEvent(self, event: QKeyEvent):
        """Handle key presses."""
        if event.key() == Qt.Key.Key_0:
            self.reset_view()
        elif event.key() == Qt.Key.Key_Plus or event.key() == Qt.Key.Key_Equal:
            self.zoom_in()
        elif event.key() == Qt.Key.Key_Minus:
            self.zoom_out()
        elif event.key() == Qt.Key.Key_G:
            self.toggle_grid()
    
    def _display_to_image(self, pos: QPoint) -> Optional[Tuple[float, float]]:
        """Convert display coordinates to image coordinates."""
        if self._image is None:
            return None
        
        h, w = self._image.shape[:2]
        scaled_size = QSize(int(w * self._zoom), int(h * self._zoom))
        
        # Image position on display
        x = (self.width() - scaled_size.width()) / 2 + self._pan_offset.x()
        y = (self.height() - scaled_size.height()) / 2 + self._pan_offset.y()
        
        # Convert to image coordinates
        img_x = (pos.x() - x) / self._zoom
        img_y = h - (pos.y() - y) / self._zoom  # Flip Y for astronomical convention
        
        if 0 <= img_x < w and 0 <= img_y < h:
            return (img_x, img_y)
        return None
    
    def get_sky_coords(self, img_x: float, img_y: float) -> Optional[SkyCoord]:
        """Get sky coordinates for image position."""
        if self._wcs is None:
            return None
        
        try:
            return self._wcs.pixel_to_world(img_x, img_y)
        except Exception:
            return None
    
    def reset_view(self):
        """Reset zoom and pan."""
        self._zoom = 1.0
        self._pan_offset = QPointF(0, 0)
        self.zoom_changed.emit(self._zoom)
        self.update()
    
    def zoom_in(self):
        """Zoom in."""
        self._zoom = min(10.0, self._zoom * 1.2)
        self.zoom_changed.emit(self._zoom)
        self.update()
    
    def zoom_out(self):
        """Zoom out."""
        self._zoom = max(0.1, self._zoom / 1.2)
        self.zoom_changed.emit(self._zoom)
        self.update()
    
    def fit_to_window(self):
        """Fit image to window."""
        if self._image is None:
            return
        
        h, w = self._image.shape[:2]
        zoom_x = self.width() / w
        zoom_y = self.height() / h
        self._zoom = min(zoom_x, zoom_y) * 0.95
        self._pan_offset = QPointF(0, 0)
        self.zoom_changed.emit(self._zoom)
        self.update()
    
    def toggle_grid(self):
        """Toggle coordinate grid."""
        self._show_grid = not self._show_grid
        self.update()
    
    def toggle_scalebar(self):
        """Toggle scalebar."""
        self._show_scalebar = not self._show_scalebar
        self.update()
    
    def toggle_beam(self):
        """Toggle beam display."""
        self._show_beam = not self._show_beam
        self.update()
    
    def add_annotation(self, annotation: Annotation):
        """Add an annotation."""
        self._annotations.append(annotation)
        self.update()
    
    def clear_annotations(self):
        """Clear all annotations."""
        self._annotations.clear()
        self.update()
    
    def set_mode(self, mode: str):
        """Set interaction mode ('pan', 'zoom', 'annotate')."""
        self._mode = mode
    
    def get_current_image(self) -> Optional[np.ndarray]:
        """Get the current displayed image."""
        return self._image.copy() if self._image is not None else None


class ImageViewer(QWidget):
    """Complete image viewer widget with status bar."""
    
    # Signals
    coordinates_changed = pyqtSignal(str)  # Formatted coordinate string
    zoom_changed = pyqtSignal(float)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        self.canvas = ImageCanvas()
        self.status_label = QLabel("Ready")
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.status_label)
        
        # Connect signals
        self.canvas.mouse_moved.connect(self._on_mouse_moved)
        self.canvas.zoom_changed.connect(self.zoom_changed)
    
    def _on_mouse_moved(self, x: float, y: float):
        """Handle mouse movement and update status."""
        status = f"Pixel: ({x:.1f}, {y:.1f})"
        
        if self.canvas._wcs is not None:
            coord = self.canvas.get_sky_coords(x, y)
            if coord:
                ra_str = coord.ra.to_string(unit=u.hour, sep=':', precision=2)
                dec_str = coord.dec.to_string(unit=u.deg, sep=':', precision=1, alwayssign=True)
                status += f"  |  RA: {ra_str}  Dec: {dec_str}"
        
        self.status_label.setText(status)
        self.coordinates_changed.emit(status)
    
    def set_image(self, image: np.ndarray, wcs: Optional[WCS] = None):
        """Set the displayed image."""
        self.canvas.set_image(image, wcs)
    
    def set_wcs(self, wcs: WCS):
        """Set WCS for coordinate display."""
        self.canvas.set_wcs(wcs)
    
    def set_beam(self, major: float, minor: float, pa: float):
        """Set beam parameters."""
        self.canvas.set_beam(major, minor, pa)
    
    def set_scalebar(self, arcsec: float):
        """Set scalebar size."""
        self.canvas.set_scalebar(arcsec)
    
    def fit_to_window(self):
        """Fit image to window."""
        self.canvas.fit_to_window()
    
    def reset_view(self):
        """Reset zoom and pan."""
        self.canvas.reset_view()
