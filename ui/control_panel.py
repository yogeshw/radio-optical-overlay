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
Control panel widget for radio-optical overlay settings.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel,
    QPushButton, QComboBox, QSlider, QCheckBox, QSpinBox,
    QDoubleSpinBox, QLineEdit, QFileDialog, QColorDialog,
    QScrollArea, QFrame, QSizePolicy, QProgressBar
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPalette
from typing import Optional, List, Dict, Any
from dataclasses import dataclass


@dataclass
class OverlaySettings:
    """Current overlay settings."""
    # Survey settings (2MASS default - full-sky coverage)
    survey: str = '2MASS'
    
    # RGB composite method
    rgb_method: str = 'balanced'  # 'balanced', 'zscale', 'lupton'
    
    # Stretch settings
    stretch_type: str = 'asinh'  # 'linear', 'asinh', 'sqrt', 'log'
    percentile_low: float = 1.0
    percentile_high: float = 99.5
    asinh_a: float = 0.05  # Lower = more aggressive stretch
    
    # Legacy Lupton params (only used if rgb_method='lupton')
    stretch_q: float = 8.0
    stretch_scale: float = 5.0
    
    # Contour settings
    contours_enabled: bool = False  # Heatmap is default now
    contour_color: str = '#00ffff'
    contour_levels_sigma: List[float] = None
    contour_smooth: float = 0.0
    contour_linewidth: float = 1.5
    show_negative: bool = True
    negative_color: str = '#ff00ff'
    
    # Heatmap settings
    heatmap_enabled: bool = True  # Default enabled
    heatmap_cmap: str = 'hot'
    heatmap_alpha: float = 0.6
    heatmap_vmin_sigma: float = 0.3  # Min sigma value
    heatmap_vmax_sigma: float = 5.0  # Reasonable default
    heatmap_stretch: str = 'sqrt'    # linear, sqrt, log, asinh, power
    
    # Annotation settings
    show_grid: bool = False
    grid_color: str = '#ffffff'
    grid_linewidth: float = 0.5
    grid_linestyle: str = '-'  # '-', '--', ':', '-.'
    show_scalebar: bool = True
    show_beam: bool = True
    show_compass: bool = False  # N-E direction marker
    compass_color: str = '#ffffff'
    
    def __post_init__(self):
        if self.contour_levels_sigma is None:
            self.contour_levels_sigma = [3, 5, 10, 20, 50, 100]


class ColorButton(QPushButton):
    """Button that displays and selects a color."""
    
    color_changed = pyqtSignal(str)
    
    def __init__(self, color: str = '#ffffff', parent=None):
        super().__init__(parent)
        self._color = color
        self.setFixedSize(30, 24)
        self._update_style()
        self.clicked.connect(self._pick_color)
    
    def _update_style(self):
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {self._color};
                border: 1px solid #888;
                border-radius: 3px;
            }}
            QPushButton:hover {{
                border: 2px solid #fff;
            }}
        """)
    
    def _pick_color(self):
        color = QColorDialog.getColor(QColor(self._color), self)
        if color.isValid():
            self._color = color.name()
            self._update_style()
            self.color_changed.emit(self._color)
    
    def get_color(self) -> str:
        return self._color
    
    def set_color(self, color: str):
        self._color = color
        self._update_style()


class ControlPanel(QWidget):
    """Control panel for adjusting overlay settings."""
    
    # Signals
    load_radio_clicked = pyqtSignal()
    fetch_optical_clicked = pyqtSignal()
    load_custom_rgb_clicked = pyqtSignal()  # Signal for custom RGB loading
    settings_changed = pyqtSignal(OverlaySettings)
    export_clicked = pyqtSignal(str)  # format
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = OverlaySettings()
        self._setup_ui()
        
    def _setup_ui(self):
        """Setup the control panel UI."""
        # Create scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(10)
        
        # Radio Image section
        layout.addWidget(self._create_radio_section())
        
        # Optical Background section
        layout.addWidget(self._create_optical_section())
        
        # Overlay section
        layout.addWidget(self._create_overlay_section())
        
        # Annotations section
        layout.addWidget(self._create_annotations_section())
        
        # Export section
        layout.addWidget(self._create_export_section())
        
        layout.addStretch()
        
        scroll.setWidget(content)
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.addWidget(scroll)
        
        self.setMinimumWidth(280)
        self.setMaximumWidth(350)
    
    def _create_radio_section(self) -> QGroupBox:
        """Create radio image controls."""
        group = QGroupBox("Radio Image")
        layout = QVBoxLayout(group)
        
        # Load button
        self.load_radio_btn = QPushButton("📂 Load FITS...")
        self.load_radio_btn.clicked.connect(self.load_radio_clicked)
        layout.addWidget(self.load_radio_btn)
        
        # File info
        self.radio_file_label = QLabel("No file loaded")
        self.radio_file_label.setWordWrap(True)
        self.radio_file_label.setStyleSheet("color: #888;")
        layout.addWidget(self.radio_file_label)
        
        # Coordinate info
        self.coord_label = QLabel("")
        self.coord_label.setStyleSheet("font-family: monospace; font-size: 11px;")
        layout.addWidget(self.coord_label)
        
        # FOV info
        self.fov_label = QLabel("")
        self.fov_label.setStyleSheet("font-family: monospace; font-size: 11px;")
        layout.addWidget(self.fov_label)
        
        # RMS info
        self.rms_label = QLabel("")
        self.rms_label.setStyleSheet("font-family: monospace; font-size: 11px;")
        layout.addWidget(self.rms_label)
        
        return group
    
    def _create_optical_section(self) -> QGroupBox:
        """Create optical background controls."""
        group = QGroupBox("Optical Background")
        layout = QVBoxLayout(group)
        
        # Survey selection
        survey_layout = QHBoxLayout()
        survey_layout.addWidget(QLabel("Survey:"))
        self.survey_combo = QComboBox()
        # 2MASS is default as it has full-sky coverage
        self.survey_combo.addItems(['2MASS', 'WISE', 'DSS', 'SDSS', 'PanSTARRS'])
        self.survey_combo.setToolTip("2MASS and WISE have full-sky coverage")
        self.survey_combo.currentTextChanged.connect(self._on_survey_changed)
        survey_layout.addWidget(self.survey_combo)
        layout.addLayout(survey_layout)
        
        # Fetch button
        self.fetch_btn = QPushButton("🌐 Fetch Background")
        self.fetch_btn.clicked.connect(self.fetch_optical_clicked)
        layout.addWidget(self.fetch_btn)
        
        # Progress bar
        self.fetch_progress = QProgressBar()
        self.fetch_progress.setVisible(False)
        layout.addWidget(self.fetch_progress)
        
        # Separator - OR load custom
        or_layout = QHBoxLayout()
        or_line1 = QFrame()
        or_line1.setFrameShape(QFrame.Shape.HLine)
        or_line1.setStyleSheet("color: #666;")
        or_layout.addWidget(or_line1)
        or_label = QLabel(" OR ")
        or_label.setStyleSheet("color: #888;")
        or_layout.addWidget(or_label)
        or_line2 = QFrame()
        or_line2.setFrameShape(QFrame.Shape.HLine)
        or_line2.setStyleSheet("color: #666;")
        or_layout.addWidget(or_line2)
        layout.addLayout(or_layout)
        
        # Custom RGB loading
        self.load_custom_btn = QPushButton("📁 Load Custom RGB...")
        self.load_custom_btn.setToolTip("Load your own R, G, B images as background")
        self.load_custom_btn.clicked.connect(self.load_custom_rgb_clicked)
        layout.addWidget(self.load_custom_btn)
        
        # Custom RGB file labels
        self.custom_rgb_label = QLabel("")
        self.custom_rgb_label.setStyleSheet("color: #888; font-size: 10px;")
        self.custom_rgb_label.setWordWrap(True)
        layout.addWidget(self.custom_rgb_label)
        
        # Separator
        sep_line = QFrame()
        sep_line.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep_line)
        
        # RGB method selection
        rgb_layout = QHBoxLayout()
        rgb_layout.addWidget(QLabel("RGB Method:"))
        self.rgb_method_combo = QComboBox()
        self.rgb_method_combo.addItems(['Balanced', 'ZScale', 'Lupton'])
        self.rgb_method_combo.setToolTip("Balanced: Best contrast\nZScale: DS9-style\nLupton: Astronomy standard")
        self.rgb_method_combo.currentTextChanged.connect(self._on_rgb_method_changed)
        rgb_layout.addWidget(self.rgb_method_combo)
        layout.addLayout(rgb_layout)
        
        # Stretch type
        stretch_layout = QHBoxLayout()
        stretch_layout.addWidget(QLabel("Stretch:"))
        self.stretch_combo = QComboBox()
        self.stretch_combo.addItems(['asinh', 'sqrt', 'log', 'linear'])
        self.stretch_combo.currentTextChanged.connect(self._on_stretch_changed)
        stretch_layout.addWidget(self.stretch_combo)
        layout.addLayout(stretch_layout)
        
        # Contrast/asinh_a parameter (lower = more contrast)
        contrast_layout = QHBoxLayout()
        contrast_layout.addWidget(QLabel("Contrast:"))
        self.contrast_slider = QSlider(Qt.Orientation.Horizontal)
        self.contrast_slider.setRange(1, 50)  # Maps to asinh_a 0.01-0.50
        self.contrast_slider.setValue(5)  # Default 0.05
        self.contrast_slider.setToolTip("Lower = more contrast")
        self.contrast_slider.valueChanged.connect(self._on_contrast_changed)
        contrast_layout.addWidget(self.contrast_slider)
        self.contrast_label = QLabel("0.05")
        self.contrast_label.setFixedWidth(35)
        contrast_layout.addWidget(self.contrast_label)
        layout.addLayout(contrast_layout)
        
        # Black point (percentile low)
        black_layout = QHBoxLayout()
        black_layout.addWidget(QLabel("Black %:"))
        self.black_slider = QSlider(Qt.Orientation.Horizontal)
        self.black_slider.setRange(0, 100)  # 0-10% in 0.1 steps
        self.black_slider.setValue(10)  # Default 1%
        self.black_slider.setToolTip("Lower percentile for black point")
        self.black_slider.valueChanged.connect(self._on_black_changed)
        black_layout.addWidget(self.black_slider)
        self.black_label = QLabel("1.0")
        self.black_label.setFixedWidth(35)
        black_layout.addWidget(self.black_label)
        layout.addLayout(black_layout)
        
        return group
    
    def _create_overlay_section(self) -> QGroupBox:
        """Create overlay controls."""
        group = QGroupBox("Radio Overlay")
        layout = QVBoxLayout(group)
        
        # Heatmap subsection (now first and default)
        self.heatmap_check = QCheckBox("Show Heatmap")
        self.heatmap_check.setChecked(True)  # Default enabled
        self.heatmap_check.stateChanged.connect(self._on_heatmap_toggled)
        layout.addWidget(self.heatmap_check)
        
        # Heatmap colormap
        cmap_layout = QHBoxLayout()
        cmap_layout.addWidget(QLabel("  Colormap:"))
        self.heatmap_cmap_combo = QComboBox()
        self.heatmap_cmap_combo.addItems([
            'hot', 'inferno', 'plasma', 'magma', 'viridis',
            'YlOrRd', 'afmhot', 'gist_heat'
        ])
        self.heatmap_cmap_combo.currentTextChanged.connect(self._on_heatmap_cmap_changed)
        cmap_layout.addWidget(self.heatmap_cmap_combo)
        layout.addLayout(cmap_layout)
        
        # Heatmap stretch
        stretch_layout = QHBoxLayout()
        stretch_layout.addWidget(QLabel("  Stretch:"))
        self.heatmap_stretch_combo = QComboBox()
        self.heatmap_stretch_combo.addItems(['sqrt', 'linear', 'log', 'asinh', 'power'])
        self.heatmap_stretch_combo.currentTextChanged.connect(self._on_heatmap_stretch_changed)
        stretch_layout.addWidget(self.heatmap_stretch_combo)
        layout.addLayout(stretch_layout)
        
        # Heatmap min level (vmin sigma) - min value 0.3
        vmin_layout = QHBoxLayout()
        vmin_layout.addWidget(QLabel("  Min (σ):"))
        self.heatmap_vmin_spin = QDoubleSpinBox()
        self.heatmap_vmin_spin.setRange(0.3, 9.5)  # Max limited to allow max > min
        self.heatmap_vmin_spin.setSingleStep(0.1)
        self.heatmap_vmin_spin.setValue(0.3)  # Default to min
        self.heatmap_vmin_spin.setDecimals(1)
        self.heatmap_vmin_spin.setToolTip("Minimum level in sigma units (min: 0.3)")
        self.heatmap_vmin_spin.valueChanged.connect(self._on_heatmap_vmin_changed)
        vmin_layout.addWidget(self.heatmap_vmin_spin)
        layout.addLayout(vmin_layout)
        
        # Heatmap max level (vmax sigma) - range 0.5 to 10, must be > min
        vmax_layout = QHBoxLayout()
        vmax_layout.addWidget(QLabel("  Max (σ):"))
        self.heatmap_vmax_spin = QDoubleSpinBox()
        self.heatmap_vmax_spin.setRange(0.5, 10.0)
        self.heatmap_vmax_spin.setSingleStep(0.5)
        self.heatmap_vmax_spin.setValue(5.0)
        self.heatmap_vmax_spin.setDecimals(1)
        self.heatmap_vmax_spin.setToolTip("Maximum level in sigma units (0.5-10, must be > min)")
        self.heatmap_vmax_spin.valueChanged.connect(self._on_heatmap_vmax_changed)
        vmax_layout.addWidget(self.heatmap_vmax_spin)
        layout.addLayout(vmax_layout)
        
        # Heatmap opacity
        opacity_layout = QHBoxLayout()
        opacity_layout.addWidget(QLabel("  Opacity:"))
        self.heatmap_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.heatmap_opacity_slider.setRange(0, 100)
        self.heatmap_opacity_slider.setValue(60)
        self.heatmap_opacity_slider.valueChanged.connect(self._on_opacity_changed)
        opacity_layout.addWidget(self.heatmap_opacity_slider)
        self.opacity_label = QLabel("60%")
        self.opacity_label.setFixedWidth(35)
        opacity_layout.addWidget(self.opacity_label)
        layout.addLayout(opacity_layout)
        
        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(line)
        
        # Contours subsection
        self.contours_check = QCheckBox("Show Contours")
        self.contours_check.setChecked(False)  # Not default
        self.contours_check.stateChanged.connect(self._on_contours_toggled)
        layout.addWidget(self.contours_check)
        
        # Contour color
        contour_color_layout = QHBoxLayout()
        contour_color_layout.addWidget(QLabel("  Color:"))
        self.contour_color_btn = ColorButton('#00ffff')
        self.contour_color_btn.color_changed.connect(self._on_contour_color_changed)
        contour_color_layout.addWidget(self.contour_color_btn)
        contour_color_layout.addStretch()
        layout.addLayout(contour_color_layout)
        
        # Contour linewidth
        lw_layout = QHBoxLayout()
        lw_layout.addWidget(QLabel("  Line width:"))
        self.contour_lw_spin = QDoubleSpinBox()
        self.contour_lw_spin.setRange(0.5, 5.0)
        self.contour_lw_spin.setSingleStep(0.5)
        self.contour_lw_spin.setValue(1.5)
        self.contour_lw_spin.valueChanged.connect(self._on_settings_changed)
        lw_layout.addWidget(self.contour_lw_spin)
        layout.addLayout(lw_layout)
        
        # Contour levels button
        self.contour_levels_btn = QPushButton("  Edit Levels...")
        self.contour_levels_btn.clicked.connect(self._on_edit_levels)
        layout.addWidget(self.contour_levels_btn)
        
        # Negative contours
        neg_layout = QHBoxLayout()
        self.show_negative_check = QCheckBox("Show negative")
        self.show_negative_check.setChecked(True)
        self.show_negative_check.stateChanged.connect(self._on_settings_changed)
        neg_layout.addWidget(self.show_negative_check)
        self.neg_color_btn = ColorButton('#ff00ff')
        self.neg_color_btn.color_changed.connect(self._on_neg_color_changed)
        neg_layout.addWidget(self.neg_color_btn)
        layout.addLayout(neg_layout)
        
        # Smoothing (applies to both)
        smooth_layout = QHBoxLayout()
        smooth_layout.addWidget(QLabel("Smoothing:"))
        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0.0, 10.0)
        self.smooth_spin.setSingleStep(0.5)
        self.smooth_spin.setValue(0.0)
        self.smooth_spin.setSuffix(" px")
        self.smooth_spin.valueChanged.connect(self._on_settings_changed)
        smooth_layout.addWidget(self.smooth_spin)
        layout.addLayout(smooth_layout)
        
        return group
    
    def _create_annotations_section(self) -> QGroupBox:
        """Create annotation controls."""
        group = QGroupBox("Annotations")
        layout = QVBoxLayout(group)
        
        # Grid checkbox
        self.grid_check = QCheckBox("Coordinate Grid")
        self.grid_check.stateChanged.connect(self._on_grid_toggled)
        layout.addWidget(self.grid_check)
        
        # Grid style controls (indented)
        grid_style_layout = QHBoxLayout()
        grid_style_layout.addWidget(QLabel("  Color:"))
        self.grid_color_btn = ColorButton('#ffffff')
        self.grid_color_btn.color_changed.connect(self._on_grid_color_changed)
        grid_style_layout.addWidget(self.grid_color_btn)
        grid_style_layout.addWidget(QLabel(" Width:"))
        self.grid_width_spin = QDoubleSpinBox()
        self.grid_width_spin.setRange(0.1, 3.0)
        self.grid_width_spin.setSingleStep(0.1)
        self.grid_width_spin.setValue(0.5)
        self.grid_width_spin.valueChanged.connect(self._on_grid_style_changed)
        grid_style_layout.addWidget(self.grid_width_spin)
        layout.addLayout(grid_style_layout)
        
        grid_linestyle_layout = QHBoxLayout()
        grid_linestyle_layout.addWidget(QLabel("  Style:"))
        self.grid_linestyle_combo = QComboBox()
        self.grid_linestyle_combo.addItems(['Solid', 'Dashed', 'Dotted', 'Dash-dot'])
        self.grid_linestyle_combo.currentTextChanged.connect(self._on_grid_style_changed)
        grid_linestyle_layout.addWidget(self.grid_linestyle_combo)
        layout.addLayout(grid_linestyle_layout)
        
        # Scalebar checkbox
        self.scalebar_check = QCheckBox("Scale Bar")
        self.scalebar_check.setChecked(True)
        self.scalebar_check.stateChanged.connect(self._on_scalebar_toggled)
        layout.addWidget(self.scalebar_check)
        
        # Beam checkbox
        self.beam_check = QCheckBox("Beam Ellipse")
        self.beam_check.setChecked(True)
        self.beam_check.stateChanged.connect(self._on_beam_toggled)
        layout.addWidget(self.beam_check)
        
        # Compass (N-E marker) checkbox
        self.compass_check = QCheckBox("N-E Compass")
        self.compass_check.stateChanged.connect(self._on_compass_toggled)
        layout.addWidget(self.compass_check)
        
        # Add annotation button
        self.add_annotation_btn = QPushButton("✏️ Add Label...")
        layout.addWidget(self.add_annotation_btn)
        
        return group
    
    def _create_export_section(self) -> QGroupBox:
        """Create export controls."""
        group = QGroupBox("Export")
        layout = QVBoxLayout(group)
        
        # Export buttons
        btn_layout = QHBoxLayout()
        
        self.export_png_btn = QPushButton("PNG")
        self.export_png_btn.clicked.connect(lambda: self.export_clicked.emit('png'))
        btn_layout.addWidget(self.export_png_btn)
        
        self.export_pdf_btn = QPushButton("PDF")
        self.export_pdf_btn.clicked.connect(lambda: self.export_clicked.emit('pdf'))
        btn_layout.addWidget(self.export_pdf_btn)
        
        self.export_fits_btn = QPushButton("FITS")
        self.export_fits_btn.clicked.connect(lambda: self.export_clicked.emit('fits'))
        btn_layout.addWidget(self.export_fits_btn)
        
        layout.addLayout(btn_layout)
        
        # DPI setting
        dpi_layout = QHBoxLayout()
        dpi_layout.addWidget(QLabel("DPI:"))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 600)
        self.dpi_spin.setValue(150)
        dpi_layout.addWidget(self.dpi_spin)
        layout.addLayout(dpi_layout)
        
        return group
    
    # Signal handlers
    def _on_survey_changed(self, survey: str):
        self.settings.survey = survey
        self._emit_settings()
    
    def _on_rgb_method_changed(self, method: str):
        self.settings.rgb_method = method.lower()
        self._emit_settings()
    
    def _on_stretch_changed(self, stretch: str):
        self.settings.stretch_type = stretch
        self._emit_settings()
    
    def _on_contrast_changed(self, value: int):
        # Slider 1-50 maps to asinh_a 0.01-0.50
        self.settings.asinh_a = value / 100.0
        self.contrast_label.setText(f"{value/100:.2f}")
        self._emit_settings()
    
    def _on_black_changed(self, value: int):
        # Slider 0-100 maps to percentile 0-10%
        self.settings.percentile_low = value / 10.0
        self.black_label.setText(f"{value/10:.1f}")
        self._emit_settings()
    
    def _on_q_changed(self, value: int):
        self.settings.stretch_q = float(value)
        self.q_label.setText(str(value))
        self._emit_settings()
    
    def _on_contours_toggled(self, state: int):
        self.settings.contours_enabled = state == Qt.CheckState.Checked.value
        self._emit_settings()
    
    def _on_contour_color_changed(self, color: str):
        self.settings.contour_color = color
        self._emit_settings()
    
    def _on_neg_color_changed(self, color: str):
        self.settings.negative_color = color
        self._emit_settings()
    
    def _on_heatmap_toggled(self, state: int):
        self.settings.heatmap_enabled = state == Qt.CheckState.Checked.value
        self._emit_settings()
    
    def _on_heatmap_cmap_changed(self, cmap: str):
        self.settings.heatmap_cmap = cmap
        self._emit_settings()
    
    def _on_heatmap_stretch_changed(self, stretch: str):
        self.settings.heatmap_stretch = stretch
        self._emit_settings()
    
    def _on_heatmap_vmin_changed(self, value: float):
        self.settings.heatmap_vmin_sigma = value
        # Ensure max > min
        if self.heatmap_vmax_spin.value() <= value:
            self.heatmap_vmax_spin.setValue(value + 0.5)
        self._emit_settings()
    
    def _on_heatmap_vmax_changed(self, value: float):
        # Ensure max > min
        if value <= self.settings.heatmap_vmin_sigma:
            value = self.settings.heatmap_vmin_sigma + 0.5
            self.heatmap_vmax_spin.setValue(value)
        self.settings.heatmap_vmax_sigma = value
        self._emit_settings()
    
    def _on_opacity_changed(self, value: int):
        self.settings.heatmap_alpha = value / 100.0
        self.opacity_label.setText(f"{value}%")
        self._emit_settings()
    
    def _on_grid_toggled(self, state: int):
        self.settings.show_grid = state == Qt.CheckState.Checked.value
        self._emit_settings()
    
    def _on_grid_color_changed(self, color: str):
        self.settings.grid_color = color
        self._emit_settings()
    
    def _on_grid_style_changed(self):
        self.settings.grid_linewidth = self.grid_width_spin.value()
        style_map = {'Solid': '-', 'Dashed': '--', 'Dotted': ':', 'Dash-dot': '-.'}
        self.settings.grid_linestyle = style_map.get(self.grid_linestyle_combo.currentText(), '-')
        self._emit_settings()
    
    def _on_scalebar_toggled(self, state: int):
        self.settings.show_scalebar = state == Qt.CheckState.Checked.value
        self._emit_settings()
    
    def _on_beam_toggled(self, state: int):
        self.settings.show_beam = state == Qt.CheckState.Checked.value
        self._emit_settings()
    
    def _on_compass_toggled(self, state: int):
        self.settings.show_compass = state == Qt.CheckState.Checked.value
        self._emit_settings()
    
    def _on_edit_levels(self):
        """Open contour levels editor."""
        from .dialogs import ContourDialog
        dialog = ContourDialog(self.settings.contour_levels_sigma, self)
        if dialog.exec():
            self.settings.contour_levels_sigma = dialog.get_levels()
            self._emit_settings()
    
    def _on_settings_changed(self):
        self.settings.contour_linewidth = self.contour_lw_spin.value()
        self.settings.show_negative = self.show_negative_check.isChecked()
        self.settings.contour_smooth = self.smooth_spin.value()
        self._emit_settings()
    
    def _emit_settings(self):
        self.settings_changed.emit(self.settings)
    
    def update_radio_info(
        self,
        filename: str,
        center_ra: float,
        center_dec: float,
        fov_x: float,
        fov_y: float,
        rms: float,
        unit: str = "Jy/beam"
    ):
        """Update radio file info display."""
        import os
        self.radio_file_label.setText(os.path.basename(filename))
        
        # Format coordinates
        from astropy.coordinates import Angle
        import astropy.units as u
        ra_str = Angle(center_ra, unit=u.deg).to_string(unit=u.hour, sep=':', precision=1)
        dec_str = Angle(center_dec, unit=u.deg).to_string(unit=u.deg, sep=':', precision=0, alwayssign=True)
        self.coord_label.setText(f"Center: {ra_str}, {dec_str}")
        
        # Format FOV
        if fov_x >= 1:
            fov_str = f"FOV: {fov_x:.2f}° × {fov_y:.2f}°"
        else:
            fov_str = f"FOV: {fov_x*60:.1f}' × {fov_y*60:.1f}'"
        self.fov_label.setText(fov_str)
        
        # Format RMS
        if rms >= 1e-3:
            rms_str = f"RMS: {rms*1e3:.2f} mJy/beam"
        else:
            rms_str = f"RMS: {rms*1e6:.1f} μJy/beam"
        self.rms_label.setText(rms_str)
    
    def show_fetch_progress(self, show: bool = True):
        """Show/hide fetch progress bar."""
        self.fetch_progress.setVisible(show)
        if show:
            self.fetch_progress.setRange(0, 0)  # Indeterminate
    
    def update_custom_rgb_info(self, r_file: str, g_file: str, b_file: str):
        """
        Update the custom RGB file labels.
        
        Parameters
        ----------
        r_file : str
            Path to red channel file
        g_file : str
            Path to green channel file
        b_file : str
            Path to blue channel file
        """
        import os
        r_name = os.path.basename(r_file) if r_file else "None"
        g_name = os.path.basename(g_file) if g_file else "None"
        b_name = os.path.basename(b_file) if b_file else "None"
        self.custom_rgb_label.setText(f"R: {r_name}\nG: {g_name}\nB: {b_name}")
    
    def get_settings(self) -> OverlaySettings:
        """Get current settings."""
        return self.settings
    
    def get_dpi(self) -> int:
        """Get export DPI setting."""
        return self.dpi_spin.value()
