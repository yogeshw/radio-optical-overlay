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
Dialog windows for the radio-optical overlay application.

Author: Yogesh Wadadekar
License: GPL-3.0
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox,
    QCheckBox, QGroupBox, QFileDialog, QListWidget, QListWidgetItem,
    QColorDialog, QDialogButtonBox, QTextEdit, QSlider, QFrame,
    QMessageBox, QTabWidget, QWidget
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QDoubleValidator
from typing import List, Optional, Tuple, Dict, Any


class ExportDialog(QDialog):
    """Dialog for configuring image export."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Image")
        self.setMinimumWidth(400)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Format selection
        format_group = QGroupBox("Format")
        format_layout = QVBoxLayout(format_group)
        
        self.format_combo = QComboBox()
        self.format_combo.addItems(['PNG', 'JPEG', 'PDF', 'FITS'])
        self.format_combo.currentTextChanged.connect(self._on_format_changed)
        format_layout.addWidget(self.format_combo)
        
        layout.addWidget(format_group)
        
        # Settings group
        settings_group = QGroupBox("Settings")
        settings_layout = QGridLayout(settings_group)
        
        # DPI
        settings_layout.addWidget(QLabel("Resolution (DPI):"), 0, 0)
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 600)
        self.dpi_spin.setValue(150)
        settings_layout.addWidget(self.dpi_spin, 0, 1)
        
        # JPEG quality
        settings_layout.addWidget(QLabel("JPEG Quality:"), 1, 0)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(1, 100)
        self.quality_spin.setValue(95)
        settings_layout.addWidget(self.quality_spin, 1, 1)
        
        layout.addWidget(settings_group)
        
        # Include options
        include_group = QGroupBox("Include")
        include_layout = QVBoxLayout(include_group)
        
        self.include_grid = QCheckBox("Coordinate Grid")
        include_layout.addWidget(self.include_grid)
        
        self.include_scalebar = QCheckBox("Scale Bar")
        self.include_scalebar.setChecked(True)
        include_layout.addWidget(self.include_scalebar)
        
        self.include_beam = QCheckBox("Beam Ellipse")
        self.include_beam.setChecked(True)
        include_layout.addWidget(self.include_beam)
        
        self.include_colorbar = QCheckBox("Color Bar (PDF only)")
        include_layout.addWidget(self.include_colorbar)
        
        layout.addWidget(include_group)
        
        # Title
        title_layout = QHBoxLayout()
        title_layout.addWidget(QLabel("Title:"))
        self.title_edit = QLineEdit()
        title_layout.addWidget(self.title_edit)
        layout.addLayout(title_layout)
        
        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self._on_format_changed('PNG')
    
    def _on_format_changed(self, format: str):
        """Update UI based on format selection."""
        is_jpeg = format == 'JPEG'
        self.quality_spin.setEnabled(is_jpeg)
        
        is_pdf = format == 'PDF'
        self.include_colorbar.setEnabled(is_pdf)
    
    def get_settings(self) -> Dict[str, Any]:
        """Get export settings."""
        return {
            'format': self.format_combo.currentText().lower(),
            'dpi': self.dpi_spin.value(),
            'quality': self.quality_spin.value(),
            'include_grid': self.include_grid.isChecked(),
            'include_scalebar': self.include_scalebar.isChecked(),
            'include_beam': self.include_beam.isChecked(),
            'include_colorbar': self.include_colorbar.isChecked(),
            'title': self.title_edit.text()
        }


class ContourDialog(QDialog):
    """Dialog for editing contour levels."""
    
    def __init__(self, current_levels: List[float] = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit Contour Levels")
        self.setMinimumWidth(350)
        
        if current_levels is None:
            current_levels = [3, 5, 10, 20, 50, 100]
        self.levels = current_levels.copy()
        
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Mode selection
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(['Sigma multiples', 'Absolute values'])
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(self.mode_combo)
        layout.addLayout(mode_layout)
        
        # Levels list
        layout.addWidget(QLabel("Levels (σ):"))
        
        self.levels_list = QListWidget()
        self._populate_levels()
        layout.addWidget(self.levels_list)
        
        # Add/Remove buttons
        btn_layout = QHBoxLayout()
        
        self.add_btn = QPushButton("Add")
        self.add_btn.clicked.connect(self._add_level)
        btn_layout.addWidget(self.add_btn)
        
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self._remove_level)
        btn_layout.addWidget(self.remove_btn)
        
        layout.addLayout(btn_layout)
        
        # Presets
        preset_layout = QHBoxLayout()
        preset_layout.addWidget(QLabel("Presets:"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItems([
            'Default (3,5,10,20,50,100)',
            'Dense (2,3,4,5,7,10,15,20,30,50)',
            'Sparse (5,20,100)',
            'Linear (3,6,9,12,15,18)',
            'Powers of 2 (4,8,16,32,64,128)'
        ])
        self.preset_combo.currentIndexChanged.connect(self._apply_preset)
        preset_layout.addWidget(self.preset_combo)
        layout.addLayout(preset_layout)
        
        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def _populate_levels(self):
        """Populate the levels list."""
        self.levels_list.clear()
        for level in sorted(self.levels):
            item = QListWidgetItem(f"{level}σ")
            item.setData(Qt.ItemDataRole.UserRole, level)
            self.levels_list.addItem(item)
    
    def _add_level(self):
        """Add a new level."""
        from PyQt6.QtWidgets import QInputDialog
        value, ok = QInputDialog.getDouble(
            self, "Add Level", "Sigma value:", 
            10.0, 0.1, 10000, 1
        )
        if ok:
            if value not in self.levels:
                self.levels.append(value)
                self._populate_levels()
    
    def _remove_level(self):
        """Remove selected level."""
        current = self.levels_list.currentItem()
        if current:
            level = current.data(Qt.ItemDataRole.UserRole)
            self.levels.remove(level)
            self._populate_levels()
    
    def _apply_preset(self, index: int):
        """Apply a preset."""
        presets = {
            0: [3, 5, 10, 20, 50, 100],
            1: [2, 3, 4, 5, 7, 10, 15, 20, 30, 50],
            2: [5, 20, 100],
            3: [3, 6, 9, 12, 15, 18],
            4: [4, 8, 16, 32, 64, 128]
        }
        self.levels = presets.get(index, presets[0]).copy()
        self._populate_levels()
    
    def _on_mode_changed(self, index: int):
        """Handle mode change."""
        # Could add absolute value mode here
        pass
    
    def get_levels(self) -> List[float]:
        """Get the configured levels."""
        return sorted(self.levels)


class AnnotationDialog(QDialog):
    """Dialog for adding annotations."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Annotation")
        self.setMinimumWidth(350)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Annotation type
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(['Text Label', 'Circle', 'Arrow', 'Rectangle'])
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        type_layout.addWidget(self.type_combo)
        layout.addLayout(type_layout)
        
        # Text content (for text labels)
        self.text_group = QGroupBox("Text")
        text_layout = QVBoxLayout(self.text_group)
        self.text_edit = QLineEdit()
        text_layout.addWidget(self.text_edit)
        
        size_layout = QHBoxLayout()
        size_layout.addWidget(QLabel("Font size:"))
        self.fontsize_spin = QSpinBox()
        self.fontsize_spin.setRange(6, 72)
        self.fontsize_spin.setValue(12)
        size_layout.addWidget(self.fontsize_spin)
        text_layout.addLayout(size_layout)
        
        layout.addWidget(self.text_group)
        
        # Position
        pos_group = QGroupBox("Position")
        pos_layout = QGridLayout(pos_group)
        
        pos_layout.addWidget(QLabel("X (pixels):"), 0, 0)
        self.x_spin = QDoubleSpinBox()
        self.x_spin.setRange(0, 10000)
        pos_layout.addWidget(self.x_spin, 0, 1)
        
        pos_layout.addWidget(QLabel("Y (pixels):"), 1, 0)
        self.y_spin = QDoubleSpinBox()
        self.y_spin.setRange(0, 10000)
        pos_layout.addWidget(self.y_spin, 1, 1)
        
        # End position for arrows
        self.x2_label = QLabel("X2:")
        pos_layout.addWidget(self.x2_label, 2, 0)
        self.x2_spin = QDoubleSpinBox()
        self.x2_spin.setRange(0, 10000)
        pos_layout.addWidget(self.x2_spin, 2, 1)
        
        self.y2_label = QLabel("Y2:")
        pos_layout.addWidget(self.y2_label, 3, 0)
        self.y2_spin = QDoubleSpinBox()
        self.y2_spin.setRange(0, 10000)
        pos_layout.addWidget(self.y2_spin, 3, 1)
        
        layout.addWidget(pos_group)
        
        # Appearance
        appear_group = QGroupBox("Appearance")
        appear_layout = QGridLayout(appear_group)
        
        appear_layout.addWidget(QLabel("Color:"), 0, 0)
        self.color_btn = QPushButton()
        self.color_btn.setFixedSize(60, 24)
        self._color = '#00ffff'
        self._update_color_btn()
        self.color_btn.clicked.connect(self._pick_color)
        appear_layout.addWidget(self.color_btn, 0, 1)
        
        appear_layout.addWidget(QLabel("Line width:"), 1, 0)
        self.linewidth_spin = QDoubleSpinBox()
        self.linewidth_spin.setRange(0.5, 10)
        self.linewidth_spin.setValue(2.0)
        appear_layout.addWidget(self.linewidth_spin, 1, 1)
        
        appear_layout.addWidget(QLabel("Radius:"), 2, 0)
        self.radius_spin = QDoubleSpinBox()
        self.radius_spin.setRange(1, 500)
        self.radius_spin.setValue(20)
        appear_layout.addWidget(self.radius_spin, 2, 1)
        
        layout.addWidget(appear_group)
        
        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        
        self._on_type_changed('Text Label')
    
    def _on_type_changed(self, ann_type: str):
        """Update UI based on annotation type."""
        is_text = ann_type == 'Text Label'
        is_arrow = ann_type == 'Arrow'
        is_circle = ann_type == 'Circle'
        
        self.text_group.setVisible(is_text)
        self.x2_label.setVisible(is_arrow)
        self.x2_spin.setVisible(is_arrow)
        self.y2_label.setVisible(is_arrow)
        self.y2_spin.setVisible(is_arrow)
        self.radius_spin.setEnabled(is_circle)
    
    def _pick_color(self):
        """Pick annotation color."""
        color = QColorDialog.getColor(QColor(self._color), self)
        if color.isValid():
            self._color = color.name()
            self._update_color_btn()
    
    def _update_color_btn(self):
        """Update color button appearance."""
        self.color_btn.setStyleSheet(
            f"background-color: {self._color}; border: 1px solid #888;"
        )
    
    def get_annotation(self) -> Dict[str, Any]:
        """Get the configured annotation."""
        ann_type = self.type_combo.currentText()
        
        result = {
            'type': ann_type.lower().replace(' ', '_'),
            'x': self.x_spin.value(),
            'y': self.y_spin.value(),
            'color': self._color,
            'linewidth': self.linewidth_spin.value()
        }
        
        if ann_type == 'Text Label':
            result['text'] = self.text_edit.text()
            result['fontsize'] = self.fontsize_spin.value()
        elif ann_type == 'Arrow':
            result['x2'] = self.x2_spin.value()
            result['y2'] = self.y2_spin.value()
        elif ann_type == 'Circle':
            result['radius'] = self.radius_spin.value()
        
        return result
    
    def set_position(self, x: float, y: float):
        """Set the initial position."""
        self.x_spin.setValue(x)
        self.y_spin.setValue(y)


class AboutDialog(QDialog):
    """About dialog with application information."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About Radio-Optical Overlay")
        self.setFixedSize(450, 380)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Title
        title = QLabel("Radio-Optical Overlay")
        title.setFont(QFont('Arial', 16, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        
        # Version
        version = QLabel("Version 1.0.0")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(version)
        
        layout.addSpacing(10)
        
        # Author
        author = QLabel("Author: Yogesh Wadadekar")
        author.setAlignment(Qt.AlignmentFlag.AlignCenter)
        author.setFont(QFont('Arial', 10, QFont.Weight.Bold))
        layout.addWidget(author)
        
        layout.addSpacing(10)
        
        # Description
        desc = QLabel(
            "A tool for creating beautiful overlays of radio astronomy "
            "images on optical survey backgrounds.\n\n"
            "Designed for public outreach with scientific accuracy."
        )
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(desc)
        
        layout.addSpacing(10)
        
        # License
        license_label = QLabel(
            "License: GNU General Public License v3.0 (GPL-3.0)"
        )
        license_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(license_label)
        
        layout.addSpacing(10)
        
        # Credits
        credits = QLabel(
            "Uses data from:\n"
            "• SDSS (Sloan Digital Sky Survey)\n"
            "• 2MASS (Two Micron All Sky Survey)\n"
            "• Pan-STARRS\n"
            "• DSS (Digitized Sky Survey)"
        )
        credits.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(credits)
        
        layout.addStretch()
        
        # OK button
        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        layout.addWidget(ok_btn)


class PreferencesDialog(QDialog):
    """Application preferences dialog."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumSize(450, 400)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        tabs = QTabWidget()
        
        # General tab
        general_tab = QWidget()
        general_layout = QVBoxLayout(general_tab)
        
        # Default survey
        survey_layout = QHBoxLayout()
        survey_layout.addWidget(QLabel("Default survey:"))
        self.default_survey = QComboBox()
        self.default_survey.addItems(['SDSS', '2MASS', 'PanSTARRS', 'DSS'])
        survey_layout.addWidget(self.default_survey)
        general_layout.addLayout(survey_layout)
        
        # Default image size
        size_layout = QHBoxLayout()
        size_layout.addWidget(QLabel("Default image size:"))
        self.default_size = QSpinBox()
        self.default_size.setRange(256, 4096)
        self.default_size.setValue(1024)
        self.default_size.setSuffix(" px")
        size_layout.addWidget(self.default_size)
        general_layout.addLayout(size_layout)
        
        general_layout.addStretch()
        tabs.addTab(general_tab, "General")
        
        # Display tab
        display_tab = QWidget()
        display_layout = QVBoxLayout(display_tab)
        
        # Default stretch
        stretch_layout = QHBoxLayout()
        stretch_layout.addWidget(QLabel("Default stretch:"))
        self.default_stretch = QComboBox()
        self.default_stretch.addItems(['asinh', 'linear', 'log', 'sqrt'])
        stretch_layout.addWidget(self.default_stretch)
        display_layout.addLayout(stretch_layout)
        
        # Default colormap
        cmap_layout = QHBoxLayout()
        cmap_layout.addWidget(QLabel("Default radio colormap:"))
        self.default_cmap = QComboBox()
        self.default_cmap.addItems(['hot', 'inferno', 'plasma', 'viridis'])
        cmap_layout.addWidget(self.default_cmap)
        display_layout.addLayout(cmap_layout)
        
        display_layout.addStretch()
        tabs.addTab(display_tab, "Display")
        
        # Export tab
        export_tab = QWidget()
        export_layout = QVBoxLayout(export_tab)
        
        # Default DPI
        dpi_layout = QHBoxLayout()
        dpi_layout.addWidget(QLabel("Default export DPI:"))
        self.default_dpi = QSpinBox()
        self.default_dpi.setRange(72, 600)
        self.default_dpi.setValue(150)
        dpi_layout.addWidget(self.default_dpi)
        export_layout.addLayout(dpi_layout)
        
        # Default format
        format_layout = QHBoxLayout()
        format_layout.addWidget(QLabel("Default format:"))
        self.default_format = QComboBox()
        self.default_format.addItems(['PNG', 'JPEG', 'PDF'])
        format_layout.addWidget(self.default_format)
        export_layout.addLayout(format_layout)
        
        export_layout.addStretch()
        tabs.addTab(export_tab, "Export")
        
        layout.addWidget(tabs)
        
        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def get_preferences(self) -> Dict[str, Any]:
        """Get configured preferences."""
        return {
            'default_survey': self.default_survey.currentText(),
            'default_size': self.default_size.value(),
            'default_stretch': self.default_stretch.currentText(),
            'default_cmap': self.default_cmap.currentText(),
            'default_dpi': self.default_dpi.value(),
            'default_format': self.default_format.currentText()
        }


class CustomRGBDialog(QDialog):
    """
    Dialog for loading custom RGB images for optical background.
    
    Allows users to select three separate image files for the red,
    green, and blue channels to create a custom RGB composite.
    """
    
    def __init__(self, parent=None):
        """
        Initialize the CustomRGBDialog.
        
        Parameters
        ----------
        parent : QWidget, optional
            Parent widget
        """
        super().__init__(parent)
        self.setWindowTitle("Load Custom RGB Images")
        self.setMinimumWidth(500)
        self._r_file = ""
        self._g_file = ""
        self._b_file = ""
        self._setup_ui()
    
    def _setup_ui(self):
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        
        # Instructions
        instructions = QLabel(
            "Select three image files for the RGB channels.\n"
            "Supported formats: FITS, PNG, JPEG, TIFF\n"
            "Images should be aligned and have the same dimensions."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        
        layout.addSpacing(10)
        
        # File selection group
        file_group = QGroupBox("Image Files")
        file_layout = QGridLayout(file_group)
        
        # Red channel
        file_layout.addWidget(QLabel("Red Channel:"), 0, 0)
        self.r_label = QLabel("No file selected")
        self.r_label.setStyleSheet("color: #888;")
        file_layout.addWidget(self.r_label, 0, 1)
        self.r_btn = QPushButton("Browse...")
        self.r_btn.clicked.connect(lambda: self._browse_file('r'))
        file_layout.addWidget(self.r_btn, 0, 2)
        
        # Green channel
        file_layout.addWidget(QLabel("Green Channel:"), 1, 0)
        self.g_label = QLabel("No file selected")
        self.g_label.setStyleSheet("color: #888;")
        file_layout.addWidget(self.g_label, 1, 1)
        self.g_btn = QPushButton("Browse...")
        self.g_btn.clicked.connect(lambda: self._browse_file('g'))
        file_layout.addWidget(self.g_btn, 1, 2)
        
        # Blue channel
        file_layout.addWidget(QLabel("Blue Channel:"), 2, 0)
        self.b_label = QLabel("No file selected")
        self.b_label.setStyleSheet("color: #888;")
        file_layout.addWidget(self.b_label, 2, 1)
        self.b_btn = QPushButton("Browse...")
        self.b_btn.clicked.connect(lambda: self._browse_file('b'))
        file_layout.addWidget(self.b_btn, 2, 2)
        
        layout.addWidget(file_group)
        
        layout.addSpacing(10)
        
        # Note about WCS
        note = QLabel(
            "Note: If FITS files are used, WCS information from the first\n"
            "file with valid WCS will be used for coordinate display."
        )
        note.setStyleSheet("color: #666; font-style: italic;")
        layout.addWidget(note)
        
        layout.addStretch()
        
        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | 
            QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def _browse_file(self, channel: str):
        """
        Open file browser for the specified channel.
        
        Parameters
        ----------
        channel : str
            Channel identifier ('r', 'g', or 'b')
        """
        file_filter = "Image files (*.fits *.fit *.fts *.png *.jpg *.jpeg *.tiff *.tif);;FITS files (*.fits *.fit *.fts);;All files (*)"
        filename, _ = QFileDialog.getOpenFileName(
            self, f"Select {channel.upper()} Channel Image", "", file_filter
        )
        
        if filename:
            import os
            basename = os.path.basename(filename)
            if channel == 'r':
                self._r_file = filename
                self.r_label.setText(basename)
                self.r_label.setStyleSheet("color: #cc4444;")
            elif channel == 'g':
                self._g_file = filename
                self.g_label.setText(basename)
                self.g_label.setStyleSheet("color: #44cc44;")
            elif channel == 'b':
                self._b_file = filename
                self.b_label.setText(basename)
                self.b_label.setStyleSheet("color: #4444cc;")
    
    def _validate_and_accept(self):
        """Validate selections and accept dialog."""
        if not self._r_file or not self._g_file or not self._b_file:
            QMessageBox.warning(
                self, "Missing Files",
                "Please select files for all three RGB channels."
            )
            return
        self.accept()
    
    def get_files(self) -> Tuple[str, str, str]:
        """
        Get the selected file paths.
        
        Returns
        -------
        tuple
            (red_file, green_file, blue_file) paths
        """
        return (self._r_file, self._g_file, self._b_file)
