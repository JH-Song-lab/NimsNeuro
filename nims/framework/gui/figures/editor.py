"""Pro figure editor: redraw one plot from its data (not a screenshot) for papers and slides.

Left: settings in groups (file, size, text, axes, lines & colours, image). Right: a live preview at the
real proportions; it redraws a moment after each change. Save writes to the project's figures folder
(nims/framework/gui/figures/target.py) and keeps the editor open, so several versions can be saved.
"Use as my default style" keeps size / fonts / colours for the next figure (nims/framework/gui/figures/style.py).

The plot's data is read when the editor opens (extract.py); "Read plot again" picks up a new view
(scrolled, zoomed or recomputed) without losing the settings.
"""
from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (QCheckBox, QColorDialog, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

from .extract import Image, Line, extract
from .render import preview_png, save
from .style import (AXES_MODES, COLOR_MODES, COLORMAPS, DPIS, FONTS, FORMATS, SIZE_PRESETS, load_default,
                    save_default)
from .target import FigureTarget

MM_RANGE = (10.0, 600.0)


def _spin(lo, hi, value, step=1.0, decimals=1, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    return s


def _range_spin(value: float, span: float):
    return _spin(-1e12, 1e12, value, step=span / 20, decimals=3)


def _swatch(rgba) -> QIcon:
    pm = QPixmap(14, 14)
    c = QColor.fromRgbF(*rgba) if not isinstance(rgba, str) else QColor(rgba)
    pm.fill(c)
    return QIcon(pm)


class FigureEditor(QWidget):
    def __init__(self, item: pg.PlotItem, name: str, category: str = "", parent=None):
        super().__init__(parent, Qt.Window)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setWindowTitle(f"Figure editor — {name}")
        self.item = item
        self.spec = extract(item)
        self.style = load_default()
        self._loading = True
        r = item.sceneBoundingRect()
        self.aspect = (r.height() / r.width()) if r.width() > 0 else 0.7

        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._redraw)

        side = QWidget()
        col = QVBoxLayout(side)
        col.addWidget(self._file_group(name, category))
        col.addWidget(self._size_group())
        col.addWidget(self._text_group())
        col.addWidget(self._axes_group())
        col.addWidget(self._lines_group())
        self.image_group = self._image_group()
        col.addWidget(self.image_group)
        self.skipped = QLabel()
        self.skipped.setWordWrap(True)
        self.skipped.setStyleSheet("color:#8d6e63;")
        col.addWidget(self.skipped)
        col.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side)
        scroll.setMinimumWidth(430)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet("background:#cfd8dc;")
        self.preview.setMinimumSize(300, 240)
        self.size_info = QLabel()
        self.size_info.setStyleSheet("color:#607d8b;")
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.preview, 1)
        rl.addWidget(self.size_info)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setSizes([450, 750])

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.save_button = QPushButton("Save")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self.save)
        default = QPushButton("Use as my default style")
        default.setToolTip("Size, resolution, fonts and colours become the starting point of the next figure")
        default.clicked.connect(self._save_default)
        again = QPushButton("Read plot again")
        again.setToolTip("Take the plot's current view and data (after scrolling, zooming or a recompute)")
        again.clicked.connect(self.reread)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(default)
        buttons.addWidget(again)
        buttons.addWidget(self.status, 1)
        buttons.addWidget(self.save_button)
        buttons.addWidget(close)

        lay = QVBoxLayout(self)
        lay.addWidget(split, 1)
        lay.addLayout(buttons)
        self.resize(1200, 760)
        self._fill_from_spec()
        self._loading = False
        self._changed()

    # groups ---------------------------------------------------------------------------------------
    def _file_group(self, name, category):
        g = QGroupBox("File")
        form = QFormLayout(g)
        self.target = FigureTarget(name, g, form)
        if category:
            self.target.category.setCurrentText(category)
        self.fmt = QComboBox()
        for key, text in FORMATS:
            self.fmt.addItem(text, key)
        self.fmt.setCurrentIndex(max(0, self.fmt.findData(self.style.format)))
        self.dpi = QComboBox()
        for d in DPIS:
            self.dpi.addItem(f"{d} dpi", d)
        self.dpi.setCurrentIndex(max(0, self.dpi.findData(self.style.dpi)))
        self.transparent = QCheckBox("Transparent background")
        self.transparent.setChecked(self.style.transparent)
        form.addRow("Format", self.fmt)
        form.addRow("Resolution", self.dpi)
        form.addRow("", self.transparent)
        self.target.changed.connect(self._changed)
        for w in (self.fmt, self.dpi):
            w.currentIndexChanged.connect(self._changed)
        self.transparent.toggled.connect(self._changed)
        return g

    def _size_group(self):
        g = QGroupBox("Size")
        form = QFormLayout(g)
        self.preset = QComboBox()
        self.preset.addItems([p[0] for p in SIZE_PRESETS])
        self.width = _spin(*MM_RANGE, self.style.width_mm, 1, 1, " mm")
        self.height = _spin(*MM_RANGE, self.style.height_mm, 1, 1, " mm")
        self.keep = QCheckBox("Keep the plot's shape")
        self.keep.setChecked(self.style.keep_shape)
        form.addRow("Preset", self.preset)
        form.addRow("Width", self.width)
        form.addRow("Height", self.height)
        form.addRow("", self.keep)
        i = self.preset.findText(self.style.preset)
        self.preset.setCurrentIndex(i if i >= 0 else len(SIZE_PRESETS) - 1)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        self.width.valueChanged.connect(self._width_changed)
        self.height.valueChanged.connect(self._height_changed)
        self.keep.toggled.connect(self._keep_toggled)
        return g

    def _text_group(self):
        g = QGroupBox("Text")
        form = QFormLayout(g)
        self.font = QComboBox()
        self.font.setEditable(True)
        self.font.addItems(FONTS)
        self.font.setCurrentText(self.style.font)
        self.font_size = _spin(4, 36, self.style.font_size, 0.5, 1, " pt")
        self.title = QLineEdit()
        self.x_label = QLineEdit()
        self.y_label = QLineEdit()
        form.addRow("Font", self.font)
        form.addRow("Font size", self.font_size)
        form.addRow("Title", self.title)
        form.addRow("X axis label", self.x_label)
        form.addRow("Y axis label", self.y_label)
        self.font.currentTextChanged.connect(self._changed)
        self.font_size.valueChanged.connect(self._changed)
        for w in (self.title, self.x_label, self.y_label):
            w.textChanged.connect(self._changed)
        return g

    def _axes_group(self):
        g = QGroupBox("Axes")
        form = QFormLayout(g)
        self.axes_mode = QComboBox()
        for key, text in AXES_MODES:
            self.axes_mode.addItem(text, key)
        self.axes_mode.setCurrentIndex(max(0, self.axes_mode.findData(self.style.axes_mode)))
        self.x_from = _range_spin(0, 1)
        self.x_to = _range_spin(1, 1)
        self.y_from = _range_spin(0, 1)
        self.y_to = _range_spin(1, 1)
        xr, yr = QHBoxLayout(), QHBoxLayout()
        for row, a, b in ((xr, self.x_from, self.x_to), (yr, self.y_from, self.y_to)):
            row.addWidget(a)
            row.addWidget(QLabel("to"))
            row.addWidget(b)
        reset = QPushButton("As shown on screen")
        reset.clicked.connect(self._reset_ranges)
        self.box = QCheckBox("Box (lines on all four sides)")
        self.box.setChecked(self.style.box)
        self.ticks_out = QCheckBox("Ticks outside")
        self.ticks_out.setChecked(self.style.ticks_out)
        self.grid = QCheckBox("Grid")
        self.grid.setChecked(self.style.grid)
        form.addRow("Style", self.axes_mode)
        form.addRow("X range", xr)
        form.addRow("Y range", yr)
        form.addRow("", reset)
        form.addRow("", self.box)
        form.addRow("", self.ticks_out)
        form.addRow("", self.grid)
        self.axes_mode.currentIndexChanged.connect(self._changed)
        for w in (self.x_from, self.x_to, self.y_from, self.y_to):
            w.valueChanged.connect(self._changed)
        for w in (self.box, self.ticks_out, self.grid):
            w.toggled.connect(self._changed)
        return g

    def _lines_group(self):
        g = QGroupBox("Lines & colours")
        form = QFormLayout(g)
        self.line_width = _spin(0.1, 5, self.style.line_width, 0.05, 2, " pt")
        self.line_width.setToolTip("Width of a 1-pixel screen line; thicker screen lines stay thicker")
        self.color_mode = QComboBox()
        for key, text in COLOR_MODES:
            self.color_mode.addItem(text, key)
        self.color_mode.setCurrentIndex(max(0, self.color_mode.findData(self.style.color_mode)))
        self.lines = QListWidget()
        self.lines.setMaximumHeight(170)
        self.lines.setToolTip("Untick to leave a line out; double-click to choose its colour")
        self.lines.itemChanged.connect(lambda *_: self._changed())
        self.lines.itemDoubleClicked.connect(self._pick_color)
        pick = QPushButton("Colour of the selected line…")
        pick.clicked.connect(lambda: self._pick_color(self.lines.currentItem()))
        self.show_spans = QCheckBox("Shaded ranges (artifacts, selections)")
        self.show_reflines = QCheckBox("Threshold / marker lines")
        self.show_bars = QCheckBox("Boxes and bars (spike boxes)")
        self.show_text = QCheckBox("Text labels")
        self.legend = QCheckBox("Legend")
        for w, on in ((self.show_spans, self.style.show_spans), (self.show_reflines, self.style.show_reflines),
                      (self.show_bars, self.style.show_bars), (self.show_text, self.style.show_text),
                      (self.legend, self.style.legend)):
            w.setChecked(on)
            w.toggled.connect(self._changed)
        form.addRow("Line width", self.line_width)
        form.addRow("Colours", self.color_mode)
        form.addRow(self.lines)
        form.addRow("", pick)
        for w in (self.show_spans, self.show_reflines, self.show_bars, self.show_text, self.legend):
            form.addRow("", w)
        self.line_width.valueChanged.connect(self._changed)
        self.color_mode.currentIndexChanged.connect(self._changed)
        return g

    def _image_group(self):
        g = QGroupBox("Image")
        form = QFormLayout(g)
        self.colormap = QComboBox()
        self.colormap.addItems(COLORMAPS)
        self.colormap.setCurrentText(self.style.colormap)
        self.colorbar = QCheckBox("Colour bar")
        self.colorbar.setChecked(self.style.colorbar)
        form.addRow("Colour map", self.colormap)
        form.addRow("", self.colorbar)
        self.colormap.currentTextChanged.connect(self._changed)
        self.colorbar.toggled.connect(self._changed)
        return g

    # spec -> widgets ----------------------------------------------------------------------------------
    def _fill_from_spec(self):
        s = self.spec
        self.title.setText(s.title)
        self.x_label.setText(s.x.text)
        self.y_label.setText(s.y.text)
        self._set_ranges()
        self.lines.blockSignals(True)
        self.lines.clear()
        for i, ln in enumerate(s.of(Line)):
            it = QListWidgetItem(f"{i + 1}. {ln.name or 'Line'}")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked if i in self.style.hidden else Qt.Checked)
            it.setIcon(_swatch(self.style.colors.get(str(i), ln.color or (0, 0, 0, 1))))
            self.lines.addItem(it)
        self.lines.blockSignals(False)
        has_image = bool(s.of(Image))
        self.image_group.setVisible(has_image or s.colorscale is not None)
        self.colormap.setEnabled(has_image)
        self.colormap.setToolTip("" if has_image else "Coloured cells / points keep the plot's colours")
        if s.colorscale is not None:
            self.colorbar.setChecked(True)          # the plot shows a colour bar: so does the figure
        self.skipped.setText(("Not drawn (not supported yet): " + ", ".join(sorted(set(s.skipped))))
                             if s.skipped else "")
        if self.keep.isChecked():
            self.height.setValue(round(self.width.value() * self.aspect))

    def _set_ranges(self):
        (x0, x1), (y0, y1) = self.spec.xrange, self.spec.yrange
        for w, v, span in ((self.x_from, x0, x1 - x0), (self.x_to, x1, x1 - x0),
                           (self.y_from, y0, y1 - y0), (self.y_to, y1, y1 - y0)):
            w.blockSignals(True)
            d = int(min(8, max(0, 3 - math.floor(math.log10(abs(span)))))) if span else 3
            w.setDecimals(d)
            w.setSingleStep(abs(span) / 20 if span else 1.0)
            w.setValue(v)
            w.blockSignals(False)

    def _reset_ranges(self):
        self._set_ranges()
        self._changed()

    def reread(self):
        """Read the plot again (new view / data); settings stay."""
        try:
            self.spec = extract(self.item)
        except RuntimeError:  # the plot was closed
            self.status.setText("<span style='color:#c62828'>The plot is closed.</span>")
            return
        self._loading = True
        self._fill_from_spec()
        self._loading = False
        self._changed()

    # size ------------------------------------------------------------------------------------------------
    def _preset_changed(self, i):
        _, w, h = SIZE_PRESETS[i]
        if w is None:
            return
        self.width.blockSignals(True)
        self.width.setValue(w)
        self.width.blockSignals(False)
        if h is not None:
            self.keep.setChecked(False)
            self.height.setValue(h)
        elif self.keep.isChecked():
            self.height.setValue(round(w * self.aspect))
        self._changed()

    def _width_changed(self, w):
        p = self.preset.currentIndex()
        if SIZE_PRESETS[p][1] != w:
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(len(SIZE_PRESETS) - 1)
            self.preset.blockSignals(False)
        if self.keep.isChecked():
            self.height.blockSignals(True)
            self.height.setValue(round(w * self.aspect))
            self.height.blockSignals(False)
        self._changed()

    def _height_changed(self, h):
        if self.keep.isChecked() and abs(h - round(self.width.value() * self.aspect)) > 0.5:
            self.keep.blockSignals(True)
            self.keep.setChecked(False)   # typing a height means a custom shape
            self.keep.blockSignals(False)
        self._changed()

    def _keep_toggled(self, on):
        if on:
            self.height.setValue(round(self.width.value() * self.aspect))
        self._changed()

    # colours ---------------------------------------------------------------------------------------------
    def _pick_color(self, item):
        if item is None:
            return
        i = self.lines.row(item)
        line = self.spec.of(Line)[i]
        start = QColor(self.style.colors[str(i)]) if str(i) in self.style.colors else \
            QColor.fromRgbF(*(line.color or (0, 0, 0, 1)))
        c = QColorDialog.getColor(start, self, f"Colour of line {i + 1}")
        if not c.isValid():
            return
        self.style.colors[str(i)] = c.name()
        item.setIcon(_swatch(c.name()))
        self.color_mode.setCurrentIndex(self.color_mode.findData("custom"))
        self._changed()

    # widgets -> style -------------------------------------------------------------------------------------
    def _read(self):
        s = self.style
        s.name = self.target.name.text().strip()
        s.category = self.target.category_name()
        s.format = self.fmt.currentData()
        s.dpi = int(self.dpi.currentData())
        s.transparent = self.transparent.isChecked()
        s.preset = self.preset.currentText()
        s.width_mm, s.height_mm = self.width.value(), self.height.value()
        s.keep_shape = self.keep.isChecked()
        s.font = self.font.currentText().strip() or "Arial"
        s.font_size = self.font_size.value()
        s.title = self.title.text()
        s.x_label = self.x_label.text()
        s.y_label = self.y_label.text()
        s.x_min, s.x_max = self.x_from.value(), self.x_to.value()
        s.y_min, s.y_max = self.y_from.value(), self.y_to.value()
        s.axes_mode = self.axes_mode.currentData()
        s.box, s.ticks_out, s.grid = self.box.isChecked(), self.ticks_out.isChecked(), self.grid.isChecked()
        s.line_width = self.line_width.value()
        s.color_mode = self.color_mode.currentData()
        s.hidden = [i for i in range(self.lines.count()) if self.lines.item(i).checkState() != Qt.Checked]
        s.show_spans, s.show_reflines = self.show_spans.isChecked(), self.show_reflines.isChecked()
        s.show_bars, s.show_text = self.show_bars.isChecked(), self.show_text.isChecked()
        s.legend = self.legend.isChecked()
        s.colormap, s.colorbar = self.colormap.currentText(), self.colorbar.isChecked()

    def _changed(self, *_):
        if self._loading:
            return
        self._read()
        if self.target.ext != self.style.format:
            self.target.set_ext(self.style.format)
        self.save_button.setEnabled(not self.target.problem())
        w_px = round(self.style.size_in[0] * self.style.dpi)
        h_px = round(self.style.size_in[1] * self.style.dpi)
        raster = self.style.format in ("png", "tiff")
        self.size_info.setText(f"{self.style.width_mm:g} × {self.style.height_mm:g} mm"
                               + (f", {self.style.dpi} dpi → {w_px} × {h_px} px" if raster else ", vector"))
        self.timer.start()

    def _redraw(self):
        try:
            png = preview_png(self.spec, self.style, max(100, self.preview.width() - 20),
                              max(100, self.preview.height() - 20))
        except Exception as e:  # show the problem instead of a stale picture
            self.preview.setText(f"Cannot draw this figure:\n{type(e).__name__}: {e}")
            return
        pm = QPixmap()
        pm.loadFromData(png, "PNG")
        self.preview.setPixmap(pm)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if not self._loading:
            self.timer.start()

    # actions -----------------------------------------------------------------------------------------------
    def save(self) -> str | None:
        self._read()
        path = self.target.resolve()
        if not path:
            return None
        try:
            save(self.spec, self.style, path)
        except Exception as e:
            QMessageBox.warning(self, "Save figure", f"Could not save the figure:\n{type(e).__name__}: {e}")
            return None
        self.target.update_view()   # the same name now shows the next number
        self.status.setText(f"Saved {path}")
        return path

    def _save_default(self):
        self._read()
        save_default(self.style)
        self.status.setText("This size, resolution, font and colour setup is now your default.")
