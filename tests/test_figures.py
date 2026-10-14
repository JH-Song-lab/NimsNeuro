"""Figures: read a plot as data, redraw it with matplotlib, save into the project's figures folder (offscreen Qt)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.graph import project  # noqa: E402
from nims.graph.serialize import Workspace  # noqa: E402


def _app():
    return QApplication.instance() or QApplication([])


def _project():
    from nims.gui.figures import set_project_source
    root = tempfile.mkdtemp()
    ws = project.create(root, "exp")
    Workspace(path=ws).save()
    set_project_source(lambda: ws)
    return ws


def _busy_plot():
    import pyqtgraph as pg
    w = pg.PlotWidget()
    w.resize(600, 400)
    t = np.linspace(0, 10, 100_001)
    for i in range(3):                      # stacked like the Signal Viewer: offset with setPos
        c = w.plot(t, np.sin(t * (i + 1)), pen=pg.mkPen((200, 0, 0), width=2))
        c.setPos(0, -5 * i)
    w.getAxis("left").setTicks([[(0, "ch1"), (-5, "ch2"), (-10, "ch3")]])
    w.setLabel("bottom", "Time", units="s")
    w.addItem(pg.LinearRegionItem((2, 3), movable=False, brush=(255, 0, 0, 60)))
    w.addItem(pg.LinearRegionItem(orientation="horizontal", values=(-1, 1), brush=(0, 0, 0, 1)))  # click band
    line = pg.InfiniteLine(pos=0.5, angle=0, pen=pg.mkPen("b"))
    pg.InfLineLabel(line, text="High: 0.5 µV")
    w.addItem(line)
    w.addItem(pg.BarGraphItem(x0=[1, 4], width=[0.2, 0.2], y0=[-1, -1], height=[2, 2], brush=(0, 100, 255, 80)))
    w.addItem(pg.ScatterPlotItem(x=[5, 6], y=[0, 1], brush="g"))
    img = pg.ImageItem(np.arange(20.0).reshape(4, 5))   # col-major: 4 wide, 5 high
    img.setRect(6, -12, 2, 4)
    w.addItem(img)
    txt = pg.TextItem("peak", color="k")
    txt.setPos(7, 2)
    w.addItem(txt)
    w.setXRange(0, 10, padding=0)
    w.setYRange(-14, 3, padding=0)
    return w


def test_extract_reads_data_offsets_and_labels():
    _app()
    from nims.gui.figures.extract import Bars, Image, Line, Points, RefLine, Span, Text, extract
    w = _busy_plot()
    spec = extract(w.plotItem)
    lines = spec.of(Line)
    assert [ln.name for ln in lines] == ["ch1", "ch2", "ch3"]
    assert len(lines[0].x) == 100_001                          # full data, not the screen's copy
    assert abs(np.nanmean(lines[2].y) + 10) < 0.2              # moved by setPos
    assert abs(lines[0].width - 2) < 1e-9 and lines[0].color[0] > 0.7
    spans = spec.of(Span)
    assert len(spans) == 1 and spans[0].vertical and (spans[0].a, spans[0].b) == (2, 3)   # faint band skipped
    ref = spec.of(RefLine)[0]
    assert ref.horizontal and ref.value == 0.5 and "High" in ref.label
    bars = spec.of(Bars)[0]
    assert np.allclose(bars.x0, [1, 4]) and np.allclose(bars.h, [2, 2])
    assert len(spec.of(Points)[0].x) == 2
    im = spec.of(Image)[0]
    assert im.data.shape == (5, 4) and np.allclose(im.extent, (6, 8, -12, -8))
    assert spec.of(Text)[0].text == "peak"
    assert spec.x.text == "Time (s)" and spec.y.ticks[1] == (-5, "ch2")
    assert spec.xrange == (0, 10) and not spec.skipped


def test_render_every_format_at_the_requested_size():
    _app()
    from PySide6.QtGui import QImage
    from nims.gui.figures.extract import extract
    from nims.gui.figures.render import save
    from nims.gui.figures.style import FigureStyle
    w = _busy_plot()
    spec = extract(w.plotItem)
    d = tempfile.mkdtemp()
    for fmt in ("png", "tiff", "svg", "pdf"):
        st = FigureStyle(format=fmt, dpi=300, width_mm=85, height_mm=60, axes_mode="scalebar", colorbar=True)
        path = save(spec, st, os.path.join(d, f"f.{fmt}"))
        assert os.path.getsize(path) > 1000, fmt
    img = QImage(os.path.join(d, "f.png"))
    assert abs(img.width() - round(85 / 25.4 * 300)) <= 1 and abs(img.height() - round(60 / 25.4 * 300)) <= 1
    svg = open(os.path.join(d, "f.svg"), encoding="utf-8").read()
    assert "ch2" in svg and "<path" in svg                       # text stays text; lines are vectors
    assert os.path.getsize(os.path.join(d, "f.svg")) < 3_000_000  # 300k points thinned to the output width


def test_thin_keeps_peaks_and_leaves_snippets_alone():
    from nims.gui.figures.render import thin
    x = np.linspace(0, 100, 1_000_000)
    y = np.zeros_like(x)
    y[123_457] = 50.0
    tx, ty = thin(x, y, 0, 100, 2000)
    assert len(tx) <= 4100 and ty.max() == 50.0
    tx, _ = thin(x, y, 10, 20, 2000)
    assert tx.min() >= 9.99 and tx.max() <= 20.01
    snip_x = np.tile(np.append(np.arange(40.0), np.nan), 500)    # overlaid waveforms: not a time series
    sx, _ = thin(snip_x, snip_x.copy(), 0, 40, 100)
    assert len(sx) == len(snip_x)


def test_quick_export_dialog_names_and_numbers_into_figures():
    _app()
    from nims.gui.figures.export_dialog import FigureExportDialog
    ws = _project()
    host = QApplication.instance() and _busy_plot()
    host.setWindowTitle("Signal Viewer")
    host.show()
    QApplication.processEvents()
    dlg = FigureExportDialog(host)
    assert dlg.what.count() == 1 and "Whole window" not in [dlg.what.itemText(i) for i in range(dlg.what.count())]
    dlg.target.name.setText("trace")
    dlg.target.category.setCurrentText("Fig1")
    dlg._save()
    first = os.path.join(project.project_dir(ws), "figures", "Fig1", "trace.png")
    assert dlg.written == first and os.path.exists(first)
    again = FigureExportDialog(host)
    again.target.name.setText("trace")
    again.target.category.setCurrentText("Fig1")
    assert again.target.final_path().endswith("trace (2).png") and "trace (2).png" in again.target.note.text()
    host.close()


def test_pro_editor_saves_journal_size_and_keeps_open():
    _app()
    from PySide6.QtGui import QImage
    from nims.gui.figures.editor import FigureEditor
    from nims.gui.figures.style import SIZE_PRESETS
    ws = _project()
    w = _busy_plot()
    ed = FigureEditor(w.plotItem, "spikes", "Fig2")
    ed.preset.setCurrentIndex(2)                      # 2 columns, 174 mm
    assert ed.width.value() == SIZE_PRESETS[2][1] and ed.keep.isChecked()
    ed.lines.item(1).setCheckState(ed.lines.item(1).checkState().__class__.Unchecked)
    ed.color_mode.setCurrentIndex(ed.color_mode.findData("black"))
    ed._redraw()
    assert ed.preview.pixmap() is not None and not ed.preview.pixmap().isNull()
    p1 = ed.save()
    p2 = ed.save()
    folder = os.path.join(project.project_dir(ws), "figures", "Fig2")
    assert p1 == os.path.join(folder, "spikes.png") and p2 == os.path.join(folder, "spikes (2).png")
    assert ed.style.hidden == [1]
    assert abs(QImage(p1).width() - round(174 / 25.4 * 300)) <= 1
    ed.close()


def test_signal_viewer_traces_are_named_by_channel():
    _app()
    from nims.data import SignalData
    from nims.gui.figures.extract import Line, extract
    from nims.gui.viewers.signal_viewer_traces import StackedTraces
    x = SignalData(data=np.random.default_rng(1).normal(size=(3, 5000)), fs=1000.0, channels=[4, 5, 6])
    st = StackedTraces()
    st.resize(700, 400)
    st.set_data(x)
    spec = extract(st.plot.plotItem)
    assert [ln.name for ln in spec.of(Line)] == [x.channel_label(i) for i in range(3)]
