"""Figures: read a plot as data, redraw it with matplotlib, save into the project's figures folder (offscreen Qt)."""
import os
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from nims.framework.graph import project  # noqa: E402
from nims.framework.graph.serialize import Workspace  # noqa: E402


def _app():
    return QApplication.instance() or QApplication([])


def _project():
    from nims.framework.gui.figures import set_project_source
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
    for i in range(3):                      # stacked like the Signal view: offset with setPos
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
    from nims.framework.gui.figures.extract import Bars, Image, Line, Points, RefLine, Span, Text, extract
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
    from nims.framework.gui.figures.extract import extract
    from nims.framework.gui.figures.render import save
    from nims.framework.gui.figures.style import FigureStyle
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
    from nims.framework.gui.figures.render import thin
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
    from nims.framework.gui.figures.export_dialog import FigureExportDialog
    ws = _project()
    host = QApplication.instance() and _busy_plot()
    host.setWindowTitle("Signal view")
    host.show()
    QApplication.processEvents()
    dlg = FigureExportDialog(host)
    assert dlg.what.count() == 1 and "Whole window" not in [dlg.what.item(i).text() for i in range(dlg.what.count())]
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


def test_quick_export_of_several_graphs_in_one_image_or_one_file_each():
    import pyqtgraph as pg
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QGridLayout, QWidget
    _app()
    from nims.framework.gui.figures.export_dialog import EACH_FILE, FigureExportDialog
    ws = _project()
    host = QWidget()
    host.setWindowTitle("Probe map")
    grid = QGridLayout(host)
    grid.setSpacing(10)
    plots = []
    for i in range(4):                                # 2 × 2 plots, like a probe map
        p = pg.PlotWidget(title=f"ch{i + 1}")
        p.setFixedSize(200, 150)
        p.plot([0, 1, 2], [0, i, 0])
        grid.addWidget(p, i // 2, i % 2)
        plots.append(p.plotItem)
    host.show()
    QApplication.processEvents()
    dlg = FigureExportDialog(host, plots[2])
    assert [it for _, it in dlg.checked()] == [plots[2]] and dlg.target.name.text() == "Probe map - ch3"
    assert not dlg.layout_box.isEnabled() and dlg.pro_button.isEnabled()
    dlg.check_all(True)
    assert len(dlg.checked()) == 4 and dlg.target.name.text() == "Probe map"   # the name follows the ticks
    assert dlg.layout_box.isEnabled() and not dlg.pro_button.isEnabled()       # Pro editor: one graph
    dlg.scale.setCurrentIndex(dlg.scale.findData(1))
    dlg._save()
    img = QImage(dlg.written)
    assert len(dlg.written_all) == 1 and dlg.written.endswith(os.path.join("figures", "Probe map.png"))
    assert abs(img.width() - 410) <= 2 and abs(img.height() - 310) <= 2       # 2 plots + the gap, as on screen
    assert img.pixelColor(205, 50).name() == "#ffffff"                        # the gap stays white
    # one file per graph
    again = FigureExportDialog(host)
    again.check_all(True)
    again.layout_box.setCurrentIndex(again.layout_box.findData(EACH_FILE))
    assert "Saves 4 files" in again.files_note.text()
    again.target.name.setText("map")
    again._save()
    names = sorted(os.path.basename(p) for p in again.written_all)
    assert names == ["map - ch1.png", "map - ch2.png", "map - ch3.png", "map - ch4.png"]
    assert all(QImage(p).width() > 100 for p in again.written_all)
    # SVG: one vector file with every plot
    svg = FigureExportDialog(host)
    svg.check_all(True)
    svg.fmt.setCurrentIndex(svg.fmt.findData("svg"))
    svg._save()
    text = open(svg.written, encoding="utf-8").read()
    assert svg.written.endswith(".svg") and all(f"ch{i}" in text for i in range(1, 5))
    host.close()
    assert project.project_dir(ws)


def test_pro_editor_saves_journal_size_and_keeps_open():
    _app()
    from PySide6.QtGui import QImage
    from nims.framework.gui.figures.editor import FigureEditor
    from nims.framework.gui.figures.style import SIZE_PRESETS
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
    from nims.framework.datatype import SignalData
    from nims.framework.gui.figures.extract import Line, extract
    from nims.modlib.internal.windows.signal_viewer_traces import StackedTraces
    x = SignalData(data=np.random.default_rng(1).normal(size=(3, 5000)), fs=1000.0, channels=[4, 5, 6])
    st = StackedTraces()
    st.resize(700, 400)
    st.set_data(x)
    spec = extract(st.plot.plotItem)
    assert [ln.name for ln in spec.of(Line)] == [x.channel_label(i) for i in range(3)]


def test_colour_bars_are_not_listed_as_graphs_of_their_own():
    import pyqtgraph as pg
    _app()
    from nims.framework.gui.figures import find_plots
    w = pg.GraphicsLayoutWidget()
    p = w.addPlot(title="Spectrogram")
    img = pg.ImageItem(np.random.default_rng(0).random((10, 10)))
    p.addItem(img)
    pg.ColorBarItem(values=(0, 1)).setImageItem(img, insert_in=p)
    w.show()
    QApplication.processEvents()
    assert [label for label, _ in find_plots(w)] == ["Spectrogram"]
    w.close()


def test_pro_editor_keeps_map_shapes_marker_sizes_and_colour_scale():
    import pyqtgraph as pg
    from matplotlib.collections import EllipseCollection
    _app()
    from nims.framework.gui.figures.extract import extract
    from nims.framework.gui.figures.render import render
    from nims.framework.gui.figures.style import FigureStyle
    # a probe-like map: locked aspect, circles 40 µm wide, a colour bar inserted in the plot
    w = pg.PlotWidget(title="map")
    w.resize(900, 300)                                     # a wide window: the locked plot widens its x range
    w.plotItem.setAspectLocked(True)
    xs, ys = np.repeat([0.0, 50.0], 4), np.tile([0.0, 50.0, 100.0, 150.0], 2)
    dots = pg.ScatterPlotItem(x=xs, y=ys, size=40.0, pxMode=False, brush="r")
    w.addItem(dots)
    img = pg.ImageItem(np.zeros((2, 2)))
    img.setVisible(False)
    w.addItem(img)
    pg.ColorBarItem(values=(2.0, 9.0), colorMap="viridis", label="Hz").setImageItem(img, insert_in=w.plotItem)
    w.show()
    QApplication.processEvents()
    spec = extract(w.plotItem)
    (pts,) = spec.of(type(spec.items[0]))
    assert pts.data_units and np.allclose(pts.size, 40.0)
    assert spec.aspect_locked and spec.colorscale is not None
    assert spec.colorscale.levels == (2.0, 9.0) and spec.colorscale.label == "Hz"
    shown = w.plotItem.getViewBox().viewRange()[0]
    assert spec.xrange[1] - spec.xrange[0] < 0.5 * (shown[1] - shown[0])   # what is drawn, not the window's width
    fig = render(spec, FigureStyle(width_mm=80, height_mm=80, colorbar=True))
    ax = fig.axes[0]
    ell = [c for c in ax.collections if isinstance(c, EllipseCollection)]
    assert len(ell) == 1 and ax.get_aspect() == 1.0
    assert len(fig.axes) == 2 and fig.axes[1].get_ylabel() == "Hz"          # the colour bar, with its label
    lo, hi = fig.axes[1].get_ylim()
    assert abs(lo - 2.0) < 1e-6 and abs(hi - 9.0) < 1e-6
    w.close()
