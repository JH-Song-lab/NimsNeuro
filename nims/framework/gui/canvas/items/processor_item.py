"""Processor block item: Simulink-style triangle with its name and inline parameter editors below.

Blocks of the "Data Editor" category are violet with scissors inside; computing blocks whose window draws
their data (Spectral analysis, Spike Detection, PSTH, …) are light blue with a small chart inside
(block_marks.py); display-only view blocks are monitors (viewer_item.py). The block widens when its port
names and the mark need the room. Ports can change at any time (variadic
inputs in1, in2, …; outputs that depend on the parameters): refresh() re-syncs and re-lays them out.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath, QPen, QPolygonF

from nims.framework.core.registry import group_color, group_letter
from nims.framework.graph import model as M

from .block_marks import EDITOR, PLOT, block_shows_plot, draw_mark, mark_size
from .disk_input import place_toggles
from .style import SUBTEXT, TEXT, _font
from .node_base import NodeItem, _summary_lines
from .param_panel import ParamPanel, ParamProxy

EDITOR_CATEGORY = "Data Editor"
FILL = {"processor": QColor("#fff8e1"), "editor": QColor("#f3e5f5"), "plot": QColor("#e1f0fd"),
        "error": QColor("#ffebee")}
LABEL_GAP = 6.0     # between a port name and the mark


class ProcessorItem(NodeItem):
    """Simulink-style triangle (single output) or arrow block (several outputs)."""

    MAX_PARAM_LINES = 3
    PORT_STEP = 26.0

    # parameters ---------------------------------------------------------------
    def _inline_enabled(self) -> bool:
        sc = self.scene()
        return getattr(sc, "show_params", True) if sc is not None else True

    def _proxy(self) -> ParamProxy | None:
        """The inline editor panel (created on first use, rebuilt if the params class changed)."""
        node = self.node
        proxy = getattr(self, "_param_proxy", None)
        if node.params is None or not self._fields_exist():
            if proxy is not None:
                proxy.setVisible(False)
            return None
        if proxy is not None and proxy.panel.params_cls is not type(node.params):
            proxy.setParentItem(None)
            if proxy.scene():
                proxy.scene().removeItem(proxy)
            proxy = None
        if proxy is None:
            panel = ParamPanel(node, on_resized=self.refresh,
                               can_commit=lambda: not getattr(self.scene(), "busy", False),
                               on_edit=self._open_editor)
            proxy = ParamProxy(panel, self)
            self._param_proxy = proxy
        return proxy

    def _fields_exist(self) -> bool:
        import dataclasses
        if not dataclasses.is_dataclass(self.node.params):
            return False
        spec = self.node.spec
        if spec is not None and spec.describe_fn is not None:
            return True
        return any(not f.metadata.get("hidden") for f in dataclasses.fields(self.node.params))

    def _open_editor(self):
        sc = self.scene()
        if sc is not None:
            sc.nodeDoubleClicked.emit(self.node)

    @property
    def param_panel(self) -> ParamPanel | None:
        proxy = getattr(self, "_param_proxy", None)
        return proxy.panel if proxy is not None else None

    # grouped inputs (group sections: core/registry.py) ---------------------------------------------------------
    SECTION_GAP = 10.0

    def _port_group(self, name: str) -> tuple[int, int] | None:
        """(group, n) of a grouped input port, else None."""
        spec = self.node.spec
        role = spec.port_role(name) if spec is not None else ("",)
        return (role[2], role[3]) if role[0] == "grouped" else None

    def port_label(self, name: str) -> str:
        """The name drawn next to an input port: a grouped port shows its group's name ("ctrl 2")."""
        g = self._port_group(name)
        if g is None:
            return name
        return f"{self.node.group_names().get(g[0]) or group_letter(g[0])} {g[1]}"

    def _sections(self) -> int:
        """How many group sections the input side has (0: none)."""
        groups = {g[0] for g in map(self._port_group, self.node.inputs()) if g is not None}
        return len(groups)

    def _place_inputs(self, h: float):
        """Input ports top to bottom in the order of node.inputs(), a gap before each new group section."""
        names = list(self.node.inputs())
        gaps = max(0, self._sections() - 1) * self.SECTION_GAP
        step = (h - gaps) / (len(names) + 1)
        y, last, self._dividers = 0.0, None, []
        for name in names:
            g = self._port_group(name)
            if last is not None and g is not None and g[0] != last:
                self._dividers.append(y + step / 2 + self.SECTION_GAP / 2)
                y += self.SECTION_GAP
            y += step
            if g is not None:
                last = g[0]
            port = self.in_ports.get(name)
            if port is not None:
                port.setPos(0, y)

    # geometry -----------------------------------------------------------------
    def body_size(self, n_in: int, n_out: int) -> tuple[float, float]:
        h = max(64.0, self.PORT_STEP * max(n_in, n_out) + 16 + max(0, self._sections() - 1) * self.SECTION_GAP)
        w = 78.0 if n_out <= 1 else 96.0
        lw_in, lw_out = self._label_widths()
        mw, mh = mark_size(self.mark)
        x0 = 6 + lw_in + LABEL_GAP if lw_in else 13.0
        self._mark_rect = QRectF(x0, h / 2 - mh / 2, mw, mh) if mw else QRectF()
        if n_out <= 1:
            if mw:   # the triangle must still be tall enough where the mark ends
                w = max(w, (x0 + mw) / max(1 - (mh + 8) / h, 0.2))
        else:        # arrow block: left names | mark | right names, all clear of each other
            w = max(w, x0 + mw + (LABEL_GAP if mw else 0) + lw_out + 12, x0 + mw + 22)
        return w, h

    def _label_widths(self) -> tuple[float, float]:
        """Widths of the port names drawn inside the block (only when a side has several ports)."""
        fm = QFontMetricsF(_font(7))
        ins, outs = [self.port_label(n) for n in self.node.inputs()], list(self.node.outputs())
        width = lambda names: max((fm.horizontalAdvance(n) for n in names), default=0.0) if len(names) > 1 else 0.0
        return width(ins), width(outs)

    @property
    def mark(self) -> str:
        """What is drawn inside: "editor" (Data Editor), "plot" (its window draws the data) or nothing."""
        if self.is_editor:
            return EDITOR
        return PLOT if block_shows_plot(self.node.spec) else ""

    def caption_top(self) -> float:
        return self.body.bottom() + 4

    def layout(self):
        n_in, n_out = max(1, len(self.node.inputs())), max(1, len(self.node.outputs()))
        w, h = self.body_size(n_in, n_out)
        self.body = QRectF(0, 0, w, h)
        title_fm = QFontMetricsF(_font(9, bold=True))
        title_h = title_fm.height() + 3
        mode = self.view_mode
        proxy = self._proxy()
        inline = proxy is not None and self._inline_enabled() and mode != "min"
        if proxy is not None:
            proxy.setVisible(inline)
            if inline:
                if mode == "max":  # expanded block: every parameter row
                    proxy.panel.set_expanded(True)
                    self._forced_expand = True
                elif getattr(self, "_forced_expand", False):
                    proxy.panel.set_expanded(False)
                    self._forced_expand = False
                proxy.panel.sync()
                proxy.panel.adjustSize()
                proxy.resize(proxy.panel.sizeHint())
        lines = [] if inline or mode == "min" else self._param_lines(everything=(mode == "max"))
        self._lines = lines
        fm = QFontMetricsF(_font(8))
        pw = proxy.size().width() if inline else 0.0
        ph = proxy.size().height() + 4 if inline else 0.0
        width = max([w, 60.0, title_fm.horizontalAdvance(self.node.title) + 4, pw]
                    + [fm.horizontalAdvance(f"{k}: {v}") for k, v in lines])
        top = self.caption_top()
        self.extra = QRectF((w - width) / 2 - 6, top, width + 12, title_h + fm.height() * len(lines) + ph + 6)
        if inline:
            proxy.setPos((w - pw) / 2, top + title_h + 2)
        if self._sections():
            self._place_inputs(h)
        else:
            self._dividers = []
            self._place_ports_vertical(self.in_ports, 0, 0, h)
        if len(self.out_ports) == 1:
            next(iter(self.out_ports.values())).setPos(w, h / 2)
        else:
            self._place_ports_vertical(self.out_ports, w, 0, h)
        place_toggles(self)   # |▶ disk input marks (large recordings)

    def _param_lines(self, everything: bool = False):
        s = self.node.summary()
        if everything:
            return _summary_lines(s)
        lines = _summary_lines(s)[: self.MAX_PARAM_LINES]
        if len(s) > self.MAX_PARAM_LINES:
            lines.append(("…", ""))
        return lines

    def shape_path(self) -> QPainterPath:
        b = self.body
        path = QPainterPath()
        if len(self.out_ports) <= 1:
            path.addPolygon(QPolygonF([b.topLeft(), QPointF(b.right(), b.center().y()), b.bottomLeft()]))
        else:
            tip = b.right() - 16
            path.addPolygon(QPolygonF([b.topLeft(), QPointF(tip, b.top()), QPointF(b.right(), b.center().y()),
                                       QPointF(tip, b.bottom()), b.bottomLeft()]))
        path.closeSubpath()
        return path

    # painting -----------------------------------------------------------------
    @property
    def shows_plot(self) -> bool:
        return self.mark == PLOT

    @property
    def is_editor(self) -> bool:
        spec = self.node.spec
        return bool(spec and spec.category == EDITOR_CATEGORY)

    def fill_color(self) -> QColor:
        if self.node.state == M.ERROR:
            return FILL["error"]
        return FILL.get(self.mark, FILL["processor"])

    def draw_body(self, p):
        p.setPen(self.outline_pen())
        p.setBrush(self.fill_color())
        p.drawPath(self.shape_path())
        rect = getattr(self, "_mark_rect", QRectF())
        if not rect.isNull():
            draw_mark(p, rect, self.mark)
        self.draw_port_labels(p, SUBTEXT)
        self.draw_caption(p)

    def draw_port_labels(self, p, color):
        p.setFont(_font(7))
        p.setPen(color)
        if len(self.in_ports) > 1:
            fm = QFontMetricsF(p.font())
            used = {l.dst_port for l in self.node.graph.links.values() if l.dst == self.node.id} \
                if self.node.graph is not None else set()
            for name, port in self.in_ports.items():
                text, g = self.port_label(name), self._port_group(name)
                if g is not None:   # the group's colour; a free port of the section is paler
                    c = QColor(group_color(g[0]))
                    if name not in used:
                        c.setAlpha(110)
                    p.setPen(c)
                w = max(40.0, fm.horizontalAdvance(text) + 2)
                p.drawText(QRectF(6, port.pos().y() - 7, w, 14), Qt.AlignLeft | Qt.AlignVCenter, text)
                p.setPen(color)
            p.setPen(QPen(QColor("#b0bec5"), 1, Qt.DashLine))
            for y in getattr(self, "_dividers", []):   # between group sections, as long as the names (inside)
                half = self.body.height() / 2
                inside = self.body.width() * (1 - abs(y - half) / max(half, 1)) if len(self.out_ports) <= 1 \
                    else self.body.width() - 16
                p.drawLine(QPointF(2, y), QPointF(max(8.0, min(8 + self._label_widths()[0], inside - 4)), y))
            p.setPen(color)
        if len(self.out_ports) > 1:
            for name, port in self.out_ports.items():
                w = max(40.0, QFontMetricsF(p.font()).horizontalAdvance(name) + 2)
                p.drawText(QRectF(port.pos().x() - 10 - w, port.pos().y() - 7, w, 14),
                           Qt.AlignRight | Qt.AlignVCenter, name)

    def draw_caption(self, p):
        """Title + (when the inline editors are hidden) the main parameters as text."""
        e = self.extra
        p.setFont(_font(9, bold=True))
        p.setPen(TEXT)
        th = QFontMetricsF(p.font()).height() + 3
        p.drawText(QRectF(e.left(), e.top(), e.width(), th), Qt.AlignHCenter | Qt.AlignTop, self.node.title)
        proxy = getattr(self, "_param_proxy", None)
        if proxy is not None and proxy.isVisible():
            return
        p.setFont(_font(8))
        p.setPen(SUBTEXT)
        fh = QFontMetricsF(p.font()).height()
        for i, (k, v) in enumerate(getattr(self, "_lines", [])):
            text = f"{k}: {v}" if v else k
            p.drawText(QRectF(e.left(), e.top() + th + i * fh, e.width(), fh), Qt.AlignHCenter | Qt.AlignVCenter,
                       text)

    def shape(self):
        path = self.shape_path()
        path.addRect(self.extra)
        for r in self.control_rects().values():   # the minimise / expand buttons above the block take clicks too
            path.addRect(r.adjusted(-2, -2, 2, 2))
        return path
