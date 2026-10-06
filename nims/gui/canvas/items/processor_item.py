"""Processor block item: Simulink-style triangle with its name and inline parameter editors below.

Blocks of the "Data Editor" category get a violet tint. Ports can change at any time (variadic
inputs in1, in2, …; outputs that depend on the parameters): refresh() re-syncs and re-lays them out.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath, QPolygonF

from nims.graph import model as M

from .style import SUBTEXT, TEXT, _font
from .node_base import NodeItem, _summary_lines
from .param_panel import ParamPanel, ParamProxy

EDITOR_CATEGORY = "Data Editor"
FILL = {"processor": QColor("#fff8e1"), "editor": QColor("#f3e5f5"), "error": QColor("#ffebee")}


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

    # geometry -----------------------------------------------------------------
    def body_size(self, n_in: int, n_out: int) -> tuple[float, float]:
        h = max(64.0, self.PORT_STEP * max(n_in, n_out) + 16)
        return (78.0 if n_out <= 1 else 96.0), h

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
        self._place_ports_vertical(self.in_ports, 0, 0, h)
        if len(self.out_ports) == 1:
            next(iter(self.out_ports.values())).setPos(w, h / 2)
        else:
            self._place_ports_vertical(self.out_ports, w, 0, h)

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
    def is_editor(self) -> bool:
        spec = self.node.spec
        return bool(spec and spec.category == EDITOR_CATEGORY)

    def fill_color(self) -> QColor:
        if self.node.state == M.ERROR:
            return FILL["error"]
        return FILL["editor"] if self.is_editor else FILL["processor"]

    def draw_body(self, p):
        p.setPen(self.outline_pen())
        p.setBrush(self.fill_color())
        p.drawPath(self.shape_path())
        if self.is_editor:  # small pencil mark for data editor blocks
            b = self.body
            p.setPen(QColor("#8e24aa"))
            p.setFont(_font(9, bold=True))
            p.drawText(QRectF(b.left() + 4, b.top() + 2, 18, 16), Qt.AlignLeft | Qt.AlignTop, "✎")
        self.draw_port_labels(p, SUBTEXT)
        self.draw_caption(p)

    def draw_port_labels(self, p, color):
        p.setFont(_font(7))
        p.setPen(color)
        if len(self.in_ports) > 1:
            for name, port in self.in_ports.items():
                p.drawText(QRectF(6, port.pos().y() - 7, 40, 14), Qt.AlignLeft | Qt.AlignVCenter, name)
        if len(self.out_ports) > 1:
            for name, port in self.out_ports.items():
                p.drawText(QRectF(port.pos().x() - 50, port.pos().y() - 7, 40, 14),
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
        return path
