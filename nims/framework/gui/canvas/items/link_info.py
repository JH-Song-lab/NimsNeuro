"""The note a link shows when double-clicked: what data flows through it.

    ■ Clusters
    Spike Clustering · clusters  →  Spike Curation · clusters
    Clusters: spikes sorted into units, with quality metrics and curation labels
    (the input accepts Spikes)

A small popup next to the mouse; a click elsewhere or Esc closes it. The type is the one that actually flows
(once the source block has run) — see PortItem.flow_type and type_colors.py.
"""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

from .type_colors import type_color, type_name, type_text

MAX_W = 380


def link_html(link_item) -> str:
    src, dst = link_item.src, link_item.dst
    t = link_item.flow_type()
    color = type_color(t).name()
    declared_in, declared_out = dst.dtype, src.dtype
    parts = [f"<span style='color:{color}; font-size:15px'>■</span> <b>{escape(type_name(t))}</b>",
             f"<span style='color:#455a64'>{escape(src.node_item.node.title)} · {escape(src.name)}  →  "
             f"{escape(dst.node_item.node.title)} · {escape(dst.name)}</span>"]
    text = type_text(t)
    if text:
        parts.append(f"<span style='color:#37474f'>{escape(text)}</span>")
    notes = []
    if declared_out is not None and declared_out is not t:
        notes.append(f"the output is declared as {type_name(declared_out)}")
    if declared_in is not None and declared_in is not t:
        notes.append(f"the input accepts {type_name(declared_in)}")
    if notes:
        parts.append(f"<span style='color:#78909c'>({escape('; '.join(notes))})</span>")
    return "<br>".join(parts)


class LinkInfo(QFrame):
    def __init__(self, html: str, parent=None):
        super().__init__(parent, Qt.Popup)
        self.setObjectName("linkInfo")
        self.setStyleSheet("#linkInfo { background:#ffffff; border:1px solid #b0bec5; border-radius:4px; }")
        self.label = QLabel(html)
        self.label.setTextFormat(Qt.RichText)
        self.label.setWordWrap(True)
        self.label.setMaximumWidth(MAX_W)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.addWidget(self.label)


def show_link_info(link_item, screen_pos) -> LinkInfo:
    scene = link_item.scene()
    views = scene.views() if scene is not None else []
    popup = LinkInfo(link_html(link_item), views[0] if views else None)
    popup.adjustSize()
    popup.move(QPoint(int(screen_pos.x()) + 12, int(screen_pos.y()) + 12))
    popup.show()
    if scene is not None:
        scene._link_info = popup      # keep it alive while it is shown
    return popup
