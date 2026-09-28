"""Status bar widget: Live mode state (on / off / computing…) and result cache usage + Clear cache."""
from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QToolButton, QWidget

from .. import icons


def format_bytes(n: int) -> str:
    if n < 1024 ** 2:
        return f"{n / 1024:.0f} KB"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} MB"
    return f"{n / 1024 ** 3:.2f} GB"


class LiveStatus(QWidget):
    REFRESH_MS = 1000

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.state = QLabel()
        self.state.setToolTip("Live mode: open viewers and scopes recompute whenever a parameter changes")
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)  # indeterminate
        self.bar.setFixedSize(56, 10)
        self.bar.setTextVisible(False)
        self.bar.setVisible(False)
        self.cache = QLabel()
        self.cache.setStyleSheet("color:#607d8b;")
        self.clear_btn = QToolButton()
        self.clear_btn.setIcon(icons.clear_cache())
        self.clear_btn.setAutoRaise(True)
        self.clear_btn.setToolTip("Clear cache: drop cached block results (they are recomputed when needed)")
        self.clear_btn.clicked.connect(self.clear_cache)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 0, 4, 0)
        lay.setSpacing(6)
        lay.addWidget(self.state)
        lay.addWidget(self.bar)
        lay.addSpacing(10)
        lay.addWidget(self.cache)
        lay.addWidget(self.clear_btn)

        controller.liveChanged.connect(lambda _: self.update_state())
        controller.busyChanged.connect(lambda _: self.update_state())
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_state)
        self.timer.start(self.REFRESH_MS)
        self.update_state()

    def update_state(self):
        c = self.controller
        busy = bool(getattr(c, "busy", False))
        n = len(c.subscriptions()) if hasattr(c, "subscriptions") else 0
        if busy:
            text, color = "◉ Live: computing…", "#1e88e5"
        elif c.live:
            text, color = "● Live", "#43a047"
        else:
            text, color = "○ Live off", "#90a4ae"
        if n:
            text += f"  ({n} window{'s' if n != 1 else ''})"
        self.state.setText(text)
        self.state.setStyleSheet(f"color:{color}; font-weight:bold;")
        self.bar.setVisible(busy)
        self.update_cache()

    def update_cache(self):
        cache = self.controller.cache
        self.cache.setText(f"Cache {format_bytes(cache.used_bytes)} / {format_bytes(cache.budget)}"
                           f"  ({len(cache)} results)")

    def clear_cache(self):
        self.controller.clear_cache()
        self.update_cache()
