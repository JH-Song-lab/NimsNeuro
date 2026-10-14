"""Status bar widget: Live mode state (on / off / computing…) and result cache usage + Clear cache.

Clicking the cache text chooses the cache size and the number of parallel worker processes (both
kept for the next start). A bigger cache keeps more
results (e.g. spikes for many threshold values) so going back is instant; when it is full the least
recently used results are dropped and recomputed when needed.
"""
from __future__ import annotations

from PySide6.QtCore import QSettings, QTimer
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMenu, QProgressBar, QToolButton, QWidget

from nims.core import workers

from .. import icons

CACHE_SIZES_GB = [1, 2, 4, 8, 16, 32]
SETTINGS_KEY = "cache/budget_gb"
WORKERS_KEY = "compute/workers"
WORKER_CHOICES = [2, 4, 8, 16]


def _settings() -> QSettings:
    return QSettings("NIMS Neuro", "NIMS Neuro")


def total_ram() -> int | None:
    """Physical memory in bytes (None when it cannot be found)."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = _Status()
        st.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys)
    except Exception:
        pass
    return None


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
        self.cache = QToolButton()
        self.cache.setAutoRaise(True)
        self.cache.setStyleSheet("color:#607d8b;")
        self.cache.setToolTip("Result cache: click to choose its size")
        self.cache.setPopupMode(QToolButton.InstantPopup)
        self.cache.setMenu(self._cache_menu())
        try:
            saved = float(_settings().value(SETTINGS_KEY, 0) or 0)
        except (TypeError, ValueError):
            saved = 0
        if saved > 0:
            controller.cache.set_budget(int(saved * 1024 ** 3))
        n = _settings().value(WORKERS_KEY, None)
        if n not in (None, "", "auto"):
            try:
                workers.set_max_workers(int(n))
            except (TypeError, ValueError):
                pass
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

    def _cache_menu(self) -> QMenu:
        menu = QMenu(self)
        ram = total_ram()
        title = "Cache size" + (f" (this computer: {ram / 1024 ** 3:.0f} GB RAM)" if ram else "")
        menu.addSection(title)
        group = QActionGroup(menu)
        self.size_actions = {}
        for gb in CACHE_SIZES_GB:
            act = QAction(f"{gb} GB", menu, checkable=True)
            if ram and gb * 1024 ** 3 > 0.75 * ram:
                act.setEnabled(False)   # leave room for the data itself and the system
                act.setToolTip("More than 3/4 of this computer's memory")
            act.triggered.connect(lambda _=False, g=gb: self.set_cache_size(g))
            group.addAction(act)
            menu.addAction(act)
            self.size_actions[gb] = act
        menu.addSection("Parallel workers (clustering; ~120 MB each while in use)")
        wgroup = QActionGroup(menu)
        self.worker_actions = {}
        auto = workers.auto_workers()
        for n in [None, 0] + [k for k in WORKER_CHOICES if k <= max(auto, 2) * 2]:
            text = f"Automatic ({auto})" if n is None else ("Off (one core)" if n == 0 else f"{n} processes")
            act = QAction(text, menu, checkable=True)
            act.triggered.connect(lambda _=False, k=n: self.set_workers(k))
            wgroup.addAction(act)
            menu.addAction(act)
            self.worker_actions[n] = act
        menu.aboutToShow.connect(self._check_size)
        return menu

    def set_workers(self, n: int | None):
        """Number of worker processes for per-channel work (None = automatic), now and from the next start on."""
        workers.set_max_workers(n)
        _settings().setValue(WORKERS_KEY, "auto" if n is None else int(n))

    def _check_size(self):
        gb = self.controller.cache.budget / 1024 ** 3
        for g, act in self.size_actions.items():
            act.setChecked(abs(g - gb) < 1e-6)
        current = workers._configured
        for n, act in self.worker_actions.items():
            act.setChecked(n == current or (n == 0 and current == 1))

    def set_cache_size(self, gb: float):
        """Use a cache of `gb` GB now and from the next start on."""
        self.controller.cache.set_budget(int(gb * 1024 ** 3))
        _settings().setValue(SETTINGS_KEY, gb)
        self.update_cache()
