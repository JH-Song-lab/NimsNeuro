"""Memory panel: opens from the status bar's "Memory … · held …" text.

    This app uses 3.2 GB of this computer's 16 GB
      held by blocks 2.8 GB  ·  working memory of the computation and the program itself 0.4 GB
      cached results 1.1 GB of the 2 GB cache · RAM / Save results 0.9 GB · loaded data 0.8 GB
    Computing now        each with Stop: the Run (its running block and %), each window being computed
    Held in memory       biggest first: block, what it holds, size, Clear; earlier results (settings no block uses
                         now); Clear all cache
    Settings             the result cache's size and the number of worker processes

It refreshes every second while open; rows are rebuilt only when what they show changes (so a button does not
move away under the pointer).
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QToolButton, QVBoxLayout,
                               QWidget)

from nims.framework.core.system_memory import app_ram, total_ram
from nims.framework.graph import disk_cache, memory
from nims.framework.graph import model as M

MAX_ROWS = 15


def _clear_layout(lay):
    while lay.count():
        item = lay.takeAt(0)
        w = item.widget()
        if w is not None:
            w.deleteLater()
        elif item.layout() is not None:
            _clear_layout(item.layout())


def _pct(node) -> str:
    return f" {round(node.run_progress * 100)}%" if node.run_progress is not None else ""


class MemoryPanel(QFrame):
    REFRESH_MS = 1000

    def __init__(self, status, settings_menu=None):
        super().__init__(status, Qt.Popup)
        self.status = status                       # the LiveStatus widget (controller, main window)
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("MemoryPanel { background: white; } QLabel[head='1'] { font-weight: bold; }")
        self.setMinimumWidth(460)
        self.header = QLabel()
        self.header.setWordWrap(True)
        self.computing = QVBoxLayout()
        self.held_title = self._head("Held in memory")
        self.held = QGridLayout()
        self.held.setColumnStretch(0, 1)
        self.clear_all = QPushButton("Clear all cache")
        self.clear_all.setToolTip("Drop every cached block result (they are computed again when needed)")
        self.clear_all.clicked.connect(self._clear_all)
        settings = QToolButton()
        settings.setText("Settings")
        settings.setToolTip("Result cache size and number of worker processes")
        settings.setPopupMode(QToolButton.InstantPopup)
        if settings_menu is not None:
            settings.setMenu(settings_menu)
        bottom = QHBoxLayout()
        bottom.addWidget(self.clear_all)
        bottom.addStretch(1)
        bottom.addWidget(settings)

        lay = QVBoxLayout(self)
        lay.addWidget(self.header)
        lay.addWidget(self._head("Computing now"))
        lay.addLayout(self.computing)
        lay.addWidget(self.held_title)
        lay.addLayout(self.held)
        lay.addLayout(bottom)
        self._shown = {"computing": None, "held": None}
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    @staticmethod
    def _head(text: str) -> QLabel:
        lab = QLabel(text)
        lab.setProperty("head", "1")
        return lab

    # what is shown -----------------------------------------------------------------
    @property
    def controller(self):
        return self.status.controller

    @property
    def window_(self):
        return self.status.parent() if hasattr(self.status.parent(), "stop_run") else None

    def _root(self):
        s = getattr(self.controller, "session", None)
        return s.root if s is not None else None

    def computing_rows(self) -> list[tuple[str, object]]:
        """[(text, stop function)] — the Run, then each window being computed."""
        rows, root, w = [], self._root(), self.window_
        running = [n for n in root.iter_all() if n.state == M.RUNNING] if root is not None else []
        if w is not None and w.busy:
            names = ", ".join(n.title + _pct(n) for n in running) or "starting…"
            rows.append((f"Run: {names}", w.stop_run))
        c = self.controller
        now = c.running_id() if hasattr(c, "running_id") else None
        for sub in c.computing() if hasattr(c, "computing") else []:
            if sub.node.graph is None:
                continue
            if sub.id == now:
                pulled = memory.pulled_by([sub.node])
                inner = [n for n in running if n.id in pulled]
                what = ("computing " + ", ".join(n.title + _pct(n) for n in inner)) if inner else "computing…"
            else:
                what = "waiting"
            rows.append((f"Window on {sub.node.title}: {what}", lambda s=sub: c.stop([s])))
        return rows

    def refresh(self):
        root = self._root()
        cache = self.controller.cache
        ov = memory.overview(root, cache) if root is not None else {"blocks": [], "earlier": 0,
                                                                     "summary": {"held": cache.used_bytes}}
        held = ov["summary"]["held"]
        app, total = app_ram(), total_ram()
        fmt = memory.format_bytes
        if app is not None:
            text = f"This app uses <b>{fmt(app)}</b>" + (f" of this computer's {fmt(total)}" if total else "")
            text += (f"<br>held by blocks {fmt(held)} · working memory of the computation and the program itself "
                     f"{fmt(max(0, app - held))}")
        else:
            text = f"Held by blocks <b>{fmt(held)}</b>"
        s = ov["summary"]
        if "cache" in s:
            text += (f"<br>cached results {fmt(s['cache'])} of the {fmt(cache.budget)} cache · "
                     f"RAM / Save results {fmt(s['results'])} · loaded data {fmt(s['data'])}")
        if s.get("disk"):
            text += (f"<br>on disk: RAM results kept on disk {fmt(s['disk'])} in {disk_cache.root()} "
                     "(deleted when the app closes)")
        self.header.setText(text)
        self._fill_computing(self.computing_rows())
        self._fill_held(ov)

    def _fill_computing(self, rows):
        key = [text for text, _ in rows]
        if key == self._shown["computing"]:
            return
        self._shown["computing"] = key
        _clear_layout(self.computing)
        if not rows:
            self.computing.addWidget(QLabel("Nothing is being computed."))
        for text, stop in rows:
            line = QHBoxLayout()
            lab = QLabel(text)
            lab.setWordWrap(True)
            line.addWidget(lab, 1)
            btn = QPushButton("Stop")
            btn.clicked.connect(lambda _=False, f=stop: (f(), self.refresh()))
            line.addWidget(btn)
            self.computing.addLayout(line)

    def _fill_held(self, ov):
        fmt = memory.format_bytes
        blocks = ov["blocks"][:MAX_ROWS]
        key = [(n.id, kind, size) for n, kind, size in blocks] + [("earlier", ov["earlier"])]
        disk = ov["summary"].get("disk", 0)
        self.held_title.setText(f"Held in memory ({fmt(ov['summary']['held'])})"
                                + (f" and on disk ({fmt(disk)})" if disk else ""))
        if key == self._shown["held"]:
            return
        self._shown["held"] = key
        _clear_layout(self.held)
        row = 0
        for n, kind, size in blocks:
            self._held_row(row, n.title, memory.KIND_LABEL[kind], size, lambda node=n: self._clear([node]))
            row += 1
        if ov["earlier"]:
            self._held_row(row, "Earlier results", "settings no block uses now", ov["earlier"], self._clear_earlier)
            row += 1
        if row == 0:
            self.held.addWidget(QLabel("No block holds anything."), 0, 0, 1, 4)
        elif len(ov["blocks"]) > MAX_ROWS:
            self.held.addWidget(QLabel(f"… and {len(ov['blocks']) - MAX_ROWS} smaller"), row, 0, 1, 4)

    def _held_row(self, row: int, title: str, what: str, size: int, clear):
        self.held.addWidget(QLabel(title), row, 0)
        sub = QLabel(what)
        sub.setStyleSheet("color:#607d8b;")
        self.held.addWidget(sub, row, 1)
        self.held.addWidget(QLabel(memory.format_bytes(size)), row, 2, Qt.AlignRight)
        btn = QPushButton("Clear")
        btn.setEnabled(not self._busy())
        btn.clicked.connect(lambda _=False: (clear(), self.refresh()))
        self.held.addWidget(btn, row, 3)

    # actions ------------------------------------------------------------------------
    def _busy(self) -> bool:
        w = self.window_
        return bool(w is not None and w.busy)

    def _clear(self, nodes):
        w = self.window_
        if w is not None:
            w.clear_nodes_memory(nodes)
        elif self._root() is not None:
            memory.clear_held(self._root(), nodes, self.controller.cache)
        self.status.update_state()

    def _clear_earlier(self):
        root = self._root()
        if root is not None:
            freed = memory.clear_earlier(root, self.controller.cache)
            w = self.window_
            if w is not None:
                w.log(f"freed {memory.format_bytes(freed)} of earlier results")
        self.status.update_state()

    def _clear_all(self):
        self.status.clear_cache()
        self.refresh()

    # showing ------------------------------------------------------------------------
    def popup_at(self, anchor: QWidget):
        self._shown = {"computing": None, "held": None}
        self.refresh()
        self.adjustSize()
        pos = anchor.mapToGlobal(anchor.rect().topLeft())
        self.move(pos.x() + anchor.width() - self.width(), pos.y() - self.height() - 4)
        self.show()
        self.timer.start(self.REFRESH_MS)

    def hideEvent(self, e):
        self.timer.stop()
        super().hideEvent(e)


__all__ = ["MemoryPanel"]
