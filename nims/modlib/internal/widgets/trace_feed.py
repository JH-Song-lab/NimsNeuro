"""The samples of a signal's channels for the curves of one plot, from memory or — for a recording still in its
file (FileArray) — around the view only (nims/modlib/internal/widgets/file_traces.py).

    feed = TraceFeed(viewbox, on_progress=lambda: None, read="all")
    feed.set_signal(x)          # a new signal (the same object again: nothing happens)
    feed.show({row: curve})     # the curves shown now, by data row: each gets that row's samples
    feed.t_span()               # (time of the first, of the last sample)
    feed.lazy                   # True: the signal stays in its file
    feed.sample(rows)           # short parts spread over the recording (spacing, y ranges)
    feed.part(row, t_a, t_b)    # (t, y) of one row between two times (read from the file when in it)
    feed.progress()             # how far the overview of the file is (1.0 when in memory)
    feed.stop()                 # window closed (also done when the view box is deleted)

In memory a curve gets its whole row once per signal; pyqtgraph clips and downsamples the view, as before.
In the file the curves get the points around the view, read ahead in the background, and keep what they show
until new points replace them (never emptied in between). read="all" reads every row, so showing other rows
(one channel alone, scrolling through rows) is at once; read="shown" reads only the shown rows (a window that
shows a few chosen channels of many), and a new set of rows starts a new read.
map_y {row: f}: the points of that row are drawn as f(y) (e.g. squeezed into 0..1 behind other items).
"""
from __future__ import annotations

import numpy as np

from nims.api import LazyArray
from nims.modlib.internal.widgets.file_traces import FileTraceFeeder


class TraceFeed:
    def __init__(self, viewbox, on_progress=lambda: None, read: str = "all"):
        self.vb = viewbox
        self.on_progress = on_progress
        self.read = read
        self.x = None
        self.t = np.zeros(0)
        self.feeder: FileTraceFeeder | None = None
        self._shown: dict = {}       # row -> curve
        self._filled: set = set()    # (row, id(curve)) holding the current signal (in memory)
        self._map: dict = {}
        self._points = None          # the feeder's last (t, y)
        viewbox.sigXRangeChanged.connect(self._view_changed)
        viewbox.sigResized.connect(self._view_changed)
        viewbox.destroyed.connect(self.stop)

    @property
    def lazy(self) -> bool:
        return self.x is not None and isinstance(self.x.data, LazyArray)

    def set_signal(self, x):
        if x is self.x:
            return
        self.stop()
        self.x = x
        self._filled, self._points = set(), None
        if x is None or not x.n_samples:
            self.t = np.zeros(0)
        elif self.lazy:   # never x.time(): it alone may be hundreds of MB
            self.t = np.array([x.t0, x.t0 + (x.n_samples - 1) / x.fs])
        else:
            self.t = x.time()

    def t_span(self) -> tuple[float, float]:
        return (float(self.t[0]), float(self.t[-1])) if len(self.t) > 1 else (0.0, 1.0)

    def show(self, curves: dict, map_y: dict | None = None):
        """The curves shown now ({data row: curve}); each gets its row's samples (curves not given keep theirs)."""
        if map_y is not None:
            self._map = dict(map_y)
            self._filled = set()
        self._shown = dict(curves)
        x = self.x
        if x is None or not x.n_samples:
            return
        if not self.lazy:
            for row, c in self._shown.items():
                if (row, id(c)) not in self._filled:
                    y = x.data[row]
                    f = self._map.get(row)
                    c.setData(self.t, f(y) if f is not None else y)
                    self._filled.add((row, id(c)))
            return
        rows = None if self.read == "all" else tuple(sorted(self._shown))
        if self.feeder is None or self.feeder.rows != rows:
            self._stop_feeder()
            if rows == ():
                return
            self.feeder = FileTraceFeeder(x, self._deliver, on_progress=self.on_progress, rows=rows)
        elif self._points is not None:
            self._deliver(*self._points)
        self._view_changed()

    def sample(self, rows=None, total: int = 200_000) -> np.ndarray:
        """Short parts spread over the recording (all of it when in memory, thinned), rows: None = all."""
        d = self.x.data
        if isinstance(d, LazyArray):
            return d.sample(total=total, rows=rows)
        y = d if rows is None else d[list(rows)]
        return y[:, ::max(1, y.shape[1] * y.shape[0] // max(1, total))]

    def part(self, row: int, t_a: float, t_b: float) -> tuple[np.ndarray, np.ndarray]:
        x = self.x
        a = int(np.clip(np.floor((t_a - x.t0) * x.fs), 0, x.n_samples))
        b = int(np.clip(np.ceil((t_b - x.t0) * x.fs) + 1, a, x.n_samples))
        return x.t0 + np.arange(a, b) / x.fs, np.asarray(x.data[row, a:b], np.float64)

    def progress(self) -> float:
        return self.feeder.progress() if self.feeder is not None else 1.0

    def stop(self, *_):
        self._stop_feeder()

    # the file -------------------------------------------------------------------------------------------
    def _stop_feeder(self):
        if self.feeder is not None:
            self.feeder.stop()
            self.feeder = None
            self._points = None

    def _view_changed(self, *_):
        if self.feeder is None:
            return
        try:
            (xa, xb), _ = self.vb.viewRange()
            width = int(self.vb.width())
        except RuntimeError:   # the view box is being deleted
            return
        self.feeder.view_changed(xa, xb, width)

    def _deliver(self, t, y):
        """New points around the view: every shown curve gets them at once (no blank frame in between)."""
        self._points = (t, y)
        rows = self.feeder.rows if self.feeder is not None and self.feeder.rows is not None else range(y.shape[0])
        for k, row in enumerate(rows):
            c = self._shown.get(row)
            if c is not None and k < y.shape[0]:
                f = self._map.get(row)
                c.setData(t, f(y[k]) if f is not None else y[k], connect="finite")
