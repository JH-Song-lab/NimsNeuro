"""Stacked traces of a recording that is still in its file (FileArray): only what is around the view is read.

Read-ahead. The part held for drawing ("buffer") is the view plus READ_AHEAD view widths on each side
(READ_AHEAD_FORWARD on the side the view last moved to). While the view stays inside the buffer the curves
already hold everything (pyqtgraph clips and downsamples as for any curve); when it comes within one view width
of the buffer's edge, or the zoom changes the detail needed, the next buffer is read in a background thread.
Only what the old buffer does not already hold is read (scrolling reads only the newly reached part), and a
request is dropped only when a newer one is somewhere else (a jump), never while scrolling on. After a jump (or
a new zoom) the view itself is read first and drawn at once, then the parts around it. The curves are never
emptied while reading: they keep what they show until the new points replace them in one go.
Zoomed in (at most RAW_PER_PIXEL samples per pixel) the buffer holds the samples. Zoomed out it holds the
minimum and maximum of every half pixel (an envelope, bins on fixed sample positions), so a wide view never
holds its samples, only about four values per pixel and channel.

Overview. After the window opens, a second background thread reads the whole recording once and keeps the
min/max of OVERVIEW_BYTES worth of bins in memory (nothing is written to disk). It starts where the view is
and goes on from there (then wraps to the start), and everything the read-ahead reads fills it too. It runs at
low priority: on Windows the thread is in background mode (low CPU and disk priority), it waits while the
read-ahead is reading, and it rests between pieces. Where the buffer does not cover the view yet, the
overview's coarse picture is drawn and the exact one replaces it when it arrives; where the overview is not
ready either, that part stays blank until the read-ahead brings it. Zoomed out beyond the overview's own detail,
the overview is the exact picture and nothing is read. Windows drawing the same signal (and the same rows) share
one overview: the recording is scanned once.

    feeder = FileTraceFeeder(signal, deliver, on_progress, rows=None)
        rows                the data rows to read (None: all)
        deliver(t, y)       on the GUI thread: the points to draw (t shared, y one row per read row; NaN = blank)
        on_progress()       while the overview grows
    feeder.view_changed(t_a, t_b, pixels)         # on every view change; draws at once what is known
    feeder.progress()                             # fraction of the overview done
    feeder.stop()                                 # window closed / other data
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

RAW_PER_PIXEL = 4          # up to this many samples per pixel the samples themselves are drawn
BINS_PER_PIXEL = 2         # zoomed out: min/max of every half pixel
READ_AHEAD = 2.0           # view widths read on each side …
READ_AHEAD_FORWARD = 3.0   # … and on the side the view moves to
BUFFER_BYTES = 256 * 1024 ** 2
PIECE_BYTES = 16 * 1024 ** 2           # one read of the read-ahead
OVERVIEW_BYTES = 64 * 1024 ** 2
OVERVIEW_PIECE_BYTES = 8 * 1024 ** 2   # one read of the overview (small: the read-ahead never waits long)
OVERVIEW_REST = 0.5        # rest this fraction of a piece's reading time after it
REDRAW_MS = 300            # while the overview grows under a coarse view: redraw this often


def minmax(chunk: np.ndarray, bin_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Min and max of every `bin_len` samples of chunk (channels, samples); a last partial bin counts."""
    n_ch, n = chunk.shape
    full = n // bin_len * bin_len
    lo, hi = [], []
    if full:
        r = chunk[:, :full].reshape(n_ch, -1, bin_len)
        lo.append(r.min(axis=2))
        hi.append(r.max(axis=2))
    if full < n:
        lo.append(chunk[:, full:].min(axis=1, keepdims=True))
        hi.append(chunk[:, full:].max(axis=1, keepdims=True))
    if not lo:
        return np.zeros((n_ch, 0), np.float32), np.zeros((n_ch, 0), np.float32)
    return np.concatenate(lo, axis=1), np.concatenate(hi, axis=1)


def envelope_points(t0: float, fs: float, first_bin: int, bin_len: int, lo: np.ndarray, hi: np.ndarray):
    """Curve points of an envelope: each bin as min then max at the bin's middle (a vertical stroke)."""
    k = lo.shape[1]
    t = t0 + ((first_bin + np.arange(k)) * bin_len + bin_len / 2.0) / fs
    y = np.empty((lo.shape[0], 2 * k), np.float32)
    y[:, 0::2], y[:, 1::2] = lo, hi
    return np.repeat(t, 2), y


def _background_mode():
    """Lower this thread's CPU and disk priority (Windows; elsewhere nothing happens)."""
    if sys.platform == "win32":
        try:
            k32 = ctypes.windll.kernel32
            k32.SetThreadPriority(k32.GetCurrentThread(), 0x00010000)   # THREAD_MODE_BACKGROUND_BEGIN
        except Exception:
            pass




class _Buffer:
    """What the read-ahead holds: units ua..ub of `unit` samples each (1: samples, else bins).
    parts: [y] for samples, [lo, hi] for bins, each (channels, ub - ua)."""

    def __init__(self, ua: int, ub: int, unit: int, parts: list, n: int):
        self.ua, self.ub, self.unit, self.parts = ua, ub, unit, parts
        self.a, self.b = ua * unit, min(n, ub * unit)   # samples covered


class _Overview:
    """Min / max of the whole recording in bins (OVERVIEW_BYTES in all), built once per signal and set of rows
    and shared by every feeder drawing it: two windows on one recording scan it once. A low-priority thread
    fills it from where the last view is; what a read-ahead reads fills it too."""

    _all: dict = {}
    _lock = threading.Lock()

    @classmethod
    def attach(cls, source, rows, data) -> "_Overview":
        key = (id(source), rows)
        with cls._lock:
            ov = cls._all.get(key)
            if ov is None or ov.source is not source or ov.stop.is_set():
                ov = cls._all[key] = cls(source, rows, data)
            ov.users += 1
            return ov

    def detach(self):
        with self._lock:
            self.users -= 1
            if self.users > 0:
                return
            self.stop.set()
            if self._all.get((id(self.source), self.rows)) is self:
                del self._all[(id(self.source), self.rows)]
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def __init__(self, source, rows, data):
        self.source, self.rows, self.data = source, rows, data
        n_ch, n = data.shape
        self.n, self.n_ch = n, n_ch
        bins = max(1, OVERVIEW_BYTES // max(1, n_ch * 2 * 4))
        self.bin = max(1, -(-n // bins))
        n_bins = -(-n // self.bin) if n else 0
        self.lo = np.full((n_ch, n_bins), np.nan, np.float32)
        self.hi = np.full((n_ch, n_bins), np.nan, np.float32)
        self.filled = np.zeros(n_bins, bool)
        self.users = 0
        self.here = 0                      # where the last view starts (sample): the scan goes on from there
        self.reading = 0                   # read-aheads reading now: the scan waits
        self.stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="nims-overview")
        self._thread.start()

    def reading_started(self):
        with self._lock:
            self.reading += 1

    def reading_ended(self):
        with self._lock:
            self.reading -= 1

    def range(self, a: int, b: int) -> slice:
        return slice(a // self.bin, -(-b // self.bin))

    def progress(self) -> float:
        return float(self.filled.mean()) if self.filled.size else 1.0

    def feed(self, start: int, chunk: np.ndarray):
        """Bins lying wholly inside samples start.. of `chunk` (read for something else)."""
        ov, end = self.bin, start + chunk.shape[1]
        i = -(-start // ov)
        j = (end // ov) if end < self.n else -(-end // ov)
        if j > i and not self.filled[i:j].all():
            lo, hi = minmax(chunk[:, i * ov - start:min(end, j * ov) - start], ov)
            self.lo[:, i:j], self.hi[:, i:j] = lo, hi
            self.filled[i:j] = True

    def _loop(self):
        _background_mode()
        n_bins = self.filled.size
        step = max(1, OVERVIEW_PIECE_BYTES // max(1, self.n_ch * 4 * self.bin))   # bins per piece
        while not self.stop.is_set() and not self.filled.all():
            while self.reading > 0 and not self.stop.is_set():
                time.sleep(0.02)
            # the first missing bin from where the view is, going on (then from the start)
            here = min(n_bins - 1, self.here // self.bin)
            ahead = np.flatnonzero(~self.filled[here:])
            missing = ahead if ahead.size else np.flatnonzero(~self.filled)
            if not missing.size:   # a read-ahead filled the last bins meanwhile
                return
            i = here + int(ahead[0]) if ahead.size else int(missing[0])
            j = i + 1
            while j < min(n_bins, i + step) and not self.filled[j]:
                j += 1
            started = time.perf_counter()
            try:
                chunk = self.data.read(None, i * self.bin, min(self.n, j * self.bin))
            except Exception:
                return
            lo, hi = minmax(chunk, self.bin)
            self.lo[:, i:j], self.hi[:, i:j] = lo, hi
            self.filled[i:j] = True
            time.sleep(OVERVIEW_REST * (time.perf_counter() - started))


class FileTraceFeeder(QObject):
    """Points around the view of a recording still in its file (module docstring). `rows`: the data rows to read
    (None: all); deliver's y has one row per read row, in that order."""

    _delivered = Signal(object)

    def __init__(self, signal, deliver, on_progress=lambda: None, rows=None):
        super().__init__()
        self.sig = signal
        self.rows = None if rows is None else tuple(int(r) for r in rows)
        self.data = signal.data if self.rows is None else signal.data.view(rows=list(self.rows))
        self.deliver = deliver
        self.on_progress = on_progress
        n_ch, n = self.data.shape
        self.n, self.n_ch = n, n_ch
        self.buffer: _Buffer | None = None
        self.view = (0, 0, 1)                 # samples a, b and pixels of the last view
        self._direction = 1
        self._stop = self.stop_event = threading.Event()
        self._request = None
        self._wake = threading.Condition()
        self.ov = _Overview.attach(signal.data, self.rows, self.data)
        self._coarse_shown = False
        self._delivered.connect(self._on_delivered)
        self._redraw = QTimer(self)
        self._redraw.setInterval(REDRAW_MS)
        self._redraw.timeout.connect(self._overview_grew)
        self._thread = threading.Thread(target=self._read_ahead_loop, daemon=True, name="nims-read-ahead")
        self._thread.start()
        self._redraw.start()

    # the overview (shared) ------------------------------------------------------------------------------
    @property
    def ov_bin(self) -> int:
        return self.ov.bin

    @property
    def ov_lo(self) -> np.ndarray:
        return self.ov.lo

    @property
    def ov_hi(self) -> np.ndarray:
        return self.ov.hi

    @property
    def ov_filled(self) -> np.ndarray:
        return self.ov.filled

    # GUI thread ------------------------------------------------------------------------------------------
    def stop(self):
        """Stop reading; returns when the read-ahead is done (it finishes at most one short piece). The overview
        goes on while another feeder still draws the same signal."""
        if self._stop.is_set():
            return
        self._stop.set()
        with self._wake:
            self._wake.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)
        self.ov.detach()
        try:
            self._redraw.stop()
        except RuntimeError:   # already deleted with the window
            pass

    def progress(self) -> float:
        return self.ov.progress()

    def view_changed(self, t_a: float, t_b: float, pixels: int):
        fs, t0 = self.sig.fs, self.sig.t0
        a = int(np.clip(np.floor((t_a - t0) * fs), 0, self.n))
        b = int(np.clip(np.ceil((t_b - t0) * fs) + 1, 0, self.n))
        if b <= a:
            return
        pixels = max(50, int(pixels))
        if a != self.view[0]:
            self._direction = 1 if a > self.view[0] else -1
        self.view = (a, b, pixels)
        self.ov.here = a
        want = self._detail(b - a, pixels)
        if self._overview_exact(want, a, b):
            self.buffer = None
            self._show()
            return
        buf, width = self.buffer, b - a
        right_detail = buf is not None and buf.unit <= want <= 2 * buf.unit
        roomy = buf is not None and buf.a <= max(0, a - width) and buf.b >= min(self.n, b + width)
        if not (right_detail and roomy):
            self._ask(a, b, want)
        if not (right_detail and buf.a <= a and b <= buf.b):
            self._show()   # not covered (or too coarse): what is known now, coarse overview around the buffer

    def _detail(self, samples: int, pixels: int) -> int:
        """Bin length the view needs (1 = the samples themselves)."""
        per_px = samples / pixels
        return 1 if per_px <= RAW_PER_PIXEL else max(1, int(per_px / BINS_PER_PIXEL))

    def _ov_range(self, a: int, b: int) -> slice:
        return self.ov.range(a, b)

    def _overview_exact(self, want: int, a: int, b: int) -> bool:
        """Zoomed out beyond the overview's detail, with the overview ready there: it is the picture."""
        width = b - a
        return want >= self.ov.bin > 1 and bool(self.ov.filled[self._ov_range(max(0, a - width),
                                                                                min(self.n, b + width))].all())

    def _ask(self, a: int, b: int, want: int):
        width = b - a
        ahead_l = READ_AHEAD_FORWARD if self._direction < 0 else READ_AHEAD
        ahead_r = READ_AHEAD_FORWARD if self._direction > 0 else READ_AHEAD
        lo, hi = a - int(ahead_l * width), b + int(ahead_r * width)
        cost = (hi - lo) * self.n_ch * 4 * (1 if want == 1 else 2 / want)
        if cost > BUFFER_BYTES:   # keep the buffer within BUFFER_BYTES: less on each side
            keep = BUFFER_BYTES / cost
            lo, hi = a - int((a - lo) * keep), b + int((hi - b) * keep)
        with self._wake:
            self._request = (max(0, lo), min(self.n, hi), want, a, b)
            self._wake.notify_all()

    def _show(self):
        """Draw what is known for the view now: the buffer, and the overview around it (blank where neither)."""
        a, b, _ = self.view
        width = b - a
        lo_s, hi_s = max(0, a - width), min(self.n, b + width)
        parts = []          # (t, y) pieces in time order
        buf = self.buffer
        ov = self.ov

        def coarse(s, e):
            if e > s and ov.lo.shape[1]:
                r = ov.range(s, e)
                parts.append(envelope_points(self.sig.t0, self.sig.fs, r.start, ov.bin, ov.lo[:, r], ov.hi[:, r]))

        if buf is None or buf.b <= lo_s or buf.a >= hi_s:
            coarse(lo_s, hi_s)
        else:
            coarse(lo_s, buf.a)
            parts.append(self._buffer_points(buf))
            coarse(buf.b, hi_s)
        if not parts:
            return
        t = np.concatenate([p[0] for p in parts])
        y = np.concatenate([p[1] for p in parts], axis=1)
        self._coarse_shown = buf is None or buf.a > lo_s or buf.b < hi_s
        self.deliver(t, y)

    def _buffer_points(self, buf: _Buffer):
        if buf.unit == 1:
            return self.sig.t0 + np.arange(buf.a, buf.b) / self.sig.fs, buf.parts[0]
        return envelope_points(self.sig.t0, self.sig.fs, buf.ua, buf.unit, *buf.parts)

    def _on_delivered(self, buf: _Buffer):
        if self._stop.is_set():
            return
        self.buffer = buf
        self._show()

    def _overview_grew(self):
        if self._stop.is_set():
            self._redraw.stop()
            return
        self.on_progress()
        if self._coarse_shown:
            self._show()
        if self.ov.filled.all():
            self._redraw.stop()
            self.on_progress()

    # background thread ---------------------------------------------------------------------------------
    def _read_units(self, ua: int, ub: int, unit: int, cancelled) -> list | None:
        """Units ua..ub (samples, or bins of `unit` samples) read from the file in pieces."""
        step = max(1, PIECE_BYTES // max(1, self.n_ch * 4 * unit))   # units per piece
        got = []
        for s in range(ua, ub, step):
            if cancelled():
                return None
            a, b = s * unit, min(self.n, min(ub, s + step) * unit)
            chunk = self.data.read(None, a, b)
            self.ov.feed(a, chunk)
            got.append([chunk] if unit == 1 else list(minmax(chunk, unit)))
        if not got:
            return [np.zeros((self.n_ch, 0), np.float32)] * (1 if unit == 1 else 2)
        return [np.concatenate([g[k] for g in got], axis=1) for k in range(len(got[0]))]

    def _fetch(self, a: int, b: int, unit: int) -> _Buffer | None:
        """The buffer for samples a..b at `unit`, reusing what the current buffer holds (only new parts read)."""
        ua, ub = a // unit, -(-b // unit)

        def cancelled():   # stopped, or a newer request somewhere else (a jump / another zoom)
            req = self._request
            return self._stop.is_set() or (req is not None and (req[2] != unit or req[1] <= a or req[0] >= b))

        old = self.buffer
        if old is not None and old.unit == unit and old.ua < ub and old.ub > ua:
            pieces = []
            if ua < old.ua:
                pieces.append(self._read_units(ua, old.ua, unit, cancelled))
            pieces.append([p[:, max(ua, old.ua) - old.ua:min(ub, old.ub) - old.ua] for p in old.parts])
            if old.ub < ub:
                pieces.append(self._read_units(old.ub, ub, unit, cancelled))
            if any(p is None for p in pieces):
                return None
            parts = [np.concatenate([p[k] for p in pieces], axis=1) for k in range(len(old.parts))]
        else:
            parts = self._read_units(ua, ub, unit, cancelled)
            if parts is None:
                return None
        return _Buffer(ua, ub, unit, parts, self.n)

    def _publish(self, buf: _Buffer | None) -> bool:
        if buf is None or self._stop.is_set():
            return False
        self.buffer = buf          # the next request builds on it at once
        self._delivered.emit(buf)
        return True

    def _read_ahead_loop(self):
        while not self._stop.is_set():
            with self._wake:
                while self._request is None and not self._stop.is_set():
                    self._wake.wait()
                req, self._request = self._request, None
            if req is None:
                continue
            lo, hi, unit, va, vb = req
            self.ov.reading_started()
            try:
                old = self.buffer
                fresh = old is None or old.unit != unit or old.b <= va or old.a >= vb
                if fresh and (va, vb) != (lo, hi):
                    # a jump (or another zoom): the view itself first, drawn as soon as it is read; then around it
                    if not self._publish(self._fetch(va, vb, unit)):
                        continue
                self._publish(self._fetch(lo, hi, unit))
            except Exception:   # e.g. the file went away: draw what is there
                pass
            finally:
                self.ov.reading_ended()
