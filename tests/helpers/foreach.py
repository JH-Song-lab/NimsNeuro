"""For-each test material: a folder of small recordings and a frame that filters and measures each one."""
from __future__ import annotations

import os

import numpy as np

from nims.framework.core import load_plugins
from nims.framework.datatype import SignalData
from nims.framework.graph import foreach as F
from nims.framework.graph import model as M

load_plugins()
FS = 1000.0
BP = {"low": 5.0, "high": 100.0, "order": 2}
MEASURE = {"start": 0.5, "end": 2.0}


def write_recs(folder, n=3, n_ch=3, n_samp=4000):
    paths = []
    for i in range(n):
        p = os.path.join(folder, f"rec{i}.npz")
        rng = np.random.default_rng(i)
        SignalData(data=rng.normal(size=(n_ch, n_samp)).astype(np.float32), fs=FS,
                   channels=list(range(1, n_ch + 1))).save(p)
        paths.append(p)
    return paths


def loop_graph(folder, save=None):
    """Graph with a frame over folder/*.npz: Current file -> Frequency filter -> Measure -> Loop output 'table'
    (+ an optional Save block with the given path template after the filter)."""
    g = M.Graph()
    fr = F.new_frame(g, pos=(0, 0), pattern=os.path.join(folder, "*.npz"))
    cur = fr.current_node()
    bp = fr.inner.add_node(M.ProcessorNode("Frequency filter", dict(BP), pos=(220, 120)))
    ms = fr.inner.add_node(M.ProcessorNode("Measure", dict(MEASURE), pos=(440, 120)))
    fr.inner.connect(cur, "out", bp, "in")
    fr.inner.connect(bp, "out", ms, "signal")
    fr.inner.connect(ms, "out", fr.output_nodes()[0], "in")
    sv = None
    if save:
        sv = fr.inner.add_node(M.SinkNode("save", path=save, pos=(440, 260)))
        fr.inner.connect(bp, "out", sv, "in")
    return g, fr, dict(cur=cur, bp=bp, ms=ms, sv=sv)
