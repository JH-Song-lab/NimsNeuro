"""Parameters: conditional settings (param(show=...))."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")

import numpy as np
from PySide6.QtWidgets import QApplication

from nims.framework.core import load_plugins
from nims.framework.core import params as P
from nims.framework.core.registry import PROCESSORS
from nims.framework.datatype import EventData, SignalData

APP = QApplication.instance() or QApplication([])
load_plugins()

FS = 1000.0


def recording(n=5000):
    """4 channels; channel 4 ("TTL") has two 5 V pulses at 1 s and 3 s; 3 stored events."""
    rng = np.random.default_rng(0)
    data = rng.normal(size=(4, n)).astype(np.float32)
    data[3] = 0
    data[3, 1000:1050] = 5
    data[3, 3000:3050] = 5
    return SignalData(data=data, fs=FS, channels=[1, 2, 3, 4], channel_names=["", "", "", "TTL"],
                      events=EventData(np.array([0.5, 1.5, 2.5]), labels=["DIN1", "stim ch5", "DIN1"]))


# --- API ----------------------------------------------------------------------------------------------
def test_show_condition_api():
    p = PROCESSORS["Events"].params_cls(source="Periodic")
    f = {f.name: f for f in P.describe(type(p))}
    assert f["interval"].shown(p) and not f["times"].shown(p) and f["source"].shown(p)
    two = lambda q, ports: "events" in ports  # noqa: E731
    assert P.shown(two, p, {"in", "events"}) and not P.shown(two, p, {"in"})
    assert P.shown(two, p, None)  # connections unknown: shown
    assert P.shown(lambda q: 1 / 0, p)  # a failing condition shows the parameter
    pick = f["only"].pick
    assert pick.kind == "many" and pick.split("DIN1; stim ch5,") == ["DIN1", "stim ch5"]
    assert pick.text("") == "all" and P.Pick.join(["a", "b"]) == "a, b"
    x = recording()
    assert pick.choices({"in": x}, p) == [("DIN1", "DIN1  (2)"), ("stim ch5", "stim ch5  (1)")]
    assert pick.choices({}, p) == []
    ch = f["channel"].pick.choices({"in": x}, p)
    assert ch[3] == ("4", "4 (TTL)") and len(ch) == 4
    # Old workspaces: the stored text format is unchanged
    old = P.from_dict(type(p), {"source": "Manual", "times": "1.5, 10:stim", "only": "DIN1"})
    assert old.times == "1.5, 10:stim" and old.only == "DIN1"
