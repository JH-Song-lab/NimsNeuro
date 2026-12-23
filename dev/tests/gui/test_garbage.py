"""With a main window open, objects in reference cycles are freed in its thread only, whatever a worker does."""
import threading

from helpers.qt import close_window, main_window, pump
from nims.framework.core import garbage

freed: list[int] = []


class Ring:
    def __init__(self):
        self.me = self

    def __del__(self):
        freed.append(threading.get_ident())


def work():
    rings = [Ring() for _ in range(20_000)]     # far more than Python lets pile up on its own
    del rings
    keep = [[i] for i in range(50_000)]
    garbage.collect()                           # e.g. disk_cache.remove() called by a run
    del keep


def test_a_worker_never_frees_objects_in_cycles():
    w = main_window()
    freed.clear()
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert not freed
    assert pump(lambda: len(freed) == 20_000, 15), f"{len(freed)} freed"      # by the window's timer
    assert set(freed) == {threading.get_ident()}
    close_window(w)
