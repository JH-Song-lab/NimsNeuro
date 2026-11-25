"""For each and memory: one file's estimate follows the frame's blocks in order (known answer), the files run at
once are limited by memory, and a RAM block with Keep on disk makes the files run one at a time, each file's
files on disk deleted when it is done."""
import os
import tempfile

from helpers.foreach import loop_graph, write_recs
from nims.framework.core import memory_guard
from nims.framework.graph import disk_cache
from nims.framework.graph import model as M
from nims.framework.graph.engine import Engine
from nims.framework.graph.foreach_run import files_at_once, job_memory


def test_one_files_estimate_goes_through_the_blocks_in_order():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=3, n_ch=3, n_samp=4000)
        _g, fr, _ = loop_graph(tmp)
        size = 3 * 4000 * 4
        # the recording (held) + Frequency filter's 3 × input, then its result held + Measure's 3 × input
        assert job_memory(fr) == size + size + 3 * size


def test_files_at_once_follow_the_memory_that_may_be_used():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=6, n_ch=3, n_samp=4000)
        _g, fr, _ = loop_graph(tmp)
        fr.workers = 4
        need = job_memory(fr)
        before = memory_guard.usable
        memory_guard.usable = lambda: int(2.5 * need)
        try:
            n, why = files_at_once(fr, 6)
        finally:
            memory_guard.usable = before
        assert n == 2 and "memory allows 2 file(s)" in why
        assert files_at_once(fr, 6) == (4, "")       # plenty of memory: one per core


def test_keep_on_disk_in_the_frame_runs_one_file_at_a_time_and_leaves_no_files():
    with tempfile.TemporaryDirectory() as tmp:
        write_recs(tmp, n=3)
        g, fr, b = loop_graph(tmp)
        ram = fr.inner.add_node(M.SinkNode("ram", pos=(440, 260)))
        ram.disk = True
        fr.inner.connect(b["bp"], "out", ram, "in")
        fr.workers = 2
        disk_cache.set_workspace_source(lambda: os.path.join(tmp, "ws.nimsws"))
        try:
            lines = []
            assert not Engine(log=lines.append).run(g)
            assert any("one file at a time" in m for m in lines)
            assert list(fr.result["status"].df["status"]) == ["done"] * 3
            left = [f for _r, _d, fs in os.walk(os.path.join(tmp, "cache")) for f in fs]
            assert left == []
        finally:
            disk_cache.set_workspace_source(lambda: None)
