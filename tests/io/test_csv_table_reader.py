"""CSV read as a table: chosen by hand (the automatic reader stays the signal one), the table comes back as it was
saved, links the table cannot feed are removed, undo brings the signal back; Read as in the app."""
import os
import tempfile

import numpy as np
import pandas as pd
from PySide6.QtCore import QPointF

from nims.framework.core import load_plugins
from nims.framework.core.registry import READERS, find_reader, readers_for
from nims.framework.datatype import TableData
from nims.framework.graph import model as M
from nims.framework.graph.history import _update_data
from nims.framework.io.writer_registry import write

load_plugins()


def _saved_table(folder) -> tuple[str, pd.DataFrame]:
    df = pd.DataFrame({"channel": [1, 2, 3], "rms": [1.5, 2.25, 0.125], "조건": ["자극", "휴식", "자극"]})
    path = write(TableData(df=df), os.path.join(folder, "result.csv"), format="CSV")
    return path, df


def test_a_saved_table_reads_back_as_a_table_when_chosen():
    with tempfile.TemporaryDirectory() as tmp:
        path, df = _saved_table(tmp)
        assert find_reader(path).name == "CSV"                          # opening a .csv: still a signal
        assert [s.name for s in readers_for(path)] == ["CSV", "CSV table"]
        node = M.DataNode(path=path)
        node.probe()
        assert node.kind == "signal"
        g = M.Graph()
        g.add_node(node)
        assert node.set_reader("CSV table") == []
        assert node.kind == "table" and node.outputs()["out"] is TableData
        assert node.cached_summary["rows"] == 3 and node.cached_summary["columns"] == 3
        t = node.load()
        assert isinstance(t, TableData)
        pd.testing.assert_frame_equal(t.df, df, check_dtype=False)


def test_links_the_table_cannot_feed_are_removed_and_undo_restores_the_signal():
    with tempfile.TemporaryDirectory() as tmp:
        path, _df = _saved_table(tmp)
        g = M.Graph()
        node = g.add_node(M.DataNode(path=path))
        node.probe()
        filt = g.add_node(M.ProcessorNode("Frequency filter"))
        g.connect(node, "out", filt, "in")
        before = node.to_dict()
        dropped = node.set_reader("CSV table")
        assert dropped == [f"{node.title} → Frequency filter.in"] and not g.output_links(node)
        assert _update_data(node, before) and node.reader == "CSV" and node.kind == "signal"


def test_read_as_in_the_app():
    from helpers.qt import close_window, main_window
    with tempfile.TemporaryDirectory() as tmp:
        path, df = _saved_table(tmp)
        w = main_window()
        try:
            filters = w._reader_filters()
            assert filters["CSV as a table (rows and columns as they are) (*.csv)"] == "CSV table"
            assert next(iter(filters.values())) is None                    # "All supported": by extension
            w.add_data_files([path], QPointF(0, 0), reader="CSV table")    # the Load dialog's table filter
            node = next(n for n in w.ws.graph.nodes.values() if isinstance(n, M.DataNode))
            assert node.reader == "CSV table" and node.kind == "table"
            w.read_as(node, "CSV")
            assert node.reader == "CSV" and node.kind == "signal"
            assert "read as CSV with ch* columns" in w.log_view.toPlainText()
            assert np.isclose(node.load().data[1, 2], df["rms"][2])          # the signal reading is unchanged
        finally:
            close_window(w)
