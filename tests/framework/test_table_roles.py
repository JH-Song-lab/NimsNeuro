"""Column roles of result tables (id / info / value): naming, guessing, carrying them through changes, stacking
(For each) and saving."""
import os
import tempfile

import numpy as np

from nims.framework.datatype import DataObject, TableData
from nims.framework.graph.nodes.foreach_node import stack_tables, status_table


def bands(power=(1.0, 2.0, 3.0, 4.0)) -> TableData:
    return TableData.from_columns({"channel": [1, 1, 2, 2], "band": ["Alpha", "Beta"] * 2, "f_lo": [8.0, 13.0] * 2,
                                   "power": list(power), "note": ["a", "b", "c", "d"]},
                                  ids=["channel", "band"], info=["f_lo", "not a column"])


def test_named_ids_and_info_the_rest_guessed():
    t = bands()
    assert t.roles == {"channel": "id", "band": "id", "f_lo": "info", "power": "value", "note": "info"}
    assert t.ids == ["channel", "band"] and t.value_columns == ["power"]
    assert t.summary()["one row per"] == "channel × band"
    try:
        TableData.from_columns({"a": [1]}, ids=["b"])
        raise AssertionError("an id column that is not in the table must be refused")
    except ValueError as e:
        assert "'b'" in str(e)


def test_a_table_without_roles_guesses_and_has_no_ids():
    t = TableData.from_columns({"cond": ["x", "y"], "v": [1.0, 2.0], "ok": [True, False]})
    assert t.roles == {} and t.ids == []
    assert [t.role(c) for c in t.columns] == ["info", "value", "info"]


def test_changed_tables_keep_the_roles_of_the_columns_they_keep():
    t = bands()
    rows = t.with_df(t.df[t.df["band"] == "Alpha"], {"op": "filter"})
    assert rows.roles == t.roles and rows.history[-1] == {"op": "filter"}
    cols = t.with_df(t.df[["band", "power"]].rename(columns={"power": "P"}), rename={"power": "P"})
    assert cols.roles == {"band": "id", "P": "value"}
    # a kept column renamed to the name of a dropped one takes its own role, not the dropped one's
    swap = t.with_df(t.df[["power"]].rename(columns={"power": "channel"}), rename={"power": "channel"})
    assert swap.roles == {"channel": "value"}


def test_for_each_stacking_adds_the_file_and_sweep_as_ids():
    out = stack_tables([bands(), bands((5.0, 6.0, 7.0, 8.0))], ["rec1", "rec2"], sweep_columns=["gain"],
                       values=[(1,), (2,)])
    assert set(out.ids) == {"file", "channel", "band", "gain"} and out.ids[0] == "file"
    assert not out.df.duplicated(subset=out.ids).any()
    # rows of tables that do not say what they are: the file only describes them
    loose = TableData.from_columns({"v": [1.0, 2.0]})
    plain = stack_tables([loose, loose], ["rec1", "rec2"])
    assert plain.ids == [] and plain.role("file") == "info"
    status = status_table([{"file": "rec1", "status": "done"}, {"file": "rec2", "status": "error"}])
    assert status.ids == ["file"]


def test_roles_are_saved_with_the_table():
    t = bands()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.npz")
        t.save(path)
        back = DataObject.load(path)
    assert back.roles == t.roles and np.allclose(back.df["power"], t.df["power"])
