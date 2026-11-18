"""Result table: rows of numbers / text (measurements, band powers, statistics), e.g. for Excel.

    TableData.from_records([{"channel": 1, "power": 3.2}, ...])
    TableData.from_columns({"channel": [1, 2], "power": [3.2, 4.1]})
    t.df                       # pandas DataFrame (columns keep their order)
    TableData.concat([t1, t2], key="file", keys=["rec01", "rec02"])   # stacked, with a key column

Blocks that measure things output a TableData; the Save block writes it as CSV (or Excel), the
"Table view" shows it, Statistics blocks take it as input, and the For-each loop stacks the tables
of every file into one (adding a "file" column).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .base import DataObject, register_data_type, to_jsonable


@register_data_type
@dataclass
class TableData(DataObject):
    kind = "table"
    label = "Table"
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    source: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    def __post_init__(self):
        if not isinstance(self.df, pd.DataFrame):
            self.df = pd.DataFrame(self.df)
        self.df = self.df.reset_index(drop=True)
        self.df.columns = [str(c) for c in self.df.columns]

    # construction -------------------------------------------------------------------------
    @classmethod
    def from_records(cls, records: list[dict], columns: list[str] | None = None, **kw) -> "TableData":
        return cls(df=pd.DataFrame.from_records(records, columns=columns), **kw)

    @classmethod
    def from_columns(cls, columns: dict, **kw) -> "TableData":
        return cls(df=pd.DataFrame(dict(columns)), **kw)

    @classmethod
    def concat(cls, tables: list["TableData"], key: str | None = None, keys: list | None = None,
               **kw) -> "TableData":
        """Stack tables (columns are unioned). With `key`, a first column `key` = keys[i] per table."""
        frames = []
        for i, t in enumerate(tables):
            df = t.df.copy()
            if key is not None:
                df.insert(0, key, keys[i] if keys is not None else i)
            frames.append(df)
        return cls(df=pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(), **kw)

    # info ------------------------------------------------------------------------------
    @property
    def n_rows(self) -> int:
        return len(self.df)

    @property
    def columns(self) -> list[str]:
        return list(self.df.columns)

    @property
    def nbytes(self) -> int:
        return int(self.df.memory_usage(deep=True).sum())

    def numeric_columns(self) -> list[str]:
        return [c for c in self.df.columns if pd.api.types.is_numeric_dtype(self.df[c])]

    def summary(self) -> dict:
        cols = ", ".join(self.columns[:6]) + (" …" if len(self.columns) > 6 else "")
        return {"type": self.label, "rows": self.n_rows, "columns": cols or "-"}

    def details(self) -> dict:
        d = dict(self.summary(), name=self.source.get("name", "-"))
        d["first rows"] = to_jsonable(self.df.head(20).to_dict(orient="records"), max_items=100)
        if self.history:
            d["history"] = self.history
        return d

    # persistence ----------------------------------------------------------------------------
    def _arrays(self):
        # the column types go along: read_json alone guesses them ("1" -> 1, 2.0 -> 2)
        dtypes = json.dumps({c: str(t) for c, t in self.df.dtypes.items()})
        return {"table_json": np.array(self.df.to_json(orient="split", double_precision=15)),
                "table_dtypes": np.array(dtypes)}

    def _meta(self):
        return dict(source=to_jsonable(self.source), history=self.history)

    @classmethod
    def _from_saved(cls, arrays, meta):
        import io
        df = pd.read_json(io.StringIO(str(arrays["table_json"])), orient="split", dtype=False, convert_dates=False)
        dtypes = json.loads(str(arrays["table_dtypes"])) if "table_dtypes" in arrays else {}
        for col, t in dtypes.items():
            if col in df.columns:
                try:
                    df[col] = df[col].astype(t)
                except (TypeError, ValueError):
                    pass
        return cls(df=df, **meta)
