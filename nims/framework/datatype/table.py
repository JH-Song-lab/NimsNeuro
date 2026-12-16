"""Result table: rows of numbers / text (measurements, band powers, statistics), e.g. for Excel.

    TableData.from_records([{"channel": 1, "power": 3.2}, ...], ids=["channel"])
    TableData.from_columns({"channel": [1, 2], "band": ["Alpha", "Alpha"], "power": [3.2, 4.1]},
                           ids=["channel", "band"])
    t.df                       # pandas DataFrame (columns keep their order)
    TableData.concat([t1, t2], key="file", keys=["rec01", "rec02"])   # stacked, with a key column

Blocks that measure things output a TableData; the Save block writes it as CSV (or Excel), the
"Table view" shows it, Statistics blocks take it as input, and the For-each loop stacks the tables
of every file into one (adding a "file" column).

Column roles — the table says what each column is (`roles`: column -> role):
    "id"     says what the row is about (channel, unit, band, epoch …); together the id columns are
             different on every row (one row per combination)
    "info"   describes the row (condition label, frequency range, channel of a unit …); can be used to
             group rows, is not a measurement
    "value"  a measurement (power, firing rate, p …)
The block that makes the table names its id columns (`ids=`) and, if needed, its info columns (`info=`;
names not in the table are skipped, so optional columns can be listed); every other column becomes a value
when it holds numbers and info when it holds text (or yes / no).
A table made without `ids` / `info` / `roles` (Python block, CSV file) has no roles: `role(column)`
then guesses the same way, and `ids` is empty. Roles of columns that are not in the table are dropped.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .base import DataObject, register_data_type, to_jsonable

ID, INFO, VALUE = "id", "info", "value"
ROLES = (ID, INFO, VALUE)


def guess_role(series: pd.Series) -> str:
    """Role of a column nobody named: numbers are values, text and yes / no are info."""
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    return VALUE if numeric else INFO


def make_roles(df: pd.DataFrame, ids=None, info=None) -> dict:
    """Roles of every column of df: `ids` -> id, `info` -> info, the rest guessed (numbers = value).
    An id column must be in df; an info column that is not (an optional column left out) is skipped."""
    ids, info = [str(c) for c in ids or []], [str(c) for c in info or []]
    for c in ids:
        if c not in df.columns:
            raise ValueError(f"Table: id column '{c}' is not in the table (columns: {', '.join(df.columns)}).")
    return {c: ID if c in ids else INFO if c in info else guess_role(df[c]) for c in df.columns}


@register_data_type
@dataclass
class TableData(DataObject):
    kind = "table"
    label = "Table"
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    source: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    roles: dict = field(default_factory=dict)       # column -> "id" / "info" / "value" (see the module text)

    def __post_init__(self):
        if not isinstance(self.df, pd.DataFrame):
            self.df = pd.DataFrame(self.df)
        self.df = self.df.reset_index(drop=True)
        self.df.columns = [str(c) for c in self.df.columns]
        bad = {str(r) for r in (self.roles or {}).values()} - set(ROLES)
        if bad:
            raise ValueError(f"Table: unknown column role {', '.join(sorted(bad))} (use id, info or value).")
        self.roles = {str(c): str(r) for c, r in (self.roles or {}).items() if str(c) in self.df.columns}

    # construction -------------------------------------------------------------------------
    @classmethod
    def from_records(cls, records: list[dict], columns: list[str] | None = None, ids=None, info=None,
                     **kw) -> "TableData":
        return cls._made(pd.DataFrame.from_records(records, columns=columns), ids, info, kw)

    @classmethod
    def from_columns(cls, columns: dict, ids=None, info=None, **kw) -> "TableData":
        return cls._made(pd.DataFrame(dict(columns)), ids, info, kw)

    @classmethod
    def _made(cls, df: pd.DataFrame, ids, info, kw: dict) -> "TableData":
        if ids is not None or info is not None:
            kw["roles"] = make_roles(df, ids, info)
        return cls(df=df, **kw)

    def with_df(self, df: pd.DataFrame, step: dict | None = None, rename: dict | None = None) -> "TableData":
        """A new table from a changed copy of this one's rows / columns: same source, history (+ step), and the
        roles of the columns it keeps (`rename`: old name -> new name, so a renamed column keeps its role)."""
        rename = rename or {}
        taken = set(rename.values())       # a renamed column takes the name (and role) of a dropped one
        roles = {rename.get(c, c): r for c, r in self.roles.items() if c in rename or c not in taken}
        return TableData(df=df, source=dict(self.source), history=list(self.history) + ([step] if step else []),
                         roles=roles)

    @classmethod
    def concat(cls, tables: list["TableData"], key: str | None = None, keys: list | None = None,
               **kw) -> "TableData":
        """Stack tables (columns are unioned, so are the roles). With `key`, a first column `key` = keys[i] per
        table: an id column when every table says what its rows are (has ids, or at most one row), else info."""
        frames, roles = [], {}
        for i, t in enumerate(tables):
            df = t.df.copy()
            if key is not None:
                df.insert(0, key, keys[i] if keys is not None else i)
            frames.append(df)
            for c, r in t.roles.items():
                roles.setdefault(c, r)
        if key is not None:
            roles[key] = ID if all(t.ids or t.n_rows <= 1 for t in tables) else INFO
        kw.setdefault("roles", roles)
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

    def role(self, column: str) -> str:
        """"id" / "info" / "value" of a column (guessed when the table does not say)."""
        return self.roles.get(column) or guess_role(self.df[column])

    @property
    def ids(self) -> list[str]:
        """The id columns the table names (in column order); [] when it names none."""
        return [c for c in self.df.columns if self.roles.get(c) == ID]

    @property
    def value_columns(self) -> list[str]:
        return [c for c in self.df.columns if self.role(c) == VALUE]

    @property
    def info_columns(self) -> list[str]:
        return [c for c in self.df.columns if self.role(c) == INFO]

    def summary(self) -> dict:
        cols = ", ".join(self.columns[:6]) + (" …" if len(self.columns) > 6 else "")
        out = {"type": self.label, "rows": self.n_rows, "columns": cols or "-"}
        if self.ids:
            out["one row per"] = " × ".join(self.ids)
        return out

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
        return dict(source=to_jsonable(self.source), history=self.history, roles=dict(self.roles))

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
