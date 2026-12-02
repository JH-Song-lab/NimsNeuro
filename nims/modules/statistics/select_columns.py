"""Block: Select columns — keep some columns of a table, in a chosen order, optionally renamed.

Edited in the editor window: tick the columns to keep, move them with ▲ / ▼ and type a new name
(empty = keep the name). Stored in `columns` as a JSON list of [column, new name]; empty keeps the
table as it is. A column that is no longer in the input is skipped with a warning.
"""
from __future__ import annotations

from dataclasses import dataclass

from nims.api import TableData, param, processor, to_dict, warn
from nims.modlib.internal.statistics.common import Field, get_table, load_list, result, short_list

BLOCK_NAME = "Select columns"
WHERE = BLOCK_NAME


@dataclass
class SelectColumnsParams:
    columns: str = param("", label="Columns", hidden=True,
                         help='JSON list of [column, new name] in output order, e.g. [["power", "Power (uV²)"]]')


FORM = [Field("columns", "Columns to keep", "pick_rename",
              help="Tick the columns to keep, order them with ▲ / ▼ and type a new name if you like.")]


def entries(p: SelectColumnsParams) -> list[tuple[str, str]]:
    out = []
    for e in load_list(p.columns):
        if isinstance(e, list):
            out.append((str(e[0]), str(e[1]) if len(e) > 1 and e[1] is not None else ""))
        else:
            out.append((str(e), ""))
    return out


def describe(p: SelectColumnsParams) -> list[tuple[str, str]]:
    es = entries(p)
    if not es:
        return [("columns", "all (unchanged)")]
    return [("columns", short_list([f"{c} → {n}" if n and n != c else c for c, n in es], 4))]


@processor(BLOCK_NAME, inputs={"in": TableData}, outputs={"out": TableData}, params=SelectColumnsParams,
           window=BLOCK_NAME, describe=describe)
def select_columns(p: SelectColumnsParams, **inputs) -> TableData:
    """Keep, reorder and rename table columns. Open the block (Edit…) to choose."""
    t = inputs.get("in")
    if not isinstance(t, TableData):
        get_table(inputs, WHERE)
    es = entries(p)
    if not es:
        return result(t, t.df.copy(), {"op": BLOCK_NAME, **to_dict(p)})
    missing = [c for c, _ in es if c not in t.df.columns]
    if missing:
        warn(f"{WHERE}: column(s) not in the table, skipped: {short_list(missing, 5)}")
    es = [(c, n) for c, n in es if c in t.df.columns]
    if not es:
        raise ValueError(f"{WHERE}: none of the chosen columns is in the table. Columns: {short_list(t.columns, 12)}")
    names = [n.strip() or c for c, n in es]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"{WHERE}: two columns would be called {short_list(dup)}. Give them different names.")
    out = t.df[[c for c, _ in es]].copy()
    out.columns = names
    table = result(t, out, {"op": BLOCK_NAME, **to_dict(p)}, rename=dict(zip([c for c, _ in es], names)))
    dropped = [c for c in t.ids if c not in dict(es)]
    if dropped and table.ids and table.df.duplicated(subset=table.ids).any():
        # the rows are no longer told apart: what is left of the ids only describes them
        warn(f"{WHERE}: without {short_list(dropped)} the rows are no longer one per "
             f"{' × '.join(table.ids)}; those columns now count as information, not as ids")
        table.roles.update({c: "info" for c in table.ids})
    return table
