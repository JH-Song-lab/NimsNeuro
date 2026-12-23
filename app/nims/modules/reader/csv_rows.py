"""Reader: CSV as a table (rows and columns as they are), e.g. a result table saved with a Save block (CSV).

Not chosen by itself: a .csv opens as a signal (reader "CSV") unless "CSV table" is chosen on the data block
(double-click ▸ Read as, or right-click ▸ Read as). The probe reads the column names and counts the rows.
"""
import os

from nims.api import TableData, reader

NAME = "CSV table"


def _rows(path: str) -> int:
    """Data rows (lines after the header; a last line without a newline counts)."""
    n, last = 0, b"\n"
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            n, last = n + chunk.count(b"\n"), chunk[-1:]
    return max(0, n + (last != b"\n") - 1)


def probe_csv_table(path: str) -> dict:
    import pandas as pd
    columns = [str(c) for c in pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns]
    rows = _rows(path)
    return {"kind": "table", "summary": {"rows": rows, "columns": len(columns)}, "header": {"columns": columns}}


@reader(NAME, extensions=["csv"], description="CSV as a table (rows and columns as they are)",
        probe=probe_csv_table, auto=False)
def read_csv_table(path: str) -> TableData:
    import pandas as pd
    df = pd.read_csv(path, encoding="utf-8-sig")   # the CSV writer adds a BOM (Excel); plain UTF-8 reads too
    return TableData(df=df, source={"name": os.path.splitext(os.path.basename(path))[0], "file": path})
