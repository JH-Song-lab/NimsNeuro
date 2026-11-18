"""Writer: Excel (.xlsx) for result tables. Needs the optional `openpyxl` package."""
from __future__ import annotations

from nims.framework.datatype import TableData

from nims.framework.io.writer_registry import writer


@writer("Excel", extension="xlsx", data_types=(TableData,), description="Excel workbook (.xlsx, result tables)")
def write_excel(obj: TableData, path: str):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        raise ValueError("Excel: the 'openpyxl' package is not installed (pip install openpyxl). "
                         "Use CSV instead — Excel opens .csv files too.") from None
    obj.df.to_excel(path, index=False, sheet_name="results")
