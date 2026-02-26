"""
Excel bridge — read market context and write Chronos forecasts to Excel.

Uses ``openpyxl`` (no COM/win32 dependency) so it works on Linux/Mac as well
as Windows.  For live updating an already-open Excel file on Windows you can
swap in ``xlwings`` — see the note at the bottom of this file.

Worksheet layout written by write_forecast()
--------------------------------------------

Sheet: "Chronos Forecasts"
  Row 1: headers
  Row 2+: one row per forecast × horizon step

    A: epic          B: model_id      C: created_at     D: horizon_step
    E: freq_seconds  F: bar_time      G: q10            H: q25
    I: q50 (median)  J: q75           K: q90            L: crps (if available)
    M: coverage_50   N: coverage_90

Sheet: "Quality Summary"
  Written by write_quality_summary() from a PredictionQualityTracker summary dict.

Reading context from Excel (read_context_series)
-------------------------------------------------
If you maintain a manual price series in Excel (e.g. Bloomberg DDE feed or
hand-entered data), this function reads a column of numbers as a torch.Tensor
for Chronos context.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

try:
    import torch
except ImportError as e:
    raise ImportError("Install torch: pip install torch") from e

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
except ImportError as e:
    raise ImportError("Install openpyxl: pip install openpyxl") from e


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FORECAST_HEADERS = [
    "Epic",
    "Model",
    "Created At",
    "Horizon Step",
    "Freq (s)",
    "Bar Time (UTC)",
    "Q10",
    "Q25",
    "Q50 (Median)",
    "Q75",
    "Q90",
    "CRPS",
    "Coverage 50%",
    "Coverage 90%",
]

_QUALITY_HEADERS = [
    "Epic",
    "Horizon Step",
    "N Evaluations",
    "Mean CRPS",
    "Coverage 50%",
    "Coverage 90%",
]

_HEADER_FILL = PatternFill("solid", fgColor="1F497D")
_HEADER_FONT = Font(bold=True, color="FFFFFF")


def _style_header_row(ws, n_cols: int) -> None:
    for col in range(1, n_cols + 1):
        cell = ws.cell(row=1, column=col)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center")


# ---------------------------------------------------------------------------
# ExcelBridge
# ---------------------------------------------------------------------------


class ExcelBridge:
    """Read and write Excel files for Chronos forecast data.

    Parameters
    ----------
    path:
        Path to the ``.xlsx`` file.  Created if it does not exist.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        if self.path.exists():
            self._wb = openpyxl.load_workbook(self.path)
        else:
            self._wb = openpyxl.Workbook()
            # Remove default sheet
            if "Sheet" in self._wb.sheetnames:
                del self._wb["Sheet"]

    # ------------------------------------------------------------------
    # Reading context from Excel
    # ------------------------------------------------------------------

    def read_context_series(
        self,
        sheet_name: str,
        column: Union[str, int] = "A",
        start_row: int = 2,
        end_row: Optional[int] = None,
        drop_nan: bool = True,
    ) -> "torch.Tensor":
        """Read a column of numbers as a Chronos context tensor.

        Parameters
        ----------
        sheet_name:
            Name of the worksheet containing the price data.
        column:
            Column letter (e.g. ``"B"``) or 1-based column index.
        start_row:
            First data row (default 2, assuming row 1 is a header).
        end_row:
            Last data row. If None, reads until the first empty cell.
        drop_nan:
            If True, NaN/None values are dropped. If False, replaced with NaN.

        Returns
        -------
        1-D ``torch.Tensor`` of float32.
        """
        if sheet_name not in self._wb.sheetnames:
            raise ValueError(f"Sheet '{sheet_name}' not found in {self.path}")

        ws = self._wb[sheet_name]
        col_idx = (
            openpyxl.utils.column_index_from_string(column)
            if isinstance(column, str)
            else int(column)
        )

        values: list = []
        row = start_row
        while True:
            if end_row is not None and row > end_row:
                break
            cell = ws.cell(row=row, column=col_idx)
            if cell.value is None:
                if end_row is None:
                    break   # auto-detect end
                values.append(float("nan"))
            else:
                try:
                    values.append(float(cell.value))
                except (TypeError, ValueError):
                    values.append(float("nan"))
            row += 1

        arr = np.array(values, dtype=np.float32)
        if drop_nan:
            arr = arr[~np.isnan(arr)]
        return torch.tensor(arr)

    # ------------------------------------------------------------------
    # Writing forecasts
    # ------------------------------------------------------------------

    def write_forecast(
        self,
        epic: str,
        model_id: str,
        created_at: datetime.datetime,
        horizon_steps: int,
        freq_seconds: int,
        quantiles: np.ndarray,
        values: np.ndarray,
        quality_scores: Optional[List[dict]] = None,
        sheet_name: str = "Chronos Forecasts",
    ) -> None:
        """Append a Chronos forecast to the Excel workbook.

        Parameters
        ----------
        values:
            Shape ``[horizon_steps, n_quantiles]``.
        quality_scores:
            Optional list of QualityScore dicts (from PredictionQualityTracker).
        """
        if sheet_name not in self._wb.sheetnames:
            ws = self._wb.create_sheet(sheet_name)
            ws.append(_FORECAST_HEADERS)
            _style_header_row(ws, len(_FORECAST_HEADERS))
            # Auto-width
            for i, h in enumerate(_FORECAST_HEADERS, 1):
                ws.column_dimensions[get_column_letter(i)].width = max(12, len(h) + 2)
        else:
            ws = self._wb[sheet_name]

        quantiles = np.asarray(quantiles, dtype=float)
        values = np.asarray(values, dtype=float)

        # Build lookup by horizon_step for quality scores
        qs_lookup: Dict[int, dict] = {}
        if quality_scores:
            for qs in quality_scores:
                qs_lookup[qs.get("horizon_step", 0)] = qs

        for step in range(horizon_steps):
            qvals = values[step]
            q10 = float(np.interp(0.10, quantiles, qvals))
            q25 = float(np.interp(0.25, quantiles, qvals))
            q50 = float(np.interp(0.50, quantiles, qvals))
            q75 = float(np.interp(0.75, quantiles, qvals))
            q90 = float(np.interp(0.90, quantiles, qvals))

            bar_time = created_at + datetime.timedelta(seconds=freq_seconds * (step + 1))

            qs = qs_lookup.get(step + 1, {})
            crps = qs.get("crps", None)
            cov50 = qs.get("coverage_50", None)
            cov90 = qs.get("coverage_90", None)

            ws.append([
                epic,
                model_id,
                created_at.strftime("%Y-%m-%d %H:%M:%S"),
                step + 1,
                freq_seconds,
                bar_time.strftime("%Y-%m-%d %H:%M:%S"),
                round(q10, 5),
                round(q25, 5),
                round(q50, 5),
                round(q75, 5),
                round(q90, 5),
                round(crps, 6) if crps is not None else "",
                "Yes" if cov50 is True else ("No" if cov50 is False else ""),
                "Yes" if cov90 is True else ("No" if cov90 is False else ""),
            ])

    def write_quality_summary(
        self,
        rows: List[dict],
        sheet_name: str = "Quality Summary",
    ) -> None:
        """Write a quality summary table.

        Parameters
        ----------
        rows:
            List of dicts with keys matching ``_QUALITY_HEADERS`` (snake_case):
            ``epic``, ``horizon_step``, ``n_evals``, ``mean_crps``,
            ``coverage_50_pct``, ``coverage_90_pct``.
        """
        if sheet_name in self._wb.sheetnames:
            del self._wb[sheet_name]

        ws = self._wb.create_sheet(sheet_name)
        ws.append(_QUALITY_HEADERS)
        _style_header_row(ws, len(_QUALITY_HEADERS))

        for r in rows:
            ws.append([
                r.get("epic", ""),
                r.get("horizon_step", ""),
                r.get("n_evals", ""),
                round(r["mean_crps"], 6) if r.get("mean_crps") is not None else "",
                round(r.get("coverage_50_pct", 0), 1),
                round(r.get("coverage_90_pct", 0), 1),
            ])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Save the workbook to disk."""
        self._wb.save(self.path)

    def __enter__(self) -> "ExcelBridge":
        return self

    def __exit__(self, *_) -> None:
        self.save()


# ---------------------------------------------------------------------------
# xlwings note (Windows live update)
# ---------------------------------------------------------------------------
# If you need to update an *already-open* Excel file in real time on Windows,
# use xlwings instead:
#
#   import xlwings as xw
#   wb = xw.Book("forecasts.xlsx")   # connects to already-open file
#   ws = wb.sheets["Chronos Forecasts"]
#   ws["A2"].value = [row_data]
#
# xlwings can also call Python from Excel VBA macros, enabling a button that
# triggers a Chronos forecast on demand.
