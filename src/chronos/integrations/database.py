"""
Time-series database layer using DuckDB.

Stores:
  - Raw ticks from IG Streaming API
  - Chronos-Bolt quantile forecasts
  - Prediction quality scores (for the Kronos quality pass)

Why DuckDB?
  - Zero-server setup (embedded, like SQLite)
  - Columnar storage → fast time-series aggregations
  - Native Arrow/Pandas interop (Chronos uses tensors/DataFrames)
  - Runs locally alongside Excel on Windows/Linux/Mac
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import duckdb
except ImportError as e:
    raise ImportError(
        "Install duckdb: pip install duckdb"
    ) from e

try:
    import pandas as pd
except ImportError as e:
    raise ImportError("Install pandas: pip install pandas") from e


_TICK_TABLE = """
CREATE TABLE IF NOT EXISTS ticks (
    epic        VARCHAR NOT NULL,      -- IG instrument identifier e.g. 'IX.D.FTSE.CFD.IP'
    timestamp   TIMESTAMPTZ NOT NULL,
    bid         DOUBLE PRECISION,
    ask         DOUBLE PRECISION,
    mid         DOUBLE PRECISION GENERATED ALWAYS AS ((bid + ask) / 2) VIRTUAL,
    volume      DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS ticks_epic_ts ON ticks (epic, timestamp);
"""

_FORECAST_TABLE = """
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id  VARCHAR NOT NULL,     -- UUID for linking to quality scores
    epic         VARCHAR NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL,
    horizon_steps INTEGER NOT NULL,    -- number of future steps predicted
    freq_seconds INTEGER NOT NULL,     -- seconds between steps (e.g. 60 = 1-min bars)
    model_id     VARCHAR NOT NULL,     -- e.g. 'amazon/chronos-bolt-tiny'
    quantiles    DOUBLE PRECISION[],   -- quantile levels [0.01, 0.05, ..., 0.99]
    values       DOUBLE PRECISION[][]  -- shape: [horizon_steps, n_quantiles]
);
CREATE INDEX IF NOT EXISTS forecasts_epic_ts ON forecasts (epic, created_at);
"""

_QUALITY_TABLE = """
CREATE TABLE IF NOT EXISTS prediction_quality (
    forecast_id   VARCHAR NOT NULL,    -- links to forecasts table
    epic          VARCHAR NOT NULL,
    evaluated_at  TIMESTAMPTZ NOT NULL,
    horizon_step  INTEGER NOT NULL,    -- which step 1..horizon_steps
    actual_mid    DOUBLE PRECISION,    -- realised mid price
    crps          DOUBLE PRECISION,    -- Continuous Ranked Probability Score (lower = better)
    coverage_50   BOOLEAN,             -- actual inside [0.25, 0.75] quantile band?
    coverage_90   BOOLEAN              -- actual inside [0.05, 0.95] quantile band?
);
"""


class TimeSeriesDB:
    """Embedded DuckDB database for tick data and Chronos forecasts.

    Parameters
    ----------
    db_path:
        Path to the DuckDB file. Defaults to ``chronos_ts.duckdb`` in the
        current working directory. Use ``:memory:`` for an in-process database.
    """

    def __init__(self, db_path: str | Path = "chronos_ts.duckdb") -> None:
        self.db_path = str(db_path)
        self._conn = duckdb.connect(self.db_path)
        self._init_schema()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        self._conn.execute(_TICK_TABLE)
        self._conn.execute(_FORECAST_TABLE)
        self._conn.execute(_QUALITY_TABLE)

    # ------------------------------------------------------------------
    # Tick ingestion
    # ------------------------------------------------------------------

    def insert_tick(
        self,
        epic: str,
        timestamp: datetime.datetime,
        bid: float,
        ask: float,
        volume: Optional[float] = None,
    ) -> None:
        """Insert a single tick from the IG Streaming API."""
        self._conn.execute(
            "INSERT INTO ticks (epic, timestamp, bid, ask, volume) VALUES (?, ?, ?, ?, ?)",
            [epic, timestamp, bid, ask, volume],
        )

    def insert_ticks_df(self, df: "pd.DataFrame") -> None:
        """Bulk-insert ticks from a DataFrame.

        Expected columns: ``epic``, ``timestamp``, ``bid``, ``ask``, ``volume`` (optional).
        """
        required = {"epic", "timestamp", "bid", "ask"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"DataFrame missing columns: {missing}")
        if "volume" not in df.columns:
            df = df.copy()
            df["volume"] = None
        self._conn.execute(
            "INSERT INTO ticks SELECT epic, timestamp, bid, ask, volume FROM df"
        )

    def get_ticks(
        self,
        epic: str,
        start: Optional[datetime.datetime] = None,
        end: Optional[datetime.datetime] = None,
        limit: int = 512,
    ) -> "pd.DataFrame":
        """Retrieve recent ticks as a DataFrame for Chronos context."""
        query = "SELECT timestamp, mid FROM ticks WHERE epic = ?"
        params: list = [epic]
        if start:
            query += " AND timestamp >= ?"
            params.append(start)
        if end:
            query += " AND timestamp <= ?"
            params.append(end)
        query += f" ORDER BY timestamp DESC LIMIT {int(limit)}"
        df = self._conn.execute(query, params).df()
        return df.sort_values("timestamp").reset_index(drop=True)

    def get_ohlc(
        self,
        epic: str,
        freq_seconds: int = 60,
        n_bars: int = 512,
    ) -> "pd.DataFrame":
        """Aggregate ticks into OHLC bars for a given frequency."""
        interval = f"{freq_seconds} seconds"
        query = f"""
            SELECT
                time_bucket(INTERVAL '{interval}', timestamp) AS bar_time,
                first(mid ORDER BY timestamp) AS open,
                max(mid) AS high,
                min(mid) AS low,
                last(mid ORDER BY timestamp) AS close,
                sum(volume) AS volume
            FROM ticks
            WHERE epic = ?
            GROUP BY bar_time
            ORDER BY bar_time DESC
            LIMIT {int(n_bars)}
        """
        df = self._conn.execute(query, [epic]).df()
        return df.sort_values("bar_time").reset_index(drop=True)

    # ------------------------------------------------------------------
    # Forecast storage
    # ------------------------------------------------------------------

    def insert_forecast(
        self,
        forecast_id: str,
        epic: str,
        created_at: datetime.datetime,
        horizon_steps: int,
        freq_seconds: int,
        model_id: str,
        quantiles: list[float],
        values: np.ndarray,
    ) -> None:
        """Store a Chronos quantile forecast.

        Parameters
        ----------
        values:
            Array of shape ``[horizon_steps, n_quantiles]``.
        """
        self._conn.execute(
            """
            INSERT INTO forecasts
                (forecast_id, epic, created_at, horizon_steps, freq_seconds,
                 model_id, quantiles, values)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                forecast_id,
                epic,
                created_at,
                horizon_steps,
                freq_seconds,
                model_id,
                quantiles,
                values.tolist(),
            ],
        )

    def get_forecasts(
        self,
        epic: str,
        limit: int = 10,
    ) -> "pd.DataFrame":
        """Retrieve recent forecasts for an epic."""
        return self._conn.execute(
            "SELECT * FROM forecasts WHERE epic = ? ORDER BY created_at DESC LIMIT ?",
            [epic, limit],
        ).df()

    # ------------------------------------------------------------------
    # Quality scores
    # ------------------------------------------------------------------

    def insert_quality_score(
        self,
        forecast_id: str,
        epic: str,
        evaluated_at: datetime.datetime,
        horizon_step: int,
        actual_mid: float,
        crps: float,
        coverage_50: bool,
        coverage_90: bool,
    ) -> None:
        """Record a quality score once the actual price is observed."""
        self._conn.execute(
            """
            INSERT INTO prediction_quality
                (forecast_id, epic, evaluated_at, horizon_step,
                 actual_mid, crps, coverage_50, coverage_90)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                forecast_id,
                epic,
                evaluated_at,
                horizon_step,
                actual_mid,
                crps,
                coverage_50,
                coverage_90,
            ],
        )

    def get_quality_summary(self, epic: str) -> "pd.DataFrame":
        """Return mean CRPS and coverage rates per horizon step."""
        return self._conn.execute(
            """
            SELECT
                epic,
                horizon_step,
                count(*) AS n_evals,
                avg(crps) AS mean_crps,
                avg(coverage_50::INTEGER) AS coverage_50_pct,
                avg(coverage_90::INTEGER) AS coverage_90_pct
            FROM prediction_quality
            WHERE epic = ?
            GROUP BY epic, horizon_step
            ORDER BY horizon_step
            """,
            [epic],
        ).df()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TimeSeriesDB":
        return self

    def __exit__(self, *_) -> None:
        self.close()
