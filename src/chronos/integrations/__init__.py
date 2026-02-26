"""
Chronos Integrations Package
-----------------------------
Connects Chronos-Bolt inference with:
  - IG Streaming API (live market tick ingestion)
  - DuckDB time-series database (tick + forecast storage)
  - Prediction quality tracking (CRPS, coverage, calibration)
  - Excel bridge (read context / write forecasts via openpyxl)
  - Kronos bridge (structured JSON output for downstream repository)
"""

from .database import TimeSeriesDB
from .ig_streaming import IGStreamingBuffer
from .prediction_quality import PredictionQualityTracker
from .excel_bridge import ExcelBridge
from .kronos_bridge import KronosBridge

__all__ = [
    "TimeSeriesDB",
    "IGStreamingBuffer",
    "PredictionQualityTracker",
    "ExcelBridge",
    "KronosBridge",
]
