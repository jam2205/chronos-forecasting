"""
Kronos Bridge — structured output formatter for the Kronos trading repository.

This module serialises Chronos-Bolt forecasts and quality scores into a
well-defined JSON schema that the Kronos repository can consume.

Two transport modes are supported:

1. **File-based** (default, simplest)
   Write a JSON file to a shared directory that Kronos polls.
   Works across any two processes on the same machine.

2. **HTTP POST** (optional)
   POST the payload to a local Kronos REST endpoint.
   Requires Kronos to expose an endpoint like ``POST /api/v1/forecasts``.

Payload schema (ChronosForecastPayload)
----------------------------------------
{
  "schema_version": "1.0",
  "source": "chronos-bolt",
  "generated_at": "2025-10-01T12:00:00Z",
  "epic": "IX.D.FTSE.CFD.IP",
  "model_id": "amazon/chronos-bolt-tiny",
  "context_bars": 256,
  "freq_seconds": 60,
  "forecast": {
    "created_at": "2025-10-01T12:00:00Z",
    "horizon_steps": 10,
    "quantiles": [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99],
    "steps": [
      {
        "step": 1,
        "bar_time": "2025-10-01T12:01:00Z",
        "q10": 7500.0,
        "q25": 7505.0,
        "q50": 7510.0,
        "q75": 7515.0,
        "q90": 7520.0,
        "full_quantiles": [7490.0, 7495.0, ...]   // one per quantile level
      },
      ...
    ]
  },
  "quality": {                          // null if no historical scores yet
    "n_forecasts_evaluated": 50,
    "mean_crps": 12.34,
    "coverage_50_pct": 51.2,
    "coverage_90_pct": 89.7
  }
}
"""

from __future__ import annotations

import datetime
import json
import os
import uuid
from pathlib import Path
from typing import Optional, Union
from urllib import request as urllib_request
from urllib.error import URLError

import numpy as np


_SCHEMA_VERSION = "1.0"
_SOURCE = "chronos-forecasting"


class KronosBridge:
    """Serialise and deliver Chronos forecasts to the Kronos repository.

    Parameters
    ----------
    output_dir:
        Directory where JSON payload files are written.  Kronos should watch
        this directory.  Defaults to ``./kronos_output``.
    endpoint_url:
        Optional HTTP endpoint to POST payloads to, e.g.
        ``"http://localhost:8765/api/v1/forecasts"``.  If None, only
        file-based delivery is used.
    keep_n_files:
        Maximum number of JSON files to keep per epic (older ones are deleted).
        Set to 0 to keep all.
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "kronos_output",
        endpoint_url: Optional[str] = None,
        keep_n_files: int = 100,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.endpoint_url = endpoint_url
        self.keep_n_files = keep_n_files

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def send_forecast(
        self,
        epic: str,
        model_id: str,
        created_at: datetime.datetime,
        horizon_steps: int,
        freq_seconds: int,
        quantiles: np.ndarray,
        values: np.ndarray,
        context_bars: int = 0,
        quality_summary: Optional[dict] = None,
    ) -> dict:
        """Build and deliver a forecast payload to Kronos.

        Parameters
        ----------
        values:
            Shape ``[horizon_steps, n_quantiles]``.
        quality_summary:
            Output of ``PredictionQualityTracker.summary()``.

        Returns
        -------
        The payload dict (also written to disk / POSTed).
        """
        quantiles = np.asarray(quantiles, dtype=float)
        values = np.asarray(values, dtype=float)

        payload = self._build_payload(
            epic=epic,
            model_id=model_id,
            created_at=created_at,
            horizon_steps=horizon_steps,
            freq_seconds=freq_seconds,
            quantiles=quantiles,
            values=values,
            context_bars=context_bars,
            quality_summary=quality_summary,
        )

        self._write_file(epic, payload)

        if self.endpoint_url:
            self._http_post(payload)

        return payload

    # ------------------------------------------------------------------
    # Payload construction
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        epic: str,
        model_id: str,
        created_at: datetime.datetime,
        horizon_steps: int,
        freq_seconds: int,
        quantiles: np.ndarray,
        values: np.ndarray,
        context_bars: int,
        quality_summary: Optional[dict],
    ) -> dict:
        steps = []
        for i in range(horizon_steps):
            qvals = values[i].tolist()
            bar_time = created_at + datetime.timedelta(seconds=freq_seconds * (i + 1))
            steps.append({
                "step": i + 1,
                "bar_time": bar_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "q10": float(np.interp(0.10, quantiles, qvals)),
                "q25": float(np.interp(0.25, quantiles, qvals)),
                "q50": float(np.interp(0.50, quantiles, qvals)),
                "q75": float(np.interp(0.75, quantiles, qvals)),
                "q90": float(np.interp(0.90, quantiles, qvals)),
                "full_quantiles": [round(v, 6) for v in qvals],
            })

        quality_block = None
        if quality_summary and quality_summary.get("n_forecasts", 0) > 0:
            quality_block = {
                "n_forecasts_evaluated": quality_summary["n_forecasts"],
                "mean_crps": quality_summary.get("mean_crps"),
                "coverage_50_pct": quality_summary.get("coverage_50_pct"),
                "coverage_90_pct": quality_summary.get("coverage_90_pct"),
            }

        return {
            "schema_version": _SCHEMA_VERSION,
            "source": _SOURCE,
            "payload_id": str(uuid.uuid4()),
            "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "epic": epic,
            "model_id": model_id,
            "context_bars": context_bars,
            "freq_seconds": freq_seconds,
            "forecast": {
                "created_at": created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "horizon_steps": horizon_steps,
                "quantile_levels": quantiles.tolist(),
                "steps": steps,
            },
            "quality": quality_block,
        }

    # ------------------------------------------------------------------
    # File delivery
    # ------------------------------------------------------------------

    def _write_file(self, epic: str, payload: dict) -> Path:
        """Write payload as JSON to output_dir/<epic>/<timestamp>.json."""
        epic_dir = self.output_dir / epic.replace(".", "_")
        epic_dir.mkdir(parents=True, exist_ok=True)

        ts = payload["generated_at"].replace(":", "").replace("-", "")
        filename = epic_dir / f"forecast_{ts}.json"

        with open(filename, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

        # Purge old files
        if self.keep_n_files > 0:
            existing = sorted(epic_dir.glob("forecast_*.json"))
            for old in existing[: -self.keep_n_files]:
                old.unlink(missing_ok=True)

        return filename

    # ------------------------------------------------------------------
    # HTTP delivery
    # ------------------------------------------------------------------

    def _http_post(self, payload: dict) -> None:
        """POST payload JSON to the Kronos endpoint (fire-and-forget)."""
        body = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(
            self.endpoint_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(req, timeout=5) as resp:
                if resp.status not in (200, 201, 202):
                    print(
                        f"[KronosBridge] WARNING: Kronos endpoint returned HTTP {resp.status}"
                    )
        except URLError as exc:
            print(f"[KronosBridge] WARNING: Could not reach Kronos endpoint: {exc}")

    # ------------------------------------------------------------------
    # Latest payload reader (for Kronos to call)
    # ------------------------------------------------------------------

    @staticmethod
    def read_latest(output_dir: Union[str, Path], epic: str) -> Optional[dict]:
        """Read the most recent forecast payload for an epic.

        This is the method the **Kronos** repository calls to consume the
        latest Chronos output without a live HTTP connection.

        Parameters
        ----------
        output_dir:
            Same directory passed to ``KronosBridge.__init__``.
        epic:
            Instrument code.

        Returns
        -------
        Parsed payload dict or None if no files exist.
        """
        epic_dir = Path(output_dir) / epic.replace(".", "_")
        files = sorted(epic_dir.glob("forecast_*.json"))
        if not files:
            return None
        with open(files[-1], "r", encoding="utf-8") as fh:
            return json.load(fh)
