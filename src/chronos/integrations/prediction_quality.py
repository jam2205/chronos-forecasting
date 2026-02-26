"""
Prediction quality tracker for Chronos-Bolt forecasts.

Tracks and evaluates:
  - CRPS  (Continuous Ranked Probability Score) — primary metric
  - Quantile coverage — calibration check (are 50% CI bands actually 50%?)
  - Winkler score     — penalises wide intervals
  - Mean Interval Width — interval sharpness

These scores are written to the TimeSeriesDB and exported to Kronos so the
downstream system can weight or filter Chronos predictions by quality.

CRPS Primer
-----------
CRPS is the gold-standard metric for probabilistic forecasts.  Given a set of
predicted quantiles F(q) and the actual outcome y:

    CRPS(F, y) = ∫ (F(x) - 1{x ≥ y})² dx

Lower CRPS is better.  A perfect deterministic forecast scores 0.
We approximate CRPS from the quantile predictions using the PWM estimator:

    CRPS ≈ 2 * Σ_q  αq * (y - F(q))     if y > F(q)
             2 * Σ_q  (1-αq) * (F(q) - y) if y < F(q)
"""

from __future__ import annotations

import datetime
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ForecastRecord:
    """Holds a single Chronos quantile forecast for later evaluation."""
    forecast_id: str
    epic: str
    created_at: datetime.datetime
    horizon_steps: int
    freq_seconds: int
    model_id: str
    quantiles: np.ndarray      # shape [n_quantiles]
    values: np.ndarray         # shape [horizon_steps, n_quantiles]
    # Filled in once actuals are observed
    actuals: Optional[np.ndarray] = None   # shape [horizon_steps]
    scores: Optional[List[dict]] = None


@dataclass
class QualityScore:
    """Quality metrics for one horizon step of one forecast."""
    forecast_id: str
    epic: str
    horizon_step: int          # 1-indexed
    actual_mid: float
    crps: float
    winkler_50: float          # Winkler score for [0.25, 0.75] band
    winkler_90: float          # Winkler score for [0.05, 0.95] band
    interval_width_50: float
    interval_width_90: float
    coverage_50: bool
    coverage_90: bool
    evaluated_at: datetime.datetime = field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc)
    )


def _crps_from_quantiles(
    quantiles: np.ndarray,
    qvalues: np.ndarray,
    actual: float,
) -> float:
    """Approximate CRPS using the pinball-loss decomposition.

    Parameters
    ----------
    quantiles:
        Quantile levels, e.g. [0.01, 0.05, ..., 0.99].  Shape [Q].
    qvalues:
        Predicted quantile values at those levels.  Shape [Q].
    actual:
        The realised value to score against.

    Returns
    -------
    Approximate CRPS (non-negative float, lower is better).
    """
    errors = actual - qvalues   # shape [Q]
    pinball = np.where(errors >= 0, quantiles * errors, (quantiles - 1) * errors)
    # CRPS ≈ 2 * mean(pinball) * (range of quantile levels)
    dq = np.diff(quantiles, prepend=0.0, append=1.0)
    # Trapezoid integration over quantile axis
    crps = 2.0 * float(np.sum(pinball * np.diff(quantiles, prepend=quantiles[0])))
    return abs(crps)


def _winkler_score(lower: float, upper: float, actual: float, alpha: float) -> float:
    """Winkler interval score.

    Parameters
    ----------
    lower, upper:
        Prediction interval bounds.
    actual:
        Realised value.
    alpha:
        Significance level (e.g. 0.5 for 50% PI, 0.1 for 90% PI).
    """
    width = upper - lower
    penalty = 0.0
    if actual < lower:
        penalty = (2.0 / alpha) * (lower - actual)
    elif actual > upper:
        penalty = (2.0 / alpha) * (actual - upper)
    return width + penalty


class PredictionQualityTracker:
    """Stores pending forecasts and scores them once actuals arrive.

    Parameters
    ----------
    db:
        Optional ``TimeSeriesDB`` instance.  If provided, quality scores are
        persisted automatically.
    """

    def __init__(self, db=None) -> None:
        self._db = db
        self._pending: Dict[str, ForecastRecord] = {}

    # ------------------------------------------------------------------
    # Register a new forecast
    # ------------------------------------------------------------------

    def register_forecast(
        self,
        epic: str,
        created_at: datetime.datetime,
        horizon_steps: int,
        freq_seconds: int,
        model_id: str,
        quantiles: np.ndarray,
        values: np.ndarray,
        forecast_id: Optional[str] = None,
    ) -> str:
        """Register a Chronos forecast for later evaluation.

        Parameters
        ----------
        values:
            Quantile forecast, shape ``[horizon_steps, n_quantiles]``.

        Returns
        -------
        The forecast_id string (UUID4).
        """
        if forecast_id is None:
            forecast_id = str(uuid.uuid4())

        record = ForecastRecord(
            forecast_id=forecast_id,
            epic=epic,
            created_at=created_at,
            horizon_steps=horizon_steps,
            freq_seconds=freq_seconds,
            model_id=model_id,
            quantiles=np.asarray(quantiles, dtype=float),
            values=np.asarray(values, dtype=float),
        )
        self._pending[forecast_id] = record

        if self._db is not None:
            self._db.insert_forecast(
                forecast_id=forecast_id,
                epic=epic,
                created_at=created_at,
                horizon_steps=horizon_steps,
                freq_seconds=freq_seconds,
                model_id=model_id,
                quantiles=list(quantiles),
                values=np.asarray(values),
            )

        return forecast_id

    # ------------------------------------------------------------------
    # Score a forecast once actuals are observed
    # ------------------------------------------------------------------

    def evaluate(
        self,
        forecast_id: str,
        actuals: np.ndarray,
        evaluated_at: Optional[datetime.datetime] = None,
    ) -> List[QualityScore]:
        """Compute quality scores for a forecast given observed actuals.

        Parameters
        ----------
        actuals:
            Observed prices/values, shape ``[horizon_steps]``.
            NaN values are skipped.

        Returns
        -------
        List of ``QualityScore`` (one per horizon step with a valid actual).
        """
        if forecast_id not in self._pending:
            raise KeyError(f"forecast_id '{forecast_id}' not found in pending forecasts")

        record = self._pending[forecast_id]
        actuals = np.asarray(actuals, dtype=float)
        evaluated_at = evaluated_at or datetime.datetime.now(datetime.timezone.utc)

        scores: List[QualityScore] = []
        for step_idx in range(record.horizon_steps):
            if step_idx >= len(actuals):
                break
            actual = actuals[step_idx]
            if np.isnan(actual):
                continue

            qvals = record.values[step_idx]   # shape [n_quantiles]
            q_levels = record.quantiles

            crps = _crps_from_quantiles(q_levels, qvals, actual)

            # Find bounds for 50% and 90% prediction intervals
            lo50 = float(np.interp(0.25, q_levels, qvals))
            hi50 = float(np.interp(0.75, q_levels, qvals))
            lo90 = float(np.interp(0.05, q_levels, qvals))
            hi90 = float(np.interp(0.95, q_levels, qvals))

            winkler_50 = _winkler_score(lo50, hi50, actual, alpha=0.5)
            winkler_90 = _winkler_score(lo90, hi90, actual, alpha=0.1)

            score = QualityScore(
                forecast_id=forecast_id,
                epic=record.epic,
                horizon_step=step_idx + 1,
                actual_mid=float(actual),
                crps=crps,
                winkler_50=winkler_50,
                winkler_90=winkler_90,
                interval_width_50=hi50 - lo50,
                interval_width_90=hi90 - lo90,
                coverage_50=lo50 <= actual <= hi50,
                coverage_90=lo90 <= actual <= hi90,
                evaluated_at=evaluated_at,
            )
            scores.append(score)

            if self._db is not None:
                self._db.insert_quality_score(
                    forecast_id=forecast_id,
                    epic=record.epic,
                    evaluated_at=evaluated_at,
                    horizon_step=step_idx + 1,
                    actual_mid=float(actual),
                    crps=crps,
                    coverage_50=score.coverage_50,
                    coverage_90=score.coverage_90,
                )

        record.actuals = actuals
        record.scores = [s.__dict__ for s in scores]
        return scores

    # ------------------------------------------------------------------
    # Summary helpers
    # ------------------------------------------------------------------

    def summary(self, epic: Optional[str] = None) -> dict:
        """Aggregate quality metrics across all evaluated forecasts.

        Returns a dict suitable for passing to Kronos as a quality report.
        """
        evaluated = [
            r for r in self._pending.values()
            if r.scores is not None and (epic is None or r.epic == epic)
        ]
        if not evaluated:
            return {"n_forecasts": 0}

        all_scores = [s for r in evaluated for s in (r.scores or [])]
        crps_vals = [s["crps"] for s in all_scores]
        cov50 = [s["coverage_50"] for s in all_scores]
        cov90 = [s["coverage_90"] for s in all_scores]

        return {
            "n_forecasts": len(evaluated),
            "n_steps_evaluated": len(all_scores),
            "mean_crps": float(np.mean(crps_vals)) if crps_vals else None,
            "coverage_50_pct": float(np.mean(cov50)) * 100 if cov50 else None,
            "coverage_90_pct": float(np.mean(cov90)) * 100 if cov90 else None,
            "models": list({r.model_id for r in evaluated}),
            "epics": list({r.epic for r in evaluated}),
        }

    def pending_count(self) -> int:
        """Number of forecasts awaiting evaluation."""
        return sum(1 for r in self._pending.values() if r.scores is None)
