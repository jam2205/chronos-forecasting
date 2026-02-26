"""
example_ig_chronos.py
---------------------
End-to-end example: IG Streaming API → Chronos-Bolt-Tiny → Excel + Kronos

Dependencies (install once):
    pip install "chronos-forecasting[arrow]" duckdb openpyxl trading-ig

Usage:
    python example_ig_chronos.py

For a dry-run without a live IG account, set DRY_RUN = True below.  A
synthetic sine-wave price series will be used instead of live data.
"""

from __future__ import annotations

import datetime
import time
import math
import uuid

import numpy as np
import torch

# ── Chronos ─────────────────────────────────────────────────────────────────
from chronos import BaseChronosPipeline  # pip install chronos-forecasting

# ── Integration modules ──────────────────────────────────────────────────────
from chronos.integrations import (
    IGStreamingBuffer,
    TimeSeriesDB,
    PredictionQualityTracker,
    ExcelBridge,
    KronosBridge,
)
from chronos.integrations.ig_streaming import Tick

# ── Config ───────────────────────────────────────────────────────────────────

DRY_RUN = True                        # Set False to use live IG data
IG_USERNAME = "your_username"
IG_PASSWORD = "your_password"
IG_API_KEY = "your_api_key"
IG_ACC_TYPE = "DEMO"                  # or "LIVE"

EPIC = "IX.D.FTSE.CFD.IP"            # FTSE 100 CFD
BAR_SECONDS = 60                      # 1-minute bars
CONTEXT_BARS = 256                    # bars fed to Chronos as context
HORIZON_STEPS = 10                    # forecast 10 bars ahead

MODEL_ID = "amazon/chronos-bolt-tiny"  # 9M params — fast enough for streaming
DEVICE = "cpu"                         # or "cuda" if GPU available

OUTPUT_EXCEL = "chronos_forecasts.xlsx"
KRONOS_OUTPUT_DIR = "./kronos_output"
DB_PATH = "chronos_ts.duckdb"


# ── Main ─────────────────────────────────────────────────────────────────────


def run():
    print(f"[Chronos] Loading model: {MODEL_ID}")
    pipeline = BaseChronosPipeline.from_pretrained(
        MODEL_ID,
        device_map=DEVICE,
        torch_dtype=torch.float32,
    )
    print(f"[Chronos] Model loaded.")

    db = TimeSeriesDB(DB_PATH)
    quality_tracker = PredictionQualityTracker(db=db)
    excel = ExcelBridge(OUTPUT_EXCEL)
    kronos = KronosBridge(output_dir=KRONOS_OUTPUT_DIR)

    def on_bar_closed(bar):
        """Called every time a 1-minute bar completes."""
        print(f"[Bar] {bar.epic} {bar.bar_time} O={bar.open:.2f} C={bar.close:.2f}")

        # Persist the tick to DuckDB (simplified — store the bar close as a tick)
        db.insert_tick(
            epic=bar.epic,
            timestamp=bar.bar_time,
            bid=bar.close - 0.5,
            ask=bar.close + 0.5,
            volume=bar.volume,
        )

        # Check if we have enough context
        n_bars = buffer.n_bars(bar.epic)
        if n_bars < 20:
            print(f"[Chronos] Waiting for more bars ({n_bars}/{CONTEXT_BARS})...")
            return

        # ── Chronos inference ────────────────────────────────────────────────
        context = buffer.get_context_tensor(bar.epic, field="close", include_current=False)
        context = context[-CONTEXT_BARS:]   # Trim to context window

        with torch.no_grad():
            quantile_levels = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
            quantile_forecasts, _ = pipeline.predict_quantiles(
                context=context.unsqueeze(0),           # add batch dim
                prediction_length=HORIZON_STEPS,
                quantile_levels=quantile_levels,
            )
        # quantile_forecasts: shape [1, HORIZON_STEPS, n_quantiles]
        qvals = quantile_forecasts[0].numpy()  # [HORIZON_STEPS, n_quantiles]

        forecast_id = str(uuid.uuid4())
        created_at = bar.bar_time

        # ── Register for quality tracking ────────────────────────────────────
        quality_tracker.register_forecast(
            epic=bar.epic,
            created_at=created_at,
            horizon_steps=HORIZON_STEPS,
            freq_seconds=BAR_SECONDS,
            model_id=MODEL_ID,
            quantiles=np.array(quantile_levels),
            values=qvals,
            forecast_id=forecast_id,
        )

        # ── Write to Excel ───────────────────────────────────────────────────
        excel.write_forecast(
            epic=bar.epic,
            model_id=MODEL_ID,
            created_at=created_at,
            horizon_steps=HORIZON_STEPS,
            freq_seconds=BAR_SECONDS,
            quantiles=np.array(quantile_levels),
            values=qvals,
        )
        excel.save()
        print(f"[Excel] Forecast written to {OUTPUT_EXCEL}")

        # ── Send to Kronos ───────────────────────────────────────────────────
        quality_summary = quality_tracker.summary(epic=bar.epic)
        kronos.send_forecast(
            epic=bar.epic,
            model_id=MODEL_ID,
            created_at=created_at,
            horizon_steps=HORIZON_STEPS,
            freq_seconds=BAR_SECONDS,
            quantiles=np.array(quantile_levels),
            values=qvals,
            context_bars=len(context),
            quality_summary=quality_summary,
        )
        median = float(np.interp(0.50, quantile_levels, qvals[0]))
        print(f"[Kronos] Payload sent. Next-bar median: {median:.2f}")

    # ── Set up streaming buffer ───────────────────────────────────────────────
    buffer = IGStreamingBuffer(
        epics=[EPIC],
        bar_seconds=BAR_SECONDS,
        context_bars=CONTEXT_BARS,
        on_bar_closed=on_bar_closed,
    )

    if DRY_RUN:
        _simulate_ticks(buffer, epic=EPIC, n_ticks=2000, tick_interval_seconds=2)
    else:
        _live_ig_streaming(buffer, epic=EPIC)

    db.close()


# ── Dry-run simulator ─────────────────────────────────────────────────────────


def _simulate_ticks(buffer: IGStreamingBuffer, epic: str, n_ticks: int, tick_interval_seconds: float):
    """Simulate a synthetic price feed for testing without a live IG account."""
    print(f"[DRY RUN] Simulating {n_ticks} ticks for {epic}...")
    base_price = 7500.0
    now = datetime.datetime(2025, 10, 1, 9, 0, 0, tzinfo=datetime.timezone.utc)

    for i in range(n_ticks):
        # Sine wave + random walk
        price = base_price + 50 * math.sin(i / 100) + np.random.randn() * 2
        tick = Tick(
            epic=epic,
            timestamp=now + datetime.timedelta(seconds=i * tick_interval_seconds),
            bid=price - 0.5,
            ask=price + 0.5,
            volume=float(np.random.randint(10, 200)),
        )
        buffer.on_tick(tick)
        time.sleep(0.001)  # fast-forward

    print("[DRY RUN] Simulation complete.")


# ── Live IG streaming ─────────────────────────────────────────────────────────


def _live_ig_streaming(buffer: IGStreamingBuffer, epic: str):
    """Connect to live IG Streaming API using trading-ig library.

    Install: pip install trading-ig
    Docs: https://github.com/ig-python/trading-ig
    """
    try:
        from trading_ig import IGService, IGStreamingService
        from trading_ig.lightstreamer import Subscription
    except ImportError:
        raise ImportError(
            "Install the trading-ig library: pip install trading-ig\n"
            "Or set DRY_RUN=True to use synthetic data."
        )

    ig_service = IGService(
        IG_USERNAME, IG_PASSWORD, IG_API_KEY, IG_ACC_TYPE
    )
    ig_service.create_session()

    streaming = IGStreamingService(ig_service)
    streaming.connect(ig_service.accountId)

    # Subscribe to CHART:CANDLE updates
    subscription = Subscription(
        mode="MERGE",
        items=[f"CHART:{epic}:1MINUTE"],
        fields=["BID_CLOSE", "OFR_CLOSE", "LAST_TRADED_VOLUME", "UTM", "CONS_END"],
    )

    def on_update(update):
        update["epic"] = epic
        update["BID"] = update.get("BID_CLOSE")
        update["OFR"] = update.get("OFR_CLOSE")
        buffer.on_ig_update(update)

    subscription.addlistener(on_update)
    streaming.ls_client.subscribe(subscription)

    print(f"[IG] Subscribed to {epic} 1-minute candles. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        streaming.disconnect()
        print("[IG] Disconnected.")


if __name__ == "__main__":
    run()
