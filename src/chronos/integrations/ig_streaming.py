"""
IG Streaming API buffer for Chronos inference.

This module provides a lightweight adapter that:
  1. Receives live tick data from the IG Streaming API (Lightstreamer-based)
  2. Accumulates ticks into a rolling buffer per epic
  3. Aggregates into OHLC bars at a configurable frequency
  4. Provides the last N bars as a torch.Tensor suitable for Chronos-Bolt input

IG Streaming API Notes
-----------------------
IG uses Lightstreamer under the hood. The official Python client is:
    pip install trading-ig

Subscription format for CHART:CANDLE:
    epic   : instrument code, e.g. "IX.D.FTSE.CFD.IP"
    scale  : "1MINUTE", "5MINUTE", "1HOUR", "DAY"
    fields : ["BID_OPEN","BID_HIGH","BID_LOW","BID_CLOSE","OFR_CLOSE",
               "CONS_END","CONS_TICK_COUNT","LAST_TRADED_VOLUME","UTM"]

Why Chronos-Bolt-Tiny for streaming?
  - Inference in < 50 ms on CPU (vs 500-2000 ms for Chronos-2)
  - Direct multi-step output (no autoregressive loop)
  - 9M parameters fits in RAM alongside IG client + Excel

Usage
------
See ``example_ig_chronos.py`` for a complete runnable example.
"""

from __future__ import annotations

import collections
import datetime
import threading
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional

import numpy as np

try:
    import torch
except ImportError as e:
    raise ImportError("Install torch: pip install torch") from e


@dataclass
class Tick:
    """A single price tick from the IG Streaming API."""
    epic: str
    timestamp: datetime.datetime
    bid: float
    ask: float
    volume: float = 0.0

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


@dataclass
class OHLCBar:
    """Aggregated OHLC bar."""
    epic: str
    bar_time: datetime.datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    tick_count: int = 0


class IGStreamingBuffer:
    """Rolling tick buffer and OHLC aggregator for one or more IG epics.

    Parameters
    ----------
    epics:
        List of IG instrument codes to track.
    bar_seconds:
        Bar aggregation frequency in seconds (default: 60 = 1-minute bars).
    context_bars:
        Number of completed bars to keep as context for Chronos (default: 512,
        matching Chronos training context length).
    on_bar_closed:
        Optional callback invoked whenever a bar is completed with signature
        ``callback(bar: OHLCBar) -> None``.  Use this to trigger Chronos
        inference or write to the database.
    """

    def __init__(
        self,
        epics: List[str],
        bar_seconds: int = 60,
        context_bars: int = 512,
        on_bar_closed: Optional[Callable[[OHLCBar], None]] = None,
    ) -> None:
        self.bar_seconds = bar_seconds
        self.context_bars = context_bars
        self.on_bar_closed = on_bar_closed

        self._lock = threading.Lock()

        # Raw tick buffer per epic (unbounded, cleared after bar close)
        self._tick_buffer: Dict[str, List[Tick]] = {e: [] for e in epics}

        # Current open bar per epic
        self._current_bar: Dict[str, Optional[OHLCBar]] = {e: None for e in epics}

        # Completed OHLC history per epic
        self._bars: Dict[str, Deque[OHLCBar]] = {
            e: collections.deque(maxlen=context_bars) for e in epics
        }

    # ------------------------------------------------------------------
    # Public: tick ingestion
    # ------------------------------------------------------------------

    def on_tick(self, tick: Tick) -> None:
        """Feed a live tick into the buffer.

        Thread-safe — may be called from the Lightstreamer callback thread.
        """
        with self._lock:
            epic = tick.epic
            if epic not in self._tick_buffer:
                # Auto-register new epics
                self._tick_buffer[epic] = []
                self._current_bar[epic] = None
                self._bars[epic] = collections.deque(maxlen=self.context_bars)

            self._tick_buffer[epic].append(tick)
            self._update_bar(epic, tick)

    def on_ig_update(self, update: dict) -> None:
        """Adapter for the trading-ig library's update dict.

        The trading-ig library passes update dicts to subscription listeners.
        This converts the dict to a Tick and calls ``on_tick``.

        Expected keys: ``"epic"``, ``"UTM"`` (ms epoch), ``"BID"``, ``"OFR"``
        (offer/ask).  Missing or malformed keys are silently ignored.
        """
        try:
            epic = update.get("epic", update.get("name", "UNKNOWN"))
            utm_ms = float(update.get("UTM", 0))
            timestamp = datetime.datetime.fromtimestamp(
                utm_ms / 1000.0, tz=datetime.timezone.utc
            )
            bid = float(update.get("BID", update.get("BID_CLOSE", 0)))
            ask = float(update.get("OFR", update.get("OFR_CLOSE", 0)))
            volume = float(update.get("LAST_TRADED_VOLUME", 0) or 0)
        except (TypeError, ValueError):
            return

        self.on_tick(Tick(epic=epic, timestamp=timestamp, bid=bid, ask=ask, volume=volume))

    # ------------------------------------------------------------------
    # Public: context access
    # ------------------------------------------------------------------

    def get_context_tensor(
        self,
        epic: str,
        field: str = "close",
        include_current: bool = True,
    ) -> "torch.Tensor":
        """Return completed bars as a 1-D float tensor for Chronos input.

        Parameters
        ----------
        epic:
            Instrument to retrieve.
        field:
            Which OHLC field to use: ``"close"`` (default), ``"open"``,
            ``"high"``, ``"low"``, or ``"mid"`` (average of high/low).
        include_current:
            If True, append the current (incomplete) bar's close to the end.

        Returns
        -------
        torch.Tensor of shape ``[n_bars]`` or ``[n_bars + 1]``.
        """
        with self._lock:
            bars = list(self._bars.get(epic, []))
            current = self._current_bar.get(epic)

        if not bars:
            raise ValueError(f"No completed bars yet for epic '{epic}'")

        def _extract(bar: OHLCBar) -> float:
            if field == "close":
                return bar.close
            elif field == "open":
                return bar.open
            elif field == "high":
                return bar.high
            elif field == "low":
                return bar.low
            elif field == "mid":
                return (bar.high + bar.low) / 2.0
            else:
                raise ValueError(f"Unknown field: {field}")

        values = [_extract(b) for b in bars]
        if include_current and current is not None:
            values.append(_extract(current))

        return torch.tensor(values, dtype=torch.float32)

    def get_completed_bars(self, epic: str) -> List[OHLCBar]:
        """Return a list of completed OHLC bars (most recent last)."""
        with self._lock:
            return list(self._bars.get(epic, []))

    def n_bars(self, epic: str) -> int:
        """Number of completed bars available for an epic."""
        with self._lock:
            return len(self._bars.get(epic, []))

    # ------------------------------------------------------------------
    # Internal bar management
    # ------------------------------------------------------------------

    def _bar_bucket(self, ts: datetime.datetime) -> datetime.datetime:
        """Floor timestamp to the current bar bucket."""
        epoch = ts.timestamp()
        bucket_epoch = (epoch // self.bar_seconds) * self.bar_seconds
        return datetime.datetime.fromtimestamp(bucket_epoch, tz=ts.tzinfo)

    def _update_bar(self, epic: str, tick: Tick) -> None:
        """Update or rotate the current bar (caller holds _lock)."""
        bucket = self._bar_bucket(tick.timestamp)
        current = self._current_bar[epic]

        if current is None:
            # First tick — open the first bar
            self._current_bar[epic] = OHLCBar(
                epic=epic,
                bar_time=bucket,
                open=tick.mid,
                high=tick.mid,
                low=tick.mid,
                close=tick.mid,
                volume=tick.volume,
                tick_count=1,
            )
            return

        if bucket > current.bar_time:
            # New bar period — close the current bar and open a new one
            closed_bar = current
            self._bars[epic].append(closed_bar)
            if self.on_bar_closed:
                # Fire callback outside the lock to avoid deadlocks
                threading.Thread(
                    target=self.on_bar_closed, args=(closed_bar,), daemon=True
                ).start()
            self._current_bar[epic] = OHLCBar(
                epic=epic,
                bar_time=bucket,
                open=tick.mid,
                high=tick.mid,
                low=tick.mid,
                close=tick.mid,
                volume=tick.volume,
                tick_count=1,
            )
            self._tick_buffer[epic].clear()
        else:
            # Same bar — update OHLC
            current.high = max(current.high, tick.mid)
            current.low = min(current.low, tick.mid)
            current.close = tick.mid
            current.volume += tick.volume
            current.tick_count += 1
