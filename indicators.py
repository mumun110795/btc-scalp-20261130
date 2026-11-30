"""Market reading for 1-minute bars: returns, noise and drift.

The v2 engine thinks in bar-to-bar returns, not in price levels. This
module keeps exactly what it reads:

- the latest 1-bar return and a short history of returns, in basis
  points of the previous close;
- "noise": the mean absolute 1-bar return over the last `noise_window`
  bars — how much the market is actually moving right now;
- "drift": the summed return over the last `drift_fast` and `drift_slow`
  bars — whether that movement has a direction, and how strong it is.

Everything is a deterministic function of the bars fed in, in order:
no clock, no environment, no randomness. Prices are floats derived from
the bars' integer raw prices; every quantity here is a ratio, so the
absolute scale cancels out.
"""

from collections import deque


class MarketRead:
    """Feeds one closed bar at a time and maintains the return statistics."""

    def __init__(self, noise_window=20, drift_fast=10, drift_slow=30, drift_leg=60,
                 drift_trend=90, range_window=60, history=128):
        self.noise_window = noise_window
        self.drift_fast_len = drift_fast
        self.drift_slow_len = drift_slow
        self.drift_leg_len = drift_leg
        self.drift_trend_len = drift_trend
        self.range_window = range_window
        self.rets = deque(maxlen=history)  # 1-bar returns, bps, oldest first
        self.ranges = deque(maxlen=range_window)  # bar ranges, bps, oldest first
        self.bars_seen = 0
        self.open = None
        self.close = None
        self.prev_close = None
        self.last_ret = None  # latest 1-bar return, bps

    def update(self, open_, high, low, close):
        self.open = open_
        self.prev_close = self.close
        self.close = close
        if self.prev_close:
            self.last_ret = (close / self.prev_close - 1.0) * 10000.0
            self.rets.append(self.last_ret)
        if close > 0:
            self.ranges.append((high - low) / close * 10000.0)
        self.bars_seen += 1

    @property
    def median_range(self):
        """Median bar range (high-low) over the range window, in bps.

        How much bars actually traded inside themselves recently, as
        opposed to gapping between closes: the gauge that separates a
        live market from a frozen one prodded by occasional prints.
        """
        if len(self.ranges) < self.range_window:
            return None
        ordered = sorted(self.ranges)
        mid = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[mid]
        return 0.5 * (ordered[mid - 1] + ordered[mid])

    def _window(self, n):
        """The last n returns, or None while fewer than n exist."""
        if len(self.rets) < n:
            return None
        return list(self.rets)[-n:]

    @property
    def noise(self):
        """Mean absolute 1-bar return over the noise window, in bps."""
        w = self._window(self.noise_window)
        if w is None:
            return None
        return sum(abs(r) for r in w) / len(w)

    @property
    def drift_fast(self):
        """Summed return over the fast drift window, in bps."""
        w = self._window(self.drift_fast_len)
        if w is None:
            return None
        return sum(w)

    @property
    def drift_slow(self):
        """Summed return over the slow drift window, in bps."""
        w = self._window(self.drift_slow_len)
        if w is None:
            return None
        return sum(w)

    @property
    def drift_leg(self):
        """Summed return over the leg window (60 bars), in bps."""
        w = self._window(self.drift_leg_len)
        if w is None:
            return None
        return sum(w)

    @property
    def drift_trend(self):
        """Summed return over the trend window (90 bars), in bps."""
        w = self._window(self.drift_trend_len)
        if w is None:
            return None
        return sum(w)
