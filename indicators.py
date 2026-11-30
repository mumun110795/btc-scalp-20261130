"""Incremental technical indicators for 1-minute bars.

Every indicator here is a small stateful calculator fed one closed bar at a
time, in order. Nothing reads the clock, the environment or a random source:
the same bar sequence always produces the same values, bit for bit.

Prices are handled as floats derived from the bars' integer raw prices. The
absolute scale cancels out of every ratio we compute, so no scale conversion
is needed inside this module.
"""

from collections import deque


class Ema:
    """Exponential moving average, seeded with the first value it sees."""

    def __init__(self, period):
        self.period = period
        self.k = 2.0 / (period + 1.0)
        self.value = None

    def update(self, x):
        if self.value is None:
            self.value = float(x)
        else:
            self.value += self.k * (x - self.value)
        return self.value


class Rsi:
    """Wilder's RSI: average gains/losses smoothed with alpha = 1/period."""

    def __init__(self, period=14):
        self.period = period
        self.prev_close = None
        self.avg_gain = None
        self.avg_loss = None
        self.value = None

    def update(self, close):
        if self.prev_close is None:
            self.prev_close = close
            return None
        change = close - self.prev_close
        self.prev_close = close
        gain = change if change > 0.0 else 0.0
        loss = -change if change < 0.0 else 0.0
        if self.avg_gain is None:
            self.avg_gain = gain
            self.avg_loss = loss
        else:
            p = self.period
            self.avg_gain = (self.avg_gain * (p - 1) + gain) / p
            self.avg_loss = (self.avg_loss * (p - 1) + loss) / p
        if self.avg_loss == 0.0:
            self.value = 100.0 if self.avg_gain > 0.0 else 50.0
        else:
            rs = self.avg_gain / self.avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class Bollinger:
    """Bollinger bands over the last `period` closes, population deviation."""

    def __init__(self, period=20, mult=2.0):
        self.period = period
        self.mult = mult
        self.window = deque(maxlen=period)
        self.mid = None
        self.upper = None
        self.lower = None
        self.bandwidth = None  # (upper - lower) / mid

    def update(self, close):
        self.window.append(close)
        if len(self.window) < self.period:
            return None
        n = self.period
        mean = sum(self.window) / n
        var = sum((x - mean) ** 2 for x in self.window) / n
        sd = var ** 0.5
        self.mid = mean
        self.upper = mean + self.mult * sd
        self.lower = mean - self.mult * sd
        self.bandwidth = (self.upper - self.lower) / mean if mean else 0.0
        return self.bandwidth


class Atr:
    """Wilder's average true range over OHLC bars."""

    def __init__(self, period=14):
        self.period = period
        self.prev_close = None
        self.value = None

    def update(self, high, low, close):
        if self.prev_close is None:
            tr = high - low
        else:
            tr = max(
                high - low,
                abs(high - self.prev_close),
                abs(low - self.prev_close),
            )
        self.prev_close = close
        if self.value is None:
            self.value = tr
        else:
            p = self.period
            self.value = (self.value * (p - 1) + tr) / p
        return self.value


class MeanRange:
    """Simple mean of the last `period` bar ranges (high - low)."""

    def __init__(self, period=20):
        self.window = deque(maxlen=period)
        self.value = None

    def update(self, high, low):
        self.window.append(high - low)
        if len(self.window) < self.window.maxlen:
            return None
        self.value = sum(self.window) / len(self.window)
        return self.value


def percentile(sorted_values, q):
    """The q-quantile (0..1) of an already-sorted sequence, nearest-rank."""
    if not sorted_values:
        return None
    idx = int(q * len(sorted_values))
    if idx >= len(sorted_values):
        idx = len(sorted_values) - 1
    return sorted_values[idx]


class IndicatorEngine:
    """Feeds bars through every indicator the strategy reads.

    One instance per run. `update` is called once per new bar of the traded
    symbol, in batch order, whether or not the strategy trades that bar.
    """

    def __init__(self, bandwidth_history=120):
        self.ema_fast = Ema(8)
        self.ema_slow = Ema(21)
        self.rsi = Rsi(14)
        self.bollinger = Bollinger(20, 2.0)
        self.atr = Atr(14)
        self.mean_range = MeanRange(20)
        self.bandwidths = deque(maxlen=bandwidth_history)
        self.bars_seen = 0
        # Latest raw values, kept for the strategy's convenience.
        self.prev_close = None
        self.close = None
        self.open = None
        self.high = None
        self.low = None
        self.prev_ema_gap = None  # ema_fast - ema_slow one bar ago

    def update(self, open_, high, low, close):
        self.prev_close = self.close
        self.open = open_
        self.high = high
        self.low = low
        self.close = close
        if self.ema_fast.value is not None and self.ema_slow.value is not None:
            self.prev_ema_gap = self.ema_fast.value - self.ema_slow.value
        self.ema_fast.update(close)
        self.ema_slow.update(close)
        self.rsi.update(close)
        bw = self.bollinger.update(close)
        if bw is not None:
            self.bandwidths.append(bw)
        self.atr.update(high, low, close)
        self.mean_range.update(high, low)
        self.bars_seen += 1

    @property
    def ema_gap(self):
        """ema_fast - ema_slow at the latest close (None until both exist)."""
        if self.ema_fast.value is None or self.ema_slow.value is None:
            return None
        return self.ema_fast.value - self.ema_slow.value

    @property
    def uptrend(self):
        gap = self.ema_gap
        return gap is not None and gap > 0.0

    @property
    def atr_fraction(self):
        """ATR as a fraction of the latest close (None before any bar)."""
        if self.atr.value is None or not self.close:
            return None
        return self.atr.value / self.close

    def bandwidth_quartile(self, q=0.25):
        """The q-quantile of the recent bandwidth history, or None."""
        if len(self.bandwidths) < 40:
            return None
        return percentile(sorted(self.bandwidths), q)
