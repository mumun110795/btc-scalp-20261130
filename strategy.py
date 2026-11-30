"""Volatility-gated momentum scalper for cbBTC/USDC on 1-minute bars.

Why this design: on this market a full round trip costs roughly 15-30 bps
in fees, slippage and price impact, while the median 1-minute move is
under 1 bp and dips inside uptrends do not revert at scalp horizons — they
keep dipping. The only expectancy the published dev window offers a
long-only scalper is momentum: when volatility genuinely arrives, strong
up bars inside an uptrend tend to keep running for tens of bars, and the
window's whole drift sits in a handful of such bursts. So the bot is
deliberately selective:

- Trend filter: EMA(8) above EMA(21) on closes defines the uptrend.
- Entry (momentum thrust): in an uptrend, with ATR(14) at least 5 bps of
  price (the volatility gate — below that, moves cannot cover costs), a
  bar that closes up, above both its open and the previous close.
- Size: 50% of current equity per position, so the constant-product price
  impact stays a small part of the cost stack; never below the 100 USDC
  minimum, never more than the cash held or the weight cap allows.
- Exits: a stop loss, a far take profit that only banks an exceptional
  run, a trailing stop that arms only on an exceptional run and trails
  loosely, a time stop that recycles capital into the next thrust, and
  an immediate exit if the trend collapses (the EMA gap flips far
  negative and keeps widening).
- Risk brakes: a cooldown of 3 bars after every exit, and no new entries
  while equity is 5% or more below its peak.

Orders decided on a bar fill at the next bar's open. The strategy reads
its position and its fills from the account the harness reports, never
from its own bookkeeping alone, so a rejected order simply means the
signal is re-evaluated on the next bar. Every decision is a pure function
of the bars seen so far: no clock, no environment, no randomness.
"""

from indicators import IndicatorEngine

# --- parameters -----------------------------------------------------------
MIN_HISTORY_BARS = 60        # indicator warm-up before the first entry
ATR_MIN_FRACTION = 0.0005    # 5 bps of price: the volatility gate
SIZE_FRACTION = 0.50         # share of equity spent per position
TAKE_PROFIT_BPS = 250.0      # banks only an exceptional run
STOP_LOSS_BPS = 35.0
TRAIL_ARM_BPS = 100.0        # trailing arms only on an exceptional run
TRAIL_GIVEBACK_BPS = 60.0    # ...and trails it loosely
TIME_STOP_BARS = 60          # recycle capital into the next thrust
COOLDOWN_BARS = 3            # full bars sat out after an exit fills
DRAWDOWN_BRAKE = 0.05        # no new entries 5% or more below the peak
FLIP_MIN_GAP_BPS = 25.0      # trend-collapse exit needs at least this gap
BUY_MAX_SLIPPAGE_BPS = 150
SELL_MAX_SLIPPAGE_BPS = 500  # exits must not strand the position


class ScalpStrategy:
    def __init__(self, hello):
        self.hello = hello
        self.symbol = hello["symbols"][0]["symbol"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.indicators = IndicatorEngine()
        # Position bookkeeping, synced with the reported account each batch.
        self.holding = False
        self.entry_seq = None
        self.peak_gain_bps = None
        self.last_exit_seq = None
        self.equity_peak = None

    # -- harness entry point ------------------------------------------------
    def on_batch(self, state, batch):
        self._note_fills(batch)
        bar = self._bar_for(batch)
        if bar is not None:
            self.indicators.update(
                float(bar["o"]), float(bar["h"]), float(bar["l"]), float(bar["c"])
            )
        self._sync_position(state)
        if self.equity_peak is None or state.equity > self.equity_peak:
            self.equity_peak = state.equity
        if state.warming_up:
            return []
        if self.holding:
            order = self._exit_order(state)
            return [order] if order else []
        order = self._entry_order(state)
        return [order] if order else []

    # -- bookkeeping --------------------------------------------------------
    def _bar_for(self, batch):
        for bar in batch["bars"]:
            if bar["symbol"] == self.symbol:
                return bar
        return None

    def _note_fills(self, batch):
        for fill in batch["fills"]:
            if fill.get("symbol") != self.symbol or fill.get("status") != "filled":
                continue
            if fill["side"] == "sell":
                self.last_exit_seq = batch["seq"]

    def _sync_position(self, state):
        held = self.symbol in state.positions
        if held and not self.holding:
            self.holding = True
            self.entry_seq = state.seq
            self.peak_gain_bps = None
        elif not held and self.holding:
            self.holding = False
            self.entry_seq = None
            self.peak_gain_bps = None
            if self.last_exit_seq is None:
                self.last_exit_seq = state.seq

    # -- exits --------------------------------------------------------------
    def _gain_bps(self, state):
        """Mark-to-market gain of the open position vs its full cost, in bps."""
        held = state.positions[self.symbol]
        if held.cost <= 0:
            return 0.0
        value = state.value(self.symbol, held.qty)
        return (value / held.cost - 1.0) * 10000.0

    def _exit_order(self, state):
        gain = self._gain_bps(state)
        if self.peak_gain_bps is None or gain > self.peak_gain_bps:
            self.peak_gain_bps = gain
        held_bars = state.seq - self.entry_seq
        exit_now = (
            gain >= TAKE_PROFIT_BPS
            or gain <= -STOP_LOSS_BPS
            or (
                self.peak_gain_bps >= TRAIL_ARM_BPS
                and gain <= self.peak_gain_bps - TRAIL_GIVEBACK_BPS
            )
            or held_bars >= TIME_STOP_BARS
            or self._trend_collapsed()
        )
        if not exit_now:
            return None
        held = state.positions[self.symbol]
        return {
            "side": "sell",
            "symbol": self.symbol,
            "qty": held.qty,
            "max_slippage_bps": SELL_MAX_SLIPPAGE_BPS,
        }

    def _trend_collapsed(self):
        ind = self.indicators
        gap = ind.ema_gap
        if gap is None or ind.prev_ema_gap is None or not ind.close:
            return False
        widening_down = gap < 0.0 and gap < ind.prev_ema_gap
        gap_bps = -gap / ind.close * 10000.0
        return widening_down and gap_bps >= FLIP_MIN_GAP_BPS

    # -- entries ------------------------------------------------------------
    def _entry_order(self, state):
        ind = self.indicators
        if ind.bars_seen < MIN_HISTORY_BARS:
            return None
        if (
            self.last_exit_seq is not None
            and state.seq - self.last_exit_seq <= COOLDOWN_BARS
        ):
            return None
        if (
            self.equity_peak
            and state.equity <= self.equity_peak * (1.0 - DRAWDOWN_BRAKE)
        ):
            return None
        if not self._thrust_signal():
            return None
        notional = int(state.equity * SIZE_FRACTION)
        if notional > state.cash:
            notional = state.cash
        room = state.weight_room(self.symbol)
        if notional > room:
            notional = room
        if notional < self.min_notional:
            return None
        return {
            "side": "buy",
            "symbol": self.symbol,
            "notional_quote_units": notional,
            "max_slippage_bps": BUY_MAX_SLIPPAGE_BPS,
        }

    def _thrust_signal(self):
        """A strong up bar inside an uptrend while volatility is present.

        The volatility gate comes first: with ATR under 5 bps of price the
        moves on offer cannot pay the round trip's costs, so the bot sits
        out dead air entirely, however the bars wiggle.
        """
        ind = self.indicators
        atr_fraction = ind.atr_fraction
        if atr_fraction is None or atr_fraction < ATR_MIN_FRACTION:
            return False
        if not ind.uptrend:
            return False
        if ind.prev_close is None:
            return False
        return ind.close > ind.open and ind.close > ind.prev_close
