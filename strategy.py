"""Regime-switching momentum engine for cbBTC/USDC on 1-minute bars.

One logic runs the whole bot: follow momentum, and let the market's
regime — read off the bars themselves — set the size of the bet and
the length of the hold. The evidence from this market's bars:

- Its drift does not arrive bar by bar; it arrives in legs — stretches
  of tens of bars where the market is genuinely trading (bars with
  real high-low ranges, not frozen prints that gap between closes)
  and the short drift keeps rising. A position opened in such a
  stretch and held patiently is where the money is. Every faster
  exit tested — out at the first down bar, out when a 10-bar drift
  flickers negative, out when the slow drift rolls over —
  systematically sells the dip of a leg that is still unfolding and
  pays full fare to re-enter higher, so a ride leaves only on its
  time cap, a wide loss band, or a trailing stop armed by a big run.
- In warm hours, a firm up bar (2-5 bps, fast drift positive) is
  followed, on average, by a further rise over the next ten bars,
  and the follow-through lives in its tail: capping the win early
  destroys it. So whenever the market is even stirring, the bot
  scalps a firm up bar (1.2-6 bps, fast drift positive, slow drift
  not falling) at 12% of equity with a wide take-profit and a short
  6-bar hold: near break-even by design, recycling capital fast and
  keeping the bot working in every awake stretch, while the rides
  carry the profit.
- A round trip costs 15-odd bps in fees, slippage and impact, while
  the median quiet bar moves under a basis point. Dead air cannot
  pay, so below a noise floor (the mean absolute 1-bar return over
  the last 20 bars) the bot stays flat, whatever the bars wiggle.

Exits are slow on purpose: a ride leaves on its time cap, a hard
loss band, or a loose trailing stop that only arms on a big run.
Rides scale in and out in two tranches a bar apart — smaller clips
against the pool mean less price impact per fill. A one-bar pause
follows every exit, and no new position opens while equity sits 8%
or more under its peak. Orders decided on a bar fill at the next
bar's open; the strategy reads its position and its fills from the
reported account, never from its own bookkeeping alone. Every
decision is a pure function of the bars seen so far: no clock, no
environment, no randomness.
"""

from indicators import MarketRead

# --- parameters -----------------------------------------------------------
MIN_HISTORY_BARS = 65        # returns history before the first entry
NOISE_WARM_BPS = 0.78        # noise at/above this: the market is stirring
# Scalps (stirring, no ride on): a firm up bar with the fast drift
# positive, taken small and recycled fast. Expectancy here is roughly
# break-even before costs by the factor study, so this sleeve is the
# engine's activity mode: it keeps the bot trading through every
# awake stretch at a small, bounded cost per trade, while the rides
# carry the profit.
SCALP_SIZE = 0.12            # share of equity per scalp position
SCALP_MIN_RET_BPS = 1.2      # entry bar's return must be in the firm
SCALP_MAX_RET_BPS = 6.0      # continuation zone: up, but not a spike
SCALP_DRIFT_LEG_FLOOR_BPS = -5.0  # never scalp into a falling leg
SCALP_TAKE_PROFIT_BPS = 45.0  # the follow-through tail pays; do not cap it early
SCALP_STOP_LOSS_BPS = 16.0
SCALP_MAX_HOLD_BARS = 6
# Rides (live market, short drift up): buy the leg and sit still.
RIDE_SIZE = 0.45             # share of equity per ride position
RIDE_MIN_MEDRANGE_BPS = 2.0  # median 60-bar range: bars must really trade
RIDE_DRIFT_LEG_FLOOR_BPS = 0.0  # never ride while the slow drift is in a hole
RIDE_DRIFT_TREND_FLOOR_BPS = -20.0  # ...or while the 90-bar trend is still buried
RIDE_MIN_RET_BPS = 0.0       # the entry bar itself need only not fall
RIDE_MAX_RET_BPS = 10.0      # ...but a spike bar is not an entry
RIDE_STOP_LOSS_BPS = 60.0
RIDE_TRAIL_ARM_BPS = 90.0    # trailing arms only on a big run
RIDE_TRAIL_GIVEBACK_BPS = 55.0
RIDE_MAX_HOLD_BARS = 60
RIDE_FIRST_TRANCHE = 0.55    # rides scale in and out in two tranches:
RIDE_EXIT_SECOND_DELAY = 1   # smaller clips, less impact per fill
COOLDOWN_BARS = 1            # full bars sat out after an exit fills
DRAWDOWN_BRAKE = 0.08        # no new entries 8% or more below the peak
BUY_MAX_SLIPPAGE_BPS = 250
SELL_MAX_SLIPPAGE_BPS = 600  # exits must not strand the position


class RegimeStrategy:
    def __init__(self, hello):
        self.hello = hello
        self.symbol = hello["symbols"][0]["symbol"]
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.read = MarketRead()
        # Position bookkeeping, synced with the reported account each batch.
        self.holding = False
        self.mode = None           # 'scalp' or 'ride'
        self.pending_mode = None   # mode of the buy most recently sent
        self.entry_bar = None      # bars_seen when the position appeared
        self.peak_gain_bps = None
        self.last_exit_bar = None
        self.equity_peak = None
        # Two-tranche ride scaling.
        self.add_tries = 0         # second-tranche attempts for this ride
        self.added = False         # second tranche is in
        self.exit_stage = 0        # 1 = first exit tranche filled, rest due
        self.exit_due_bar = None

    # -- harness entry point ------------------------------------------------
    def on_batch(self, state, batch):
        self._note_fills(batch)
        bar = self._bar_for(batch)
        if bar is not None:
            self.read.update(
                float(bar["o"]), float(bar["h"]), float(bar["l"]), float(bar["c"])
            )
        self._sync_position(state)
        if self.equity_peak is None or state.equity > self.equity_peak:
            self.equity_peak = state.equity
        if state.warming_up:
            return []
        if self.holding:
            order = self._exit_order(state)
            if order:
                return [order]
            order = self._add_order(state)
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
                self.last_exit_bar = self.read.bars_seen

    def _sync_position(self, state):
        held = self.symbol in state.positions
        if held and not self.holding:
            self.holding = True
            self.mode = self.pending_mode or "scalp"
            self.pending_mode = None
            self.entry_bar = self.read.bars_seen
            self.peak_gain_bps = None
            self.add_tries = 0
            self.added = False
            self.exit_stage = 0
            self.exit_due_bar = None
        elif not held and self.holding:
            self.holding = False
            self.mode = None
            self.entry_bar = None
            self.peak_gain_bps = None
            self.exit_stage = 0
            self.exit_due_bar = None
            if self.last_exit_bar is None:
                self.last_exit_bar = self.read.bars_seen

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
        held = state.positions[self.symbol]
        if self.exit_stage == 1:
            # The first exit tranche is out; the rest follows on its
            # due bar, or at once if the position turns dangerous.
            panic = self.mode == "ride" and gain <= -RIDE_STOP_LOSS_BPS
            if panic or self.read.bars_seen >= self.exit_due_bar:
                return self._sell(held.qty)
            return None
        held_bars = self.read.bars_seen - self.entry_bar
        if self.mode == "ride":
            exit_now = (
                gain <= -RIDE_STOP_LOSS_BPS
                or held_bars >= RIDE_MAX_HOLD_BARS
                or (
                    self.peak_gain_bps >= RIDE_TRAIL_ARM_BPS
                    and gain <= self.peak_gain_bps - RIDE_TRAIL_GIVEBACK_BPS
                )
            )
        else:
            exit_now = (
                gain >= SCALP_TAKE_PROFIT_BPS
                or gain <= -SCALP_STOP_LOSS_BPS
                or held_bars >= SCALP_MAX_HOLD_BARS
            )
        if not exit_now:
            return None
        if self.mode == "ride" and gain > -RIDE_STOP_LOSS_BPS:
            # Staged exit: a first clip now, the rest a bar later —
            # unless a clip would fall under the minimum order size,
            # in which case the whole position goes at once.
            qty = int(held.qty * RIDE_FIRST_TRANCHE)
            if qty > 0 and state.value(self.symbol, qty) >= self.min_notional:
                self.exit_stage = 1
                self.exit_due_bar = self.read.bars_seen + RIDE_EXIT_SECOND_DELAY
                return self._sell(qty)
        return self._sell(held.qty)

    def _sell(self, qty):
        return {
            "side": "sell",
            "symbol": self.symbol,
            "qty": qty,
            "max_slippage_bps": SELL_MAX_SLIPPAGE_BPS,
        }

    def _add_order(self, state):
        """The ride's second tranche, attempted on the first two bars
        of the position while the fast drift still rises."""
        if (
            self.mode != "ride"
            or self.added
            or self.exit_stage
            or self.add_tries >= 2
        ):
            return None
        self.add_tries += 1
        if self.read.drift_fast is None or self.read.drift_fast <= 0.0:
            return None
        order = self._buy(state, RIDE_SIZE * (1.0 - RIDE_FIRST_TRANCHE), "ride")
        if order:
            self.added = True
        return order

    # -- entries ------------------------------------------------------------
    def _entry_order(self, state):
        read = self.read
        if read.bars_seen < MIN_HISTORY_BARS:
            return None
        if (
            self.last_exit_bar is not None
            and read.bars_seen - self.last_exit_bar <= COOLDOWN_BARS
        ):
            return None
        if (
            self.equity_peak
            and state.equity <= self.equity_peak * (1.0 - DRAWDOWN_BRAKE)
        ):
            return None
        noise = read.noise
        ret = read.last_ret
        drift_leg = read.drift_leg
        medrange = read.median_range
        if noise is None or ret is None or drift_leg is None or read.drift_fast is None:
            return None
        # A live market with its short drift rising is the strongest
        # commitment the bars offer, and it wins the bar.
        if (
            medrange is not None
            and medrange >= RIDE_MIN_MEDRANGE_BPS
            and RIDE_MIN_RET_BPS < ret <= RIDE_MAX_RET_BPS
            and read.drift_fast > 0.0
            and drift_leg > RIDE_DRIFT_LEG_FLOOR_BPS
            and read.drift_trend is not None
            and read.drift_trend > RIDE_DRIFT_TREND_FLOOR_BPS
        ):
            return self._buy(state, RIDE_SIZE * RIDE_FIRST_TRANCHE, "ride")
        if noise >= NOISE_WARM_BPS:
            if (
                SCALP_MIN_RET_BPS <= ret <= SCALP_MAX_RET_BPS
                and read.drift_fast > 0.0
                and drift_leg > SCALP_DRIFT_LEG_FLOOR_BPS
            ):
                return self._buy(state, SCALP_SIZE, "scalp")
        return None

    def _buy(self, state, size_fraction, mode):
        notional = int(state.equity * size_fraction)
        if notional > state.cash:
            notional = state.cash
        room = state.weight_room(self.symbol)
        if notional > room:
            notional = room
        if notional < self.min_notional:
            return None
        self.pending_mode = mode
        return {
            "side": "buy",
            "symbol": self.symbol,
            "notional_quote_units": notional,
            "max_slippage_bps": BUY_MAX_SLIPPAGE_BPS,
        }
