"""Hedge tranche model and state machine.

Sign convention (used everywhere): option values are stored as positive
amounts. Long option value is an asset, short option value is a liability:
    spread value = long value - short liability.
Cash flows are signed from the overlay cash account's perspective
(premium paid < 0, premium received > 0).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

PENDING_LONG_ENTRY = "PENDING_LONG_ENTRY"
OPEN_LONG_PUT = "OPEN_LONG_PUT"
PENDING_SHORT_ENTRY = "PENDING_SHORT_ENTRY"
OPEN_PUT_SPREAD = "OPEN_PUT_SPREAD"
PENDING_EXIT = "PENDING_EXIT"
CLOSED_EARLY = "CLOSED_EARLY"
EXPIRED = "EXPIRED"
CANCELLED = "CANCELLED"

ACTIVE_STATES = (OPEN_LONG_PUT, PENDING_SHORT_ENTRY, OPEN_PUT_SPREAD, PENDING_EXIT)
TERMINAL_STATES = (CLOSED_EARLY, EXPIRED, CANCELLED)

_TRANSITIONS = {
    PENDING_LONG_ENTRY: {OPEN_LONG_PUT, CANCELLED},
    OPEN_LONG_PUT: {PENDING_SHORT_ENTRY, EXPIRED},
    PENDING_SHORT_ENTRY: {OPEN_PUT_SPREAD, OPEN_LONG_PUT, EXPIRED},
    OPEN_PUT_SPREAD: {PENDING_EXIT, EXPIRED},
    PENDING_EXIT: {CLOSED_EARLY, OPEN_PUT_SPREAD, EXPIRED},
    CLOSED_EARLY: set(),
    EXPIRED: set(),
    CANCELLED: set(),
}


class PositionError(RuntimeError):
    """Raised on any attempt to violate inventory invariants."""


@dataclass
class Tranche:
    tranche_id: str
    underlying: str
    entry_signal_date: object
    contract_multiplier: float
    position_status: str = PENDING_LONG_ENTRY
    entry_execution_date: object = None
    expiry_date: object = None
    initial_spot: float | None = None
    initial_forward: float | None = None
    initial_vix: float | None = None
    long_strike: float | None = None
    long_quantity: float = 0.0
    long_entry_premium: float | None = None  # USD points per unit, execution price
    long_entry_mid: float | None = None
    long_entry_transaction_cost: float = 0.0  # USD total (spread vs mid + commission)
    long_entry_commission_points: float = 0.0
    long_entry_fx: float | None = None
    long_entry_cash_base: float = 0.0  # signed base-currency cash flow (< 0)
    initial_long_strike_notional: float = 0.0  # base currency at entry FX
    short_entry_signal_date: object = None
    short_entry_execution_date: object = None
    short_strike: float | None = None
    short_quantity: float = 0.0
    short_entry_premium: float | None = None
    short_entry_mid: float | None = None
    short_entry_transaction_cost: float = 0.0
    short_entry_fx: float | None = None
    short_entry_cash_base: float = 0.0  # signed (> 0)
    short_entry_vix: float | None = None
    short_entry_regime: int | None = None
    minimum_regime_discount: float | None = None
    actual_short_strike_discount: float | None = None
    premium_recovery_ratio: float | None = None
    capped_premium_recovery_ratio: float | None = None
    premium_recovery_ratio_base: float | None = None  # in base currency incl. FX effects
    short_strike_optimized: bool = False
    current_long_option_value: float = 0.0  # base currency, mid
    current_short_option_value: float = 0.0  # base currency, liability (positive)
    current_spread_value: float = 0.0
    maximum_spread_payoff: float = 0.0  # USD
    current_gross_long_strike_notional: float = 0.0
    current_gross_short_strike_notional: float = 0.0
    current_effective_strike_notional: float = 0.0
    pricing_quality_status: str = ""
    last_valid_mark_date: object = None
    position_status_history: list = field(default_factory=list)
    exit_signal_date: object = None
    exit_execution_date: object = None
    exit_reason: str | None = None
    exit_cash_base: float = 0.0
    settlement_spot: float | None = None
    remaining_theoretical_payoff: float | None = None
    realized_pnl: float | None = None
    unrealized_pnl: float = 0.0
    settled: bool = False
    entry_structure: str = "long_put"
    # --- V1.1: accumulation origin
    entry_index: int | None = None  # trading-day index of the long entry execution
    purchase_category: str | None = None
    structural_notional: float = 0.0  # base currency at entry FX
    opportunistic_notional: float = 0.0
    deficit_trigger: str | None = None
    entry_vix_above_threshold: bool = False
    coverage_before_entry: float | None = None
    coverage_after_entry: float | None = None
    # --- V1.1: monetisation eligibility and recovery
    regime_event_after_entry: bool = False
    holding_blocked_days: int = 0
    regime_event_blocked_days: int = 0
    hurdle_blocked_days: int = 0
    dynamic_recovery_target: float | None = None
    recovery_vs_target: float | None = None
    full_original_recovery: bool = False
    dynamic_target_achieved: bool = False
    monetization_elapsed_calendar_days: int | None = None
    monetization_elapsed_trading_days: int | None = None
    monetization_life_fraction_elapsed: float | None = None
    # --- V1.1: spread utilisation (executable liquidation value / max terminal payoff)
    max_spread_utilization: float | None = None
    max_utilization_date: object = None
    max_utilization_remaining_days: int | None = None
    max_utilization_vix: float | None = None
    max_utilization_spx_return: float | None = None
    exit_signal_count: int = 0
    exit_cancel_count: int = 0

    # ------------------------------------------------------------------
    def transition(self, new_state: str, date) -> None:
        if new_state not in _TRANSITIONS.get(self.position_status, set()):
            raise PositionError(f"{self.tranche_id}: illegal transition {self.position_status} -> {new_state}")
        self.position_status_history.append((str(date), self.position_status, new_state))
        self.position_status = new_state

    @property
    def is_active(self) -> bool:
        return self.position_status in ACTIVE_STATES

    @property
    def has_short(self) -> bool:
        return self.short_quantity > 0

    def open_long(self, *, date, expiry, strike, quantity, premium, mid, cost_usd, fx, cash_base, spot, forward,
                  vix, notional_base) -> None:
        if self.position_status != PENDING_LONG_ENTRY:
            raise PositionError(f"{self.tranche_id}: long entry on a tranche in state {self.position_status}")
        if quantity <= 0 or strike <= 0:
            raise PositionError(f"{self.tranche_id}: long quantity and strike must be positive")
        self.entry_execution_date = date
        self.expiry_date = expiry
        self.long_strike, self.long_quantity = float(strike), float(quantity)
        self.long_entry_premium, self.long_entry_mid = float(premium), float(mid)
        self.long_entry_transaction_cost = float(cost_usd)
        self.long_entry_fx, self.long_entry_cash_base = float(fx), float(cash_base)
        self.initial_spot, self.initial_forward, self.initial_vix = float(spot), float(forward), vix
        self.initial_long_strike_notional = float(notional_base)
        self.transition(OPEN_LONG_PUT, date)

    def all_in_long_premium_points(self) -> float:
        """Original all-in long premium per unit (USD points): execution price + commission."""
        return float(self.long_entry_premium) + self.long_entry_commission_points


    def open_short(self, *, date, strike, quantity, premium, mid, cost_usd, fx, cash_base, vix, regime,
                   regime_discount, net_premium_points, optimized) -> None:
        if self.position_status not in (PENDING_SHORT_ENTRY, OPEN_LONG_PUT):
            raise PositionError(f"{self.tranche_id}: short entry on a tranche in state {self.position_status}")
        if self.has_short:
            raise PositionError(f"{self.tranche_id}: duplicate short put entry")
        if quantity <= 0 or quantity > self.long_quantity + 1e-9:
            raise PositionError(f"{self.tranche_id}: short quantity must be positive and <= long quantity")
        if strike >= self.long_strike:
            raise PositionError(f"{self.tranche_id}: short strike {strike} must be below long strike {self.long_strike}")
        if self.position_status == OPEN_LONG_PUT:
            self.position_status_history.append((str(date), OPEN_LONG_PUT, PENDING_SHORT_ENTRY))
            self.position_status = PENDING_SHORT_ENTRY
        self.short_entry_execution_date = date
        self.short_strike, self.short_quantity = float(strike), float(quantity)
        self.short_entry_premium, self.short_entry_mid = float(premium), float(mid)
        self.short_entry_transaction_cost = float(cost_usd)
        self.short_entry_fx, self.short_entry_cash_base = float(fx), float(cash_base)
        self.short_entry_vix, self.short_entry_regime = vix, regime
        self.minimum_regime_discount = regime_discount
        self.actual_short_strike_discount = 1.0 - strike / self.long_strike
        all_in = self.all_in_long_premium_points()
        self.premium_recovery_ratio = net_premium_points / all_in if all_in > 0 else None
        self.capped_premium_recovery_ratio = min(self.premium_recovery_ratio, 1.0) if self.premium_recovery_ratio is not None else None
        self.premium_recovery_ratio_base = (cash_base / -self.long_entry_cash_base) if self.long_entry_cash_base < 0 else None
        self.short_strike_optimized = bool(optimized)
        self.maximum_spread_payoff = quantity * self.contract_multiplier * (self.long_strike - strike)
        self.transition(OPEN_PUT_SPREAD, date)

    def close(self, *, date, state: str, reason: str, cash_base: float) -> None:
        if self.settled:
            raise PositionError(f"{self.tranche_id}: double settlement")
        if not self.is_active:
            raise PositionError(f"{self.tranche_id}: cannot close a tranche in state {self.position_status}")
        if state == CLOSED_EARLY and self.position_status != PENDING_EXIT:
            raise PositionError(f"{self.tranche_id}: early close requires a pending exit order")
        if state == EXPIRED and self.position_status in (PENDING_SHORT_ENTRY, PENDING_EXIT):
            # pending orders on the expiry date are superseded by settlement
            prev = OPEN_PUT_SPREAD if self.has_short else OPEN_LONG_PUT
            self.position_status_history.append((str(date), self.position_status, prev))
            self.position_status = prev
        self.exit_execution_date = date
        self.exit_reason = reason
        self.exit_cash_base = float(cash_base)
        self.realized_pnl = self.long_entry_cash_base + self.short_entry_cash_base + self.exit_cash_base
        self.unrealized_pnl = 0.0
        self.current_long_option_value = self.current_short_option_value = self.current_spread_value = 0.0
        self.current_gross_long_strike_notional = self.current_gross_short_strike_notional = 0.0
        self.current_effective_strike_notional = 0.0
        self.settled = True
        self.transition(state, date)

    def to_record(self) -> dict:
        d = asdict(self)
        d.pop("position_status_history", None)
        d["status_history"] = "; ".join(f"{a}:{b}->{c}" for a, b, c in self.position_status_history)
        return d
