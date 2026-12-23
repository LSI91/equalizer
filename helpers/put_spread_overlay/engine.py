"""Deterministic daily event-driven backtest engine for the overlay.

Timing convention (all inputs are end-of-day closes):
    * Signals are evaluated with data observed at the close of day t.
    * Orders execute at the close of trading day t + lag (lag >= 1) using that
      day's surface, spot, VIX and FX, after re-validating every condition.
    * Settlement of an expiry is processed on the first trading day >= expiry
      using the SPX close of the last trading day <= expiry (synthetic,
      close-based approximation of SPX AM/PM settlement).

Daily lifecycle (see ``run``):
    1 load point-in-time data          9  recompute inventory / valuations
    2 accrue cash interest / funding   10 early-exit signals
    3 expiries & settlements           11 monetisation signals
    4 reprice inventory                12 accumulation signal
    5 execute pending exits            13 queue orders (lag)
    6 execute pending short entries    14 daily metrics
    7 recompute coverage               15 accounting reconciliation
    8 execute pending long entry       16 persist daily state & audit
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import PRICING_ENGINE_VERSION
from . import notional as nt
from . import positions as ps
from . import vol_surface as vs
from .config import StrategyConfig
from .market_data import MarketData
from .pricing import SurfacePricingEngine, TransactionCostModel

ENGINE_VERSION = "1.1.0"
RECON_TOL = 1e-6  # base currency units


@dataclass
class PortfolioInputs:
    """Original (un-hedged) portfolio series in base currency, excluding the overlay."""

    nav: pd.Series
    sizing_basis: pd.Series  # selected sizing basis (may contain NaN where unavailable)
    sizing_basis_name: str = "portfolio_nav"
    external_flows: pd.Series | None = None  # contributions (+) / withdrawals (-) at date
    equity_beta: pd.Series | None = None  # point-in-time beta to SPX (for scenario analytics)
    description: str = ""


@dataclass
class Order:
    kind: str  # LONG_ENTRY / SHORT_ENTRY / EXIT
    signal_date: pd.Timestamp
    execute_index: int
    tranche_id: str | None = None
    info: dict = field(default_factory=dict)


@dataclass
class BacktestResult:
    config: StrategyConfig
    daily: pd.DataFrame
    ledger: pd.DataFrame
    tranches: pd.DataFrame
    events: pd.DataFrame
    scenarios: pd.DataFrame
    metadata: dict
    quality: dict
    timings: dict
    # V1.1: daily executable utilisation of every open spread (tranche_id, date, utilization, ...)
    spread_utilization: pd.DataFrame = field(default_factory=pd.DataFrame)


def add_months_weekday(date: pd.Timestamp, months: int) -> pd.Timestamp:
    """Synthetic expiry: date + N calendar months, rolled back to the previous weekday."""
    d = pd.Timestamp(date) + pd.DateOffset(months=months)
    while d.weekday() >= 5:
        d -= pd.Timedelta(days=1)
    return d.normalize()


def config_hash(cfg: StrategyConfig) -> str:
    return hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:16]


class OverlayBacktest:
    def __init__(self, cfg: StrategyConfig, md: MarketData, portfolio: PortfolioInputs, pricer=None):
        self.cfg = cfg.validated()
        self.md = md
        self.pf = portfolio
        p = cfg.pricing
        self.pricer = pricer or SurfacePricingEngine.from_config(p, md)
        self.costs = TransactionCostModel.from_config(cfg.execution)
        self.mult = float(cfg.contract_multiplier)

    # ------------------------------------------------------------------
    def _trading_statuses(self):
        if self.cfg.pricing.allow_controlled_extrapolation_for_trading:
            return (vs.OBSERVED, vs.INTERPOLATED, vs.CONTROLLED_EXTRAPOLATION)
        return vs.RELIABLE_FOR_OPTIMIZATION

    def run(self, progress=None) -> BacktestResult:
        t_start = time.perf_counter()
        timings = {"pricing": 0.0, "signals": 0.0, "accounting": 0.0}
        cfg, md, mult = self.cfg, self.md, self.mult
        a_cfg, m_cfg, x_cfg, r_cfg = cfg.accumulation, cfg.monetization, cfg.exit, cfg.risk_limits
        c_cfg, ex_cfg = cfg.cash_management, cfg.execution
        cal = md.calendar
        n = len(cal)
        lag = ex_cfg.execution_lag_trading_days
        trade_ok = self._trading_statuses()

        nav = self.pf.nav.sort_index().reindex(cal, method="ffill")  # as-of: last value <= t
        basis = self.pf.sizing_basis.sort_index().reindex(cal, method="ffill")
        spot = md.spot.to_numpy(float)
        vix = md.vix.to_numpy(float)
        fx = md.fx.to_numpy(float)
        cash_rate = md.cash_rate.to_numpy(float)

        tranches: dict[str, ps.Tranche] = {}
        orders: list[Order] = []
        ledger, events, daily, scen_rows = [], [], [], []
        last_mark: dict[tuple[str, str], tuple[float, int]] = {}  # (tid, leg) -> (USD points, index)
        purchase_months: set[tuple[int, int]] = set()
        premium_spend: list[tuple[pd.Timestamp, float]] = []
        cash = 0.0
        cum_flows = 0.0
        cum_interest = 0.0
        seq = 0
        regime_counts = {}
        prev_date = None
        override = a_cfg.minimum_coverage_override
        hurdle = m_cfg.recovery_execution_policy == "minimum_recovery_hurdle"
        hold_req = int(m_cfg.minimum_long_holding_period_trading_days)
        util_rows: list[dict] = []
        prev_regime = None  # regime index of the previous valid VIX (-1 = below all regimes)
        recent_causes: list[str] = []  # coverage-reducing events since the last coverage restoration
        logged_blocks: set[tuple[str, str]] = set()

        def log_event(date, kind, tid=None, **kw):
            events.append({"date": date, "event": kind, "tranche_id": tid, **kw})

        def inventory():
            act = [t for t in tranches.values() if t.is_active]
            return (sum(t.current_effective_strike_notional for t in act),
                    sum(t.current_gross_long_strike_notional for t in act),
                    sum(t.current_gross_short_strike_notional for t in act))

        def fx_cost(amount):
            return self.costs.fx_cost(amount)

        def quote(date, strikes, expiry):
            t0 = time.perf_counter()
            q = self.pricer.quote_puts(date, strikes, expiry)
            timings["pricing"] += time.perf_counter() - t0
            return q

        def book(date, signal_date, tr, action, leg, strike, qty, mid, px, cash_usd, fxr, cost_usd, base_cash, **kw):
            nonlocal cash, cum_flows
            cash += base_cash
            cum_flows += base_cash
            ledger.append({
                "execution_date": date, "signal_date": signal_date, "tranche_id": tr.tranche_id, "action": action,
                "leg": leg, "strike": strike, "quantity": qty, "mid_price": mid, "execution_price": px,
                "cash_flow_usd": cash_usd, "fx_usd_base": fxr, "transaction_cost_usd": cost_usd,
                "cash_flow_base": base_cash, **kw,
            })

        for i in range(n):
            date = cal[i]
            S, V, X = spot[i], vix[i], fx[i]
            B = float(basis.iloc[i]) if pd.notna(basis.iloc[i]) else float("nan")
            N = float(nav.iloc[i]) if pd.notna(nav.iloc[i]) else float("nan")
            day_flags: list[str] = []
            purchase_today = False
            self._day_code = None  # V1.1: reason code of the latest failed/limited long purchase attempt today
            cov = (lambda: inventory()[0] / B) if np.isfinite(B) and B > 0 else (lambda: np.nan)
            if not np.isfinite(X):
                day_flags.append("FX_MISSING")

            # 2. interest / funding on the previous balance (rate known at t-1)
            interest = 0.0
            if prev_date is not None and cash != 0.0:
                days = (date - prev_date).days
                if c_cfg.rate_source == "fixed":
                    base_rate = c_cfg.fixed_annual_rate
                else:
                    base_rate = cash_rate[i - 1]
                if not np.isfinite(base_rate):
                    day_flags.append("CASH_RATE_MISSING")
                else:
                    if cash > 0 and c_cfg.accrue_positive_cash_interest:
                        interest = cash * (base_rate + c_cfg.deposit_spread) * days / c_cfg.day_count_basis
                    elif cash < 0 and c_cfg.accrue_negative_cash_funding:
                        interest = cash * (base_rate + c_cfg.funding_spread) * days / c_cfg.day_count_basis
            cash += interest
            cum_interest += interest

            # 3. expiries & settlement (exactly once per tranche)
            for tr in list(tranches.values()):
                if tr.is_active and tr.expiry_date is not None and date >= tr.expiry_date:
                    j = i if date == tr.expiry_date else i - 1
                    while j > 0 and cal[j] > tr.expiry_date:
                        j -= 1
                    Ss, Xs = spot[j], fx[j]
                    long_pay = max(tr.long_strike - Ss, 0.0) * tr.long_quantity * mult
                    short_pay = max(tr.short_strike - Ss, 0.0) * tr.short_quantity * mult if tr.has_short else 0.0
                    usd = long_pay - short_pay
                    base_cash = usd * Xs - fx_cost(usd * Xs)
                    orders = [o for o in orders if o.tranche_id != tr.tranche_id]
                    tr.settlement_spot = float(Ss)
                    tr.remaining_theoretical_payoff = 0.0
                    cov_b = cov()
                    book(date, None, tr, "EXPIRY_SETTLEMENT", "both" if tr.has_short else "long", tr.long_strike,
                         tr.long_quantity, None, None, usd, Xs, 0.0, base_cash, settlement_spot=Ss,
                         settlement_date=cal[j], long_payoff_usd=long_pay, short_payoff_usd=-short_pay,
                         note="synthetic close-based settlement (approximation of listed SPX AM/PM settlement)")
                    tr.close(date=date, state=ps.EXPIRED, reason="maturity", cash_base=base_cash)
                    ledger[-1].update(coverage_before=cov_b, coverage_after=cov())
                    recent_causes.append("expiry")

            # 4. reprice active inventory
            day_status = vs.OBSERVED if any(t.is_active for t in tranches.values()) else ""
            t0 = time.perf_counter()
            marks = {}
            for tr in tranches.values():
                if not tr.is_active:
                    continue
                legs = [("long", tr.long_strike)] + ([("short", tr.short_strike)] if tr.has_short else [])
                q = quote(date, [k for _, k in legs], tr.expiry_date)
                statuses = []
                for li, (leg, K) in enumerate(legs):
                    st, px = q.status[li], q.mid[li]
                    if st in vs.USABLE_FOR_MARKING and np.isfinite(px):
                        last_mark[(tr.tranche_id, leg)] = (float(px), i)
                    else:
                        prev = last_mark.get((tr.tranche_id, leg))
                        if prev is None:
                            st, px = vs.INVALID, float("nan")
                        else:
                            age = i - prev[1]
                            px = prev[0]
                            st = vs.STALE_MARK if age <= cfg.pricing.max_stale_mark_trading_days else vs.INVALID
                    statuses.append(st)
                    marks[(tr.tranche_id, leg)] = (px, q, li, st)
                tr.pricing_quality_status = vs.worst_status(*statuses)
                day_status = vs.worst_status(day_status, tr.pricing_quality_status) if day_status else tr.pricing_quality_status

            def revalue(tr):
                if not tr.is_active:
                    return
                lp = marks.get((tr.tranche_id, "long"), (np.nan,))[0]
                sp = marks.get((tr.tranche_id, "short"), (0.0,))[0] if tr.has_short else 0.0
                tr.current_long_option_value = (lp if np.isfinite(lp) else 0.0) * tr.long_quantity * mult * X
                tr.current_short_option_value = (sp if np.isfinite(sp) else 0.0) * tr.short_quantity * mult * X
                tr.current_spread_value = tr.current_long_option_value - tr.current_short_option_value
                tr.current_gross_long_strike_notional = nt.strike_notional(tr.long_quantity, mult, tr.long_strike, X)
                tr.current_gross_short_strike_notional = (
                    nt.strike_notional(tr.short_quantity, mult, tr.short_strike, X) if tr.has_short else 0.0)
                tr.current_effective_strike_notional = nt.effective_notional(
                    tr.current_gross_long_strike_notional, tr.current_gross_short_strike_notional,
                    tr.premium_recovery_ratio if tr.has_short else None, m_cfg.premium_recovery_offset_cap,
                    cfg.inventory.notional_offset_method)
                tr.unrealized_pnl = tr.current_spread_value + tr.long_entry_cash_base + tr.short_entry_cash_base

            for tr in tranches.values():
                revalue(tr)
            timings["accounting"] += time.perf_counter() - t0

            due = [o for o in orders if o.execute_index == i]
            orders = [o for o in orders if o.execute_index != i]

            # 5. pending exits
            for o in [o for o in due if o.kind == "EXIT"]:
                tr = tranches[o.tranche_id]
                if tr.position_status != ps.PENDING_EXIT:
                    continue
                q = quote(date, [tr.long_strike, tr.short_strike], tr.expiry_date)
                if not all(s in vs.USABLE_FOR_MARKING for s in q.status) or not np.isfinite(X):
                    tr.transition(ps.OPEN_PUT_SPREAD, date)
                    tr.exit_cancel_count += 1
                    log_event(date, "EXIT_CANCELLED", tr.tranche_id, reason=f"pricing {list(q.status)} / fx")
                    continue
                lb, sa = float(self.costs.bid(q.mid[0])), float(self.costs.ask(q.mid[1]))
                comm = 2 * self.costs.commission_points(mult)
                liq_pts = lb - sa - comm
                ratio = liq_pts / (tr.long_strike - tr.short_strike)
                if ratio < x_cfg.early_exit_spread_value_ratio - 1e-12:
                    tr.transition(ps.OPEN_PUT_SPREAD, date)
                    tr.exit_cancel_count += 1
                    log_event(date, "EXIT_CANCELLED", tr.tranche_id, reason=f"threshold no longer met ({ratio:.3f})")
                    continue
                usd = liq_pts * tr.long_quantity * mult
                base_cash = usd * X - fx_cost(usd * X)
                cost_usd = ((q.mid[0] - lb) + (sa - q.mid[1]) + comm) * tr.long_quantity * mult
                tr.remaining_theoretical_payoff = tr.maximum_spread_payoff - usd
                cov_b = cov()
                book(date, o.signal_date, tr, "CLOSE_SPREAD", "both", tr.long_strike, tr.long_quantity,
                     float(q.mid[0] - q.mid[1]), liq_pts, usd, X, cost_usd, base_cash,
                     short_strike=tr.short_strike, spread_value_ratio=ratio, vix=V)
                tr.exit_signal_date = o.signal_date
                tr.close(date=date, state=ps.CLOSED_EARLY, reason="early_exit_spread_value_ratio", cash_base=base_cash)
                ledger[-1].update(coverage_before=cov_b, coverage_after=cov())
                recent_causes.append("early_exit")

            # 6. pending short entries
            for o in [o for o in due if o.kind == "SHORT_ENTRY"]:
                tr = tranches[o.tranche_id]
                if tr.position_status != ps.PENDING_SHORT_ENTRY:
                    continue
                res = self._try_short(tr, date, i, S, V, X, trade_ok)
                if res is None or not res["ok"]:
                    tr.transition(ps.OPEN_LONG_PUT, date)
                    if str((res or {}).get("reason", "")).startswith("HURDLE"):
                        tr.hurdle_blocked_days += 1
                    log_event(date, "SHORT_ENTRY_CANCELLED", tr.tranche_id,
                              reason=(res or {}).get("reason", "unknown"), vix=V)
                    continue
                k, qy, mid, bid = res["strike"], tr.long_quantity, res["mid"], res["bid"]
                comm_pts = self.costs.commission_points(mult)
                usd = (bid - comm_pts) * qy * mult
                base_cash = usd * X - fx_cost(usd * X)
                cost_usd = ((mid - bid) + comm_pts) * qy * mult
                tr.short_entry_signal_date = o.signal_date
                cov_b = cov()
                tr.open_short(date=date, strike=k, quantity=qy, premium=bid, mid=mid, cost_usd=cost_usd, fx=X,
                              cash_base=base_cash, vix=V, regime=res["regime"], regime_discount=res["discount"],
                              net_premium_points=bid - comm_pts, optimized=res["optimized"])
                tgt = res["target_recovery"]
                rr = tr.premium_recovery_ratio
                tr.dynamic_recovery_target = tgt
                tr.recovery_vs_target = rr / tgt if rr is not None and tgt > 0 else None
                tr.full_original_recovery = bool(rr is not None and rr >= 1.0 - 1e-9)
                tr.dynamic_target_achieved = bool(rr is not None and rr >= tgt - 1e-9)
                tr.monetization_elapsed_calendar_days = int((date - tr.entry_execution_date).days)
                tr.monetization_elapsed_trading_days = int(i - tr.entry_index) if tr.entry_index is not None else None
                tr.monetization_life_fraction_elapsed = 1.0 - nt.remaining_life_fraction(
                    tr.entry_execution_date, tr.expiry_date, date)
                book(date, o.signal_date, tr, "SELL_SHORT_PUT", "short", k, qy, mid, bid, usd, X, cost_usd, base_cash,
                     vix=V, regime=res["regime"], regime_discount=res["discount"],
                     actual_discount=tr.actual_short_strike_discount, premium_recovery_ratio=tr.premium_recovery_ratio,
                     optimization=res["reason"], candidates=res["candidates"], pricing_status=res["status"],
                     dynamic_recovery_target=tgt, recovery_vs_target=tr.recovery_vs_target,
                     capped_premium_recovery_ratio=tr.capped_premium_recovery_ratio,
                     full_original_recovery=tr.full_original_recovery,
                     dynamic_target_achieved=tr.dynamic_target_achieved,
                     life_fraction_elapsed=tr.monetization_life_fraction_elapsed,
                     elapsed_trading_days=tr.monetization_elapsed_trading_days,
                     recovery_execution_policy=m_cfg.recovery_execution_policy)
                regime_counts[res["regime"]] = regime_counts.get(res["regime"], 0) + 1
                tr.pricing_quality_status = vs.worst_status(tr.pricing_quality_status or vs.INTERPOLATED, res["status"])
                last_mark[(tr.tranche_id, "short")] = (mid, i)
                marks[(tr.tranche_id, "short")] = (mid, res["quote"], res["index"], res["status"])
                revalue(tr)
                ledger[-1].update(coverage_before=cov_b, coverage_after=cov())
                recent_causes.append("short_monetization")

            # 7. coverage
            eff, gl, gs = inventory()

            # 8. pending long entry
            for o in [o for o in due if o.kind == "LONG_ENTRY"]:
                tr = tranches[o.tranche_id]
                if override:
                    reason, plan = self._plan_long_v11(date, S, V, X, B, eff, gl, premium_spend, purchase_months,
                                                       trade_ok, exec_date=date)
                else:
                    reason, plan = self._plan_long(date, i, S, V, X, B, eff, gl, premium_spend, purchase_months,
                                                   trade_ok)
                if plan is None:
                    tr.transition(ps.CANCELLED, date)
                    tr.exit_reason = reason
                    log_event(date, "LONG_ENTRY_CANCELLED", tr.tranche_id, reason=reason, vix=V)
                    continue
                q, K, qty, expiry = plan["quote"], plan["strike"], plan["quantity"], plan["expiry"]
                mid = float(q.mid[0])
                ask = float(self.costs.ask(mid))
                comm_pts = self.costs.commission_points(mult)
                usd = -(ask + comm_pts) * qty * mult
                base_cash = usd * X - fx_cost(usd * X)
                cost_usd = ((ask - mid) + comm_pts) * qty * mult
                tr.long_entry_commission_points = comm_pts
                tr.pricing_quality_status = str(q.status[0])
                tr.entry_structure = cfg.accumulation.entry_structure
                cov_b = cov()
                tr.open_long(date=date, expiry=expiry, strike=K, quantity=qty, premium=ask, mid=mid, cost_usd=cost_usd,
                             fx=X, cash_base=base_cash, spot=S, forward=q.forward, vix=V,
                             notional_base=nt.strike_notional(qty, mult, K, X))
                tr.entry_index = i
                if override:
                    tr.purchase_category = plan["category"]
                    tr.structural_notional, tr.opportunistic_notional = plan["structural"], plan["opportunistic"]
                    tr.deficit_trigger = (o.info.get("deficit_trigger") or "nav_fx_drift") if plan["structural"] > 0 else None
                    tr.entry_vix_above_threshold = bool(a_cfg.vix_timing_enabled and np.isfinite(V)
                                                        and V > a_cfg.max_entry_vix)
                else:
                    tr.purchase_category = "OPPORTUNISTIC_MONTHLY_ACCUMULATION"
                    tr.opportunistic_notional = tr.initial_long_strike_notional
                led_i = len(ledger)
                book(date, o.signal_date, tr, "BUY_LONG_PUT", "long", K, qty, mid, ask, usd, X, cost_usd, base_cash,
                     vix=V, expiry=expiry, target_notional=plan["target_notional"],
                     limited_by=plan["limited_by"], pricing_status=str(q.status[0]), implied_vol=float(q.vol[0]),
                     purchase_category=tr.purchase_category, structural_notional=tr.structural_notional,
                     opportunistic_notional=tr.opportunistic_notional, deficit_trigger=tr.deficit_trigger,
                     vix_above_entry_threshold=tr.entry_vix_above_threshold)
                premium_spend.append((date, -base_cash))
                if not override or plan["monthly_eligible"]:
                    purchase_months.add((date.year, date.month))
                purchase_today = True
                if plan["limited_by"]:
                    self._day_code = "RISK_LIMITS"
                last_mark[(tr.tranche_id, "long")] = (mid, i)
                marks[(tr.tranche_id, "long")] = (mid, q, 0, str(q.status[0]))
                if cfg.accumulation.entry_structure == "put_spread":
                    self._simultaneous_short(tr, date, i, S, V, X, o, marks, last_mark, book, log_event)
                revalue(tr)
                tr.coverage_before_entry, tr.coverage_after_entry = cov_b, cov()
                ledger[led_i].update(coverage_before=cov_b, coverage_after=tr.coverage_after_entry)
                recent_causes.clear()

            # 9. recompute
            eff, gl, gs = inventory()
            regime_i = None
            if np.isfinite(V):
                ri_today, _ = nt.select_regime(V, m_cfg.regimes)
                regime_i = -1 if ri_today is None else ri_today
            if regime_i is not None:
                if prev_regime is not None and regime_i > prev_regime and regime_i >= 0:
                    for tr in tranches.values():
                        if tr.is_active and tr.entry_index is not None and tr.entry_index < i:
                            tr.regime_event_after_entry = True
                prev_regime = regime_i

            # V1.1: executable utilisation of every open spread (tracked even when early exit is disabled)
            util = {}
            for tr in tranches.values():
                if tr.position_status not in (ps.OPEN_PUT_SPREAD, ps.PENDING_EXIT):
                    continue
                ml = marks.get((tr.tranche_id, "long"))
                msh = marks.get((tr.tranche_id, "short"))
                if not ml or not msh or ml[3] not in vs.USABLE_FOR_MARKING or msh[3] not in vs.USABLE_FOR_MARKING:
                    continue
                liq = float(self.costs.bid(ml[0])) - float(self.costs.ask(msh[0])) - 2 * self.costs.commission_points(mult)
                ratio = liq / (tr.long_strike - tr.short_strike)
                util[tr.tranche_id] = ratio
                rem = int((tr.expiry_date - date).days)
                spx_ret = S / tr.initial_spot - 1.0 if tr.initial_spot else np.nan
                util_rows.append({"date": date, "tranche_id": tr.tranche_id, "utilization": ratio,
                                  "mid_spread_value_ratio": (ml[0] - msh[0]) / (tr.long_strike - tr.short_strike),
                                  "remaining_days": rem, "vix": V, "spx_return_since_entry": spx_ret})
                if tr.max_spread_utilization is None or ratio > tr.max_spread_utilization:
                    tr.max_spread_utilization = ratio
                    tr.max_utilization_date = date
                    tr.max_utilization_remaining_days = rem
                    tr.max_utilization_vix = V
                    tr.max_utilization_spx_return = spx_ret

            # 10-13. signals (data observed at the close of t), executed at t + lag
            t0 = time.perf_counter()
            exec_i = i + lag
            if exec_i < n:
                if x_cfg.early_exit_enabled:
                    for tr in tranches.values():
                        if tr.position_status != ps.OPEN_PUT_SPREAD or tr.tranche_id not in util:
                            continue
                        ratio = util[tr.tranche_id]
                        if ratio >= x_cfg.early_exit_spread_value_ratio - 1e-12 and cal[exec_i] < tr.expiry_date:
                            tr.transition(ps.PENDING_EXIT, date)
                            tr.exit_signal_date = date
                            tr.exit_signal_count += 1
                            orders.append(Order("EXIT", date, exec_i, tr.tranche_id, {"ratio": ratio}))
                            log_event(date, "EXIT_SIGNAL", tr.tranche_id, ratio=ratio, vix=V)
                if m_cfg.enabled and np.isfinite(V):
                    ri, reg = nt.select_regime(V, m_cfg.regimes)
                    if reg is not None:
                        for tr in tranches.values():
                            if tr.position_status != ps.OPEN_LONG_PUT or cal[exec_i] >= tr.expiry_date:
                                continue
                            if m_cfg.minimum_remaining_maturity_days is not None and \
                                    (tr.expiry_date - cal[exec_i]).days < m_cfg.minimum_remaining_maturity_days:
                                continue
                            if hold_req > 0 and tr.entry_index is not None and exec_i - tr.entry_index < hold_req:
                                tr.holding_blocked_days += 1
                                if (tr.tranche_id, "holding") not in logged_blocks:
                                    logged_blocks.add((tr.tranche_id, "holding"))
                                    log_event(date, "SHORT_SIGNAL_BLOCKED", tr.tranche_id, vix=V, regime=ri,
                                              reason=f"minimum long holding period ({hold_req} trading days)")
                                continue
                            if m_cfg.require_new_vix_regime_event_after_entry and not tr.regime_event_after_entry:
                                tr.regime_event_blocked_days += 1
                                if (tr.tranche_id, "regime_event") not in logged_blocks:
                                    logged_blocks.add((tr.tranche_id, "regime_event"))
                                    log_event(date, "SHORT_SIGNAL_BLOCKED", tr.tranche_id, vix=V, regime=ri,
                                              reason="no new upward VIX regime crossing since long entry")
                                continue
                            kmax = tr.long_strike * (1 - reg.minimum_strike_discount)
                            q = quote(date, [kmax], tr.expiry_date)
                            if q.status[0] not in trade_ok:
                                log_event(date, "SHORT_SIGNAL_SKIPPED", tr.tranche_id, vix=V, regime=ri,
                                          reason=f"pricing at regime strike is {q.status[0]}")
                                continue
                            tgt = nt.recovery_target(m_cfg.premium_recovery_target, tr.entry_execution_date,
                                                     tr.expiry_date, cal[exec_i])
                            if hurdle:
                                net0 = float(self.costs.bid(q.mid[0])) - self.costs.commission_points(mult)
                                if not np.isfinite(net0) or net0 < tgt * tr.all_in_long_premium_points() - 1e-12:
                                    tr.hurdle_blocked_days += 1
                                    if (tr.tranche_id, "hurdle") not in logged_blocks:
                                        logged_blocks.add((tr.tranche_id, "hurdle"))
                                        log_event(date, "SHORT_SIGNAL_BLOCKED", tr.tranche_id, vix=V, regime=ri,
                                                  reason=f"HURDLE: available recovery "
                                                         f"{net0 / tr.all_in_long_premium_points():.1%} < target {tgt:.1%}")
                                    continue
                            tr.transition(ps.PENDING_SHORT_ENTRY, date)
                            tr.short_entry_signal_date = date
                            orders.append(Order("SHORT_ENTRY", date, exec_i, tr.tranche_id,
                                                {"regime": ri, "target_recovery": tgt}))
                            log_event(date, "SHORT_SIGNAL", tr.tranche_id, vix=V, regime=ri, target_recovery=tgt)
                ex_date = cal[exec_i]
                pending_long = any(o.kind == "LONG_ENTRY" for o in orders)
                if not pending_long and not override and (ex_date.year, ex_date.month) not in purchase_months:
                    reason, plan = self._plan_long(date, i, S, V, X, B, eff, gl, premium_spend, purchase_months,
                                                   trade_ok, signal_only=True, exec_date=ex_date)
                    if plan is not None:
                        seq += 1
                        tid = f"T{seq:04d}-{ex_date:%Y%m}"
                        tranches[tid] = ps.Tranche(tid, cfg.underlying, date, mult)
                        orders.append(Order("LONG_ENTRY", date, exec_i, tid))
                        log_event(date, "LONG_SIGNAL", tid, vix=V, target=plan["target_notional"])
                elif not pending_long and override:
                    # anticipate known expiries and pending exits up to the execution date
                    gone = [t for t in tranches.values() if t.is_active and
                            (t.expiry_date <= ex_date or t.position_status == ps.PENDING_EXIT)]
                    eff_a = eff - sum(t.current_effective_strike_notional for t in gone)
                    gl_a = gl - sum(t.current_gross_long_strike_notional for t in gone)
                    reason, plan = self._plan_long_v11(date, S, V, X, B, eff_a, gl_a, premium_spend, purchase_months,
                                                       trade_ok, exec_date=ex_date)
                    if plan is not None:
                        if plan["structural"] > 0:
                            if any(t.expiry_date <= ex_date for t in gone):
                                trig = "expiry"
                            elif gone:
                                trig = "early_exit"
                            elif recent_causes:
                                trig = recent_causes[-1]
                            elif not any(t.entry_index is not None for t in tranches.values()):
                                trig = "initial"
                            else:
                                trig = "nav_fx_drift"
                        else:
                            trig = None
                        seq += 1
                        tid = f"T{seq:04d}-{ex_date:%Y%m}"
                        tranches[tid] = ps.Tranche(tid, cfg.underlying, date, mult)
                        orders.append(Order("LONG_ENTRY", date, exec_i, tid, {"deficit_trigger": trig}))
                        log_event(date, "LONG_SIGNAL", tid, vix=V, target=plan["target_notional"],
                                  structural=plan["structural"], opportunistic=plan["opportunistic"],
                                  category=plan["category"], deficit_trigger=trig)
            timings["signals"] += time.perf_counter() - t0

            # 14. metrics
            act = [t for t in tranches.values() if t.is_active]
            long_mv = sum(t.current_long_option_value for t in act)
            short_liab = sum(t.current_short_option_value for t in act)
            overlay = cash + long_mv - short_liab
            delta = gamma = vega = 0.0
            for t in act:
                for leg, sign, qty in (("long", 1.0, t.long_quantity), ("short", -1.0, t.short_quantity)):
                    m = marks.get((t.tranche_id, leg))
                    if not m or m[1] is None or qty <= 0:
                        continue
                    q, li = m[1], m[2]
                    delta += sign * q.delta[li] * qty * mult * S * X  # base-ccy dollar delta (per 100% spot move)
                    gamma += sign * q.gamma[li] * qty * mult * S * S * X / 100.0  # base-ccy dollar gamma per 1% move
                    vega += sign * q.vega[li] * qty * mult * X / 100.0  # base-ccy per 1 vol point
            eff_cov = eff / B if np.isfinite(B) and B > 0 else np.nan
            sts = [t.pricing_quality_status for t in act if t.pricing_quality_status]
            day_status = vs.worst_status(*sts) if sts else ("NO_POSITION" if not act else vs.INVALID)
            # 15. reconciliation
            recon = cash - (cum_flows + cum_interest)
            if abs(recon) > RECON_TOL * max(1.0, abs(cash)):
                day_flags.append("RECONCILIATION_BREAK")
            below_min = bool(np.isfinite(eff_cov) and eff_cov < a_cfg.minimum_effective_coverage - 1e-12)
            struct_def = max(0.0, a_cfg.minimum_effective_coverage * B - eff) if np.isfinite(B) and B > 0 else np.nan
            under_cause = ""
            if below_min:
                if any(o.kind == "LONG_ENTRY" for o in orders):
                    under_cause = "PENDING_EXECUTION"
                elif exec_i >= n:
                    under_cause = "END_OF_BACKTEST"
                elif not override and a_cfg.vix_timing_enabled and (not np.isfinite(V) or V > a_cfg.max_entry_vix):
                    under_cause = "LEGACY_VIX_RESTRICTION" if np.isfinite(V) else "MISSING_DATA"
                elif not override and (cal[exec_i].year, cal[exec_i].month) in purchase_months:
                    under_cause = "LEGACY_MONTHLY_RESTRICTION"
                elif override and struct_def < a_cfg.structural_minimum_trade_coverage * B - 1e-9:
                    under_cause = "ROUNDING"
                else:
                    under_cause = self._day_code or "OTHER"
            else:
                recent_causes.clear()
            daily.append({
                "date": date, "spot": S, "vix": V, "fx_usd_base": X, "sizing_basis": B, "original_nav": N,
                "cash": cash, "interest": interest, "cumulative_interest": cum_interest,
                "long_option_value": long_mv, "short_option_liability": short_liab,
                "overlay_contribution": overlay, "hedged_nav": N + overlay if np.isfinite(N) else np.nan,
                "effective_notional": eff, "gross_long_notional": gl, "gross_short_notional": gs,
                "effective_coverage": eff_cov,
                "gross_long_coverage": gl / B if np.isfinite(B) and B > 0 else np.nan,
                "gross_short_coverage": gs / B if np.isfinite(B) and B > 0 else np.nan,
                "n_active": len(act), "n_open_long": sum(t.position_status in (ps.OPEN_LONG_PUT, ps.PENDING_SHORT_ENTRY) for t in act),
                "n_open_spread": sum(t.position_status in (ps.OPEN_PUT_SPREAD, ps.PENDING_EXIT) for t in act),
                "delta_base": delta, "gamma_base_1pct": gamma, "vega_base_1vol": vega,
                "pricing_status": day_status, "flags": ",".join(day_flags),
                "below_minimum_coverage": below_min,
                "above_maximum_coverage": bool(np.isfinite(eff_cov) and eff_cov > a_cfg.maximum_effective_coverage + 1e-9),
                "purchase_today": purchase_today, "reconciliation_error": recon,
                "surface_warnings": len(self.pricer.surface_warnings(date)) if hasattr(self.pricer, "surface_warnings") else 0,
                "structural_deficit": struct_def, "undercoverage_cause": under_cause,
                "vix_regime": regime_i if regime_i is not None else np.nan,
                "max_open_spread_utilization": max(util.values()) if util else np.nan,
                "pending_long_order": any(o.kind == "LONG_ENTRY" for o in orders),
            })
            # scenario snapshots
            if self._is_scenario_date(cal, i) and act:
                scen_rows.extend(self._scenario(date, act, S, X, N))
            prev_date = date
            if progress and (i % 50 == 0 or i == n - 1):
                progress(i + 1, n)

        # end of backtest
        if n and cfg.analysis.end_of_backtest == "liquidate":
            self._liquidate_all(cal[-1], tranches, marks, X, book, log_event)
        df_daily = pd.DataFrame(daily).set_index("date") if daily else pd.DataFrame()
        if n and cfg.analysis.end_of_backtest == "liquidate" and not df_daily.empty:
            df_daily.loc[cal[-1], "cash"] = cash
            df_daily.loc[cal[-1], ["long_option_value", "short_option_liability"]] = 0.0
            df_daily.loc[cal[-1], "overlay_contribution"] = cash
            df_daily.loc[cal[-1], "hedged_nav"] = df_daily.loc[cal[-1], "original_nav"] + cash
        df_tr = pd.DataFrame([t.to_record() for t in tranches.values()])
        df_ledger = pd.DataFrame(ledger)
        df_events = pd.DataFrame(events)
        quality = self._quality(df_daily)
        meta = {
            "run_timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "engine_version": ENGINE_VERSION, "pricing_engine": PRICING_ENGINE_VERSION,
            "pricing_engine_name": getattr(self.pricer, "name", type(self.pricer).__name__),
            "synthetic_pricing": bool(getattr(self.pricer, "is_synthetic", True)),
            "config_hash": config_hash(cfg), "config": cfg.to_dict(),
            "market_data_source": md.source, "market_data_diagnostics": md.diagnostics,
            "start": str(cal[0].date()) if n else None, "end": str(cal[-1].date()) if n else None,
            "base_currency": md.base_currency, "sizing_basis": self.pf.sizing_basis_name,
            "portfolio": self.pf.description, "cost_mode": self.costs.mode,
            "regime_monetization_counts": {str(k): v for k, v in sorted(regime_counts.items())},
            "data_cutoff": str(cal[-1].date()) if n else None,
            "structural_minimum_coverage": bool(override),
            "recovery_execution_policy": m_cfg.recovery_execution_policy,
            "recovery_target_mode": m_cfg.premium_recovery_target.mode,
        }
        timings["total"] = time.perf_counter() - t_start
        return BacktestResult(cfg, df_daily, df_ledger, df_tr, df_events, pd.DataFrame(scen_rows), meta, quality, timings,
                              pd.DataFrame(util_rows))

    # ------------------------------------------------------------------
    def _plan_long(self, date, i, S, V, X, B, eff, gl, premium_spend, purchase_months, trade_ok, *,
                   signal_only=False, exec_date=None):
        """V1 (legacy) sizing. Return (reason, plan) where plan is None if no purchase is possible."""
        cfg, mult = self.cfg, self.mult
        a, r = cfg.accumulation, cfg.risk_limits
        d_exec = exec_date or date
        if not signal_only and (date.year, date.month) in purchase_months:
            self._day_code = "LEGACY_MONTHLY_RESTRICTION"
            return "monthly purchase already executed", None
        if a.vix_timing_enabled:
            if not np.isfinite(V):
                self._day_code = "MISSING_DATA"
                return "VIX unavailable", None
            if V > a.max_entry_vix:
                self._day_code = "LEGACY_VIX_RESTRICTION"
                return f"VIX {V:.2f} above entry threshold {a.max_entry_vix}", None
        if not np.isfinite(B) or B <= 0:
            self._day_code = "MISSING_DATA"
            return "sizing basis unavailable", None
        if not np.isfinite(X) or not np.isfinite(S):
            self._day_code = "MISSING_DATA"
            return "spot/FX unavailable", None
        if eff / B >= a.maximum_effective_coverage - 1e-12:
            return "effective coverage at or above maximum", None
        tgt = nt.accumulation_target(B, eff, a.minimum_effective_coverage, a.maximum_effective_coverage,
                                     a.maturity_months)
        res = self._size_long(date, S, X, B, gl, tgt.target_purchase, premium_spend, trade_ok, d_exec)
        if res[1] is not None:
            res[1].update(target=tgt, target_notional=tgt.target_purchase, monthly_eligible=True)
        return res

    def _size_long(self, date, S, X, B, gl, target, premium_spend, trade_ok, d_exec):
        """Apply gross-long limit, pricing, contract rounding and the rolling premium budget."""
        cfg, mult = self.cfg, self.mult
        a, r = cfg.accumulation, cfg.risk_limits
        limited_by = []
        if r.maximum_gross_long_coverage is not None:
            room = r.maximum_gross_long_coverage * B - gl
            if room < target:
                target = max(room, 0.0)
                limited_by.append("gross_long_coverage")
        K = S * a.long_put_moneyness
        expiry = add_months_weekday(d_exec, a.maturity_months)
        q = self.pricer.quote_puts(date, [K], expiry)
        if q.status[0] not in trade_ok or not np.isfinite(q.mid[0]) or q.mid[0] <= 0:
            self._day_code = "MISSING_DATA"
            return f"long put pricing {q.status[0]}", None
        qty = nt.contracts_for_notional(target, K, mult, X, cfg.execution.allow_fractional_contracts)
        if r.maximum_rolling_12m_premium_expenditure is not None:
            cutoff = date - pd.Timedelta(days=365)
            spent = sum(v for d, v in premium_spend if d > cutoff)
            ask = float(self.costs.ask(q.mid[0])) + self.costs.commission_points(mult)
            per_contract_base = ask * mult * X * (1 + self.costs.fx_conversion_cost_bps / 1e4 * (not self.costs.is_research))
            room = r.maximum_rolling_12m_premium_expenditure * B - spent
            max_q = max(room, 0.0) / per_contract_base
            if not cfg.execution.allow_fractional_contracts:
                max_q = float(np.floor(max_q + 1e-9))
            if max_q < qty:
                qty = max_q
                limited_by.append("rolling_12m_premium")
        if qty <= 0:
            self._day_code = "RISK_LIMITS" if limited_by else "ROUNDING"
            return "zero quantity after limits/rounding" + (f" ({', '.join(limited_by)})" if limited_by else ""), None
        return "ok", {"quote": q, "strike": K, "quantity": qty, "expiry": expiry,
                      "limited_by": ",".join(limited_by)}

    def _plan_long_v11(self, date, S, V, X, B, eff, gl, premium_spend, purchase_months, trade_ok, *, exec_date):
        """V1.1 sizing: structural replenishment (any VIX) + opportunistic monthly accumulation.

        At signal ``exec_date`` is the scheduled execution date; at execution it equals ``date``
        and every input (VIX, month usage, coverage, limits) is re-evaluated.
        """
        a = self.cfg.accumulation
        if not np.isfinite(B) or B <= 0:
            self._day_code = "MISSING_DATA"
            return "sizing basis unavailable", None
        if not np.isfinite(X) or not np.isfinite(S):
            self._day_code = "MISSING_DATA"
            return "spot/FX unavailable", None
        month_free = (exec_date.year, exec_date.month) not in purchase_months
        vix_ok = (not a.vix_timing_enabled) or (np.isfinite(V) and V <= a.max_entry_vix)
        eligible = bool(month_free and vix_ok)
        sz = nt.structural_opportunistic_target(B, eff, a.minimum_effective_coverage, a.maximum_effective_coverage,
                                                a.maturity_months, eligible)
        tol = a.structural_minimum_trade_coverage * B
        if not eligible and sz.structural < tol - 1e-9:
            if sz.structural > 0:
                self._day_code = "ROUNDING"
            return ("structural deficit below tolerance" if sz.structural > 0 else
                    "no structural deficit and not monthly eligible"), None
        if sz.total <= 0:
            return "no structural deficit and no opportunistic capacity", None
        reason, plan = self._size_long(date, S, X, B, gl, sz.total, premium_spend, trade_ok, exec_date)
        if plan is None:
            return reason, None
        executed = nt.strike_notional(plan["quantity"], self.mult, plan["strike"], X)
        struct_exec = min(sz.structural, executed)  # limits reduce the opportunistic component first
        opp_exec = max(executed - struct_exec, 0.0) if sz.opportunistic > 0 else 0.0
        plan.update(sizing=sz, target_notional=sz.total, structural=struct_exec, opportunistic=opp_exec,
                    monthly_eligible=eligible, category=nt.purchase_category(struct_exec, opp_exec))
        return reason, plan

    def _try_short(self, tr, date, i, S, V, X, trade_ok):
        m = self.cfg.monetization
        if not np.isfinite(V):
            return {"ok": False, "reason": "VIX unavailable at execution"}
        if not np.isfinite(X):
            return {"ok": False, "reason": "FX unavailable at execution"}
        ri, reg = nt.select_regime(V, m.regimes)
        if reg is None:
            return {"ok": False, "reason": f"VIX {V:.2f} below first regime at execution"}
        if date >= tr.expiry_date:
            return {"ok": False, "reason": "expired"}
        if m.minimum_remaining_maturity_days is not None and (tr.expiry_date - date).days < m.minimum_remaining_maturity_days:
            return {"ok": False, "reason": "remaining maturity below minimum"}
        hold = int(m.minimum_long_holding_period_trading_days)
        if hold > 0 and tr.entry_index is not None and i - tr.entry_index < hold:
            return {"ok": False, "reason": "minimum long holding period not reached at execution"}
        if m.require_new_vix_regime_event_after_entry and not tr.regime_event_after_entry:
            return {"ok": False, "reason": "no new upward VIX regime crossing since long entry"}
        target = nt.recovery_target(m.premium_recovery_target, tr.entry_execution_date, tr.expiry_date, date)
        kmax = tr.long_strike * (1 - reg.minimum_strike_discount)
        floor = self.pricer.reliable_strike_floor(date, tr.expiry_date)
        floor = max(floor, 0.0) if np.isfinite(floor) else kmax
        strikes = self.pricer.candidate_strikes(date, tr.expiry_date, kmax, floor, m.strike_grid_step_points)
        if len(strikes) == 0:
            strikes = np.array([kmax])
        q = self.pricer.quote_puts(date, strikes, tr.expiry_date)
        net = self.costs.bid(q.mid) - self.costs.commission_points(self.mult)
        opt = nt.optimize_short_strike(kmax, strikes, net, q.status, tr.all_in_long_premium_points(),
                                       target, m.optimize_short_strike,
                                       regime_strike_statuses=trade_ok,
                                       require_target=m.recovery_execution_policy == "minimum_recovery_hurdle")
        if not opt.ok:
            return {"ok": False, "reason": opt.reason}
        j = int(np.where(strikes == opt.strike)[0][0])
        return {"ok": True, "strike": float(opt.strike), "mid": float(q.mid[j]), "bid": float(self.costs.bid(q.mid[j])),
                "regime": ri, "discount": reg.minimum_strike_discount, "optimized": opt.optimized,
                "reason": opt.reason, "candidates": opt.candidates_evaluated, "status": str(q.status[j]),
                "quote": q, "index": j, "target_recovery": target}

    def _simultaneous_short(self, tr, date, i, S, V, X, o, marks, last_mark, book, log_event):
        """Benchmark 'static put spread at entry': sell the short leg in the same execution."""
        a = self.cfg.accumulation
        k = tr.long_strike * (1 - a.simultaneous_short_discount)
        q = self.pricer.quote_puts(date, [k], tr.expiry_date)
        if q.status[0] not in self._trading_statuses() or not np.isfinite(q.mid[0]):
            log_event(date, "SIMULTANEOUS_SHORT_SKIPPED", tr.tranche_id, reason=f"pricing {q.status[0]}")
            return
        mid = float(q.mid[0])
        bid = float(self.costs.bid(mid))
        comm = self.costs.commission_points(self.mult)
        if bid - comm <= 0:
            log_event(date, "SIMULTANEOUS_SHORT_SKIPPED", tr.tranche_id, reason="no positive net premium")
            return
        qy = tr.long_quantity
        usd = (bid - comm) * qy * self.mult
        base_cash = usd * X - self.costs.fx_cost(usd * X)
        cost_usd = ((mid - bid) + comm) * qy * self.mult
        tr.short_entry_signal_date = o.signal_date
        tr.open_short(date=date, strike=k, quantity=qy, premium=bid, mid=mid, cost_usd=cost_usd, fx=X,
                      cash_base=base_cash, vix=V, regime=None, regime_discount=a.simultaneous_short_discount,
                      net_premium_points=bid - comm, optimized=False)
        book(date, o.signal_date, tr, "SELL_SHORT_PUT", "short", k, qy, mid, bid, usd, X, cost_usd, base_cash,
             vix=V, regime=None, premium_recovery_ratio=tr.premium_recovery_ratio, optimization="static put spread at entry")
        last_mark[(tr.tranche_id, "short")] = (mid, i)
        marks[(tr.tranche_id, "short")] = (mid, q, 0, str(q.status[0]))

    def _liquidate_all(self, date, tranches, marks, X, book, log_event):
        for tr in tranches.values():
            if not tr.is_active:
                continue
            lp = marks.get((tr.tranche_id, "long"), (np.nan,))[0]
            sp = marks.get((tr.tranche_id, "short"), (0.0,))[0] if tr.has_short else 0.0
            lb = float(self.costs.bid(lp))
            sa = float(self.costs.ask(sp)) if tr.has_short else 0.0
            comm = self.costs.commission_points(self.mult) * (2 if tr.has_short else 1)
            pts = lb - sa - comm
            usd = pts * tr.long_quantity * self.mult
            base_cash = usd * X - self.costs.fx_cost(usd * X)
            book(date, None, tr, "END_OF_BACKTEST_LIQUIDATION", "both" if tr.has_short else "long", tr.long_strike,
                 tr.long_quantity, lp - sp, pts, usd, X, ((lp - lb) + (sa - sp) + comm) * tr.long_quantity * self.mult,
                 base_cash)
            if tr.position_status == ps.OPEN_PUT_SPREAD:
                tr.transition(ps.PENDING_EXIT, date)
            if tr.position_status in (ps.OPEN_LONG_PUT, ps.PENDING_SHORT_ENTRY):
                # outright long puts are only closed by the end-of-backtest accounting liquidation
                tr.position_status_history.append((str(date), tr.position_status, ps.PENDING_EXIT))
                tr.position_status = ps.PENDING_EXIT
            tr.close(date=date, state=ps.CLOSED_EARLY, reason="end_of_backtest_liquidation", cash_base=base_cash)

    def _is_scenario_date(self, cal, i) -> bool:
        f = self.cfg.analysis.scenario_frequency
        if f == "daily":
            return True
        if i == len(cal) - 1:
            return True
        nxt = cal[i + 1]
        if f == "weekly":
            return nxt.isocalendar()[1] != cal[i].isocalendar()[1]
        return nxt.month != cal[i].month

    def _scenario(self, date, act, S, X, N):
        """Instantaneous SPX shocks, sticky-moneyness vols (+ optional parallel vol shift)."""
        rows = []
        shift = self.cfg.analysis.scenario_vol_shift_points / 100.0
        base_val = sum(t.current_spread_value for t in act)
        for s in self.cfg.analysis.scenario_shocks:
            total = 0.0
            flags = set()
            for t in act:
                for K, qty, sign in ((t.long_strike, t.long_quantity, 1.0), (t.short_strike, t.short_quantity, -1.0)):
                    if not qty:
                        continue
                    # sticky moneyness: P(S(1+s), K) = (1+s) * P(S, K/(1+s))
                    k_eq = K / (1 + s)
                    q = self.pricer.quote_puts(date, [k_eq], t.expiry_date)
                    vol = q.vol[0]
                    if q.status[0] not in vs.USABLE_FOR_MARKING or not np.isfinite(vol):
                        surf = getattr(self.pricer, "surface", None)
                        vol = np.nan
                        if surf is not None:
                            sf = surf(date)
                            if sf.smiles:
                                lo = sf.reliable_spot_moneyness_floor(q.tau)
                                if np.isfinite(lo):
                                    qq = self.pricer.quote_puts(date, [max(min(k_eq, S * 1.5), lo * S)], t.expiry_date)
                                    vol = qq.vol[0]
                        flags.add("scenario_wing_vol_clamped")
                    if not np.isfinite(vol):
                        px = max(k_eq - q.forward, 0.0) * q.discount_factor
                        flags.add("scenario_intrinsic_only")
                    else:
                        px = float(vs.black76_put(q.forward, k_eq, q.discount_factor, max(vol + shift, 1e-4), q.tau))
                    total += sign * (1 + s) * px * qty * self.mult * X
            rows.append({"date": date, "shock": s, "overlay_value_shocked": total,
                         "overlay_pnl": total - base_val, "original_nav": N,
                         "overlay_pnl_pct_nav": (total - base_val) / N if N else np.nan,
                         "flags": ",".join(sorted(flags))})
        return rows

    def _quality(self, df: pd.DataFrame) -> dict:
        if df.empty:
            return {"status": "NO_DATA"}
        st = df["pricing_status"].value_counts().to_dict()
        flags = df["flags"].str.split(",").explode()
        flags = flags[flags != ""].value_counts().to_dict()
        degraded = st.get(vs.INVALID, 0) + st.get(vs.STALE_MARK, 0) + st.get(vs.MISSING_DATA, 0)
        status = "VALID"
        if degraded or flags.get("RECONCILIATION_BREAK"):
            status = "DEGRADED"
        if flags.get("RECONCILIATION_BREAK"):
            status = "RECONCILIATION_FAILED"
        return {"status": status, "pricing_status_days": st, "flag_days": flags,
                "invalid_dates": [str(d.date()) for d in df.index[df["pricing_status"] == vs.INVALID]][:200],
                "max_abs_reconciliation_error": float(df["reconciliation_error"].abs().max())}


def run_backtest(cfg: StrategyConfig, md: MarketData, portfolio: PortfolioInputs, pricer=None, progress=None) -> BacktestResult:
    return OverlayBacktest(cfg, md, portfolio, pricer).run(progress)
