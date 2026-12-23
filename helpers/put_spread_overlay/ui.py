"""Streamlit GUI for the Dynamic Put Spread Portfolio Overlay.

Entry point: ``render_overlay_tab()``. The page reuses the portfolio historical
analysis produced by the Pre-trade check page (``st.session_state["pre_trade_portfolio_data"]``),
a user-supplied NAV CSV, or cached SPX/NDX price-index closes. Bloomberg is only contacted when the user presses
the explicit "Download / update" button; backtests read the local cache only,
so parameter changes never trigger Bloomberg requests.
"""

from __future__ import annotations

import datetime as dt
import io
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import analytics as an
from . import batch
from .. import runtime
from . import bloomberg as bbg
from . import diagnostics as dg
from .benchmarks import BENCHMARKS, run_benchmarks
from .config import (
    RECOVERY_EXECUTION_POLICIES, RECOVERY_TARGET_MODES,
    COST_MODES, END_OF_BACKTEST_MODES, NOTIONAL_OFFSET_METHODS, RATE_SOURCES, SIZING_BASES,
    ConfigValidationError, StrategyConfig, delete_named_config, list_named_configs,
    load_named_config, save_named_config,
)
from .engine import config_hash, run_backtest
from .market_data import (
    DEFAULT_DB_PATH,
    CASH_RATE_TICKERS, DEFAULT_DB_PATH, EARLIEST_SURFACE_DATE, MarketDataCache, SeriesSpec, cache_completeness,
    last_completed_session, load_market_data, series_catalog, update_cache,
)
from .portfolio_integration import build_portfolio_inputs, index_cumulative_returns
from .pricing import SurfacePricingEngine

K = "pso_"  # session-state key prefix
BASE_CURRENCIES = ("CHF", "USD", "EUR", "GBP")
NDX_REFERENCE = SeriesSpec("NDX_SPOT", "NDX Index", "PX_LAST", (), "index points", "reference")
SIZING_LABELS = {
    "portfolio_nav": "Portfolio NAV",
    "gross_equity_exposure": "Gross equity exposure",
    "beta_adjusted_equity_exposure": "SPX beta-adjusted equity exposure",
}
SYNTHETIC_BANNER = (
    "**Synthetic backtest.** Options are priced with Black-76 on historical Bloomberg SPX implied-volatility "
    "surfaces (theoretical strikes, close-based synthetic settlement). Results are not executable listed-option "
    "fills. Effective hedge coverage is an inventory allocation metric, not a measure of economic protection."
)


# ----------------------------------------------------------------------
# helpers
def _ss(name, default=None):
    return st.session_state.get(K + name, default)


def _set(name, value):
    st.session_state[K + name] = value


@st.cache_resource(show_spinner=False)
def _cache_at(path: str) -> MarketDataCache:
    return MarketDataCache(path)


def _cache() -> MarketDataCache:
    # Stored mode: shared read-only dataset file, or an empty per-session file when the dataset has none.
    return _cache_at(runtime.overlay_db_path(DEFAULT_DB_PATH))


def _cache_version(cache: MarketDataCache) -> int:
    log = cache.fetch_log(1)
    return int(log["id"].iloc[0]) if len(log) else 0


def _pct(x, digits=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{digits}%}"


def _dpct(x, digits=1):
    """Metric delta (None hides the arrow when unavailable)."""
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:+.{digits}%}"


def _num(x, digits=0):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{digits}f}"


def _dl_csv(df: pd.DataFrame, label: str, fname: str, key: str):
    st.download_button(label, df.to_csv().encode("utf-8"), file_name=fname, mime="text/csv", key=K + key)


def _excel(frames: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in frames.items():
            if df is None or df.empty:
                continue
            out = df.copy()
            for c in out.columns:  # Excel does not support tz-aware datetimes / objects nicely
                if out[c].dtype == object:
                    out[c] = out[c].astype(str)
            out.to_excel(xw, sheet_name=name[:31])
    return buf.getvalue()


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp, dt.date)):
        return o.isoformat()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


# ----------------------------------------------------------------------
# 1. portfolio source
def _portfolio_source(index: str | None) -> dict | None:
    if index:
        st.caption("The index NAV tracks price returns (excluding dividends), converted to the chosen base currency. "
                   "The overlay still uses SPX options and VIX.")
        nav0 = st.number_input("Initial index NAV (base currency)", min_value=1.0, value=100_000_000.0,
                               step=1_000_000.0, format="%.0f", key=K + "nav0_index")
        return {"index": index, "initial_nav": nav0, "positions": None, "flows": None,
                "description": f"{index} price index"}
    options = ["Pre-trade check analysis", "Upload NAV CSV"]
    src = st.radio("Portfolio source", options, horizontal=True, key=K + "src")
    if src == options[0]:
        data = st.session_state.get("pre_trade_portfolio_data")
        if not data:
            st.info("No portfolio analysis in this session. Run **Analytics → Pre-trade check** first (use a long history, "
                    "e.g. from 2005, for meaningful overlay results) or upload a NAV CSV.")
            return None
        scopes = ["current"] + (["new"] if data.get("new", {}).get("status") == "success" else [])
        scope = st.radio("Portfolio scope", scopes, horizontal=True, key=K + "scope",
                         format_func=lambda s: {"current": "Current portfolio", "new": "Portfolio after trades"}[s])
        part = data[scope]
        cr = part.get("metrics", {}).get("cumulative_returns")
        pos = part.get("positions")
        if cr is None or len(cr) == 0:
            st.error("The selected analysis has no cumulative return series.")
            return None
        default_nav = 100_000_000.0
        if pos is not None and "ExpoCHF" in getattr(pos, "columns", []):
            tot = pd.to_numeric(pos["ExpoCHF"], errors="coerce").sum()
            if np.isfinite(tot) and tot > 0:
                default_nav = float(tot)
        nav0 = st.number_input("Initial portfolio NAV (base currency)", min_value=1.0, value=default_nav,
                               step=1_000_000.0, format="%.0f", key=K + "nav0_pt",
                               help="Defaults to the current total exposure of the positions (ExpoCHF).")
        idx = pd.to_datetime(pd.Series(cr).index)
        return {"cumulative_returns": pd.Series(cr, dtype=float), "positions": pos, "initial_nav": nav0,
                "description": f"Pre-trade check — {scope} portfolio", "start": idx.min().date(),
                "end": idx.max().date(), "flows": None}
    up = st.file_uploader("CSV with columns `date`, `nav` and optional `external_flow`", type=["csv"], key=K + "upl")
    if up is None:
        return None
    try:
        df = pd.read_csv(up)
        df.columns = [c.strip().lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        nav = pd.to_numeric(df["nav"], errors="coerce").dropna()
    except Exception as exc:  # user input, show the problem
        st.error(f"Could not read CSV: {exc}")
        return None
    if nav.empty or (nav <= 0).any():
        st.error("NAV column must be strictly positive.")
        return None
    flows = pd.to_numeric(df["external_flow"], errors="coerce").fillna(0.0) if "external_flow" in df else None
    return {"cumulative_returns": nav / nav.iloc[0] - 1.0, "positions": None, "initial_nav": float(nav.iloc[0]),
            "description": f"Uploaded NAV ({up.name})", "start": nav.index.min().date(),
            "end": nav.index.max().date(), "flows": flows}


# ----------------------------------------------------------------------
# 2. configuration form
def _config_form() -> StrategyConfig:
    st.subheader("2 · Strategy configuration")
    cfg: StrategyConfig = _ss("cfg") or StrategyConfig()

    with st.expander("Saved configurations", expanded=False):
        names = list_named_configs()
        c1, c2 = st.columns(2)
        with c1:
            sel = st.selectbox("Load / delete", ["—"] + names, key=K + "load_sel")
            b1, b2 = st.columns(2)
            if b1.button("Load", disabled=sel == "—", key=K + "load_btn", width="stretch"):
                try:
                    _set("cfg", load_named_config(sel))
                    _set("form_errors", [])
                    _bump_form()
                    st.rerun()
                except (ConfigValidationError, ValueError, OSError) as exc:
                    st.error(str(exc))
            if b2.button("Delete", disabled=sel == "—", key=K + "del_btn", width="stretch"):
                delete_named_config(sel)
                st.rerun()
        with c2:
            nm = st.text_input("Save current configuration as", key=K + "save_name")
            if st.button("Save", disabled=not nm, key=K + "save_btn", width="stretch"):
                try:
                    path = save_named_config(cfg, nm)
                    st.success(f"Saved to {path}")
                except ConfigValidationError as exc:
                    st.error("Only valid configurations can be saved:\n- " + "\n- ".join(exc.errors))
                except ValueError as exc:
                    st.error(str(exc))
        b1, b2 = st.columns(2)
        if b1.button("Reset to defaults", key=K + "reset"):
            _set("cfg", StrategyConfig())
            _set("form_errors", [])
            _bump_form()
            st.rerun()
        if b2.button("Reset to legacy V1 rules", key=K + "reset_v1",
                     help="V1.1 schema with V1 behaviour: VIX-gated minimum coverage, no holding period, "
                          "no regime-event restriction, fixed 100% recovery, optimisation-only policy."):
            _set("cfg", StrategyConfig.legacy_v1())
            _set("form_errors", [])
            _bump_form()
            st.rerun()

    a, m, x, r = cfg.accumulation, cfg.monetization, cfg.exit, cfg.risk_limits
    c, ex, p, al = cfg.cash_management, cfg.execution, cfg.pricing, cfg.analysis
    ver = _ss("cfg_ver", 0)  # bump to rebuild widgets after load/reset
    fk = f"{K}f{ver}_"
    with st.form(fk + "form", border=True):
        enabled = st.toggle("Enable put spread overlay", value=cfg.enabled, key=fk + "enabled",
                            help="Disabled by default. When disabled the original analysis is unchanged.")
        t_acc, t_mon, t_exit, t_cash, t_exec, t_price, t_an = st.tabs(
            ["Accumulation", "Monetisation", "Exit & limits", "Cash", "Execution & costs", "Pricing", "Analysis"])
        with t_acc:
            c1, c2, c3 = st.columns(3)
            underlying = c1.text_input("Underlying", cfg.underlying, key=fk + "und")
            mult = c2.number_input("Contract multiplier", value=float(cfg.contract_multiplier), key=fk + "mult")
            sizing = c3.selectbox("Sizing basis", SIZING_BASES, index=SIZING_BASES.index(a.sizing_basis)
                                  if a.sizing_basis in SIZING_BASES else 0,
                                  format_func=SIZING_LABELS.get, key=fk + "sizing")
            c1, c2, c3 = st.columns(3)
            mny = c1.number_input("Long put moneyness (% of spot)", value=a.long_put_moneyness * 100, step=1.0,
                                  key=fk + "mny")
            mat = c2.number_input("Maturity (months)", value=int(a.maturity_months), step=1, key=fk + "mat")
            vix_on = c3.checkbox("VIX entry timing", value=a.vix_timing_enabled, key=fk + "vixon")
            c1, c2, c3 = st.columns(3)
            max_vix = c1.number_input("Maximum entry VIX", value=float(a.max_entry_vix), step=0.5, key=fk + "maxvix")
            cmin = c2.number_input("Minimum effective coverage (%)", value=a.minimum_effective_coverage * 100,
                                   step=1.0, key=fk + "cmin")
            cmax = c3.number_input("Maximum effective coverage (%)", value=a.maximum_effective_coverage * 100,
                                   step=1.0, key=fk + "cmax")
            c1, c2 = st.columns(2)
            ovr = c1.checkbox("Mandatory minimum coverage (structural replenishment)", value=a.minimum_coverage_override,
                              key=fk + "ovr",
                              help="V1.1: restore minimum effective coverage daily regardless of VIX and of the "
                                   "monthly purchase restriction. Disable to reproduce V1 (VIX-gated minimum).")
            stol = c2.number_input("Structural minimum trade size (% of sizing basis)",
                                   value=a.structural_minimum_trade_coverage * 100, step=0.1, format="%.2f",
                                   key=fk + "stol",
                                   help="Deficits below this size are not traded (avoids dust trades from NAV/FX drift).")
            st.caption("Monthly target = max coverage × sizing basis / maturity. Opportunistic monthly purchases "
                       "require VIX ≤ maximum entry VIX. With mandatory minimum coverage, deficits below the minimum "
                       "are replenished daily at any VIX level without consuming the monthly allocation.")
        with t_mon:
            mon_on = st.checkbox("Monetisation enabled", value=m.enabled, key=fk + "monon")
            reg_df = pd.DataFrame([{"min_vix": g.min_vix, "minimum_strike_discount_pct": g.minimum_strike_discount * 100}
                                   for g in m.regimes])
            reg_ed = st.data_editor(reg_df, num_rows="dynamic", key=fk + "regimes", width="stretch",
                                    column_config={
                                        "min_vix": st.column_config.NumberColumn("VIX ≥", format="%.2f"),
                                        "minimum_strike_discount_pct": st.column_config.NumberColumn(
                                            "Min. short strike discount (%)", format="%.2f")})
            c1, c2, c3 = st.columns(3)
            opt = c1.checkbox("Optimise short strike", value=m.optimize_short_strike, key=fk + "opt")
            min_disc = c2.number_input("Minimum allowed strike discount (%)", value=m.minimum_allowed_strike_discount * 100,
                                       step=0.5, key=fk + "mindisc")
            grid = c3.number_input("Strike grid step (index points)", value=float(m.strike_grid_step_points),
                                   step=1.0, key=fk + "grid")
            rt = m.premium_recovery_target
            st.markdown("**Premium recovery target**")
            c1, c2, c3, c4 = st.columns(4)
            rmode = c1.selectbox("Mode", RECOVERY_TARGET_MODES, index=RECOVERY_TARGET_MODES.index(rt.mode),
                                 key=fk + "rmode", help="fixed = constant initial target; time_decay = decays with "
                                                        "the fraction of the hedge life consumed.")
            tgt = c2.number_input("Initial recovery (%)", value=rt.initial_recovery * 100, step=5.0, key=fk + "tgt")
            rmin = c3.number_input("Minimum recovery at expiry (%)", value=rt.minimum_recovery * 100, step=5.0,
                                   key=fk + "rmin")
            rexp = c4.number_input("Decay exponent", value=float(rt.decay_exponent), step=0.25, key=fk + "rexp",
                                   help="0 = fixed, 1 = linear, >1 faster initial decay, <1 slower initial decay.")
            st.caption("target = minimum + (initial − minimum) × remaining_fraction^exponent, remaining_fraction = "
                       "(expiry − valuation) / (expiry − entry). Floor and exponent are research parameters.")
            c1, c2, c3 = st.columns(3)
            pol = c1.selectbox("Recovery execution policy", RECOVERY_EXECUTION_POLICIES,
                               index=RECOVERY_EXECUTION_POLICIES.index(m.recovery_execution_policy), key=fk + "pol",
                               help="optimization_only: sell at the regime strike if the target is not achievable. "
                                    "minimum_recovery_hurdle: retain the outright long put and reassess daily.")
            hold = c2.number_input("Minimum long holding period (trading days)",
                                   value=int(m.minimum_long_holding_period_trading_days), step=1, key=fk + "hold")
            rev = c3.checkbox("Require new upward VIX regime crossing after entry",
                              value=m.require_new_vix_regime_event_after_entry, key=fk + "rev")
            c1, c2, c3 = st.columns(3)
            cap = c2.number_input("Premium recovery offset cap (%)", value=m.premium_recovery_offset_cap * 100,
                                  step=5.0, key=fk + "cap")
            sqr = c3.number_input("Short quantity ratio (%)", value=m.short_quantity_ratio * 100, step=5.0,
                                  key=fk + "sqr", help="Must be 100% in V1.")
            mrm_on = st.checkbox("Require minimum remaining maturity", value=m.minimum_remaining_maturity_days is not None,
                                 key=fk + "mrmon")
            mrm = st.number_input("Minimum remaining maturity (calendar days)",
                                  value=int(m.minimum_remaining_maturity_days or 30), step=1, key=fk + "mrm")
        with t_exit:
            c1, c2 = st.columns(2)
            ee = c1.checkbox("Early exit of matched spreads", value=x.early_exit_enabled, key=fk + "ee")
            eer = c2.number_input("Early exit at liquidation value ≥ (% of max payoff)",
                                  value=x.early_exit_spread_value_ratio * 100, step=1.0, key=fk + "eer")
            st.caption("Outright long puts are held to maturity. Spreads are closed at maturity or when the "
                       "executable liquidation value reaches the threshold.")
            c1, c2 = st.columns(2)
            gl_on = c1.checkbox("Gross long coverage limit", value=r.maximum_gross_long_coverage is not None, key=fk + "glon")
            gl = c1.number_input("Maximum gross long coverage (%)", value=(r.maximum_gross_long_coverage or 1.5) * 100,
                                 step=5.0, key=fk + "gl")
            pe_on = c2.checkbox("Rolling 12m premium budget", value=r.maximum_rolling_12m_premium_expenditure is not None,
                                key=fk + "peon")
            pe = c2.number_input("Max rolling 12m long premium paid (% of sizing basis)",
                                 value=(r.maximum_rolling_12m_premium_expenditure or 0.01) * 100, step=0.1,
                                 format="%.2f", key=fk + "pe")
            inv = st.selectbox("Effective notional method", NOTIONAL_OFFSET_METHODS,
                               index=NOTIONAL_OFFSET_METHODS.index(cfg.inventory.notional_offset_method), key=fk + "inv",
                               help="premium_adjusted = Long − Short × capped recovery (V1 rule).")
        with t_cash:
            c1, c2 = st.columns(2)
            acc_pos = c1.checkbox("Accrue interest on positive cash", value=c.accrue_positive_cash_interest, key=fk + "accp")
            acc_neg = c2.checkbox("Charge funding on negative cash", value=c.accrue_negative_cash_funding, key=fk + "accn")
            c1, c2, c3 = st.columns(3)
            rsrc = c1.selectbox("Rate source", RATE_SOURCES, index=RATE_SOURCES.index(c.rate_source), key=fk + "rsrc",
                                help="bloomberg = cached overnight rate of the base currency; fixed = assumption below.")
            frate = c2.number_input("Fixed annual rate (%)", value=c.fixed_annual_rate * 100, step=0.25, key=fk + "frate")
            dcb = c3.selectbox("Day count basis", (360, 365), index=(360, 365).index(c.day_count_basis), key=fk + "dcb")
            c1, c2 = st.columns(2)
            dsp = c1.number_input("Deposit spread (%)", value=c.deposit_spread * 100, step=0.05, key=fk + "dsp")
            fsp = c2.number_input("Funding spread (%)", value=c.funding_spread * 100, step=0.05, key=fk + "fsp")
            st.caption("All overlay cash flows accumulate in a separate base-currency account. Nothing is reinvested "
                       "in the portfolio or used to repay Lombard debt.")
        with t_exec:
            c1, c2, c3 = st.columns(3)
            lag = c1.number_input("Execution lag (trading sessions)", value=int(ex.execution_lag_trading_days), step=1,
                                  key=fk + "lag")
            frac = c2.checkbox("Fractional contracts", value=ex.allow_fractional_contracts, key=fk + "frac")
            cm = c3.selectbox("Cost mode", COST_MODES, index=COST_MODES.index(ex.cost_mode), key=fk + "cm",
                              help="research = zero costs, trades at mid.")
            c1, c2, c3, c4 = st.columns(4)
            hs = c1.number_input("Half spread (% of mid)", value=ex.half_spread_pct_of_mid * 100, step=0.5, key=fk + "hs")
            mhs = c2.number_input("Min half spread (points)", value=float(ex.min_half_spread_points), step=0.05,
                                  key=fk + "mhs")
            com = c3.number_input("Commission / contract (USD)", value=float(ex.commission_per_contract_usd), step=0.1,
                                  key=fk + "com")
            fxc = c4.number_input("FX conversion cost (bp)", value=float(ex.fx_conversion_cost_bps), step=1.0, key=fk + "fxc")
        with t_price:
            c1, c2, c3 = st.columns(3)
            band = c1.number_input("Controlled extrapolation band (moneyness %)",
                                   value=p.controlled_extrapolation_moneyness_band * 100, step=0.5, key=fk + "band")
            ext_trade = c2.checkbox("Allow trading on controlled extrapolation",
                                    value=p.allow_controlled_extrapolation_for_trading, key=fk + "exttr")
            unctrl = c3.checkbox("Allow uncontrolled extrapolation", value=p.allow_uncontrolled_extrapolation,
                                 key=fk + "unctrl", help="Prohibited in V1 — validation rejects it.")
            c1, c2, c3 = st.columns(3)
            mst = c1.number_input("Max stale surface (trading days)", value=int(p.max_stale_trading_days), step=1,
                                  key=fk + "mst")
            msm = c2.number_input("Max stale mark (trading days)", value=int(p.max_stale_mark_trading_days), step=1,
                                  key=fk + "msm")
            itm = c3.number_input("Deep-ITM vol sensitivity tolerance (%)", value=p.itm_vol_sensitivity_tolerance * 100,
                                  step=0.5, key=fk + "itm")
            c1, c2 = st.columns(2)
            vmin = c1.number_input("Min vol (%)", value=p.min_vol * 100, step=0.5, key=fk + "vmin")
            vmax = c2.number_input("Max vol (%)", value=p.max_vol * 100, step=10.0, key=fk + "vmax")
        with t_an:
            shocks = st.text_input("Scenario SPX shocks (%; comma separated)",
                                   ", ".join(f"{s * 100:g}" for s in al.scenario_shocks), key=fk + "shocks")
            c1, c2, c3 = st.columns(3)
            vshift = c1.number_input("Scenario vol shift (vol points)", value=float(al.scenario_vol_shift_points),
                                     step=1.0, key=fk + "vshift")
            sfreq = c2.selectbox("Scenario frequency", ("daily", "weekly", "monthly"),
                                 index=("daily", "weekly", "monthly").index(al.scenario_frequency), key=fk + "sfreq")
            eob = c3.selectbox("End of backtest", END_OF_BACKTEST_MODES,
                               index=END_OF_BACKTEST_MODES.index(al.end_of_backtest), key=fk + "eob")
            c1, c2 = st.columns(2)
            bw = c1.number_input("Beta window (days)", value=int(al.beta_window_days), step=21, key=fk + "bw")
            bmo = c2.number_input("Beta minimum observations", value=int(al.beta_min_observations), step=21, key=fk + "bmo")
        submitted = st.form_submit_button("Apply configuration", type="primary")

    if submitted:
        errors: list[str] = []
        try:
            shock_list = [float(s) / 100 for s in shocks.replace(";", ",").split(",") if s.strip()]
        except ValueError:
            shock_list, errors = [], ["Scenario shocks must be numbers"]
        regimes = [{"min_vix": float(rw["min_vix"]), "minimum_strike_discount": float(rw["minimum_strike_discount_pct"]) / 100}
                   for _, rw in reg_ed.dropna(how="all").iterrows()
                   if pd.notna(rw["min_vix"]) and pd.notna(rw["minimum_strike_discount_pct"])]
        d = cfg.to_dict()["strategy"]
        d.update(enabled=bool(enabled), underlying=underlying, contract_multiplier=float(mult))
        d["accumulation"].update(long_put_moneyness=mny / 100, maturity_months=int(mat), vix_timing_enabled=vix_on,
                                 max_entry_vix=float(max_vix), minimum_effective_coverage=cmin / 100,
                                 maximum_effective_coverage=cmax / 100, sizing_basis=sizing,
                                 minimum_coverage_override=ovr, structural_minimum_trade_coverage=stol / 100)
        d["monetization"].update(enabled=mon_on, regimes=regimes, optimize_short_strike=opt,
                                 minimum_allowed_strike_discount=min_disc / 100, strike_grid_step_points=float(grid),
                                 premium_recovery_target={"mode": rmode, "initial_recovery": tgt / 100,
                                                          "minimum_recovery": rmin / 100,
                                                          "decay_exponent": float(rexp)},
                                 recovery_execution_policy=pol,
                                 minimum_long_holding_period_trading_days=int(hold),
                                 require_new_vix_regime_event_after_entry=rev,
                                 premium_recovery_offset_cap=cap / 100,
                                 short_quantity_ratio=sqr / 100,
                                 minimum_remaining_maturity_days=int(mrm) if mrm_on else None)
        d["exit"].update(early_exit_enabled=ee, early_exit_spread_value_ratio=eer / 100)
        d["risk_limits"].update(maximum_gross_long_coverage=gl / 100 if gl_on else None,
                                maximum_rolling_12m_premium_expenditure=pe / 100 if pe_on else None)
        d["inventory"].update(notional_offset_method=inv)
        d["cash_management"].update(accrue_positive_cash_interest=acc_pos, accrue_negative_cash_funding=acc_neg,
                                    rate_source=rsrc, fixed_annual_rate=frate / 100, day_count_basis=int(dcb),
                                    deposit_spread=dsp / 100, funding_spread=fsp / 100)
        d["execution"].update(execution_lag_trading_days=int(lag), allow_fractional_contracts=frac, cost_mode=cm,
                              half_spread_pct_of_mid=hs / 100, min_half_spread_points=float(mhs),
                              commission_per_contract_usd=float(com), fx_conversion_cost_bps=float(fxc))
        d["pricing"].update(controlled_extrapolation_moneyness_band=band / 100,
                            allow_controlled_extrapolation_for_trading=ext_trade,
                            allow_uncontrolled_extrapolation=unctrl, max_stale_trading_days=int(mst),
                            max_stale_mark_trading_days=int(msm), itm_vol_sensitivity_tolerance=itm / 100,
                            min_vol=vmin / 100, max_vol=vmax / 100)
        d["analysis"].update(scenario_shocks=shock_list, scenario_vol_shift_points=float(vshift),
                             scenario_frequency=sfreq, end_of_backtest=eob, beta_window_days=int(bw),
                             beta_min_observations=int(bmo))
        try:
            new = StrategyConfig.from_dict(d)
        except ConfigValidationError as exc:
            errors += exc.errors
            new = None
        if new is not None:
            _set("cfg", new)
            cfg = new
        _set("form_errors", errors)

    errs = list(_ss("form_errors", [])) + cfg.validate()
    if errs:
        st.error("**Invalid configuration — not run, nothing was auto-corrected:**\n\n" +
                 "\n".join(f"- {e}" for e in dict.fromkeys(errs)))
    else:
        st.success(f"Configuration valid · hash `{config_hash(cfg)}` · monthly target "
                   f"{cfg.monthly_target_fraction():.2%} of sizing basis")
    return cfg


def _bump_form():
    _set("cfg_ver", _ss("cfg_ver", 0) + 1)


# ----------------------------------------------------------------------
# 3. market data
def _market_data_panel(cfg: StrategyConfig, pf_src: dict | None) -> tuple[dt.date, dt.date, str]:
    st.subheader("3 · Market data (Bloomberg cache)")
    cache = _cache()
    src = pf_src or {}
    lo = max(src.get("start", EARLIEST_SURFACE_DATE), EARLIEST_SURFACE_DATE)
    hi = min(src.get("end", last_completed_session()), last_completed_session())
    if lo > hi:
        st.error("The portfolio history ends before the first available SPX surface date "
                 f"({EARLIEST_SURFACE_DATE}).")
        lo = hi
    c1, c2, c3 = st.columns(3)
    start = c1.date_input("Backtest start", value=lo, min_value=EARLIEST_SURFACE_DATE, max_value=hi, key=K + "start")
    end = c2.date_input("Backtest end", value=hi, min_value=EARLIEST_SURFACE_DATE, max_value=last_completed_session(),
                        key=K + "end")
    ccy = c3.selectbox("Base currency", BASE_CURRENCIES, key=K + "ccy")
    specs = series_catalog(ccy, cfg.underlying, cfg.signal_index, CASH_RATE_TICKERS.get(ccy))
    if src.get("index") == "NDX":
        specs.append(NDX_REFERENCE)
    comp = cache_completeness(cache, specs, start, end)
    n_full = int(comp["fully_requested"].sum())
    with st.container(horizontal=True):
        st.metric("Series cached for range", f"{n_full} / {len(comp)}", border=True)
        st.metric("Cache version (fetches)", _cache_version(cache), border=True)
    with st.expander("Cache completeness by series"):
        st.dataframe(comp, hide_index=True, width="stretch")
        st.dataframe(cache.fetch_log(100), hide_index=True, width="stretch")
    c1, c2, c3 = st.columns([1, 1, 2])
    stored = runtime.is_stored()
    refresh = c2.checkbox("Force refresh (re-download range)", key=K + "refresh", disabled=stored,
                          help="Invalid or empty responses never overwrite cached observations.")
    if c1.button("Download / update from Bloomberg", key=K + "dl", width="stretch", disabled=stored):
        if not bbg.is_available():
            st.error("Bloomberg session unavailable (localhost:8194). Log in to the Terminal and retry. "
                     "Backtests can still run on previously cached data.")
        else:
            bar = st.progress(0.0, text="Requesting Bloomberg history…")
            log = update_cache(cache, specs, start, end, refresh=refresh,
                               progress=lambda i, n, key: bar.progress(min(1.0, (i + 1) / max(n, 1)), text=key))
            bar.empty()
            st.dataframe(log, hide_index=True, width="stretch")
            st.rerun()
    if stored:
        c3.caption("Stored data mode: backtests use the dataset's read-only overlay market data; "
                   "Bloomberg downloads are disabled.")
    else:
        c3.caption("Bloomberg is contacted only via this button. Running or re-configuring the backtest uses the "
                   "local cache (`db/overlay_market_data.db`), so it works offline once data is downloaded.")
    years = runtime.limits()["max_backtest_years"]
    if (end - start).days > years * 365.25:
        start = end - dt.timedelta(days=int(years * 365.25))
        st.warning(f"Backtests are limited to {years:g} years on this deployment; starting at {start}.")
    return start, end, ccy


def _market_data(cfg: StrategyConfig, start, end, ccy):
    cache = _cache()
    key = (start, end, ccy, cfg.underlying, cfg.signal_index, cfg.pricing.max_stale_trading_days, _cache_version(cache))
    store = st.session_state.setdefault(K + "md_store", {})
    if key not in store:
        store.clear()  # keep a single aligned data set in memory
        store[key] = load_market_data(start, end, ccy, cache, max_stale_trading_days=cfg.pricing.max_stale_trading_days,
                                      underlying=cfg.underlying, signal=cfg.signal_index,
                                      cash_rate_ticker=CASH_RATE_TICKERS.get(ccy))
    return store[key]


# ----------------------------------------------------------------------
# 4. run
def _run_panel(cfg: StrategyConfig, pf_src: dict | None, start, end, ccy):
    st.subheader("4 · Run")
    bench = st.multiselect("Benchmarks", list(BENCHMARKS), default=["1_unhedged", "2_static_monthly_puts",
                                                                     "3_vix_timed_puts", "5_optimized_dynamic"],
                           format_func=lambda k: f"{k} — {BENCHMARKS[k][0]}", key=K + "bench")
    valid = not cfg.validate() and not _ss("form_errors")
    reasons = []
    if not cfg.enabled:
        reasons.append("the overlay is disabled (toggle *Enable put spread overlay*)")
    if not valid:
        reasons.append("the configuration is invalid")
    if pf_src is None:
        reasons.append("no portfolio history is selected")
    index = (pf_src or {}).get("index")
    if index and cfg.underlying != "SPX Index":
        reasons.append("index NAV runs require SPX Index as the hedge underlying")
    if start > end:
        reasons.append("the start date is after the end date")
    if reasons:
        st.info("Backtest unavailable: " + "; ".join(reasons) + ".")
    if not st.button("Run backtest", type="primary", disabled=bool(reasons), key=K + "run"):
        return
    try:
        with st.spinner("Loading cached market data…"):
            md = _market_data(cfg, start, end, ccy)
            if index:
                closes = md.spot
                if index == "NDX":
                    key = NDX_REFERENCE.key
                    closes = _cache().read([key], start, end)[key].reindex(md.calendar)
                cr = index_cumulative_returns(index, closes, md.fx)
            else:
                cr = pf_src["cumulative_returns"]
    except ValueError as exc:
        st.error(f"{exc}")
        return
    pf, msg = build_portfolio_inputs(cr, pf_src["initial_nav"], cfg.accumulation.sizing_basis,
                                     positions=pf_src["positions"], spx=md.spot,
                                     beta_window=cfg.analysis.beta_window_days,
                                     beta_min_obs=cfg.analysis.beta_min_observations,
                                     external_flows=pf_src["flows"], description=pf_src["description"],
                                     fully_invested_in_equity=index is not None)
    if pf is None:
        st.error(f"Sizing basis **{SIZING_LABELS[cfg.accumulation.sizing_basis]}** unavailable: {msg}. "
                 "Choose another sizing basis explicitly; no substitution is made.")
        return
    bar = st.progress(0.0, text="Running overlay backtest…")
    try:
        with runtime.heavy_run():
            pricer = SurfacePricingEngine.from_config(cfg.pricing, md, cache_size=len(md.calendar) + 1)
            res = run_backtest(cfg, md, pf, pricer,
                               progress=lambda i, n: bar.progress(min(1.0, i / max(n, 1)), text=f"Day {i}/{n}"))
            benches = {}
            others = [b for b in bench if b != "5_optimized_dynamic"]
            if others:
                benches = run_benchmarks(cfg, md, pf, others, pricer,
                                         progress=lambda i, n, k: bar.progress(min(1.0, (i + 1) / max(n, 1)),
                                                                               text=f"Benchmark {k}"))
    except runtime.BusyError as exc:
        bar.empty()
        st.warning(str(exc))
        return
    bar.empty()
    _set("result", {"res": res, "bench": benches, "sizing_msg": msg, "md_diag": md.diagnostics,
                    "hash": config_hash(cfg), "pf": pf, "md_key": (start, end, ccy), "pricer": pricer, "index": index})
    _set("diag_obs", None)


# ----------------------------------------------------------------------
# 5. dashboard
def _line(series: dict[str, pd.Series], title: str, yfmt: str | None = None, height=360):
    fig = go.Figure()
    for name, s in series.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, mode="lines"))
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15))
    if yfmt:
        fig.update_yaxes(tickformat=yfmt)
    st.plotly_chart(fig, width="stretch")


def _bench_table(res, benches) -> pd.DataFrame:
    rows = [an.headline_row("5_optimized_dynamic (configured)", res)]
    s = an.summary(res)
    o = s.get("original", {})
    for k, b in benches.items():
        if b is None:
            rows.append({"strategy": k, "cagr": o.get("cagr"), "volatility": o.get("volatility"),
                         "max_drawdown": o.get("max_drawdown"), "sharpe": o.get("sharpe"), "calmar": o.get("calmar"),
                         "es99_1d": o.get("es99_1d"), "worst_month": o.get("worst_month"),
                         "cagr_drag_vs_original": 0.0, "mdd_improvement_vs_original": 0.0, "quality": "n/a"})
        else:
            rows.append(an.headline_row(k, b))
    return pd.DataFrame(rows).set_index("strategy")


def _dashboard(out: dict):
    res = out["res"]
    d = res.daily
    if d.empty:
        st.warning("The backtest produced no daily output (empty calendar).")
        return
    s = an.summary(res)
    meta = res.metadata
    q = res.quality or {}
    st.subheader("5 · Results")
    st.warning(SYNTHETIC_BANNER)
    st.caption(f"Portfolio: {meta.get('portfolio')} · {out['sizing_msg']} · base currency {meta.get('base_currency')} · "
               f"cost mode **{meta.get('cost_mode')}** · config hash `{out['hash']}` · "
               f"quality **{q.get('status')}**")
    if q.get("status") not in (None, "VALID"):
        st.error(f"Backtest quality status: {q.get('status')}. See tab G for affected dates.")

    tabs = st.tabs(["A · Overview", "B · Coverage & inventory", "C · Monetisation", "D · Exits & settlement",
                    "E · Cash & financing", "F · Risk, scenarios & Greeks", "G · Ledger & audit",
                    "H · V1.1 diagnostics"])
    o, h, inv = s.get("original", {}), s.get("hedged", {}), s.get("inventory", {})
    with tabs[0]:
        with st.container(horizontal=True):
            st.metric("CAGR hedged", _pct(h.get("cagr"), 2), delta=_dpct(s["delta"].get("cagr"), 2), border=True)
            st.metric("Max drawdown hedged", _pct(h.get("max_drawdown")), delta=_dpct(s["delta"].get("max_drawdown")),
                      border=True)
            st.metric("Volatility hedged", _pct(h.get("volatility")), delta=_dpct(s["delta"].get("volatility")),
                      delta_color="inverse", border=True)
            cd = s["delta"].get("calmar")
            st.metric("Calmar hedged", _num(h.get("calmar"), 2),
                      delta=None if cd is None or not np.isfinite(cd) else f"{cd:+.2f}", border=True)
            st.metric("Avg effective coverage", _pct(inv.get("average_effective_coverage")), border=True)
        _line({"Original NAV": d["original_nav"], "Hedged NAV": d["hedged_nav"]}, "Portfolio NAV (base currency)")
        _line({"Original": an.drawdown_series(d["original_nav"]), "Hedged": an.drawdown_series(d["hedged_nav"])},
              "Drawdown", ".0%", 280)
        perf = pd.DataFrame({"original": o, "hedged": h}).drop(
            index=["drawdown_peak", "drawdown_trough", "drawdown_recovery"], errors="ignore")
        c1, c2 = st.columns(2)
        c1.dataframe(perf, width="stretch")
        c2.dataframe(an.stress_table(d), hide_index=True, width="stretch")
        st.markdown("**Benchmarks**")
        st.dataframe(_bench_table(res, out["bench"]), width="stretch")
    with tabs[1]:
        _line({"Effective": d["effective_coverage"], "Gross long": d["gross_long_coverage"],
               "Gross short": d["gross_short_coverage"]}, "Coverage vs sizing basis", ".0%")
        _line({"VIX": d["vix"]}, "VIX (strategy signal only)", None, 220)
        c1, c2 = st.columns(2)
        c1.json(_jsonable(inv))
        with c2:
            st.markdown("**Below-minimum-coverage episodes**")
            st.dataframe(an.episodes(d["below_minimum_coverage"]), hide_index=True, width="stretch")
            st.markdown("**Unhedged episodes**")
            st.dataframe(an.episodes(d["n_active"] == 0), hide_index=True, width="stretch")
        st.caption("Passive breaches of the maximum coverage (NAV/FX moves) are tracked separately from breaches "
                   "on purchase days. Maximum coverage restricts new purchases; it never forces liquidation.")
    with tabs[2]:
        mon = s.get("monetization", {})
        with st.container(horizontal=True):
            st.metric("Tranches", mon.get("n_tranches", 0), border=True)
            st.metric("Monetised", _pct(mon.get("pct_monetized")), border=True)
            st.metric("Avg premium recovery", _pct(mon.get("avg_premium_recovery")), border=True)
            st.metric("Full recovery", _pct(mon.get("pct_full_recovery")), border=True)
            st.metric("Avg short discount", _pct(mon.get("avg_actual_discount")), border=True)
        if mon.get("first_regime_concentration_note"):
            st.info(mon["first_regime_concentration_note"])
        if mon.get("by_regime"):
            st.bar_chart(pd.Series(mon["by_regime"], name="monetisations"))
        t = res.tranches
        if not t.empty:
            cols = [c for c in ("tranche_id", "entry_execution_date", "short_entry_execution_date", "expiry_date",
                                "long_strike", "short_strike", "short_entry_vix", "short_entry_regime",
                                "minimum_regime_discount", "actual_short_strike_discount", "premium_recovery_ratio",
                                "capped_premium_recovery_ratio", "short_strike_optimized") if c in t.columns]
            st.dataframe(t[t["short_quantity"] > 0][cols], hide_index=True, width="stretch")
    with tabs[3]:
        ex = s.get("exits", {})
        c1, c2 = st.columns(2)
        c1.json(_jsonable(ex))
        L = res.ledger
        if not L.empty:
            c2.dataframe(L[L["action"].isin(["CLOSE_SPREAD", "EXPIRY_SETTLEMENT", "END_OF_BACKTEST_LIQUIDATION"])],
                         hide_index=True, width="stretch")
        st.caption("Expiry settlement is synthetic and close-based; it approximates, and is not equal to, listed "
                   "SPX AM/PM settlement.")
    with tabs[4]:
        cs = s.get("costs", {})
        with st.container(horizontal=True):
            st.metric("Net premium", _num(cs.get("net_premium")), border=True)
            st.metric("Transaction costs", _num(cs.get("transaction_costs_base_approx")), border=True)
            st.metric("Funding paid", _num(cs.get("funding_paid")), border=True)
            st.metric("Max financing (% NAV)", _pct(cs.get("maximum_financing_requirement_pct_nav"), 2), border=True)
            st.metric("Final overlay contribution", _num(cs.get("final_overlay_contribution")), border=True)
        _line({"Overlay cash": d["cash"], "Long option value": d["long_option_value"],
               "Short option liability": -d["short_option_liability"],
               "Overlay contribution": d["overlay_contribution"]}, "Overlay accounting (base currency)")
        with st.expander("Optional Lombard view (user assumptions)"):
            c1, c2, c3, c4 = st.columns(4)
            loan = c1.number_input("Loan amount", value=0.0, step=1_000_000.0, key=K + "loan")
            plr = c2.number_input("Portfolio lending ratio", value=0.6, step=0.05, key=K + "plr")
            clr = c3.number_input("Cash lending ratio", value=1.0, step=0.05, key=K + "clr")
            olr = c4.number_input("Option lending ratio", value=0.0, step=0.05, key=K + "olr")
            if loan > 0:
                lb = an.lombard_impact(d, loan, plr, clr, olr)
                _line({"Original": lb["coverage_original"], "Hedged": lb["coverage_hedged"]},
                      "Lending value / loan", ".0%", 280)
            else:
                st.caption("Enter a loan amount to compare lending-value coverage. No historical Lombard model "
                           "exists in the app; negative overlay cash is treated as additional borrowing.")
    with tabs[5]:
        nav = d["original_nav"]
        _line({"Delta (% NAV)": d["delta_base"] / nav, "Vega per vol pt (% NAV)": d["vega_base_1vol"] / nav},
              "Overlay Greeks", ".2%", 300)
        st.json(_jsonable(s.get("greeks", {})))
        sc = an.scenario_summary(res)
        if not sc.empty:
            st.markdown("**Instantaneous SPX shock scenarios** (overlay P&L, portfolio loss assumes beta 1)")
            st.dataframe(sc, hide_index=True, width="stretch")
    with tabs[6]:
        st.json(_jsonable({"quality": q, "timings": res.timings, "market_data": out["md_diag"],
                           "metadata": {k: v for k, v in meta.items() if k != "config"}}), expanded=False)
        for name, df in (("Trade ledger", res.ledger), ("Tranches", res.tranches), ("Events", res.events)):
            st.markdown(f"**{name}**")
            st.dataframe(df, hide_index=True, width="stretch", height=260)
        bad = d[d["pricing_status"].isin(["INVALID", "MISSING_DATA", "STALE_MARK"]) | (d["flags"].astype(str) != "")]
        st.markdown(f"**Flagged valuation dates** ({len(bad)})")
        st.dataframe(bad[["pricing_status", "flags", "reconciliation_error"]], width="stretch", height=200)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            _dl_csv(d, "Daily CSV", "overlay_daily.csv", "dl_daily")
        with c2:
            _dl_csv(res.ledger, "Ledger CSV", "overlay_ledger.csv", "dl_ledger")
        with c3:
            _dl_csv(res.tranches, "Tranches CSV", "overlay_tranches.csv", "dl_tr")
        with c4:
            st.download_button("Excel workbook", _excel({"daily": d, "ledger": res.ledger, "tranches": res.tranches,
                                                         "events": res.events, "scenarios": res.scenarios,
                                                         "benchmarks": _bench_table(res, out["bench"])}),
                               file_name="overlay_backtest.xlsx", key=K + "dl_xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        with c5:
            st.download_button("Config + summary JSON",
                               json.dumps(_jsonable({**res.config.to_dict(), "summary": s}), indent=2),
                               file_name="overlay_summary.json", mime="application/json", key=K + "dl_json")
    with tabs[7]:
        _diagnostics_tab(res, out, s)


_REGIME_COLORS = ["#9aa5b1", "#f2a541", "#e4572e", "#7b2cbf", "#2d6a4f"]


def _diagnostics_tab(res, out: dict, s: dict):
    """Structural replenishment, premium recovery and spread utilisation diagnostics (V1.1)."""
    d, cfg = res.daily, res.config
    v = s.get("v11", {})
    rep = dg.replenishment_diagnostics(res)
    with st.container(horizontal=True):
        st.metric("Days below minimum", v.get("days_below_minimum"), border=True,
                  help="All days below the minimum, including ROUNDING (deficit below the structural minimum "
                       "trade size) and the initial ramp.")
        st.metric("Days materially below minimum", v.get("days_materially_below_minimum"), border=True,
                  help="After the initial ramp, excluding ROUNDING days.")
        st.metric("Longest material breach (days)", v.get("longest_material_breach_days"), border=True)
        st.metric("Min coverage after ramp", _pct(v.get("min_effective_coverage_after_ramp")), border=True)
        st.metric("Purchases above entry VIX", v.get("n_vix_bypass_purchases"), border=True)
        st.metric("Dynamic target achieved", _pct(v.get("target_achievement_rate")), border=True)
        st.metric("Avg monetisation age (days)", _num(v.get("avg_monetization_age_days"), 0), border=True)
        st.metric("Max spread utilisation", _pct(v.get("max_spread_utilization")), border=True)

    st.markdown("#### Structural replenishment")
    mn = cfg.accumulation.minimum_effective_coverage
    _line({"Effective coverage": d["effective_coverage"], "Minimum": pd.Series(mn, index=d.index),
           "Gross long": d["gross_long_coverage"]}, "Effective coverage vs mandatory minimum", ".0%", 300)
    c1, c2 = st.columns(2)
    with c1:
        if isinstance(rep.get("by_category"), pd.DataFrame):
            st.markdown("**Purchases by category**")
            st.dataframe(rep["by_category"], hide_index=True, width="stretch")
        st.markdown("**Replenishment triggers**")
        st.dataframe(pd.Series(rep.get("by_trigger", {}), name="purchases"), width="stretch")
    with c2:
        st.markdown("**Undercoverage days by cause**")
        st.dataframe(pd.Series(rep.get("undercoverage_causes", {}), name="days"), width="stretch")
        st.json(_jsonable({k: rep.get(k) for k in (
            "avg_deficit_pct_basis_when_below", "max_deficit_pct_basis", "max_deficit_pct_basis_after_ramp",
            "ramp_end_date", "material_undercoverage_causes", "max_gross_long_coverage",
            "max_cash_deficit_pct_nav", "holding_blocked_days", "regime_event_blocked_days", "hurdle_blocked_days",
            "short_signal_blocked_events", "n_replenish_after_monetization", "n_monetization_cycles",
            "max_cycle_chain", "risk_limits_binding")}), expanded=False)

    st.markdown("#### Premium recovery — executed short puts")
    ex = dg.executed_shorts(res)
    curves = dg.recovery_curves(cfg)
    if ex.empty:
        st.info("No short puts were executed.")
    else:
        fig = go.Figure()
        for i, (lab, g) in enumerate(ex.groupby("vix_regime")):
            fig.add_trace(go.Scatter(x=g["life_fraction_elapsed"], y=g["premium_recovery_ratio"], mode="markers",
                                     name=lab, marker=dict(color=_REGIME_COLORS[(i + 1) % len(_REGIME_COLORS)],
                                                           size=8, line=dict(width=1, color="black")),
                                     text=g["tranche_id"]))
        fig.add_trace(go.Scatter(x=curves["life_fraction_elapsed"], y=curves["dynamic_target"], name="Dynamic target",
                                 line=dict(dash="dash", color="black")))
        fig.add_trace(go.Scatter(x=curves["life_fraction_elapsed"], y=curves["fixed_target"], name="Fixed target",
                                 line=dict(dash="dot", color="grey")))
        fig.update_layout(title="Executed recovery vs normalised hedge age", height=380, xaxis_tickformat=".0%",
                          yaxis_tickformat=".0%", xaxis_title="fraction of hedge life consumed",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ex, hide_index=True, width="stretch", height=240)

    st.markdown("#### Spread utilisation and early exits")
    ut = dg.utilization_diagnostics(res)
    tab = dg.utilization_table(res)
    c1, c2 = st.columns(2)
    with c1:
        if not tab.empty and tab["max_spread_utilization"].notna().any():
            fig = go.Figure(go.Histogram(x=tab["max_spread_utilization"], nbinsx=20))
            fig.add_vline(x=cfg.exit.early_exit_spread_value_ratio, line_dash="dash", line_color="crimson")
            fig.update_layout(title="Maximum lifetime utilisation per spread", height=300, xaxis_tickformat=".0%",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
    with c2:
        st.dataframe(pd.DataFrame(ut.get("reached", {})).T, width="stretch")
        st.json(_jsonable({k: v for k, v in ut.items() if k not in ("reached", "max_utilization_distribution")}),
                expanded=False)
    t = res.tranches
    has_exits = bool(not t.empty and "position_status" in t and (t["position_status"] == "CLOSED_EARLY").any())
    md_htm = out.get("md")
    if md_htm is None and has_exits and out.get("md_key") is not None:
        md_htm = _market_data(cfg, *out["md_key"])
    htm = dg.hold_to_maturity_counterfactual(res, md_htm) if (has_exits and md_htm is not None) else pd.DataFrame()
    if not htm.empty:
        st.markdown("**Early-closed spreads: exit proceeds vs hold-to-maturity payoff (counterfactual)**")
        st.dataframe(htm, hide_index=True, width="stretch")

    st.markdown("#### Recovery opportunity set (counterfactual)")
    st.caption("Reprices every long put daily until its original expiry at each regime discount, including after "
               "actual monetisation. Post-hoc only: never feeds back into strategy decisions.")
    if out.get("md_key") is None:
        st.info("Run the backtest from this tab to enable counterfactual repricing.")
    elif st.button("Compute opportunity set", key=K + "diag_run"):
        md = _market_data(cfg, *out["md_key"])
        pricer = out.get("pricer") or SurfacePricingEngine.from_config(cfg.pricing, md,
                                                                       cache_size=len(md.calendar) + 1)
        bar = st.progress(0.0, text="Repricing tranches…")
        obs = dg.recovery_opportunities(res, md, pricer, progress=lambda f: bar.progress(min(1.0, f)))
        bar.empty()
        _set("diag_obs", obs)
    obs = _ss("diag_obs")
    if obs is None or obs.empty:
        return
    _opportunity_views(res, obs, curves)


def _opportunity_views(res, obs: pd.DataFrame, curves: pd.DataFrame):
    opp = dg.opportunity_set(obs)
    c1, c2 = st.columns(2)
    x_axis = c1.radio("X axis", ["life_fraction_elapsed", "elapsed_calendar_days"], horizontal=True,
                      key=K + "diag_x")
    only_el = c2.checkbox("Only actual eligible opportunities", value=False, key=K + "diag_el")
    pts = opp[opp["actual_eligible"]] if only_el else opp
    pts = pts[pts["available_recovery"].notna()]
    fig = go.Figure()
    for i, (lab, g) in enumerate(pts.groupby("vix_regime")):
        fig.add_trace(go.Scattergl(x=g[x_axis], y=g["available_recovery"], mode="markers", name=lab, opacity=0.5,
                                   marker=dict(size=4, color=_REGIME_COLORS[(i + 1) % len(_REGIME_COLORS)])))
    exd = obs[obs["executed"]]
    fig.add_trace(go.Scatter(x=exd[x_axis], y=exd["actual_recovery"], mode="markers", name="executed",
                             marker=dict(symbol="x", size=9, color="black")))
    if x_axis == "life_fraction_elapsed":
        fig.add_trace(go.Scatter(x=curves["life_fraction_elapsed"], y=curves["dynamic_target"], name="Dynamic target",
                                 line=dict(dash="dash", color="black")))
        fig.add_trace(go.Scatter(x=curves["life_fraction_elapsed"], y=curves["fixed_target"], name="Fixed target",
                                 line=dict(dash="dot", color="grey")))
    fig.update_layout(title="Available recovery at the prevailing regime strike (unmatched longs)", height=420,
                      yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns(2)
    bucket = c1.selectbox("Bucket", ["elapsed_bucket", "age_bucket", "remaining_bucket"], key=K + "diag_b")
    weighting = c2.radio("Weighting", ["observation", "tranche"], horizontal=True, key=K + "diag_w")
    st.dataframe(dg.bucket_stats(opp, "available_recovery", bucket, weighting=weighting), hide_index=True,
                 width="stretch")
    st.caption(f"small_sample = fewer than {dg.SMALL_SAMPLE_TRANCHES} unique tranches in the bucket.")

    hm = dg.regime_age_heatmaps(opp)
    if hm:
        stat = st.radio("Heatmap statistic", ["median", "p75", "p90"], horizontal=True, key=K + "diag_hm")
        z = hm[stat]
        fig = go.Figure(go.Heatmap(z=z.values, x=[str(c) for c in z.columns], y=list(z.index), colorscale="Viridis",
                                   zmin=0, zmax=max(1.0, float(np.nanmax(z.values)) if z.size else 1.0),
                                   text=np.vectorize(lambda x: "" if not np.isfinite(x) else f"{x:.0%}")(z.values),
                                   texttemplate="%{text}"))
        fig.update_layout(title=f"{stat} available recovery by VIX regime and hedge age", height=320,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        st.caption("Below the first regime the first-regime discount is shown (hypothetical).")

    tids = sorted(obs["tranche_id"].unique())
    default = list(obs.loc[obs["executed"], "tranche_id"].unique()[:3]) or tids[:3]
    sel = st.multiselect("Counterfactual trajectories", tids, default=default, key=K + "diag_tr")
    rec_cols = [c for c in obs.columns if c.startswith("recovery_") and not c.startswith("recovery_mid")]
    if sel:
        fig = go.Figure()
        for tid in sel:
            g = obs[obs["tranche_id"] == tid]
            for c in rec_cols:
                fig.add_trace(go.Scatter(x=g["valuation_date"], y=g[c], mode="lines",
                                         name=f"{tid} · {int(c.split('_')[1]) / 10:g}% discount"))
            e = g[g["executed"]]
            fig.add_trace(go.Scatter(x=e["valuation_date"], y=e["actual_recovery"], mode="markers",
                                     marker=dict(symbol="x", size=10, color="black"), name=f"{tid} executed"))
        fig.update_layout(title="Recovery trajectories until original expiry", height=380, yaxis_tickformat=".0%",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    inv = dg.recovery_investigation(res, obs)
    st.markdown("**Why is full recovery rare? — checks**")
    st.json(_jsonable(inv), expanded=False)
    oc = dg.first_regime_opportunity_cost(res, obs)
    if not oc.empty:
        st.markdown("**First-regime monetisations: best later recovery had the long been retained**")
        st.dataframe(oc, hide_index=True, width="stretch")
    _dl_csv(obs, "Opportunity set CSV", "overlay_recovery_opportunities.csv", "dl_obs")


# ----------------------------------------------------------------------
# 6. parameter research
def _research_panel(cfg: StrategyConfig, out: dict | None):
    with st.expander("Parameter sweep, Pareto front and walk-forward", expanded=False):
        if out is None:
            st.caption("Run a backtest first; the sweep reuses its market data and portfolio.")
            return
        st.caption("Dotted configuration paths with comma-separated values. Invalid combinations are reported, "
                   "never corrected. Example: `accumulation.long_put_moneyness: 0.85, 0.9`")
        default = ("accumulation.long_put_moneyness: 0.85, 0.90, 0.95\n"
                   "accumulation.max_entry_vix: 14, 16, 18\n"
                   "exit.early_exit_spread_value_ratio: 0.8, 0.9")
        with st.form(K + "grid_form"):
            txt = st.text_area("Grid", default, height=120, key=K + "grid_txt")
            mode = st.radio("Mode", ["Grid + Pareto", "Walk-forward"], horizontal=True, key=K + "grid_mode")
            c1, c2, c3 = st.columns(3)
            tr_y = c1.number_input("Train years", 1, 20, 5, key=K + "wf_tr")
            te_y = c2.number_input("Test years", 1, 10, 1, key=K + "wf_te")
            obj = c3.selectbox("Objective", ["calmar", "sharpe", "cagr", "max_drawdown"], key=K + "wf_obj")
            go_ = st.form_submit_button("Run research")
        if not go_:
            if _ss("grid_out") is not None:
                st.dataframe(_ss("grid_out"), width="stretch")
            return
        grid = {}
        try:
            for line in txt.splitlines():
                if not line.strip():
                    continue
                k, v = line.split(":", 1)
                vals = []
                for tok in v.split(","):
                    tok = tok.strip()
                    vals.append(None if tok.lower() in ("none", "null") else
                                (tok.lower() == "true") if tok.lower() in ("true", "false") else
                                int(tok) if tok.lstrip("-").isdigit() else float(tok) if _isfloat(tok) else tok)
                grid[k.strip()] = vals
        except ValueError as exc:
            st.error(f"Cannot parse grid: {exc}")
            return
        n = int(np.prod([len(v) for v in grid.values()])) if grid else 0
        cap = runtime.limits()["max_grid_combinations"]
        if n == 0 or n > cap:
            st.error(f"Grid has {n} combinations; use between 1 and {cap}.")
            return
        md = _market_data(cfg, *out["md_key"])
        pf = out["pf"]
        try:
            with runtime.heavy_run():
                if mode == "Grid + Pareto":
                    bar = st.progress(0.0, text=f"0/{n}")
                    df = batch.run_grid(cfg, grid, md, pf, progress=lambda i, m: bar.progress(i / m, text=f"{i}/{m}"))
                    bar.empty()
                    ok = df[df["status"] == "OK"]
                    if not ok.empty:
                        front = batch.pareto_front(ok, maximize=["cagr", "max_drawdown"], minimize=[])
                        df["pareto"] = df.index.isin(front.index)
                        fig = go.Figure(go.Scatter(x=ok["max_drawdown"], y=ok["cagr"], mode="markers",
                                                   marker=dict(color=df.loc[ok.index, "pareto"].map({True: "crimson",
                                                                                                     False: "steelblue"})),
                                                   text=[json.dumps({k: r[k] for k in grid}, default=str)
                                                         for _, r in ok.iterrows()]))
                        fig.update_layout(title="CAGR vs max drawdown (red = Pareto)", xaxis_tickformat=".0%",
                                          yaxis_tickformat=".1%", height=380)
                        st.plotly_chart(fig, width="stretch")
                else:
                    with st.spinner("Walk-forward…"):
                        df = batch.walk_forward(cfg, grid, md, pf, int(tr_y), int(te_y), obj)
        except runtime.BusyError as exc:
            st.warning(str(exc))
            return
        except ConfigValidationError as exc:
            st.error("\n".join(exc.errors))
            return
        _set("grid_out", df)
        st.dataframe(df, width="stretch")
        st.caption("In-sample parameter selection is prone to overfitting; judge robustness with walk-forward "
                   "results and neighbouring grid points.")


def _isfloat(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


# ----------------------------------------------------------------------
def render_overlay_tab() -> None:
    st.header("Dynamic Put Spread Overlay")
    st.caption("Optional SPX put spread overlay on a portfolio or an index NAV: monthly long put "
               "accumulation in low-VIX regimes, regime-based short put monetisation with optimised strikes, "
               "separate base-currency cash account. The original portfolio backtest is never modified.")
    st.subheader("1 · Overlay target")
    target = st.segmented_control("Overlay target", ["Portfolio", "SPX", "NDX"], default="Portfolio",
                                  required=True, key=K + "target", label_visibility="collapsed")
    index = None if target == "Portfolio" else target
    pf_src = _portfolio_source(index)
    cfg = _config_form()
    start, end, ccy = _market_data_panel(cfg, pf_src)
    _run_panel(cfg, pf_src, start, end, ccy)
    out = _ss("result")
    if out is not None:
        if out.get("index") != index:
            st.info("The displayed results are for the previous overlay target. Press **Run backtest** to refresh.")
        if out["hash"] != config_hash(cfg):
            st.info("The configuration changed since the displayed results were computed. Press **Run backtest** "
                    "to refresh.")
        _dashboard(out)
    _research_panel(cfg, out)
