"""Performance, risk, inventory, monetisation, exit, cash and Greek analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult

STRESS_WINDOWS = {
    "GFC 2008-09": ("2008-09-01", "2009-03-31"),
    "Euro crisis / US downgrade 2011": ("2011-07-22", "2011-10-03"),
    "Volmageddon Feb 2018": ("2018-01-26", "2018-02-08"),
    "Q4 2018": ("2018-09-20", "2018-12-24"),
    "COVID 2020": ("2020-02-19", "2020-03-23"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
    "Apr 2025 tariff shock": ("2025-04-02", "2025-04-08"),
}


def twr_returns(nav: pd.Series, flows: pd.Series | None = None) -> pd.Series:
    """Daily time-weighted returns; external flows at t are excluded from performance."""
    nav = nav.dropna()
    f = flows.reindex(nav.index).fillna(0.0) if flows is not None else 0.0
    return ((nav - f) / nav.shift(1) - 1.0).dropna()


def max_drawdown(nav: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None, pd.Timestamp | None]:
    nav = nav.dropna()
    if nav.empty:
        return np.nan, None, None, None
    peak = nav.cummax()
    dd = nav / peak - 1.0
    trough = dd.idxmin()
    peak_date = nav.loc[:trough].idxmax()
    rec = nav.loc[trough:]
    rec = rec[rec >= nav.loc[peak_date]]
    return float(dd.min()), peak_date, trough, (rec.index[0] if len(rec) else None)


def performance(nav: pd.Series, flows: pd.Series | None = None, rf_annual: float = 0.0) -> dict:
    r = twr_returns(nav, flows)
    if len(r) < 2:
        return {}
    years = (r.index[-1] - r.index[0]).days / 365.25 or np.nan
    total = float((1 + r).prod() - 1)
    cagr = (1 + total) ** (1 / years) - 1 if years and years > 0 else np.nan
    vol = float(r.std() * np.sqrt(252))
    dn = r[r < 0]
    dvol = float(np.sqrt((dn ** 2).sum() / len(r)) * np.sqrt(252))
    mdd, pk, tr, rec = max_drawdown((1 + r).cumprod())
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    in_dd = dd < 0
    longest = 0
    cur = 0
    for flag in in_dd:
        cur = cur + 1 if flag else 0
        longest = max(longest, cur)
    monthly = (1 + r).resample("ME").prod() - 1
    quarterly = (1 + r).resample("QE").prod() - 1
    q95, q99 = np.quantile(r, 0.05), np.quantile(r, 0.01)
    return {
        "total_return": total, "cagr": cagr, "volatility": vol,
        "sharpe": (cagr - rf_annual) / vol if vol else np.nan,
        "sortino": (cagr - rf_annual) / dvol if dvol else np.nan,
        "max_drawdown": mdd, "calmar": cagr / abs(mdd) if mdd else np.nan,
        "drawdown_peak": pk, "drawdown_trough": tr, "drawdown_recovery": rec,
        "recovery_days": (rec - tr).days if rec is not None and tr is not None else None,
        "longest_drawdown_trading_days": longest,
        "var95_1d": float(q95), "es95_1d": float(r[r <= q95].mean()),
        "var99_1d": float(q99), "es99_1d": float(r[r <= q99].mean()),
        "worst_month": float(monthly.min()) if len(monthly) else np.nan,
        "worst_quarter": float(quarterly.min()) if len(quarterly) else np.nan,
        "best_month": float(monthly.max()) if len(monthly) else np.nan,
        "skew": float(r.skew()), "kurtosis": float(r.kurt()),
    }


def drawdown_series(nav: pd.Series) -> pd.Series:
    nav = nav.dropna()
    return nav / nav.cummax() - 1.0


def stress_table(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (a, b) in STRESS_WINDOWS.items():
        d = daily.loc[a:b]
        if len(d) < 2:
            continue
        o, h = d["original_nav"], d["hedged_nav"]
        o0, h0 = daily["original_nav"].loc[:a].iloc[-1] if len(daily.loc[:a]) else o.iloc[0], \
            daily["hedged_nav"].loc[:a].iloc[-1] if len(daily.loc[:a]) else h.iloc[0]
        rows.append({
            "window": name, "start": d.index[0].date(), "end": d.index[-1].date(),
            "spx_return": d["spot"].iloc[-1] / d["spot"].iloc[0] - 1,
            "original_return": o.iloc[-1] / o0 - 1, "hedged_return": h.iloc[-1] / h0 - 1,
            "original_max_dd": float(drawdown_series(o).min()), "hedged_max_dd": float(drawdown_series(h).min()),
            "overlay_pnl": d["overlay_contribution"].iloc[-1] - daily["overlay_contribution"].loc[:a].iloc[-1]
            if len(daily.loc[:a]) else d["overlay_contribution"].iloc[-1] - d["overlay_contribution"].iloc[0],
            "peak_vix": float(d["vix"].max()),
            "effective_coverage_at_start": float(d["effective_coverage"].iloc[0]),
        })
    return pd.DataFrame(rows)


def episodes(mask: pd.Series) -> pd.DataFrame:
    """Contiguous True runs of a boolean daily series."""
    mask = mask.fillna(False).astype(bool)
    if mask.empty:
        return pd.DataFrame(columns=["start", "end", "trading_days"])
    grp = (mask != mask.shift()).cumsum()
    out = []
    for _, g in mask.groupby(grp):
        if g.iloc[0]:
            out.append({"start": g.index[0].date(), "end": g.index[-1].date(), "trading_days": len(g)})
    return pd.DataFrame(out, columns=["start", "end", "trading_days"])


def inventory_stats(res: BacktestResult) -> dict:
    d = res.daily
    if d.empty:
        return {}
    cfg = res.config.accumulation
    unhedged = d["n_active"] == 0
    below = d["below_minimum_coverage"]
    passive = d["above_maximum_coverage"] & ~d["purchase_today"]
    active = d["above_maximum_coverage"] & d["purchase_today"]
    ep_below = episodes(below)
    ep_unhedged = episodes(unhedged)
    return {
        "average_effective_coverage": float(d["effective_coverage"].mean()),
        "average_gross_long_coverage": float(d["gross_long_coverage"].mean()),
        "average_gross_short_coverage": float(d["gross_short_coverage"].mean()),
        "max_effective_coverage": float(d["effective_coverage"].max()),
        "pct_days_below_minimum": float(below.mean()),
        "pct_days_unhedged": float(unhedged.mean()),
        "longest_below_minimum_days": int(ep_below["trading_days"].max()) if len(ep_below) else 0,
        "longest_unhedged_days": int(ep_unhedged["trading_days"].max()) if len(ep_unhedged) else 0,
        "n_below_minimum_episodes": len(ep_below),
        "passive_max_breach_days": int(passive.sum()),
        "purchase_caused_max_breach_days": int(active.sum()),
        "minimum_coverage": cfg.minimum_effective_coverage, "maximum_coverage": cfg.maximum_effective_coverage,
    }


def monetization_stats(res: BacktestResult) -> dict:
    t = res.tranches
    if t.empty:
        return {"n_tranches": 0}
    bought = t[t["entry_execution_date"].notna()]
    sold = bought[bought["short_quantity"] > 0]
    out = {
        "n_tranches": int(len(bought)),
        "n_monetized": int(len(sold)),
        "pct_monetized": float(len(sold) / len(bought)) if len(bought) else np.nan,
        "avg_premium_recovery": float(sold["premium_recovery_ratio"].mean()) if len(sold) else np.nan,
        "median_premium_recovery": float(sold["premium_recovery_ratio"].median()) if len(sold) else np.nan,
        "pct_full_recovery": float((sold["premium_recovery_ratio"] >= 1 - 1e-12).mean()) if len(sold) else np.nan,
        "avg_actual_discount": float(sold["actual_short_strike_discount"].mean()) if len(sold) else np.nan,
        "pct_optimized": float(sold["short_strike_optimized"].mean()) if len(sold) else np.nan,
        "avg_days_to_monetization": float((pd.to_datetime(sold["short_entry_execution_date"]) -
                                           pd.to_datetime(sold["entry_execution_date"])).dt.days.mean()) if len(sold) else np.nan,
    }
    counts = sold["short_entry_regime"].value_counts(dropna=False).sort_index()
    regimes = res.config.monetization.regimes
    by = {}
    for k, v in counts.items():
        label = (f"regime {int(k) + 1} (VIX >= {regimes[int(k)].min_vix:g})"
                 if pd.notna(k) and int(k) < len(regimes) else "static (entry)")
        by[label] = int(v)
    out["by_regime"] = by
    if len(sold) and pd.notna(counts.index[0]) and len(regimes) > 1:
        first = int(counts.get(0, 0))
        share = first / len(sold)
        out["first_regime_share"] = share
        out["first_regime_concentration_note"] = (
            f"{share:.0%} of monetisations happened in the first regime; "
            + ("most inventory is monetised before higher VIX regimes are reached." if share > 0.5 else
               "inventory remains available for higher regimes in a majority of cases.")
        )
    return out


def exit_stats(res: BacktestResult) -> dict:
    t = res.tranches
    if t.empty:
        return {}
    closed = t[t["position_status"].isin(["CLOSED_EARLY", "EXPIRED"])]
    out = {"by_reason": closed["exit_reason"].value_counts().to_dict(),
           "total_realized_pnl": float(closed["realized_pnl"].sum()),
           "pct_tranches_profitable": float((closed["realized_pnl"] > 0).mean()) if len(closed) else np.nan,
           "avg_realized_pnl": float(closed["realized_pnl"].mean()) if len(closed) else np.nan}
    early = closed[closed["position_status"] == "CLOSED_EARLY"]
    if len(early):
        out["remaining_theoretical_payoff_forgone"] = float(early["remaining_theoretical_payoff"].sum())
    return out


def cost_stats(res: BacktestResult) -> dict:
    d, L = res.daily, res.ledger
    if d.empty:
        return {}
    years = max((d.index[-1] - d.index[0]).days / 365.25, 1e-9)
    nav_avg = float(d["original_nav"].mean())
    out = {"cost_mode": res.metadata.get("cost_mode")}
    if not L.empty:
        buys = L[L["action"] == "BUY_LONG_PUT"]["cash_flow_base"].sum()
        sells = L[L["action"] == "SELL_SHORT_PUT"]["cash_flow_base"].sum()
        exits = L[L["action"].isin(["CLOSE_SPREAD", "EXPIRY_SETTLEMENT", "END_OF_BACKTEST_LIQUIDATION"])]["cash_flow_base"].sum()
        tc = (L["transaction_cost_usd"].fillna(0) * L["fx_usd_base"].fillna(0)).sum()
        out.update({"long_premium_paid": float(-buys), "short_premium_received": float(sells),
                    "net_premium": float(buys + sells), "exit_and_settlement_proceeds": float(exits),
                    "transaction_costs_base_approx": float(tc)})
    interest = d["interest"]
    out.update({
        "interest_earned": float(interest[interest > 0].sum()), "funding_paid": float(-interest[interest < 0].sum()),
        "final_overlay_contribution": float(d["overlay_contribution"].iloc[-1]),
        "annualized_overlay_pnl_pct_nav": float(d["overlay_contribution"].iloc[-1] / nav_avg / years) if nav_avg else np.nan,
        "minimum_cash_balance": float(d["cash"].min()),
        "maximum_financing_requirement_pct_nav": float((-d["cash"].clip(upper=0) / d["original_nav"]).max()),
        "days_with_negative_cash": int((d["cash"] < 0).sum()),
    })
    return out


def greek_stats(res: BacktestResult) -> dict:
    d = res.daily
    if d.empty:
        return {}
    nav = d["original_nav"]
    return {
        "avg_delta_pct_nav": float((d["delta_base"] / nav).mean()),
        "min_delta_pct_nav": float((d["delta_base"] / nav).min()),
        "avg_vega_bp_nav_per_vol": float((d["vega_base_1vol"] / nav * 1e4).mean()),
        "avg_gamma_bp_nav_per_1pct": float((d["gamma_base_1pct"] / nav * 1e4).mean()),
    }


def scenario_summary(res: BacktestResult) -> pd.DataFrame:
    s = res.scenarios
    if s is None or s.empty:
        return pd.DataFrame()
    g = s.groupby("shock")
    out = pd.DataFrame({
        "avg_overlay_pnl_pct_nav": g["overlay_pnl_pct_nav"].mean(),
        "min_overlay_pnl_pct_nav": g["overlay_pnl_pct_nav"].min(),
        "max_overlay_pnl_pct_nav": g["overlay_pnl_pct_nav"].max(),
        "n_dates": g.size(),
    })
    beta = 1.0
    out["portfolio_loss_pct_nav_beta1"] = out.index * beta
    out["avg_loss_offset_ratio"] = out["avg_overlay_pnl_pct_nav"] / (-out["portfolio_loss_pct_nav_beta1"])
    return out.reset_index()


def summary(res: BacktestResult) -> dict:
    d = res.daily
    if d.empty:
        return {"quality": res.quality}
    flows = None
    orig = performance(d["original_nav"], flows)
    hedg = performance(d["hedged_nav"], flows)
    return {
        "original": orig, "hedged": hedg,
        "delta": {k: hedg.get(k, np.nan) - orig.get(k, np.nan) for k in
                  ("cagr", "volatility", "max_drawdown", "sharpe", "sortino", "calmar", "var99_1d", "es99_1d",
                   "worst_month", "worst_quarter") if isinstance(orig.get(k), (int, float))},
        "inventory": inventory_stats(res), "monetization": monetization_stats(res), "exits": exit_stats(res),
        "costs": cost_stats(res), "greeks": greek_stats(res), "v11": _v11(res), "quality": res.quality,
        "timings": res.timings, "metadata": {k: v for k, v in res.metadata.items() if k != "config"},
    }


def _v11(res: BacktestResult) -> dict:
    from .diagnostics import v11_kpis
    return v11_kpis(res) if not res.daily.empty else {}


def headline_row(name: str, res: BacktestResult) -> dict:
    s = summary(res)
    h, o = s.get("hedged", {}), s.get("original", {})
    v = s.get("v11", {})
    return {
        "strategy": name, "cagr": h.get("cagr"), "volatility": h.get("volatility"), "max_drawdown": h.get("max_drawdown"),
        "sharpe": h.get("sharpe"), "calmar": h.get("calmar"), "es99_1d": h.get("es99_1d"),
        "worst_month": h.get("worst_month"),
        "cagr_drag_vs_original": (h.get("cagr", np.nan) - o.get("cagr", np.nan)),
        "mdd_improvement_vs_original": (h.get("max_drawdown", np.nan) - o.get("max_drawdown", np.nan)),
        "avg_effective_coverage": s.get("inventory", {}).get("average_effective_coverage"),
        "pct_days_unhedged": s.get("inventory", {}).get("pct_days_unhedged"),
        "n_tranches": s.get("monetization", {}).get("n_tranches"),
        "pct_monetized": s.get("monetization", {}).get("pct_monetized"),
        "net_premium": s.get("costs", {}).get("net_premium"),
        "max_financing_pct_nav": s.get("costs", {}).get("maximum_financing_requirement_pct_nav"),
        "es_improvement_vs_original": (h.get("es99_1d", np.nan) - o.get("es99_1d", np.nan)),
        "total_economic_hedge_cost": -s.get("costs", {}).get("final_overlay_contribution", np.nan),
        "min_effective_coverage": v.get("min_effective_coverage"),
        "days_below_minimum": v.get("days_below_minimum"),
        "max_gross_long_coverage": v.get("max_gross_long_coverage"),
        "n_long_trades": v.get("n_long_trades"), "n_short_trades": v.get("n_short_trades"),
        "avg_recovery": v.get("avg_recovery"), "premium_weighted_recovery": v.get("premium_weighted_recovery"),
        "target_achievement_rate": v.get("target_achievement_rate"),
        "avg_monetization_age_days": v.get("avg_monetization_age_days"),
        "optimization_success_rate": v.get("optimization_success_rate"),
        "max_spread_utilization": v.get("max_spread_utilization"), "n_early_exits": v.get("n_early_exits"),
        "quality": res.quality.get("status"),
    }


def lombard_impact(daily: pd.DataFrame, loan: float, portfolio_lending_ratio: float,
                   cash_lending_ratio: float = 1.0, option_lending_ratio: float = 0.0) -> pd.DataFrame:
    """Optional, user-parametrised Lombard view (no historical Lombard model exists in the app).

    Options receive ``option_lending_ratio`` (default 0) lending value; negative
    overlay cash increases the loan.
    """
    o = daily["original_nav"]
    lv_orig = o * portfolio_lending_ratio
    cash = daily["cash"]
    lv_hedged = lv_orig + cash.clip(lower=0) * cash_lending_ratio + \
        (daily["long_option_value"] - daily["short_option_liability"]).clip(lower=0) * option_lending_ratio
    loan_hedged = loan + (-cash).clip(lower=0)
    return pd.DataFrame({
        "lending_value_original": lv_orig, "coverage_original": lv_orig / loan if loan else np.nan,
        "lending_value_hedged": lv_hedged, "loan_hedged": loan_hedged,
        "coverage_hedged": lv_hedged / loan_hedged if loan else np.nan,
    })
