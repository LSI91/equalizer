"""V1.1 post-hoc diagnostics: premium recovery opportunity set, spread utilisation and
structural replenishment economics.

Everything here is computed *after* a backtest from its exported tables
(``daily``/``ledger``/``tranches``/``events``/``spread_utilization``), the market
data and the pricing engine. Nothing reads or writes engine state, so the
counterfactual valuations can never influence strategy decisions.

Recovery convention (identical to the engine): executable net short premium
(bid - commission, USD index points) divided by the original all-in long premium
(execution price + commission, USD index points). FX therefore does not enter the
recovery ratio; the base-currency ratio is reported separately for executed trades.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import notional as nt
from .market_data import MarketData
from .pricing import TransactionCostModel

CALENDAR_BUCKETS = [(0, 2), (3, 5), (6, 10), (11, 20), (21, 40), (41, 60), (61, 90), (91, 120), (121, 150),
                    (151, 180), (181, None)]
CALENDAR_BUCKET_LABELS = [f"{a}-{b}" if b is not None else f"{a}+" for a, b in CALENDAR_BUCKETS]
AGE_BUCKET_LABELS = [f"{10 * k}-{10 * (k + 1)}%" for k in range(10)]
UTILIZATION_THRESHOLDS = (0.25, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95)
SMALL_SAMPLE_TRANCHES = 10
BELOW_REGIME_LABEL = "below regimes"


def calendar_bucket(days) -> pd.Series:
    days = pd.Series(days, dtype=float)
    out = pd.Series(pd.NA, index=days.index, dtype=object)
    for (a, b), lab in zip(CALENDAR_BUCKETS, CALENDAR_BUCKET_LABELS):
        m = (days >= a) & ((days <= b) if b is not None else True)
        out[m] = lab
    return pd.Categorical(out, categories=CALENDAR_BUCKET_LABELS, ordered=True)


def age_bucket(fraction) -> pd.Categorical:
    f = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    k = np.minimum(np.floor(f * 10 + 1e-12), 9)
    lab = np.where(np.isfinite(k), np.array(AGE_BUCKET_LABELS, dtype=object)[np.nan_to_num(k).astype(int)], None)
    return pd.Categorical(lab, categories=AGE_BUCKET_LABELS, ordered=True)


def regime_label(idx, regimes) -> str:
    if idx is None or (isinstance(idx, float) and not np.isfinite(idx)) or int(idx) < 0:
        return BELOW_REGIME_LABEL
    i = int(idx)
    hi = f"-{regimes[i + 1].min_vix:g}" if i + 1 < len(regimes) else "+"
    return f"VIX {regimes[i].min_vix:g}{hi}"


def _disc_key(d: float) -> str:
    return f"{round(d * 1000):03d}"  # 0.15 -> "150", 0.175 -> "175"


# ----------------------------------------------------------------------
# 1. Executed short put transactions
# ----------------------------------------------------------------------
def executed_shorts(res) -> pd.DataFrame:
    """One row per executed short put with recovery, target and hedge-age fields."""
    t = res.tranches
    if t.empty or "short_entry_execution_date" not in t:
        return pd.DataFrame()
    s = t[t["short_entry_execution_date"].notna()].copy()
    if s.empty:
        return s
    regimes = res.config.monetization.regimes
    ent = pd.to_datetime(s["entry_execution_date"])
    ex = pd.to_datetime(s["expiry_date"])
    sh = pd.to_datetime(s["short_entry_execution_date"])
    out = pd.DataFrame({
        "tranche_id": s["tranche_id"], "entry_date": ent, "short_date": sh, "expiry_date": ex,
        "original_maturity_days": (ex - ent).dt.days, "remaining_days": (ex - sh).dt.days,
        "elapsed_calendar_days": (sh - ent).dt.days,
        "elapsed_trading_days": s["monetization_elapsed_trading_days"],
        "life_fraction_elapsed": s["monetization_life_fraction_elapsed"],
        "entry_vix": s["initial_vix"], "short_vix": s["short_entry_vix"],
        "vix_regime": [regime_label(r, regimes) if pd.notna(r) else "static (entry)" for r in s["short_entry_regime"]],
        "long_strike": s["long_strike"], "short_strike": s["short_strike"],
        "regime_discount": s["minimum_regime_discount"], "actual_discount": s["actual_short_strike_discount"],
        "optimized": s["short_strike_optimized"],
        "all_in_long_premium_points": s["long_entry_premium"] + s["long_entry_commission_points"],
        "net_short_premium_points": s["premium_recovery_ratio"] * (s["long_entry_premium"] + s["long_entry_commission_points"]),
        "premium_recovery_ratio": s["premium_recovery_ratio"],
        "premium_recovery_ratio_base": s["premium_recovery_ratio_base"],
        "capped_premium_recovery_ratio": s["capped_premium_recovery_ratio"],
        "dynamic_recovery_target": s["dynamic_recovery_target"], "recovery_vs_target": s["recovery_vs_target"],
        "full_original_recovery": s["full_original_recovery"], "dynamic_target_achieved": s["dynamic_target_achieved"],
        "purchase_category": s["purchase_category"],
        "long_premium_base": -s["long_entry_cash_base"], "short_premium_base": s["short_entry_cash_base"],
    })
    out["elapsed_bucket"] = calendar_bucket(out["elapsed_calendar_days"])
    out["age_bucket"] = age_bucket(out["life_fraction_elapsed"])
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------
# 2 + 3. Daily hypothetical opportunity set and counterfactual trajectories
# ----------------------------------------------------------------------
def recovery_opportunities(res, md: MarketData, pricer, *, optimize: bool = True, stride: int = 1,
                           progress=None) -> pd.DataFrame:
    """Counterfactual daily recovery trajectory of every long put until its original expiry.

    One row per (tranche, valuation date) from the day after long entry to the day
    before expiry, including dates after the tranche was actually monetised or
    closed (``counterfactual_after_event``). For each configured regime discount the
    executable recovery at that regime strike is computed when reliably priceable.

    Flags:
      * ``unmatched_active`` - the tranche was an open, unmatched long on that date
        (dataset 2 = these rows);
      * ``actual_eligible`` - additionally VIX was in a regime and the holding-period /
        regime-event rules were satisfied (a real monetisation opportunity);
      * ``executed`` - the engine executed the short on that date.
    Regime-discount columns for discounts other than the prevailing regime are
    hypothetical alternatives.
    """
    cfg = res.config
    m = cfg.monetization
    regimes = m.regimes
    t = res.tranches
    if t.empty:
        return pd.DataFrame()
    t = t[t["entry_execution_date"].notna() & t["long_strike"].notna()].copy()
    if t.empty:
        return pd.DataFrame()
    costs = TransactionCostModel.from_config(cfg.execution)
    from . import vol_surface as vs
    trade_ok = ((vs.OBSERVED, vs.INTERPOLATED, vs.CONTROLLED_EXTRAPOLATION)
                if cfg.pricing.allow_controlled_extrapolation_for_trading else tuple(vs.RELIABLE_FOR_OPTIMIZATION))
    cal = md.calendar
    pos = {d: i for i, d in enumerate(cal)}
    spot, vix = md.spot.to_numpy(float), md.vix.to_numpy(float)
    discs = [r.minimum_strike_discount for r in regimes]
    hold = int(m.minimum_long_holding_period_trading_days)
    policy_hurdle = m.recovery_execution_policy == "minimum_recovery_hurdle"

    # regime index with the engine's NaN-hold convention, and upward-crossing days
    reg_idx = np.full(len(cal), -1, dtype=int)
    prev = -1
    for i, v in enumerate(vix):
        if np.isfinite(v):
            ri, _ = nt.select_regime(v, regimes)
            prev = -1 if ri is None else int(ri)
        reg_idx[i] = prev
    crossing = np.zeros(len(cal), dtype=bool)
    crossing[1:] = (reg_idx[1:] > reg_idx[:-1]) & (reg_idx[1:] >= 0)

    recs = []
    for _, r in t.iterrows():
        ent, ex = pd.Timestamp(r["entry_execution_date"]), pd.Timestamp(r["expiry_date"])
        i0 = pos.get(ent)
        if i0 is None:
            continue
        sh = pd.Timestamp(r["short_entry_execution_date"]) if pd.notna(r["short_entry_execution_date"]) else None
        closed = pd.Timestamp(r["exit_execution_date"]) if pd.notna(r.get("exit_execution_date")) else None
        recs.append((r, ent, ex, i0, sh, closed))

    jobs: dict[int, list] = {}
    for k, (r, ent, ex, i0, sh, closed) in enumerate(recs):
        i = i0 + 1
        while i < len(cal) and cal[i] < ex:
            if (i - i0) % stride == 0 or (sh is not None and cal[i] == sh):
                jobs.setdefault(i, []).append(k)
            i += 1

    rows = []
    days = sorted(jobs)
    for n_done, i in enumerate(days):
        date = cal[i]
        S, V, ri = spot[i], vix[i], reg_idx[i]
        for k in jobs[i]:
            r, ent, ex, i0, sh, closed = recs[k]
            KL = float(r["long_strike"])
            all_in = float(r["long_entry_premium"]) + float(r["long_entry_commission_points"])
            mult = float(r["contract_multiplier"])
            strikes = np.array([KL] + [KL * (1 - d) for d in discs])
            q = pricer.quote_puts(date, strikes, ex)
            net = costs.bid(q.mid) - costs.commission_points(mult)
            matched = sh is not None and date >= sh
            ended = closed is not None and date >= closed
            unmatched_active = not matched and not ended
            held = (i - i0) >= hold
            event_ok = (not m.require_new_vix_regime_event_after_entry) or bool(crossing[i0 + 1:i + 1].any())
            target = nt.recovery_target(m.premium_recovery_target, ent, ex, date)
            row = {
                "tranche_id": r["tranche_id"], "entry_date": ent, "valuation_date": date, "expiry_date": ex,
                "elapsed_calendar_days": (date - ent).days, "elapsed_trading_days": i - i0,
                "original_maturity_days": (ex - ent).days, "remaining_days": (ex - date).days,
                "life_fraction_elapsed": 1.0 - nt.remaining_life_fraction(ent, ex, date),
                "original_premium_points": all_in,
                "original_premium_base": -float(r["long_entry_cash_base"]),
                "long_value_points": float(q.mid[0]),
                "long_value_ratio": float(q.mid[0]) / all_in if all_in > 0 else np.nan,
                "long_status": str(q.status[0]),
                "entry_vix": r["initial_vix"], "vix": V, "vix_regime_index": int(ri),
                "vix_regime": regime_label(ri, regimes),
                "spx_return_since_entry": S / float(r["initial_spot"]) - 1.0,
                "initial_moneyness": KL / float(r["initial_spot"]), "current_moneyness": KL / S,
                "purchase_category": r.get("purchase_category"),
                "dynamic_target": target,
                "unmatched_active": unmatched_active, "matched": matched, "ended": ended,
                "counterfactual_after_event": matched or ended,
                "holding_satisfied": held, "regime_event_satisfied": event_ok,
                "actual_eligible": unmatched_active and ri >= 0 and held and event_ok and m.enabled,
                "executed": sh is not None and date == sh,
            }
            for j, d in enumerate(discs, start=1):
                key = _disc_key(d)
                ok = q.status[j] in trade_ok and np.isfinite(net[j])
                row[f"strike_{key}"] = strikes[j]
                row[f"status_{key}"] = str(q.status[j])
                row[f"recovery_{key}"] = float(net[j]) / all_in if ok and all_in > 0 else np.nan
                row[f"recovery_mid_{key}"] = float(q.mid[j]) / all_in if ok and all_in > 0 else np.nan
            if ri >= 0:
                key = _disc_key(discs[ri])
                row["regime_strike"] = row[f"strike_{key}"]
                row["available_recovery"] = row[f"recovery_{key}"]
                row["available_recovery_mid"] = row[f"recovery_mid_{key}"]
                row["pricing_quality"] = row[f"status_{key}"]
            else:
                row["regime_strike"] = np.nan
                row["available_recovery"] = np.nan
                row["available_recovery_mid"] = np.nan
                row["pricing_quality"] = str(q.status[0])
            row["optimized_strike"] = np.nan
            row["optimized_recovery"] = np.nan
            row["target_met"] = np.nan
            if optimize and ri >= 0 and np.isfinite(row["available_recovery"]):
                kmax = KL * (1 - discs[ri])
                floor = pricer.reliable_strike_floor(date, ex)
                floor = max(floor, 0.0) if np.isfinite(floor) else kmax
                cand = pricer.candidate_strikes(date, ex, kmax, floor, m.strike_grid_step_points)
                if len(cand):
                    qc = pricer.quote_puts(date, cand, ex)
                    netc = costs.bid(qc.mid) - costs.commission_points(mult)
                    opt = nt.optimize_short_strike(kmax, cand, netc, qc.status, all_in, target,
                                                   m.optimize_short_strike, regime_strike_statuses=trade_ok,
                                                   require_target=policy_hurdle)
                    row["target_met"] = bool(opt.target_met)
                    if opt.ok:
                        row["optimized_strike"] = float(opt.strike)
                        row["optimized_recovery"] = float(opt.recovery_ratio)
                        row["optimized_discount"] = 1.0 - float(opt.strike) / KL
            rows.append(row)
        if progress and n_done % 250 == 0:
            progress(n_done / max(len(days), 1))
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["elapsed_bucket"] = calendar_bucket(out["elapsed_calendar_days"])
    out["age_bucket"] = age_bucket(out["life_fraction_elapsed"])
    out["remaining_bucket"] = calendar_bucket(out["remaining_days"])
    out["target_achievable"] = out["available_recovery"] >= out["dynamic_target"] - 1e-12
    out = out.merge(_executed_actuals(res), on=["tranche_id", "valuation_date"], how="left")
    return out.sort_values(["tranche_id", "valuation_date"]).reset_index(drop=True)


def _executed_actuals(res) -> pd.DataFrame:
    L = res.ledger
    if L.empty:
        return pd.DataFrame(columns=["tranche_id", "valuation_date", "actual_strike", "actual_recovery"])
    s = L[L["action"] == "SELL_SHORT_PUT"]
    return pd.DataFrame({"tranche_id": s["tranche_id"], "valuation_date": pd.to_datetime(s["execution_date"]),
                         "actual_strike": s["strike"], "actual_recovery": s["premium_recovery_ratio"]})


def opportunity_set(obs: pd.DataFrame) -> pd.DataFrame:
    """Dataset 2: daily hypothetical recovery for active unmatched long puts."""
    return obs[obs["unmatched_active"]].copy() if not obs.empty else obs


# ----------------------------------------------------------------------
# Distribution statistics
# ----------------------------------------------------------------------
def _stats(g: pd.DataFrame, col: str, weight_col: str | None, target_col: str | None) -> dict:
    v = g[col].astype(float)
    ok = v.notna()
    v = v[ok]
    n = int(len(v))
    d = {"count": n, "unique_tranches": int(g.loc[ok, "tranche_id"].nunique()) if "tranche_id" in g else np.nan}
    if n == 0:
        return d | {k: np.nan for k in ("mean", "median", "p10", "p25", "p75", "p90", "max", "premium_weighted",
                                         "full_recovery_rate", "target_achievement_rate")} | {"small_sample": True}
    d.update({"mean": v.mean(), "median": v.median(), "p10": v.quantile(0.10), "p25": v.quantile(0.25),
              "p75": v.quantile(0.75), "p90": v.quantile(0.90), "max": v.max()})
    if weight_col and weight_col in g:
        w = g.loc[ok, weight_col].astype(float)
        d["premium_weighted"] = float((v * w).sum() / w.sum()) if w.sum() > 0 else np.nan
    else:
        d["premium_weighted"] = np.nan
    d["full_recovery_rate"] = float((v >= 1.0 - 1e-12).mean())
    if target_col and target_col in g:
        tg = g.loc[ok, target_col].astype(float)
        d["target_achievement_rate"] = float((v >= tg - 1e-12).mean())
    else:
        d["target_achievement_rate"] = np.nan
    d["small_sample"] = d["unique_tranches"] < SMALL_SAMPLE_TRANCHES
    return d


def bucket_stats(df: pd.DataFrame, value_col: str, by, *, weight_col: str | None = "original_premium_base",
                 target_col: str | None = "dynamic_target", weighting: str = "observation") -> pd.DataFrame:
    """Recovery distribution by bucket(s).

    ``weighting='observation'`` treats every (tranche, day) as one observation.
    ``weighting='tranche'`` first averages each tranche within the bucket, so long-lived
    positions are not over-weighted.
    """
    if df.empty or value_col not in df:
        return pd.DataFrame()
    by = [by] if isinstance(by, str) else list(by)
    d = df
    if weighting == "tranche":
        agg = {value_col: "mean"}
        for c in (weight_col, target_col):
            if c and c in d:
                agg[c] = "mean"
        d = d.groupby(by + ["tranche_id"], observed=True).agg(agg).reset_index()
    rows = []
    for key, g in d.groupby(by, observed=True, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by, key)) | _stats(g, value_col, weight_col, target_col))
    out = pd.DataFrame(rows)
    out.insert(len(by), "weighting", weighting)
    return out


def regime_age_heatmaps(opps: pd.DataFrame, col: str = "available_recovery_any") -> dict[str, pd.DataFrame]:
    """Median / P75 / P90 recovery by VIX regime (rows) and normalised hedge age (columns).

    For VIX below the first regime the first-regime discount is used (hypothetical).
    """
    if opps.empty:
        return {}
    d = opps.copy()
    first = [c for c in d.columns if c.startswith("recovery_") and not c.startswith("recovery_mid")]
    d[col] = d["available_recovery"].where(d["vix_regime_index"] >= 0, d[first[0]] if first else np.nan)
    out = {}
    for name, q in (("median", 0.5), ("p75", 0.75), ("p90", 0.9)):
        out[name] = d.pivot_table(index="vix_regime", columns="age_bucket", values=col,
                                  aggfunc=lambda s, q=q: s.quantile(q), observed=False)
    out["count"] = d.pivot_table(index="vix_regime", columns="age_bucket", values=col, aggfunc="count",
                                 observed=False)
    return out


def recovery_curves(cfg, maturity_days: int = 182, n: int = 50) -> pd.DataFrame:
    """Fixed vs configured dynamic recovery target as a function of normalised hedge age."""
    from .config import PremiumRecoveryTargetConfig
    e = pd.Timestamp("2000-01-03")
    x = e + pd.Timedelta(days=maturity_days)
    p = cfg.monetization.premium_recovery_target
    fixed = PremiumRecoveryTargetConfig("fixed", p.initial_recovery, p.minimum_recovery, p.decay_exponent)
    ages = np.linspace(0, 1, n)
    vals = [e + pd.Timedelta(days=float(a) * maturity_days) for a in ages]
    return pd.DataFrame({"life_fraction_elapsed": ages,
                         "fixed_target": [nt.recovery_target(fixed, e, x, v) for v in vals],
                         "dynamic_target": [nt.recovery_target(p, e, x, v) for v in vals]})


# ----------------------------------------------------------------------
# Investigation: why is 100% recovery rare?
# ----------------------------------------------------------------------
def recovery_investigation(res, obs: pd.DataFrame) -> dict:
    """Unit / FX / cost / boundary checks plus the economic upper bound on recovery."""
    out: dict = {}
    ex = executed_shorts(res)
    L = res.ledger
    if not ex.empty and not L.empty:
        s = L[L["action"] == "SELL_SHORT_PUT"].set_index("tranche_id")
        b = L[L["action"] == "BUY_LONG_PUT"].set_index("tranche_id")
        common = ex["tranche_id"][ex["tranche_id"].isin(s.index) & ex["tranche_id"].isin(b.index)]
        if len(common):
            # premium units: ledger cash flows (USD) / (qty * mult) must reproduce the points ratio
            tr = res.tranches.set_index("tranche_id").loc[common]
            mult = tr["contract_multiplier"]
            rec_usd = (s.loc[common, "cash_flow_usd"] / (s.loc[common, "quantity"] * mult)) / \
                      ((-b.loc[common, "cash_flow_usd"]) / (b.loc[common, "quantity"] * mult))
            out["unit_check_max_abs_diff"] = float((rec_usd - tr["premium_recovery_ratio"]).abs().max())
            out["fx_effect_mean_base_minus_points"] = float((tr["premium_recovery_ratio_base"] -
                                                             tr["premium_recovery_ratio"]).mean())
            out["matched_quantities"] = bool(np.allclose(s.loc[common, "quantity"], b.loc[common, "quantity"]))
            # the short leg has no separate expiry field: it settles on the tranche expiry, which must equal
            # the expiry booked for the long leg
            out["identical_expiries"] = bool((pd.to_datetime(tr["expiry_date"]) ==
                                              pd.to_datetime(b.loc[common, "expiry"])).all())
            cost_drag = (s.loc[common, "mid_price"] - s.loc[common, "execution_price"]) / \
                        (tr["long_entry_premium"] + tr["long_entry_commission_points"])
            long_drag = (b.loc[common, "execution_price"] - b.loc[common, "mid_price"]) / b.loc[common, "mid_price"]
            out["avg_short_cost_drag_recovery_pts"] = float(cost_drag.mean())
            out["avg_long_entry_spread_pct_of_mid"] = float(long_drag.mean())
        out["n_executed"] = int(len(ex))
        out["n_full_recovery"] = int(ex["full_original_recovery"].sum())
        out["max_executed_recovery"] = float(ex["premium_recovery_ratio"].max())
        out["pct_optimized"] = float(ex["optimized"].mean())
        out["pct_regime_strike_binding"] = float((ex["actual_discount"] - ex["regime_discount"]).abs().lt(1e-9).mean())
        out["avg_elapsed_days_at_monetization"] = float(ex["elapsed_calendar_days"].mean())
        out["median_elapsed_days_at_monetization"] = float(ex["elapsed_calendar_days"].median())
    if obs is not None and not obs.empty:
        u = obs[obs["unmatched_active"]]
        cols = [c for c in obs.columns if c.startswith("recovery_") and not c.startswith("recovery_mid")]
        per = u.groupby("tranche_id")[cols].max() if len(u) else pd.DataFrame()
        if len(per):
            out["pct_tranches_ever_100pct_while_unmatched"] = {c: float((per[c] >= 1).mean()) for c in cols}
            out["max_available_recovery_while_unmatched"] = {c: float(per[c].max()) for c in cols}
        el = u[u["actual_eligible"]]
        if len(el):
            out["eligible_days"] = int(len(el))
            out["pct_eligible_days_target_achievable"] = float(el["target_achievable"].mean())
            out["pct_eligible_days_full_recovery_available"] = float((el["available_recovery"] >= 1).mean())
            out["pct_eligible_days_optimizer_active"] = float((el["optimized_recovery"].notna() &
                                                               (el["optimized_strike"] < el["regime_strike"] - 1e-9)).mean())
            out["avg_mid_vs_exec_recovery_gap"] = float((el["available_recovery_mid"] - el["available_recovery"]).mean())
        q = obs["pricing_quality"].value_counts(normalize=True)
        out["pricing_quality_mix"] = {k: float(v) for k, v in q.items()}
        out["pct_regime_strike_unpriceable"] = float(obs.loc[obs["vix_regime_index"] >= 0, "available_recovery"]
                                                     .isna().mean()) if (obs["vix_regime_index"] >= 0).any() else np.nan
        lv = u.groupby("tranche_id")["long_value_ratio"].max() if len(u) else pd.Series(dtype=float)
        if len(lv):
            out["pct_tranches_long_value_ever_above_entry_premium"] = float((lv >= 1).mean())
    return out


def first_regime_opportunity_cost(res, obs: pd.DataFrame) -> pd.DataFrame:
    """For tranches monetised in the first VIX regime: the best counterfactual recovery available
    later (before original expiry) at higher regimes, had the long been retained."""
    ex = executed_shorts(res)
    if ex.empty or obs.empty:
        return pd.DataFrame()
    regimes = res.config.monetization.regimes
    first = ex[ex["vix_regime"] == regime_label(0, regimes)]
    rows = []
    for _, r in first.iterrows():
        later = obs[(obs["tranche_id"] == r["tranche_id"]) & (obs["valuation_date"] > r["short_date"])]
        row = {"tranche_id": r["tranche_id"], "short_date": r["short_date"],
               "actual_recovery": r["premium_recovery_ratio"], "elapsed_days": r["elapsed_calendar_days"],
               "later_peak_vix": float(later["vix"].max()) if len(later) else np.nan}
        for k in range(1, len(regimes)):
            key = _disc_key(regimes[k].minimum_strike_discount)
            sub = later[later["vix_regime_index"] >= k]
            row[f"reached_regime_{k + 1}"] = bool(len(sub))
            row[f"best_later_recovery_regime_{k + 1}"] = float(sub[f"recovery_{key}"].max()) if len(sub) else np.nan
        row["best_later_long_value_ratio"] = float(later["long_value_ratio"].max()) if len(later) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Early exit / spread utilisation
# ----------------------------------------------------------------------
def utilization_diagnostics(res) -> dict:
    t = res.tranches
    if t.empty or "max_spread_utilization" not in t:
        return {"n_spreads": 0}
    s = t[t["short_quantity"] > 0]
    mu = s["max_spread_utilization"].astype(float)
    ev = res.events
    out = {
        "n_spreads": int(len(s)),
        "n_with_utilization": int(mu.notna().sum()),
        "max_utilization_distribution": mu.describe(percentiles=[.1, .25, .5, .75, .9]).to_dict(),
        "reached": {f"{th:.0%}": {"count": int((mu >= th).sum()),
                                  "pct": float((mu >= th).mean()) if len(mu) else np.nan}
                    for th in UTILIZATION_THRESHOLDS},
        "exit_threshold": res.config.exit.early_exit_spread_value_ratio,
        "exit_signals": int((ev["event"] == "EXIT_SIGNAL").sum()) if not ev.empty else 0,
        "exit_signal_count_tranches": int(s["exit_signal_count"].sum()),
        "failed_revalidations": int(s["exit_cancel_count"].sum()),
        "executed_exits": int((s["position_status"] == "CLOSED_EARLY").sum()),
    }
    if mu.notna().any():
        out["avg_remaining_days_at_max"] = float(s["max_utilization_remaining_days"].mean())
        out["avg_vix_at_max"] = float(s["max_utilization_vix"].mean())
        out["avg_spx_return_at_max"] = float(s["max_utilization_spx_return"].mean())
        ent = pd.to_datetime(s["short_entry_execution_date"])
        out["avg_days_from_short_to_max"] = float((pd.to_datetime(s["max_utilization_date"]) - ent).dt.days.mean())
    return out


def utilization_table(res) -> pd.DataFrame:
    t = res.tranches
    if t.empty or "max_spread_utilization" not in t:
        return pd.DataFrame()
    s = t[t["short_quantity"] > 0]
    cols = ["tranche_id", "entry_execution_date", "short_entry_execution_date", "expiry_date", "long_strike",
            "short_strike", "max_spread_utilization", "max_utilization_date", "max_utilization_remaining_days",
            "max_utilization_vix", "max_utilization_spx_return", "exit_signal_count", "exit_cancel_count",
            "position_status", "exit_reason", "realized_pnl"]
    return s[[c for c in cols if c in s]].reset_index(drop=True)


def verify_utilization(res, md: MarketData, pricer, sample: int = 200, seed: int = 0) -> dict:
    """Independent recomputation of executable utilisation for a random sample of spread-days."""
    u = res.spread_utilization
    if u is None or u.empty:
        return {"n": 0}
    costs = TransactionCostModel.from_config(res.config.execution)
    t = res.tranches.set_index("tranche_id")
    smp = u.sample(min(sample, len(u)), random_state=seed)
    diffs, pnl_vs_value = [], []
    for _, r in smp.iterrows():
        tr = t.loc[r["tranche_id"]]
        KL, KS = float(tr["long_strike"]), float(tr["short_strike"])
        q = pricer.quote_puts(pd.Timestamp(r["date"]), [KL, KS], pd.Timestamp(tr["expiry_date"]))
        comm = costs.commission_points(float(tr["contract_multiplier"]))
        val = float(costs.bid(q.mid[0]) - costs.ask(q.mid[1]) - 2 * comm)
        diffs.append(abs(val / (KL - KS) - r["utilization"]))
        # spread value ratio vs trade P&L: P&L also nets the original net premium paid
        net_paid = float(tr["long_entry_premium"] + tr["long_entry_commission_points"]
                         - tr["premium_recovery_ratio"] * (tr["long_entry_premium"] + tr["long_entry_commission_points"]))
        pnl_vs_value.append((val - net_paid) / (KL - KS))
    return {"n": len(diffs), "max_abs_diff": float(np.max(diffs)),
            "avg_utilization": float(smp["utilization"].mean()),
            "avg_trade_pnl_as_pct_of_max_payoff": float(np.mean(pnl_vs_value))}


def hold_to_maturity_counterfactual(res, md: MarketData) -> pd.DataFrame:
    """Early-closed spreads: realised exit proceeds vs settlement value had they been held."""
    t = res.tranches
    if t.empty:
        return pd.DataFrame()
    e = t[t["position_status"] == "CLOSED_EARLY"]
    rows = []
    for _, r in e.iterrows():
        ex = pd.Timestamp(r["expiry_date"])
        if ex > md.calendar[-1]:
            continue
        i = md.calendar.searchsorted(ex)
        i = min(i, len(md.calendar) - 1)
        ST, X = float(md.spot.iloc[i]), float(md.fx.iloc[i])
        q, mult = float(r["long_quantity"]), float(r["contract_multiplier"])
        pay = (max(r["long_strike"] - ST, 0) - max(r["short_strike"] - ST, 0)) * q * mult * X
        rows.append({"tranche_id": r["tranche_id"], "exit_date": r["exit_execution_date"], "expiry_date": ex,
                     "exit_proceeds_base": r["exit_cash_base"], "hold_to_maturity_payoff_base": pay,
                     "hold_minus_exit_base": pay - r["exit_cash_base"], "settlement_spot": ST})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Structural replenishment economics
# ----------------------------------------------------------------------
def replenishment_diagnostics(res) -> dict:
    from .analytics import episodes
    d, L, t, ev = res.daily, res.ledger, res.tranches, res.events
    out: dict = {}
    if not L.empty and "purchase_category" in L:
        b = L[L["action"] == "BUY_LONG_PUT"].copy()
        b["premium_base"] = -b["cash_flow_base"]
        g = b.groupby("purchase_category", dropna=False)
        out["by_category"] = pd.DataFrame({"count": g.size(), "premium_base": g["premium_base"].sum(),
                                           "avg_entry_vix": g["vix"].mean(),
                                           "structural_notional": g["structural_notional"].sum(),
                                           "opportunistic_notional": g["opportunistic_notional"].sum()}).reset_index()
        out["by_trigger"] = b["deficit_trigger"].fillna("none (opportunistic only)").value_counts().to_dict()
        out["n_vix_bypass_purchases"] = int(b["vix_above_entry_threshold"].fillna(False).astype(bool).sum())
        out["premium_vix_bypass_base"] = float(b.loc[b["vix_above_entry_threshold"].fillna(False).astype(bool),
                                                     "premium_base"].sum())
        lim = b["limited_by"] if "limited_by" in b else pd.Series(dtype=object)
        lim = lim.map(lambda v: tuple(v) if isinstance(v, (list, tuple)) else ((v,) if isinstance(v, str) and v else ()))
        out["n_risk_limited_purchases"] = int(lim.map(bool).sum())
        out["risk_limits_binding"] = pd.Series([x for v in lim for x in v]).value_counts().to_dict()
        out["coverage_transactions"] = L[["execution_date", "tranche_id", "action", "purchase_category",
                                          "deficit_trigger", "coverage_before", "coverage_after", "limited_by"]
                                         ].copy() if "coverage_before" in L else pd.DataFrame()
    if not d.empty:
        below = d["below_minimum_coverage"].astype(bool)
        sb = d["sizing_basis"].replace(0, np.nan)
        deficit = (d["structural_deficit"] / sb).where(below)
        ep = episodes(below)
        out["days_below_minimum"] = int(below.sum())
        out["avg_deficit_pct_basis_when_below"] = float(deficit.mean()) if below.any() else 0.0
        out["max_deficit_pct_basis"] = float(deficit.max()) if below.any() else 0.0
        out["longest_breach_days"] = int(ep["trading_days"].max()) if len(ep) else 0
        out["undercoverage_causes"] = d.loc[below, "undercoverage_cause"].value_counts().to_dict()
        out["max_gross_long_coverage"] = float(d["gross_long_coverage"].max())
        out["min_effective_coverage"] = float(d["effective_coverage"].min())
        out["avg_effective_coverage"] = float(d["effective_coverage"].mean())
        out["max_cash_deficit_base"] = float(-d["cash"].clip(upper=0).min()) if (d["cash"] < 0).any() else 0.0
        out["max_cash_deficit_pct_nav"] = float((-d["cash"].clip(upper=0) / d["original_nav"]).max())
        # Material breaches exclude the initial ramp (no inventory before the first fill) and ROUNDING days
        # (deficit below the structural minimum trade size, tolerated by design).
        a = res.config.accumulation
        reached = d["effective_coverage"] >= a.minimum_effective_coverage - a.structural_minimum_trade_coverage - 1e-12
        if reached.any():
            post = d.loc[reached.idxmax():]
            mat = post["below_minimum_coverage"].astype(bool) & (post["undercoverage_cause"] != "ROUNDING")
            mep = episodes(mat)
            out["ramp_end_date"] = reached.idxmax().date()
            out["min_effective_coverage_after_ramp"] = float(post["effective_coverage"].min())
            out["days_materially_below_minimum"] = int(mat.sum())
            out["longest_material_breach_days"] = int(mep["trading_days"].max()) if len(mep) else 0
            dpost = (post["structural_deficit"] / post["sizing_basis"].replace(0, np.nan))
            out["max_deficit_pct_basis_after_ramp"] = float(dpost.max()) if len(dpost) else 0.0
            out["material_undercoverage_causes"] = post.loc[mat, "undercoverage_cause"].value_counts().to_dict()
    if not t.empty and "holding_blocked_days" in t:
        out["holding_blocked_days"] = int(t["holding_blocked_days"].sum())
        out["regime_event_blocked_days"] = int(t["regime_event_blocked_days"].sum())
        out["hurdle_blocked_days"] = int(t["hurdle_blocked_days"].sum())
        out["tranches_blocked_by_holding"] = int((t["holding_blocked_days"] > 0).sum())
        out["tranches_blocked_by_regime_event"] = int((t["regime_event_blocked_days"] > 0).sum())
        out["tranches_blocked_by_hurdle"] = int((t["hurdle_blocked_days"] > 0).sum())
    out["short_signal_blocked_events"] = {}
    if not ev.empty and "event" in ev and "reason" in ev:
        blk = ev[ev["event"] == "SHORT_SIGNAL_BLOCKED"]
        out["short_signal_blocked_events"] = blk["reason"].astype(str).str.split(":").str[0].value_counts().to_dict()
    out.update(_monetization_cycles(res))
    return out


def _monetization_cycles(res) -> dict:
    """Repetitive monetisation/replenishment: a short sale followed within ``window`` trading days by a
    structural purchase that is itself monetised (buy -> sell -> buy -> sell chains)."""
    L = res.ledger
    if L.empty or "deficit_trigger" not in L:
        return {"n_replenish_after_monetization": 0, "n_monetization_cycles": 0, "max_cycle_chain": 0}
    b = L[(L["action"] == "BUY_LONG_PUT") & (L["deficit_trigger"] == "short_monetization")]
    sold = set(L.loc[L["action"] == "SELL_SHORT_PUT", "tranche_id"])
    cyc = b[b["tranche_id"].isin(sold)]
    # chain length: consecutive cycles whose short sale triggers the next replenishment
    s = L[L["action"] == "SELL_SHORT_PUT"].sort_values("execution_date")
    chain, best, last_cycle = 0, 0, None
    for _, r in s.iterrows():
        if r["tranche_id"] in set(cyc["tranche_id"]):
            chain = chain + 1 if last_cycle is not None else 1
            last_cycle = r["execution_date"]
        else:
            chain, last_cycle = 0, None
        best = max(best, chain)
    return {"n_replenish_after_monetization": int(len(b)), "n_monetization_cycles": int(len(cyc)),
            "max_cycle_chain": int(best)}


def v11_kpis(res) -> dict:
    """Compact V1.1 KPIs for comparison tables (no pricing required)."""
    ex = executed_shorts(res)
    rep = replenishment_diagnostics(res)
    ut = utilization_diagnostics(res)
    L = res.ledger
    n_long = int((L["action"] == "BUY_LONG_PUT").sum()) if not L.empty else 0
    n_short = int((L["action"] == "SELL_SHORT_PUT").sum()) if not L.empty else 0
    k = {
        "n_long_trades": n_long, "n_short_trades": n_short,
        "min_effective_coverage": rep.get("min_effective_coverage"),
        "avg_effective_coverage": rep.get("avg_effective_coverage"),
        "days_below_minimum": rep.get("days_below_minimum"),
        "longest_breach_days": rep.get("longest_breach_days"),
        "min_effective_coverage_after_ramp": rep.get("min_effective_coverage_after_ramp"),
        "days_materially_below_minimum": rep.get("days_materially_below_minimum"),
        "longest_material_breach_days": rep.get("longest_material_breach_days"),
        "max_deficit_pct_basis_after_ramp": rep.get("max_deficit_pct_basis_after_ramp"),
        "holding_blocked_days": rep.get("holding_blocked_days", 0),
        "regime_event_blocked_days": rep.get("regime_event_blocked_days", 0),
        "hurdle_blocked_days": rep.get("hurdle_blocked_days", 0),
        "max_gross_long_coverage": rep.get("max_gross_long_coverage"),
        "max_cash_deficit_pct_nav": rep.get("max_cash_deficit_pct_nav"),
        "n_vix_bypass_purchases": rep.get("n_vix_bypass_purchases", 0),
        "n_monetization_cycles": rep.get("n_monetization_cycles", 0),
        "max_spread_utilization": ut.get("max_utilization_distribution", {}).get("max", np.nan),
        "n_early_exits": ut.get("executed_exits", 0),
    }
    if not ex.empty:
        w = ex["long_premium_base"]
        regs = ex["vix_regime"].value_counts().to_dict()
        k.update({
            "avg_recovery": float(ex["premium_recovery_ratio"].mean()),
            "premium_weighted_recovery": float(ex["short_premium_base"].sum() / w.sum()) if w.sum() > 0 else np.nan,
            "target_achievement_rate": float(ex["dynamic_target_achieved"].mean()),
            "full_recovery_rate": float(ex["full_original_recovery"].mean()),
            "avg_monetization_age_days": float(ex["elapsed_calendar_days"].mean()),
            "avg_monetization_life_fraction": float(ex["life_fraction_elapsed"].mean()),
            "avg_optimized_discount": float(ex["actual_discount"].mean()),
            "optimization_success_rate": float(ex["optimized"].mean()),
            "monetizations_by_regime": regs,
        })
    else:
        k.update({c: np.nan for c in ("avg_recovery", "premium_weighted_recovery", "target_achievement_rate",
                                      "full_recovery_rate", "avg_monetization_age_days",
                                      "avg_monetization_life_fraction", "avg_optimized_discount",
                                      "optimization_success_rate")})
        k["monetizations_by_regime"] = {}
    return k
