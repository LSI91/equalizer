"""V1.1 staged historical research (Stage A/B/C) on the cached Bloomberg data.

Usage (offline, cache only)::

    python -m helpers.put_spread_overlay.research --out docs/put_spread_overlay/research_v11 --workers 6

Every variant shares the portfolio, pricing, FX, execution and financing assumptions;
only the V1.1 rules under study differ. Results are descriptive in-sample statistics:
nothing here selects an "optimal" configuration.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .config import StrategyConfig

PERIODS = {"2005": dt.date(2005, 1, 3), "2010": dt.date(2010, 10, 19)}
END = dt.date(2026, 12, 18)
BASE_CCY = "CHF"
DEGRADED_BEFORE = pd.Timestamp("2010-10-19")
GFC_DEMO = ("2007-01-01", "2009-12-31")
STRESS = {
    "2007-09 GFC": ("2007-07-02", "2009-03-31"),
    "2011": ("2011-07-22", "2011-10-03"),
    "Q4 2018": ("2018-09-20", "2018-12-24"),
    "COVID-19": ("2020-02-19", "2020-03-23"),
    "2022": ("2022-01-03", "2022-10-12"),
}
DETAIL = ("A0_v1_legacy", "A1_mand_H0", "A4_mand_H20", "B2_linear20_opt", "B3_linear20_hurdle")
OPPORTUNITY = ("A0_v1_legacy", "B2_linear20_opt", "B3_linear20_hurdle")

_FIXED = {"monetization.premium_recovery_target.mode": "fixed",
          "monetization.premium_recovery_target.initial_recovery": 1.0}


def _cfg(updates: dict) -> StrategyConfig:
    return StrategyConfig(enabled=True).with_updates(updates).validated()


def stage_variants() -> dict[str, tuple[str, str, StrategyConfig]]:
    """name -> (stage, description, config). Stage B/C share H=20, mandatory minimum, no regime-event rule."""
    v: dict[str, tuple[str, str, StrategyConfig]] = {}
    v["A0_v1_legacy"] = ("A", "Original V1 (VIX-gated minimum, H=0, fixed 100%)",
                         StrategyConfig.legacy_v1(enabled=True).validated())
    for k, h in enumerate((0, 5, 10, 20, 40), start=1):
        v[f"A{k}_mand_H{h}"] = ("A", f"Mandatory minimum, holding {h}d, fixed 100%, optimisation-only",
                                _cfg({"accumulation.minimum_coverage_override": True,
                                      "monetization.minimum_long_holding_period_trading_days": h,
                                      "monetization.require_new_vix_regime_event_after_entry": False,
                                      "monetization.recovery_execution_policy": "optimization_only", **_FIXED}))
    v["A6_mand_H20_regime_event"] = ("A", "Mandatory minimum, holding 20d, new regime crossing, fixed 100%",
                                     _cfg({"accumulation.minimum_coverage_override": True,
                                           "monetization.minimum_long_holding_period_trading_days": 20,
                                           "monetization.require_new_vix_regime_event_after_entry": True,
                                           "monetization.recovery_execution_policy": "optimization_only", **_FIXED}))
    common = {"accumulation.minimum_coverage_override": True,
              "monetization.minimum_long_holding_period_trading_days": 20,
              "monetization.require_new_vix_regime_event_after_entry": False}
    lin20 = {"monetization.premium_recovery_target.mode": "time_decay",
             "monetization.premium_recovery_target.initial_recovery": 1.0,
             "monetization.premium_recovery_target.minimum_recovery": 0.20,
             "monetization.premium_recovery_target.decay_exponent": 1.0}
    for name, desc, tgt, pol in (("B1_fixed100_opt", "Fixed 100%, optimisation-only", _FIXED, "optimization_only"),
                                 ("B2_linear20_opt", "Linear, 20% floor, optimisation-only", lin20,
                                  "optimization_only"),
                                 ("B3_linear20_hurdle", "Linear, 20% floor, minimum-recovery hurdle", lin20,
                                  "minimum_recovery_hurdle"),
                                 ("B4_fixed100_hurdle", "Fixed 100%, minimum-recovery hurdle", _FIXED,
                                  "minimum_recovery_hurdle")):
        v[name] = ("B", desc, _cfg({**common, **tgt, "monetization.recovery_execution_policy": pol}))
    for floor in (0.0, 0.2, 0.4):
        for ex in (0.5, 1.0, 2.0):
            for pol, tag in (("optimization_only", "opt"), ("minimum_recovery_hurdle", "hurdle")):
                v[f"C_f{int(floor * 100):02d}_e{ex:g}_{tag}"] = (
                    "C", f"Floor {floor:.0%}, exponent {ex:g}, {pol}",
                    _cfg({**common, "monetization.premium_recovery_target.mode": "time_decay",
                          "monetization.premium_recovery_target.initial_recovery": 1.0,
                          "monetization.premium_recovery_target.minimum_recovery": floor,
                          "monetization.premium_recovery_target.decay_exponent": ex,
                          "monetization.recovery_execution_policy": pol}))
    return v


# ----------------------------------------------------------------------
# Worker side
# ----------------------------------------------------------------------
_CTX: dict = {}


def _context(period: str):
    if period not in _CTX:
        from .engine import PortfolioInputs
        from .market_data import load_market_data
        from .pricing import SurfacePricingEngine
        md = load_market_data(PERIODS[period], END, BASE_CCY)
        usd = md.spot * md.fx
        nav = 100e6 * usd / usd.iloc[0]
        pf = PortfolioInputs(nav=nav, sizing_basis=nav, description=f"SPX proxy in {BASE_CCY}")
        pr = SurfacePricingEngine.from_config(StrategyConfig().pricing, md, cache_size=len(md.calendar) + 1)
        _CTX[period] = (md, pf, pr)
    return _CTX[period]


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, dt.date)):
        return str(x)[:10]
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient="records")
    return x


def _stress(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, (a, b) in STRESS.items():
        w = d.loc[a:b]
        if len(w) < 2:
            continue
        pre = d.loc[:a]
        base = pre.iloc[-1] if len(pre) else w.iloc[0]
        o, h = w["original_nav"], w["hedged_nav"]
        dd = lambda s: float((s / s.cummax() - 1).min())  # noqa: E731
        rows.append({"window": name, "start": w.index[0].date(), "end": w.index[-1].date(),
                     "degraded_data": bool(w.index[0] < DEGRADED_BEFORE),
                     "spx_return": w["spot"].iloc[-1] / base["spot"] - 1,
                     "original_return": o.iloc[-1] / base["original_nav"] - 1,
                     "hedged_return": h.iloc[-1] / base["hedged_nav"] - 1,
                     "original_max_dd": dd(o), "hedged_max_dd": dd(h),
                     "overlay_pnl_pct_nav": (w["overlay_contribution"].iloc[-1] - base["overlay_contribution"])
                     / base["original_nav"],
                     "coverage_at_start": float(base["effective_coverage"]),
                     "min_coverage_in_window": float(w["effective_coverage"].min()),
                     "peak_vix": float(w["vix"].max())})
    return pd.DataFrame(rows)


def run_variant(period: str, name: str, cfg: StrategyConfig, detail: bool, opportunity: bool) -> dict:
    from . import analytics as an
    from . import diagnostics as dg
    from .engine import run_backtest
    md, pf, pr = _context(period)
    t0 = time.time()
    res = run_backtest(cfg, md, pf, pr)
    out = {"period": period, "name": name, "run_seconds": time.time() - t0}
    row = an.headline_row(name, res)
    v = dg.v11_kpis(res)
    for k in ("avg_effective_coverage", "longest_breach_days", "max_cash_deficit_pct_nav", "full_recovery_rate",
              "avg_optimized_discount", "avg_monetization_life_fraction", "n_monetization_cycles",
              "n_vix_bypass_purchases", "min_effective_coverage_after_ramp", "days_materially_below_minimum",
              "longest_material_breach_days", "max_deficit_pct_basis_after_ramp", "holding_blocked_days",
              "regime_event_blocked_days", "hurdle_blocked_days"):
        row[k] = v.get(k)
    for reg, n in (v.get("monetizations_by_regime") or {}).items():
        row[f"n_mon[{reg}]"] = n
    s = an.summary(res)
    row["original_cagr"] = s["original"].get("cagr")
    row["original_max_drawdown"] = s["original"].get("max_drawdown")
    row["original_es99_1d"] = s["original"].get("es99_1d")
    row["final_cash_pct_nav"] = float(res.daily["cash"].iloc[-1] / res.daily["original_nav"].iloc[-1])
    out["row"] = row
    out["stress"] = _stress(res.daily)
    if detail:
        d = res.daily
        cols = [c for c in ("spot", "vix", "effective_coverage", "gross_long_coverage", "cash", "overlay_contribution",
                            "original_nav", "hedged_nav", "below_minimum_coverage", "undercoverage_cause",
                            "structural_deficit", "sizing_basis") if c in d]
        out["daily"] = d[cols].copy()
        L = res.ledger
        keep = [c for c in ("execution_date", "signal_date", "tranche_id", "action", "strike", "quantity", "vix",
                            "purchase_category", "deficit_trigger", "coverage_before", "coverage_after",
                            "premium_recovery_ratio", "dynamic_recovery_target", "cash_flow_base") if c in L]
        out["ledger"] = L[keep].copy() if not L.empty else L
        out["executed"] = dg.executed_shorts(res)
        out["util_table"] = dg.utilization_table(res)
        out["util"] = dg.utilization_diagnostics(res)
        out["util_verify"] = dg.verify_utilization(res, md, pr, sample=300)
        out["htm"] = dg.hold_to_maturity_counterfactual(res, md)
        out["replenishment"] = dg.replenishment_diagnostics(res)
        out["curves"] = dg.recovery_curves(cfg)
    if opportunity:
        t0 = time.time()
        obs = dg.recovery_opportunities(res, md, pr)
        out["obs"] = obs
        out["investigation"] = dg.recovery_investigation(res, obs)
        out["first_regime_cost"] = dg.first_regime_opportunity_cost(res, obs)
        out["obs_seconds"] = time.time() - t0
    return out


def _job(args):
    return run_variant(*args)


# ----------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------
def run_all(out_dir: str, workers: int = 6, periods=("2005", "2010"), only: list[str] | None = None) -> dict:
    from .engine import config_hash
    variants = stage_variants()
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    # identical configurations run once (e.g. A4 == B1, C_f20_e1_* == B2/B3)
    by_hash: dict[str, str] = {}
    alias: dict[str, str] = {}
    for name, (_, _, cfg) in variants.items():
        h = config_hash(cfg)
        alias[name] = by_hash.setdefault(h, name)
    jobs = [(p, n, variants[n][2], n in DETAIL and p == "2005", n in OPPORTUNITY and p == "2005")
            for p in periods for n in variants if alias[n] == n]
    results: dict[tuple[str, str], dict] = {}
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, j): j[:2] for j in sorted(jobs, key=lambda j: -(j[3] + 2 * j[4]))}
        for f in as_completed(futs):
            r = f.result()
            results[(r["period"], r["name"])] = r
            print(f"[{time.time() - t0:6.0f}s] {r['period']} {r['name']} ({r['run_seconds']:.0f}s"
                  + (f", opp {r['obs_seconds']:.0f}s" if "obs_seconds" in r else "") + ")", flush=True)
    for name, base in alias.items():
        for p in periods:
            if name != base and (p, base) in results:
                r = dict(results[(p, base)])
                r["name"] = name
                r["row"] = dict(r["row"], strategy=name)
                results[(p, name)] = r
    meta = {"variants": {k: {"stage": s, "description": d, "alias_of": alias[k]} for k, (s, d, _) in variants.items()},
            "periods": {k: str(v) for k, v in PERIODS.items()}, "end": str(END), "base_ccy": BASE_CCY}
    with open(os.path.join(out_dir, "raw_results.pkl"), "wb") as fh:
        pickle.dump({"meta": meta, "results": results}, fh)
    return {"meta": meta, "results": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=os.path.join("docs", "put_spread_overlay", "research_v11"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--periods", nargs="*", default=["2005", "2010"])
    a = ap.parse_args()
    run_all(a.out, a.workers, tuple(a.periods), a.only)
    from .research_report import build_report
    build_report(a.out)
