"""Bloomberg market data discovery & diagnostics.

Usage (Bloomberg Terminal running):
    python -m helpers.put_spread_overlay.discovery [--start 2004-01-01] [--skip-download]

Steps
1. API field discovery (//blp/apiflds FieldSearch + FieldInfo) for IV, forward
   and dividend fields.
2. Full-history requests of the overlay catalogue into the cache (incremental).
3. Data validation per series: date range, % valid vs the SPX calendar,
   longest gap, implausible values, request/entitlement errors.
4. Surface coverage matrix (tenor x moneyness: first date, completeness).
5. Alternative fields probes (fixed-moneyness *_IMPVOL_*MNY_DF, delta IV).
6. Listed SPX option probes: reference data + synthetic vs listed price/IV.
7. Writes MARKET_DATA_DISCOVERY_REPORT.md and discovery_results.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os

import numpy as np
import pandas as pd

from . import bloomberg as bbg
from . import market_data as mdm
from .pricing import SurfacePricingEngine

_DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "put_spread_overlay")

SEARCH_TERMS = ["implied volatility moneyness", "IVOL moneyness", "implied forward", "IVOL delta",
                "implied dividend", "dividend yield index"]
FIELDS_TO_DOCUMENT = ["IVOL_MONEYNESS", "IVOL_IMPLIED_FORWARD", "IVOL_DELTA", "IVOL_MATURITY",
                      "IVOL_MONEYNESS_LEVEL", "6MTH_IMPVOL_90.0%MNY_DF", "12MTH_IMPVOL_90.0%MNY_DF",
                      "EQY_DVD_YLD_12M", "BEST_DIV_YLD", "PX_BID", "PX_ASK", "IVOL_MID", "OPT_CONT_SIZE"]
ALT_FIELDS = [("SPX Index", "6MTH_IMPVOL_90.0%MNY_DF", {}), ("SPX Index", "12MTH_IMPVOL_90.0%MNY_DF", {}),
              ("SPX Index", "3MTH_IMPVOL_80%MNY_DF", {}),
              ("SPX Index", "IVOL_DELTA", {"IVOL_MATURITY": "MATURITY_180D", "IVOL_DELTA_LEVEL": "DELTA_LVL_25",
                                           "IVOL_DELTA_PUT_OR_CALL": "IVOL_PUT"}),
              ("SPX Index", "EQY_DVD_YLD_12M", {}), ("SPX Index", "BEST_DIV_YLD", {})]
LISTED_PROBES = ["SPX US 12/20/24 P5000 Index", "SPX US 12/15/23 P3800 Index", "SPX US 06/21/24 P4700 Index",
                 "SPX US 12/16/22 P3500 Index", "SPX US 06/18/21 P3400 Index", "SPX US 12/18/20 P2800 Index",
                 "SPX US 12/19/25 P5400 Index", "SPX US 06/20/25 P4800 Index"]


def _series_stats(s: pd.Series, cal: pd.DatetimeIndex) -> dict:
    s = s.dropna()
    if s.empty:
        return {"first": None, "last": None, "n_obs": 0, "pct_valid_in_range": 0.0, "longest_gap_days": None}
    rng = cal[(cal >= s.index[0]) & (cal <= s.index[-1])]
    present = s.index.intersection(rng)
    missing = rng.difference(s.index)
    longest = 0
    if len(missing):
        run = (pd.Series(1, index=missing).reindex(rng).fillna(0).astype(int))
        grp = (run != run.shift()).cumsum()
        longest = int(run.groupby(grp).sum().max())
    return {"first": str(s.index[0].date()), "last": str(s.index[-1].date()), "n_obs": int(len(s)),
            "pct_valid_in_range": round(100 * len(present) / max(len(rng), 1), 2),
            "longest_gap_trading_days": longest, "min": float(s.min()), "max": float(s.max())}


def run_discovery(start=dt.date(2004, 1, 1), end=None, base_currency="CHF", download=True, cache=None,
                  out_dir=_DOCS, progress=print) -> dict:
    end = end or mdm.last_completed_session()
    cache = cache or mdm.MarketDataCache()
    out: dict = {"run_at": dt.datetime.now().isoformat(timespec="seconds"), "start": str(start), "end": str(end),
                 "base_currency": base_currency, "bloomberg_available": bbg.is_available()}
    if not out["bloomberg_available"]:
        out["error"] = "Bloomberg session unavailable: live validation outstanding"
    else:
        progress("1/6 field discovery")
        out["field_search"] = {t: bbg.field_search(t, 25) for t in SEARCH_TERMS}
        out["field_info"] = bbg.field_info(FIELDS_TO_DOCUMENT)
    specs = mdm.series_catalog(base_currency)
    if download and out["bloomberg_available"]:
        progress("2/6 downloading catalogue (incremental)")
        log = mdm.update_cache(cache, specs, start, end,
                               progress=lambda i, n, k: progress(f"   {i}/{n} {k}") if i % 10 == 0 else None)
        out["download_log"] = log.assign(start=log["start"].astype(str), end=log["end"].astype(str)).to_dict("records")
    progress("3/6 series validation")
    raw = cache.read([s.key for s in specs], start, end)
    cal = raw["SPX_SPOT"].dropna().index if "SPX_SPOT" in raw else pd.DatetimeIndex([])
    errs = cache.fetch_log(5000)
    errs = errs[errs["status"] != "OK"]
    series = {}
    for s in specs:
        st = _series_stats(raw[s.key] if s.key in raw else pd.Series(dtype=float), cal)
        st.update({"security": s.security, "field": s.field, "overrides": s.overrides_dict, "role": s.role})
        e = errs[errs["series_key"] == s.key]["message"].tolist()
        st["errors"] = e[:3]
        series[s.key] = st
    out["series"] = series
    # plausibility checks
    issues = []
    for t in mdm.IV_TENORS_DAYS:
        for lvl in mdm.IV_MONEYNESS_LEVELS:
            k = mdm.iv_key(t, lvl)
            if k in raw:
                v = raw[k].dropna()
                bad = ((v < 1) | (v > 300)).sum()
                if bad:
                    issues.append(f"{k}: {int(bad)} vols outside [1%, 300%]")
        fk = mdm.fwd_key(t)
        if fk in raw and "SPX_SPOT" in raw:
            ratio = (raw[fk] / raw["SPX_SPOT"]).dropna()
            bad = ((ratio < 0.8) | (ratio > 1.2)).sum()
            if bad:
                issues.append(f"{fk}: {int(bad)} forwards deviating > 20% from spot")
    out["plausibility_issues"] = issues
    # coverage matrix
    progress("4/6 surface coverage")
    cov = {}
    for t in mdm.IV_TENORS_DAYS:
        cov[f"{t}D"] = {f"{lvl:g}": series[mdm.iv_key(t, lvl)]["first"] for lvl in mdm.IV_MONEYNESS_LEVELS}
    out["surface_first_dates"] = cov
    full = {}
    for t in mdm.IV_TENORS_DAYS:
        keys = [mdm.iv_key(t, lvl) for lvl in mdm.IV_MONEYNESS_LEVELS]
        sub = raw.reindex(columns=keys).reindex(cal)
        full[f"{t}D"] = {f"{lvl:g}": round(100 * sub[mdm.iv_key(t, lvl)].notna().mean(), 1) for lvl in mdm.IV_MONEYNESS_LEVELS}
    out["surface_pct_valid_over_spx_calendar"] = full
    if out["bloomberg_available"]:
        progress("5/6 alternative fields")
        alt = {}
        for sec, f, ov in ALT_FIELDS:
            r = bbg.historical(sec, [f], start, end, ov)
            d = pd.Series(r.data.get(f, {}), dtype=float)
            d.index = pd.to_datetime(d.index)
            alt[f"{sec}|{f}|{json.dumps(ov)}"] = {**_series_stats(d, cal), "errors": r.errors + r.entitlement_errors}
        out["alternative_fields"] = alt
        progress("6/6 listed option probes")
        out["listed_options"] = listed_option_comparison(cache, base_currency)
    out["recommendation"] = recommendation(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "discovery_results.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1, default=str)
        with open(os.path.join(out_dir, "MARKET_DATA_DISCOVERY_REPORT.md"), "w", encoding="utf-8") as fh:
            fh.write(render_report(out))
    return out


def listed_option_comparison(cache, base_currency="CHF") -> dict:
    ref, ref_err = bbg.reference(LISTED_PROBES, ["OPT_STRIKE_PX", "OPT_EXPIRE_DT", "OPT_CONT_SIZE", "OPT_EXER_TYP",
                                                 "OPT_PUT_CALL", "CRNCY", "OPT_UNDL_TICKER"])
    out = {"reference": ref, "reference_errors": ref_err, "comparisons": {}}
    for tkr in LISTED_PROBES:
        info = ref.get(tkr) or {}
        try:
            K = float(info.get("OPT_STRIKE_PX"))
            expiry = pd.Timestamp(info.get("OPT_EXPIRE_DT"))
        except (TypeError, ValueError):
            out["comparisons"][tkr] = {"error": "reference data unavailable"}
            continue
        a = (expiry - pd.DateOffset(months=12)).date()
        b = min(expiry.date(), mdm.last_completed_session())
        r = bbg.historical(tkr, ["PX_BID", "PX_ASK", "PX_MID", "IVOL_MID"], a, b)
        h = pd.DataFrame({f: pd.Series(v, dtype=float) for f, v in r.data.items()})
        if h.empty:
            out["comparisons"][tkr] = {"error": "; ".join(r.errors + r.entitlement_errors) or "no history"}
            continue
        h.index = pd.to_datetime(h.index)
        try:
            md = mdm.load_market_data(a, b, base_currency, cache)
        except ValueError as e:
            out["comparisons"][tkr] = {"error": str(e)}
            continue
        eng = SurfacePricingEngine(md, cache_size=8)
        rows = []
        for d in h.index.intersection(md.calendar):
            if (expiry - d).days < 7:
                continue
            q = eng.quote_puts(d, [K], expiry)
            bid, ask = h.at[d, "PX_BID"] if "PX_BID" in h else np.nan, h.at[d, "PX_ASK"] if "PX_ASK" in h else np.nan
            mid = h.at[d, "PX_MID"] if "PX_MID" in h and np.isfinite(h.at[d, "PX_MID"]) else (bid + ask) / 2
            if not (np.isfinite(bid) and np.isfinite(ask) and ask >= bid > 0):
                continue
            rows.append({"date": d, "listed_bid": bid, "listed_ask": ask, "listed_mid": mid,
                         "listed_iv": h.at[d, "IVOL_MID"] / 100 if "IVOL_MID" in h else np.nan,
                         "synthetic_mid": q.mid[0], "synthetic_iv": q.vol[0], "status": q.status[0],
                         "moneyness": K / md.spot.loc[d], "days_to_expiry": (expiry - d).days})
        c = pd.DataFrame(rows)
        if c.empty:
            out["comparisons"][tkr] = {"error": "no overlapping valid dates"}
            continue
        ok = c[c["status"].isin(["OBSERVED", "INTERPOLATED", "CONTROLLED_EXTRAPOLATION"])]
        err = ok["synthetic_mid"] - ok["listed_mid"]
        out["comparisons"][tkr] = {
            "strike": K, "expiry": str(expiry.date()), "n_days": int(len(c)), "n_priced": int(len(ok)),
            "moneyness_range": [round(float(c["moneyness"].min()), 3), round(float(c["moneyness"].max()), 3)],
            "mean_listed_mid": float(ok["listed_mid"].mean()) if len(ok) else None,
            "mean_error_points": float(err.mean()) if len(ok) else None,
            "mean_abs_error_points": float(err.abs().mean()) if len(ok) else None,
            "mean_abs_rel_error": float((err.abs() / ok["listed_mid"]).mean()) if len(ok) else None,
            "mean_iv_diff_vol_pts": float(((ok["synthetic_iv"] - ok["listed_iv"]) * 100).mean()) if len(ok) else None,
            "pct_within_bid_ask": float(((ok["synthetic_mid"] >= ok["listed_bid"]) & (ok["synthetic_mid"] <= ok["listed_ask"])).mean()) if len(ok) else None,
            "mean_listed_half_spread_pct_mid": float(((ok["listed_ask"] - ok["listed_bid"]) / 2 / ok["listed_mid"]).mean()) if len(ok) else None,
            "status_counts": c["status"].value_counts().to_dict(),
        }
    return out


def recommendation(out: dict) -> list[str]:
    rec = []
    s = out.get("series", {})
    core = [mdm.iv_key(t, l) for t in (180, 360) for l in (80.0, 90.0, 100.0)]
    if all(s.get(k, {}).get("n_obs", 0) > 0 for k in core):
        rec.append("Use Bloomberg IVOL_MONEYNESS constant-maturity smiles (30D-720D, spot moneyness grid) with "
                   "IVOL_IMPLIED_FORWARD forwards as the historical surface (Black-76 on the forward).")
        firsts = [s[mdm.iv_key(180, l)]["first"] for l in (50.0, 60.0, 70.0, 75.0) if s.get(mdm.iv_key(180, l), {}).get("first")]
        if firsts:
            rec.append(f"Deep OTM wing (50-75% moneyness) history starts {max(firsts)}; before that the reliable "
                       "strike domain is narrower and short-strike optimisation is bounded by the grid floor.")
    else:
        rec.append("Core IV surface series are missing: the synthetic engine cannot be validated; do not run production backtests.")
    lo = out.get("listed_options", {}).get("comparisons", {})
    errs = [v.get("mean_abs_rel_error") for v in lo.values() if isinstance(v, dict) and v.get("mean_abs_rel_error") is not None]
    if errs:
        rec.append(f"Synthetic vs listed SPX put mids: median mean-absolute relative error {np.median(errs):.1%} "
                   f"across {len(errs)} expired contracts — use conservative transaction costs and treat results as synthetic.")
    rec.append("Listed-option history (PX_BID/PX_ASK of expired contracts) is available and suitable for a future "
               "listed-option pricing engine and validation; the V1 strategy remains a synthetic backtest.")
    return rec


def render_report(out: dict) -> str:
    L = ["# Market Data Discovery Report — Dynamic Put Spread Overlay", "",
         f"Generated {out['run_at']} · window {out['start']} → {out['end']} · base currency {out['base_currency']} · "
         f"Bloomberg available: **{out['bloomberg_available']}**", ""]
    if out.get("error"):
        L += [f"> **{out['error']}**", ""]
    L += ["## Recommended pricing methodology", ""] + [f"- {r}" for r in out.get("recommendation", [])] + [""]
    if out.get("field_info"):
        L += ["## Field discovery (//blp/apiflds)", "", "| Field | Description | Type |", "|---|---|---|"]
        for k, v in out["field_info"].items():
            L.append(f"| `{k}` | {v.get('description', v.get('error', ''))} | {v.get('datatype', '')} |")
        L.append("")
        L += ["Field search hits (first 8 per term):", ""]
        for term, hits in out.get("field_search", {}).items():
            L.append(f"- *{term}*: " + ", ".join(f"`{h['mnemonic']}`" for h in hits[:8]))
        L.append("")
    L += ["## Requested series", "", "| Key | Security | Field | Overrides | First | Last | Obs | % valid in range | Longest gap | Errors |",
          "|---|---|---|---|---|---|---:|---:|---:|---|"]
    for k, v in out.get("series", {}).items():
        if v["role"] == "iv":
            continue
        L.append(f"| {k} | {v['security']} | {v['field']} | {json.dumps(v['overrides']) if v['overrides'] else ''} | "
                 f"{v['first']} | {v['last']} | {v['n_obs']} | {v.get('pct_valid_in_range', 0)} | "
                 f"{v.get('longest_gap_trading_days', '')} | {'; '.join(v['errors'])[:120]} |")
    L += ["", "## IV surface (`SPX Index` `IVOL_MONEYNESS`): first available date", ""]
    cov = out.get("surface_first_dates", {})
    if cov:
        lv = list(next(iter(cov.values())).keys())
        L += ["| Tenor | " + " | ".join(lv) + " |", "|---|" + "---|" * len(lv)]
        for t, row in cov.items():
            L.append(f"| {t} | " + " | ".join(str(row[x] or "—") for x in lv) + " |")
    pv = out.get("surface_pct_valid_over_spx_calendar", {})
    if pv:
        lv = list(next(iter(pv.values())).keys())
        L += ["", "## IV surface: % of SPX trading days with a valid value (whole window)", "",
              "| Tenor | " + " | ".join(lv) + " |", "|---|" + "---|" * len(lv)]
        for t, row in pv.items():
            L.append(f"| {t} | " + " | ".join(f"{row[x]:.0f}" for x in lv) + " |")
    L += ["", "## Plausibility checks", ""] + ([f"- {i}" for i in out.get("plausibility_issues", [])] or ["- none"])
    if out.get("alternative_fields"):
        L += ["", "## Alternative fields probed", "", "| Request | First | Last | Obs | Errors |", "|---|---|---|---:|---|"]
        for k, v in out["alternative_fields"].items():
            L.append(f"| `{k}` | {v['first']} | {v['last']} | {v['n_obs']} | {'; '.join(v['errors'])[:100]} |")
        L += ["", "Note: `nMTH_IMPVOL_x%MNY_DF` fields refer to listed expiry months (rolling), not constant maturities, "
              "so the constant-maturity `IVOL_MONEYNESS` grid is preferred."]
    lo = out.get("listed_options")
    if lo:
        L += ["", "## Listed SPX options: synthetic vs Bloomberg history", "",
              "| Contract | Days priced | Moneyness range | Mean listed mid | Mean err (pts) | Mean abs rel err | IV diff (vol pts) | % in bid/ask | Listed half-spread % mid |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
        for k, v in lo["comparisons"].items():
            if "error" in v:
                L.append(f"| {k} | — | — | — | — | — | — | — | {v['error']} |")
                continue
            f = lambda x, p="{:.2f}": (p.format(x) if x is not None and np.isfinite(x) else "—")
            L.append(f"| {k} | {v['n_priced']}/{v['n_days']} | {v['moneyness_range']} | {f(v['mean_listed_mid'])} | "
                     f"{f(v['mean_error_points'])} | {f(v['mean_abs_rel_error'], '{:.1%}')} | {f(v['mean_iv_diff_vol_pts'])} | "
                     f"{f(v['pct_within_bid_ask'], '{:.0%}')} | {f(v['mean_listed_half_spread_pct_mid'], '{:.1%}')} |")
        if lo.get("reference"):
            any_ref = next(iter(lo["reference"].values()))
            L += ["", f"Reference data example: `{json.dumps(any_ref)}`"]
        if lo.get("reference_errors"):
            L += ["", "Reference errors: " + "; ".join(lo["reference_errors"][:5])]
    L += ["", "## Known data limitations", "",
          "- Bloomberg surface values are end-of-day; intraday execution cannot be simulated.",
          "- Treasury constant-maturity yields are used as the USD discount proxy (no historical OIS curve before 2018 via SOFR).",
          "- Settlement uses the SPX close of the expiry date (synthetic approximation of AM/PM settlement).",
          "- `OPT_UNDL_PX` has no history; listed comparisons use the cached SPX close.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--base-currency", default="CHF")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    run_discovery(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end) if a.end else None,
                  a.base_currency, download=not a.skip_download)


if __name__ == "__main__":
    main()
