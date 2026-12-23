"""Per-holding volatility dashboard metrics.

Uses the Bloomberg snapshot (90/100/110 moneyness implied vols, realised vols,
event dates, open interest) and the stored daily history of 3M implied vols to
express the current level and put skew as percentiles of their own history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import market_data as md_mod
from . import params as P, runtime

COLUMNS = [
    "IV 1M", "IV 3M", "IV 6M", "Put skew 3M", "Call skew 3M", "Skew 90-110 3M", "Term slope 6M-1M",
    "RV 20D", "RV 60D", "VRP (IV1M-RV20)", "IV pct", "Skew pct", "Next earnings", "Days to earnings",
    "Next ex-div", "Div yield", "Open interest", "Options liquid", "Vol regime",
]


def percentile_of_last(series: pd.Series, current: float) -> float:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty or not np.isfinite(current):
        return float("nan")
    return float((s <= current).mean() * 100.0)


def _days_until(value, today: pd.Timestamp) -> float:
    try:
        d = pd.Timestamp(value)
    except (TypeError, ValueError):
        return float("nan")
    if pd.isna(d):
        return float("nan")
    return float((d.normalize() - today.normalize()).days)


def classify_regime(iv_pct: float, skew_pct: float, liquid: bool, values: dict) -> str:
    if not liquid:
        return "Share-only (illiquid options)"
    rich = P.get(values, "vol.iv_rich_pct")
    cheap = P.get(values, "vol.iv_cheap_pct")
    steep = P.get(values, "vol.skew_steep_pct")
    parts = []
    if np.isfinite(iv_pct):
        if iv_pct >= rich:
            parts.append("IV rich")
        elif iv_pct <= cheap:
            parts.append("IV cheap")
        else:
            parts.append("IV normal")
    else:
        parts.append("IV n/a")
    if np.isfinite(skew_pct) and skew_pct >= steep:
        parts.append("put skew steep")
    return ", ".join(parts)


def vol_table(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    today = pd.Timestamp(today or runtime.today(normalize=False))
    snap = md.snapshot
    years = int(P.get(values, "vol.history_years"))
    start = today - pd.DateOffset(years=years)
    atm_h = md.history.get(md_mod.HIST_ATM, pd.DataFrame())
    put_h = md.history.get(md_mod.HIST_PUT, pd.DataFrame())
    call_h = md.history.get(md_mod.HIST_CALL, pd.DataFrame())
    min_oi = float(P.get(values, "vol.min_open_interest"))

    rows = {}
    for t in tickers:
        r = snap.loc[t] if t in snap.index else pd.Series(dtype=object)
        f = lambda name: md_mod.as_float(r.get(name))  # noqa: E731
        iv1, iv3, iv6 = f("30DAY_IMPVOL_100.0%MNY_DF"), f("3MTH_IMPVOL_100.0%MNY_DF"), f("6MTH_IMPVOL_100.0%MNY_DF")
        p90, c110 = f("3MTH_IMPVOL_90.0%MNY_DF"), f("3MTH_IMPVOL_110.0%MNY_DF")
        rv20, rv60 = f("VOLATILITY_20D"), f("VOLATILITY_60D")
        oi = np.nansum([f("OPEN_INT_TOTAL_CALL"), f("OPEN_INT_TOTAL_PUT")])
        liquid = bool(np.isfinite(iv3) and oi >= min_oi)

        iv_pct = skew_pct = float("nan")
        if t in atm_h.columns:
            hist = atm_h.loc[atm_h.index >= start, t]
            iv_pct = percentile_of_last(hist, iv3)
        if t in put_h.columns and t in atm_h.columns:
            skew_hist = (put_h[t] - atm_h[t]).loc[lambda s: s.index >= start]
            skew_pct = percentile_of_last(skew_hist, p90 - iv3)

        earn = r.get("EXPECTED_REPORT_DT")
        rows[t] = {
            "IV 1M": iv1,
            "IV 3M": iv3,
            "IV 6M": iv6,
            "Put skew 3M": p90 - iv3,
            "Call skew 3M": c110 - iv3,
            "Skew 90-110 3M": p90 - c110,
            "Term slope 6M-1M": iv6 - iv1,
            "RV 20D": rv20,
            "RV 60D": rv60,
            "VRP (IV1M-RV20)": iv1 - rv20,
            "IV pct": iv_pct,
            "Skew pct": skew_pct,
            "Next earnings": earn if isinstance(earn, str) else None,
            "Days to earnings": _days_until(earn, today),
            "Next ex-div": r.get("BDVD_NEXT_EST_EX_DT") if isinstance(r.get("BDVD_NEXT_EST_EX_DT"), str) else None,
            "Div yield": f("BDVD_PROJ_12M_YLD") if np.isfinite(f("BDVD_PROJ_12M_YLD")) else f("EQY_DVD_YLD_IND"),
            "Open interest": oi,
            "Options liquid": liquid,
            "Vol regime": classify_regime(iv_pct, skew_pct, liquid, values),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    return out.reindex(columns=COLUMNS)


def iv_history(md: md_mod.MarketData, ticker: str) -> pd.DataFrame:
    """ATM 3M IV, 90% and 110% IV and put skew history for one name (vol points)."""
    cols = {}
    for name, f in (("ATM 3M", md_mod.HIST_ATM), ("90% 3M", md_mod.HIST_PUT), ("110% 3M", md_mod.HIST_CALL)):
        panel = md.history.get(f, pd.DataFrame())
        if ticker in panel.columns:
            cols[name] = panel[ticker]
    df = pd.DataFrame(cols)
    if {"ATM 3M", "90% 3M"}.issubset(df.columns):
        df["Put skew"] = df["90% 3M"] - df["ATM 3M"]
    return df.dropna(how="all")
