"""Signal screens feeding the share recommendation engine.

Each raw metric is turned into a z-score and combined into a weighted
composite score. Valuation is scored against the name's own forward P/E
history (cheap vs itself); the others are cross-sectional across the universe
(holdings + watchlist).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import market_data as md_mod
from . import params as P

SIGNALS = (
    ("valuation", "signals.w_valuation", "Fwd P/E z (own hist)"),
    ("momentum", "signals.w_momentum", "Momentum 12-1m"),
    ("revisions", "signals.w_revisions", "EPS revision"),
    ("relative_strength", "signals.w_relative_strength", "Rel. strength"),
    ("trend", "signals.w_trend", "vs 200d MA"),
    ("drawdown", "signals.w_drawdown", "Drawdown 52w"),
)


def _value_on_or_before(series: pd.Series, date: pd.Timestamp) -> float:
    s = series.dropna()
    s = s[s.index <= date]
    return float(s.iloc[-1]) if not s.empty else float("nan")


def _ret_over(series: pd.Series, n_back: int, n_skip: int = 0) -> float:
    s = series.dropna()
    if len(s) <= n_back:
        return float("nan")
    end = s.iloc[-1 - n_skip]
    start = s.iloc[-1 - n_back]
    return float(end / start - 1.0) if start else float("nan")


def zscore(values: pd.Series, clip: float) -> pd.Series:
    v = pd.to_numeric(values, errors="coerce")
    std = v.std(ddof=0)
    if v.count() < 3 or not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=v.index).where(v.notna())
    return ((v - v.mean()) / std).clip(-clip, clip)


def raw_metrics(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    today = pd.Timestamp(today or pd.Timestamp.today())
    px = md.px()
    pe_h = md.history.get("BEST_PE_RATIO", pd.DataFrame())
    eps_h = md.history.get("BEST_EPS", pd.DataFrame())
    bench = str(P.get(values, "risk.benchmark")).strip()
    rs_days = int(P.get(values, "signals.rs_days"))
    val_start = today - pd.DateOffset(years=int(P.get(values, "signals.valuation_years")))
    rev_date = today - pd.Timedelta(days=int(P.get(values, "signals.revisions_days")))
    bench_ret = _ret_over(px[bench], rs_days) if bench in px.columns else float("nan")

    rows = {}
    for t in tickers:
        snap = md.snapshot.loc[t] if t in md.snapshot.index else pd.Series(dtype=object)
        fwd_pe = md_mod.as_float(snap.get("BEST_PE_RATIO"))
        pe_z = float("nan")
        if t in pe_h.columns and np.isfinite(fwd_pe) and fwd_pe > 0:
            hist = pe_h.loc[pe_h.index >= val_start, t].dropna()
            hist = hist[hist > 0]
            if len(hist) >= 60 and hist.std(ddof=0) > 0:
                pe_z = float((fwd_pe - hist.mean()) / hist.std(ddof=0))

        series = px[t] if t in px.columns else pd.Series(dtype=float)
        s = series.dropna()
        mom = _ret_over(s, 252, 21)
        ma200 = float(s.iloc[-200:].mean()) if len(s) >= 200 else float("nan")
        trend = float(s.iloc[-1] / ma200 - 1.0) if np.isfinite(ma200) and ma200 else float("nan")
        high = float(s.iloc[-252:].max()) if len(s) else float("nan")
        dd = float(s.iloc[-1] / high - 1.0) if len(s) and high else float("nan")
        rs = _ret_over(s, rs_days) - bench_ret if np.isfinite(bench_ret) else float("nan")

        rev = float("nan")
        if t in eps_h.columns:
            eps_now = _value_on_or_before(eps_h[t], today)
            eps_then = _value_on_or_before(eps_h[t], rev_date)
            if np.isfinite(eps_now) and np.isfinite(eps_then) and abs(eps_then) > 1e-9:
                rev = (eps_now - eps_then) / abs(eps_then)

        rows[t] = {
            "Fwd P/E": fwd_pe,
            "Fwd P/E z (own hist)": pe_z,
            "Momentum 12-1m": mom,
            "EPS revision": rev,
            "Rel. strength": rs,
            "vs 200d MA": trend,
            "Drawdown 52w": dd,
            "FCF yield": md_mod.as_float(snap.get("FREE_CASH_FLOW_YIELD")),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def score(raw: pd.DataFrame, values: dict) -> pd.DataFrame:
    clip = float(P.get(values, "signals.z_clip"))
    out = raw.copy()
    z = pd.DataFrame(index=raw.index)
    # Cheap vs own history scores positively.
    z["valuation"] = (-raw["Fwd P/E z (own hist)"]).clip(-clip, clip)
    z["momentum"] = zscore(raw["Momentum 12-1m"], clip)
    z["revisions"] = zscore(raw["EPS revision"], clip)
    z["relative_strength"] = zscore(raw["Rel. strength"], clip)
    z["trend"] = zscore(raw["vs 200d MA"], clip)
    z["drawdown"] = zscore(raw["Drawdown 52w"], clip)

    weights = {name: float(P.get(values, key)) for name, key, _ in SIGNALS}
    num = pd.Series(0.0, index=raw.index)
    den = pd.Series(0.0, index=raw.index)
    for name, w in weights.items():
        if w <= 0:
            continue
        col = z[name]
        num += col.fillna(0.0) * w
        den += col.notna().astype(float) * w
    composite = (num / den.replace(0.0, np.nan)).clip(-clip, clip)

    for name, _, _ in SIGNALS:
        out[f"z {name}"] = z[name]
    out["Score"] = composite
    alert = -abs(float(P.get(values, "signals.drawdown_alert_pct"))) / 100.0
    out["Flags"] = np.where(raw["Drawdown 52w"] <= alert, "Review: drawdown", "")
    return out


def signal_table(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    return score(raw_metrics(md, tickers, values, today), values)
