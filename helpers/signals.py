"""Signal screens feeding the share recommendation engine.

Combine a standalone score with a Bloomberg peer score when available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import market_data as md_mod
from . import params as P, runtime

SIGNALS = (
    ("valuation", "signals.w_valuation", "Fwd P/E z (own hist)"),
    ("momentum", "signals.w_momentum", "Momentum 12-1m"),
    ("revisions", "signals.w_revisions", "EPS revision"),
    ("relative_strength", "signals.w_relative_strength", "Rel. strength"),
    ("trend", "signals.w_trend", "vs 200d MA"),
    ("drawdown", "signals.w_drawdown", "Drawdown 52w"),
)
MIN_PEERS = 3

# Reference moves for one standalone score point; valuation uses its own historical z-score.
ABSOLUTE_SCALES = {
    "momentum": (0.0, 0.20),
    "revisions": (0.0, 0.10),
    "relative_strength": (0.0, 0.10),
    "trend": (0.0, 0.10),
    "drawdown": (-0.15, 0.15),
}


def _value_on_or_before(series: pd.Series, date: pd.Timestamp) -> float:
    s = series.dropna()
    if s.empty:
        return float("nan")
    s = s[s.index <= date]
    return float(s.iloc[-1]) if not s.empty else float("nan")


def trailing_return(series: pd.Series, n_back: int, n_skip: int = 0) -> float:
    s = series.dropna()
    if len(s) <= n_back:
        return float("nan")
    end = s.iloc[-1 - n_skip]
    start = s.iloc[-1 - n_back]
    return float(end / start - 1.0) if start else float("nan")


def estimate_revision(current: float, prior: float) -> float:
    if np.isfinite(current) and np.isfinite(prior) and abs(prior) > 1e-9:
        return (current - prior) / abs(prior)
    return float("nan")


def raw_metrics(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    today = pd.Timestamp(today or runtime.today(normalize=False))
    px = md.px()
    pe_h = md.history.get("BEST_PE_RATIO", pd.DataFrame())
    eps_h = md.history.get("BEST_EPS", pd.DataFrame())
    bench = str(P.get(values, "risk.benchmark")).strip()
    rs_days = int(P.get(values, "signals.rs_days"))
    val_start = today - pd.DateOffset(years=int(P.get(values, "signals.valuation_years")))
    rev_date = today - pd.Timedelta(days=int(P.get(values, "signals.revisions_days")))
    bench_ret = trailing_return(px[bench], rs_days) if bench in px.columns else float("nan")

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
        mom = trailing_return(s, 252, 21)
        ma200 = float(s.iloc[-200:].mean()) if len(s) >= 200 else float("nan")
        trend = float(s.iloc[-1] / ma200 - 1.0) if np.isfinite(ma200) and ma200 else float("nan")
        high = float(s.iloc[-252:].max()) if len(s) else float("nan")
        dd = float(s.iloc[-1] / high - 1.0) if len(s) and high else float("nan")
        rs_return = trailing_return(s, rs_days)
        rs = rs_return - bench_ret

        rev = float("nan")
        if t in eps_h.columns:
            eps_now = _value_on_or_before(eps_h[t], today)
            eps_then = _value_on_or_before(eps_h[t], rev_date)
            rev = estimate_revision(eps_now, eps_then)

        rows[t] = {
            "Fwd P/E": fwd_pe,
            "Fwd P/E z (own hist)": pe_z,
            "Momentum 12-1m": mom,
            "EPS revision": rev,
            "Return (RS window)": rs_return,
            "Rel. strength": rs,
            "vs 200d MA": trend,
            "Drawdown 52w": dd,
            "FCF yield": md_mod.as_float(snap.get("FREE_CASH_FLOW_YIELD")),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _peer_zscores(metric: pd.Series, targets: pd.Index, peer_groups: dict) -> pd.Series:
    out = pd.Series(np.nan, index=targets)
    for ticker, point in metric.reindex(targets).dropna().items():
        members = dict.fromkeys(p for p in peer_groups.get(ticker, ()) if p != ticker)
        neighbors = metric.reindex(list(members)).dropna()
        if len(neighbors) < MIN_PEERS:
            continue
        std = neighbors.std(ddof=0)
        if std > 1e-12:
            out.at[ticker] = (point - neighbors.mean()) / std
    return out


def _composite(components: pd.DataFrame, weights: pd.Series) -> pd.Series:
    weighted = components.mul(weights, axis="columns")
    available = components.notna().mul(weights, axis="columns").sum(axis=1)
    return weighted.sum(axis=1) / available.where(available > 0)


def score(raw: pd.DataFrame, values: dict, peer_groups=None, *, peer_raw=None) -> pd.DataFrame:
    clip = float(P.get(values, "signals.z_clip"))
    out = raw.copy()
    peer_groups = peer_groups or {}
    source = raw if peer_raw is None else pd.concat([raw, peer_raw.loc[~peer_raw.index.isin(raw.index)]])
    absolute, peer = pd.DataFrame(index=raw.index), pd.DataFrame(index=raw.index)
    weights = pd.Series({name: float(P.get(values, key)) for name, key, _ in SIGNALS})

    def metric(column):
        return pd.to_numeric(source.get(column, pd.Series(np.nan, index=source.index)), errors="coerce").replace(
            [np.inf, -np.inf], np.nan)

    for name, _, column in SIGNALS:
        if name == "valuation":
            absolute[name] = -metric(column)
            pe = metric("Fwd P/E")
            peer_input = -np.log(pe.where(pe > 0))
        else:
            center, scale = ABSOLUTE_SCALES[name]
            own_column = "Return (RS window)" if name == "relative_strength" else column
            absolute[name] = (metric(own_column) - center) / scale
            peer_input = metric(own_column)
        peer[name] = _peer_zscores(peer_input, raw.index, peer_groups)

    absolute = absolute.clip(-clip, clip)
    peer = peer.clip(-clip, clip)
    out["Bloomberg peer count"] = [len(peer_groups.get(t, ())) for t in raw.index]
    out["Peer signals available"] = peer.loc[:, weights.gt(0)].notna().sum(axis=1)
    out["Absolute score"] = _composite(absolute, weights)
    out["Peer score"] = _composite(peer, weights)
    out["Score"] = out[["Absolute score", "Peer score"]].mean(axis=1)
    for name, _, _ in SIGNALS:
        out[f"Absolute {name}"] = absolute[name]
        out[f"Peer {name}"] = peer[name]
    alert = -abs(float(P.get(values, "signals.drawdown_alert_pct"))) / 100.0
    out["Flags"] = np.where(metric("Drawdown 52w").reindex(raw.index) <= alert, "Review: drawdown", "")
    return out


def signal_table(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    raw = raw_metrics(md, tickers, values, today)
    peers = list(dict.fromkeys(t for group in md.peer_groups.values() for t in group))
    missing = [t for t in peers if t not in raw.index]
    external = None
    if missing and md.peer_data is not None:
        external = raw_metrics(md.peer_data, missing, values, today)
    return score(raw, values, md.peer_groups, peer_raw=external)
