"""Stock scores feeding the share recommendation engine.

Each stock gets a Score from -100 to +100: 0 means no positive or negative evidence.
Ten inputs in four groups (Fundamentals, Momentum, Risk, Analysts) are each scored
from -1 to +1 twice: once on the stock's own numbers (Absolute half) and once against
its Bloomberg peers (Peer half). Score = mean of the two halves. A missing input
keeps its weight and contributes 0, so missing data pulls the score towards neutral;
stocks whose Coverage falls below a minimum are excluded from rating.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from . import market_data as md_mod
from . import params as P, runtime


@dataclass(frozen=True)
class Group:
    name: str
    label: str
    weight_key: str


@dataclass(frozen=True)
class Input:
    name: str
    label: str
    group: str
    share: float   # share of the group's weight
    column: str    # raw metric column


GROUPS = (
    Group("fundamentals", "Fundamentals", "signals.w_fundamentals"),
    Group("momentum", "Momentum", "signals.w_momentum"),
    Group("risk", "Risk", "signals.w_risk"),
    Group("analysts", "Analysts", "signals.w_analysts"),
)
INPUTS = (
    Input("valuation", "Valuation", "fundamentals", 1 / 2, "Fwd P/E z (own hist)"),
    Input("revisions", "EPS revisions", "fundamentals", 1 / 2, "EPS revision"),
    Input("momentum", "6m return", "momentum", 1 / 3, "Momentum 6m"),
    Input("relative_strength", "Relative strength", "momentum", 1 / 3, "Rel. strength"),
    Input("trend", "Trend", "momentum", 1 / 3, "vs 6m MA"),
    Input("drawdown", "Drawdown", "risk", 1.0, "Drawdown 52w"),
    Input("analyst_rating", "Analyst rating", "analysts", 1 / 2, "Analyst rating"),
    Input("analyst_1w", "Analyst change 1W", "analysts", 1 / 6, "Analyst chg 1W"),
    Input("analyst_4w", "Analyst change 4W", "analysts", 1 / 6, "Analyst chg 4W"),
    Input("analyst_3m", "Analyst change 3M", "analysts", 1 / 6, "Analyst chg 3M"),
)
MIN_PEERS = 3

# Absolute half: the move that earns a full +1 (or -1).
ABSOLUTE_FULL_SCALE = {
    "revisions": 0.10,         # +10% change in forward EPS
    "momentum": 0.25,          # +25% over 6 months
    "relative_strength": 0.20,  # 20% ahead of the benchmark over 6 months
    "trend": 0.15,             # 15% above the 6-month average price
    "analyst_1w": 0.20,        # consensus up 0.2 rating points
    "analyst_4w": 0.20,
    "analyst_3m": 0.20,
}
DRAWDOWN_FREE = 0.10   # drawdowns up to 10% are neutral...
DRAWDOWN_FULL = 0.40   # ...a 40% drawdown is the full -1
RATING_NEUTRAL = 3.0   # Bloomberg consensus: 5 = buy, 3 = hold, 1 = sell

# Bloomberg consensus-change field -> (raw column, calendar days used when derived from rating history)
ANALYST_CHANGES = (
    ("BEST_ANALYST_REC_1WK_CHG", "Analyst chg 1W", 7),
    ("BEST_ANALYST_REC_4WK_CHG", "Analyst chg 4W", 28),
    ("BEST_ANALYST_REC_3MO_CHG", "Analyst chg 3M", 91),
)
POINTS = 100.0

# Bump when the Score methodology changes; stored Score comparisons across versions are suppressed.
MODEL_VERSION = "2"
SCORE_PARAM_KEYS = (*(g.weight_key for g in GROUPS), "signals.min_coverage_pct", "signals.price_days",
                    "signals.valuation_years", "signals.revisions_days", "risk.benchmark")


def fingerprint(values: dict) -> str:
    """Short id of the model version and every parameter that changes a Score."""
    material = json.dumps([MODEL_VERSION, {k: P.get(values, k) for k in SCORE_PARAM_KEYS}], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()[:12]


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


def estimate_revision(current: float, prior: float, *, positive_prior: bool = False) -> float:
    """Relative change in forward EPS; ``positive_prior`` treats a non-positive or near-zero prior as missing."""
    floor = 1e-6 if positive_prior else None
    if np.isfinite(current) and np.isfinite(prior) and (prior > floor if floor is not None else abs(prior) > 1e-9):
        return (current - prior) / abs(prior)
    return float("nan")


def raw_metrics(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    today = pd.Timestamp(today or runtime.today(normalize=False))
    px = md.px()
    pe_h = md.history.get("BEST_PE_RATIO", pd.DataFrame())
    eps_h = md.history.get("BEST_EPS", pd.DataFrame())
    rating_h = md.history.get("BEST_ANALYST_RATING", pd.DataFrame())
    bench = str(P.get(values, "risk.benchmark")).strip()
    days = int(P.get(values, "signals.price_days"))
    val_start = today - pd.DateOffset(years=int(P.get(values, "signals.valuation_years")))
    rev_date = today - pd.Timedelta(days=int(P.get(values, "signals.revisions_days")))
    bench_ret = trailing_return(px[bench], days) if bench in px.columns else float("nan")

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

        s = (px[t] if t in px.columns else pd.Series(dtype=float)).dropna()
        mom = trailing_return(s, days)
        avg = float(s.iloc[-days:].mean()) if len(s) >= days else float("nan")
        trend = float(s.iloc[-1] / avg - 1.0) if np.isfinite(avg) and avg else float("nan")
        high = float(s.iloc[-252:].max()) if len(s) else float("nan")
        dd = float(s.iloc[-1] / high - 1.0) if len(s) and high else float("nan")

        rev = float("nan")
        if t in eps_h.columns:
            rev = estimate_revision(_value_on_or_before(eps_h[t], today), _value_on_or_before(eps_h[t], rev_date),
                                    positive_prior=True)

        ratings = rating_h[t] if t in rating_h.columns else pd.Series(dtype=float)
        rating_now = _value_on_or_before(ratings, today)
        rating = md_mod.as_float(snap.get("BEST_ANALYST_RATING"))
        if not np.isfinite(rating):
            rating = rating_now
        row = {
            "Fwd P/E": fwd_pe,
            "Fwd P/E z (own hist)": pe_z,
            "EPS revision": rev,
            "Momentum 6m": mom,
            "Rel. strength": mom - bench_ret,
            "vs 6m MA": trend,
            "Drawdown 52w": dd,
            "Analyst rating": rating,
            "FCF yield": md_mod.as_float(snap.get("FREE_CASH_FLOW_YIELD")),
        }
        for field, column, lag in ANALYST_CHANGES:
            change = md_mod.as_float(snap.get(field))
            if not np.isfinite(change):
                # Same horizon from dated rating history; never a different horizon.
                change = rating_now - _value_on_or_before(ratings, today - pd.Timedelta(days=lag))
            row[column] = change
        rows[t] = row
    return pd.DataFrame.from_dict(rows, orient="index")


def _metric(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame.get(column, pd.Series(np.nan, index=frame.index))
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def absolute_scores(raw: pd.DataFrame) -> pd.DataFrame:
    """Each input scored -1..+1 on the stock's own numbers (NaN = missing)."""
    out = pd.DataFrame(index=raw.index)
    for inp in INPUTS:
        x = _metric(raw, inp.column)
        if inp.name == "valuation":
            s = -x / 2.0
        elif inp.name == "drawdown":
            s = ((x + DRAWDOWN_FREE) / (DRAWDOWN_FULL - DRAWDOWN_FREE)).clip(upper=0.0)
        elif inp.name == "analyst_rating":
            s = (x - RATING_NEUTRAL) / (5.0 - RATING_NEUTRAL)
        else:
            s = x / ABSOLUTE_FULL_SCALE[inp.name]
        out[inp.name] = s.clip(-1.0, 1.0)
    return out


def _peer_zscores(metric: pd.Series, targets: pd.Index, peer_groups: dict) -> pd.Series:
    out = pd.Series(np.nan, index=targets)
    for ticker, point in metric.reindex(targets).dropna().items():
        members = dict.fromkeys(p for p in peer_groups.get(ticker, ()) if p != ticker)
        neighbors = metric.reindex(list(members)).dropna()
        if len(neighbors) < MIN_PEERS:
            continue
        std = neighbors.std(ddof=0)
        # Identical peers (e.g. no rating change anywhere): the stock is level with them.
        out.at[ticker] = (point - neighbors.mean()) / std if std > 1e-12 else 0.0
    return out


def peer_scores(raw: pd.DataFrame, peer_groups: dict, peer_raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Each input scored -1..+1 against Bloomberg peers (z-score / 2, NaN without 3 usable peers)."""
    source = raw if peer_raw is None else pd.concat([raw, peer_raw.loc[~peer_raw.index.isin(raw.index)]])
    out = pd.DataFrame(index=raw.index)
    for inp in INPUTS:
        if inp.name == "valuation":
            pe = _metric(source, "Fwd P/E")
            x = -np.log(pe.where(pe > 0))
        elif inp.name == "relative_strength":
            # The benchmark return is common to all peers, so this ranks the same as the 6m return.
            x = _metric(source, "Momentum 6m")
        else:
            x = _metric(source, inp.column)
        s = (_peer_zscores(x, raw.index, peer_groups or {}) / 2.0).clip(-1.0, 1.0)
        out[inp.name] = s.clip(upper=0.0) if inp.group == "risk" else s
    return out


def group_weights(values: dict) -> pd.Series:
    w = pd.Series({g.name: max(float(P.get(values, g.weight_key)), 0.0) for g in GROUPS})
    total = w.sum()
    return w / total if total > 0 else w


def group_signals(half: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(signal, coverage) per group: share-weighted inputs, a missing input counting as 0 / not covered."""
    signal, coverage = pd.DataFrame(index=half.index), pd.DataFrame(index=half.index)
    for g in GROUPS:
        members = [i for i in INPUTS if i.group == g.name]
        shares = pd.Series({i.name: i.share for i in members})
        part = half[shares.index]
        signal[g.name] = part.fillna(0.0).mul(shares).sum(axis=1)
        coverage[g.name] = part.notna().mul(shares).sum(axis=1)
    return signal, coverage


def _missing_text(absolute: pd.DataFrame, peer: pd.DataFrame, weights: pd.Series) -> pd.Series:
    used = [i for i in INPUTS if weights[i.group] > 0]
    out = {}
    for t in absolute.index:
        no_peers = all(pd.isna(peer.at[t, i.name]) for i in used)
        items = []
        for i in used:
            a, p = pd.isna(absolute.at[t, i.name]), pd.isna(peer.at[t, i.name])
            if a and (p or no_peers):
                items.append(i.label)
            elif a:
                items.append(f"{i.label} (own)")
            elif p and not no_peers:
                items.append(f"{i.label} (peers)")
        if no_peers:
            items.insert(0, "No peer comparison")
        out[t] = ", ".join(items)
    return pd.Series(out, dtype=object).reindex(absolute.index)


def combine(absolute: pd.DataFrame, peer: pd.DataFrame, values: dict, funds=()) -> pd.DataFrame:
    """Score, group points and Coverage from the two scored halves (the only weight-dependent step)."""
    w = group_weights(values)
    abs_sig, abs_cov = group_signals(absolute)
    peer_sig, peer_cov = group_signals(peer)
    coverage = (POINTS * 0.5 * (abs_cov.mul(w).sum(axis=1) + peer_cov.mul(w).sum(axis=1))).round(6)
    is_fund = absolute.index.isin(list(funds))
    rated = (coverage >= float(P.get(values, "signals.min_coverage_pct"))) & ~is_fund
    contributions = POINTS * 0.5 * (abs_sig + peer_sig).mul(w)

    out = pd.DataFrame(index=absolute.index)
    out["Score"] = contributions.sum(axis=1).where(rated)
    out["Absolute score"] = POINTS * abs_sig.mul(w).sum(axis=1)
    out["Peer score"] = POINTS * peer_sig.mul(w).sum(axis=1)
    for g in GROUPS:
        out[g.label] = contributions[g.name].where(rated)
    out["Coverage"] = coverage
    out["Rated"] = rated
    out["Fund"] = is_fund
    return out


def score(raw: pd.DataFrame, values: dict, peer_groups=None, *, peer_raw=None, funds=()) -> pd.DataFrame:
    """Score table; ``funds`` (ETFs etc.) are reported as not rated rather than as missing data."""
    peer_groups = peer_groups or {}
    absolute = absolute_scores(raw)
    peer = peer_scores(raw, peer_groups, peer_raw)
    w = group_weights(values)
    combined = combine(absolute, peer, values, funds)
    rated, is_fund, coverage = combined.pop("Rated"), combined.pop("Fund"), combined["Coverage"]
    out = pd.concat([raw, combined], axis=1)

    min_cov = float(P.get(values, "signals.min_coverage_pct"))
    status = pd.Series("Excluded: coverage " + coverage.round(0).astype(int).astype(str) + f"% < {min_cov:.0f}%",
                       index=raw.index)
    status[rated] = "Rated"
    status[is_fund] = "Not rated: fund"
    out["Rating status"] = status
    out["Missing inputs"] = _missing_text(absolute, peer, w)
    out["Bloomberg peer count"] = [len(peer_groups.get(t, ())) for t in raw.index]
    used = [i.name for i in INPUTS if w[i.group] > 0]
    out["Peer signals available"] = peer[used].notna().sum(axis=1)
    for inp in INPUTS:
        out[f"Absolute {inp.name}"] = absolute[inp.name]
        out[f"Peer {inp.name}"] = peer[inp.name]
    alert = -abs(float(P.get(values, "signals.drawdown_alert_pct"))) / 100.0
    out["Flags"] = np.where(_metric(raw, "Drawdown 52w") <= alert, "Review: drawdown", "")
    return out


def excluded(signals: pd.DataFrame) -> pd.DataFrame:
    """Stocks without a score: too few inputs available (or funds, which are not rated)."""
    if signals is None or signals.empty or "Rating status" not in signals:
        return pd.DataFrame(columns=["Coverage", "Rating status", "Missing inputs"])
    mask = signals["Rating status"].astype(str).ne("Rated")
    return signals.loc[mask, ["Coverage", "Rating status", "Missing inputs"]]


def data_age(md: md_mod.MarketData, values: dict, today=None) -> tuple[pd.Timestamp | None, str]:
    """Last market-data date and a warning when it is unknown or older than ``signals.stale_days``."""
    px = md.px() if md is not None else pd.DataFrame()
    last = px.dropna(how="all").index.max() if not px.empty else None
    if last is None or pd.isna(last):
        return None, "Last market-data update unknown: scores may be out of date."
    today = pd.Timestamp(today or runtime.today(normalize=False)).normalize()
    limit = int(P.get(values, "signals.stale_days"))
    age = (today - pd.Timestamp(last).normalize()).days
    if age > limit:
        return pd.Timestamp(last), (f"Last market-data update {pd.Timestamp(last):%Y-%m-%d} is {age} days old "
                                    f"(more than {limit}): scores may be out of date.")
    return pd.Timestamp(last), ""


def signal_table(md: md_mod.MarketData, tickers, values: dict, today=None) -> pd.DataFrame:
    raw = raw_metrics(md, tickers, values, today)
    peers = list(dict.fromkeys(t for group in md.peer_groups.values() for t in group))
    missing = [t for t in peers if t not in raw.index]
    external = None
    if missing and md.peer_data is not None:
        external = raw_metrics(md.peer_data, missing, values, today)
    return score(raw, values, md.peer_groups, peer_raw=external, funds=md_mod._fund_tickers(md.snapshot))
