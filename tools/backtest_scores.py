"""Backtest the stock Score group weights (exploratory).

At each quarterly review the stocks are scored point-in-time with the live model
(``helpers.signals``), the top 20% of rated stocks (ties included) are picked and
their average forward excess return over the S&P 500 is measured (6 months; 3 months
also reported). Review averages are then averaged across reviews.

A grid of group weights (5pp steps, summing to 100) is ranked on the earlier
*selection* reviews and checked on the later *evaluation* reviews, which start
only once the last selection window has closed (no overlapping 6-month windows)::

    python tools/backtest_scores.py                 # local cache only
    python tools/backtest_scores.py --fetch --start 2018-01-01   # backfill from Bloomberg first

Limitations (printed with the results): today's Bloomberg peer lists and universe
are used for every past date (survivorship / look-ahead in peer membership), returns
are local-currency price returns, gross of costs, for both legs, and picks without a
complete forward window are counted as missing outcomes, not as zero.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from helpers import market_data as md_mod  # noqa: E402
from helpers import params as P  # noqa: E402
from helpers import peers as peers_mod  # noqa: E402
from helpers import price_store, refdata  # noqa: E402
from helpers import signals as sig  # noqa: E402

OUTCOME_BENCHMARK = "SPX Index"
TOP_SHARE = 0.20
HORIZONS = {"6m": 6, "3m": 3}
GRID = {
    "fundamentals": range(30, 55, 5),
    "momentum": range(20, 45, 5),
    "risk": range(5, 20, 5),
    "analysts": range(10, 30, 5),
}
FALLBACK_ANALYSTS = 20
SIGNAL_FIELDS = ("BEST_PE_RATIO", "BEST_EPS", "BEST_ANALYST_RATING")
PRICE_FIELD = "PX_LAST_SPLIT_ADJ"
PE_MAX_AGE_DAYS = 10


# ---------------------------------------------------------------------------
# Pure helpers (unit tested)
# ---------------------------------------------------------------------------

def weight_grid(analysts_fixed: int | None = None) -> list[dict[str, int]]:
    """Group-weight combinations (5pp steps) summing to 100."""
    analysts = [analysts_fixed] if analysts_fixed is not None else GRID["analysts"]
    return [dict(fundamentals=f, momentum=m, risk=r, analysts=a)
            for f, m, r, a in product(GRID["fundamentals"], GRID["momentum"], GRID["risk"], analysts)
            if f + m + r + a == 100]


def top_picks(scores: pd.Series, share: float = TOP_SHARE) -> pd.Index:
    """Top ``share`` of rated (non-NaN) scores, keeping every stock tied with the last pick."""
    rated = scores.dropna()
    if rated.empty:
        return rated.index
    cutoff = rated.nlargest(max(1, math.ceil(share * len(rated)))).iloc[-1]
    return rated.index[rated >= cutoff - 1e-9]


def review_dates(index: pd.DatetimeIndex, first, last) -> list[pd.Timestamp]:
    """Last trading day of each calendar quarter in [first, last]."""
    index = pd.DatetimeIndex(index).sort_values()
    out = []
    for quarter_end in pd.date_range(pd.Timestamp(first), pd.Timestamp(last), freq="QE"):
        days = index[index <= quarter_end]
        if len(days) and (quarter_end - days[-1]).days <= 7:
            out.append(days[-1])
    return list(dict.fromkeys(out))


def forward_returns(px: pd.DataFrame, date: pd.Timestamp, months: int) -> pd.Series:
    """Price return from ``date`` to ``date + months``; NaN without a price within a week of both ends."""
    end = date + pd.DateOffset(months=months)
    out = pd.Series(np.nan, index=px.columns)
    if px.empty or px.index.max() < end:
        return out
    before, until = px.loc[:date], px.loc[:end]
    for t in px.columns:
        start_s, end_s = before[t].dropna(), until[t].dropna()
        if start_s.empty or end_s.empty:
            continue
        if (date - start_s.index[-1]).days > 7 or (end - end_s.index[-1]).days > 7 or not start_s.iloc[-1]:
            continue
        out[t] = end_s.iloc[-1] / start_s.iloc[-1] - 1.0
    return out


def split_reviews(dates: list[pd.Timestamp], months: int = 6) -> tuple[list, list]:
    """Earlier half for selection; evaluation starts once the last selection window has closed."""
    if len(dates) < 2:
        return list(dates), []
    selection = dates[: len(dates) // 2]
    gap_end = selection[-1] + pd.DateOffset(months=months)
    return selection, [d for d in dates if d >= gap_end]


@dataclass
class Review:
    date: pd.Timestamp
    absolute: pd.DataFrame
    peer: pd.DataFrame
    funds: set
    excess: dict[str, pd.Series] = field(default_factory=dict)  # horizon -> excess return per stock


def evaluate(reviews: list[Review], values: dict) -> pd.DataFrame:
    """Per review: rated count, picks, outcomes, missing outcomes and average excess return of the picks."""
    rows = []
    for r in reviews:
        scores = sig.combine(r.absolute, r.peer, values, r.funds)["Score"]
        picks = top_picks(scores)
        row = {"date": r.date, "rated": int(scores.notna().sum()), "picks": len(picks)}
        for h, excess in r.excess.items():
            outcome = excess.reindex(picks)
            row[f"outcomes_{h}"] = int(outcome.notna().sum())
            row[f"missing_{h}"] = int(outcome.isna().sum())
            row[f"excess_{h}"] = float(outcome.mean()) if outcome.notna().any() else np.nan
            everyone = excess.reindex(scores.dropna().index)
            row[f"all_rated_{h}"] = float(everyone.mean()) if everyone.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_review: pd.DataFrame) -> dict:
    out = {"reviews": len(per_review)}
    for h in HORIZONS:
        col = per_review.get(f"excess_{h}", pd.Series(dtype=float)).dropna()
        out[f"excess_{h}"] = float(col.mean()) if len(col) else np.nan
        out[f"reviews_{h}"] = len(col)
        base = per_review.get(f"all_rated_{h}", pd.Series(dtype=float)).dropna()
        out[f"all_rated_{h}"] = float(base.mean()) if len(base) else np.nan
        out[f"missing_{h}"] = int(per_review.get(f"missing_{h}", pd.Series(dtype=int)).sum())
    return out


def with_weights(values: dict, weights: dict[str, int]) -> dict:
    out = dict(values)
    for g in sig.GROUPS:
        out[g.weight_key] = float(weights[g.name])
    return out


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _peer_lists(db_path: str) -> dict[str, peers_mod.PeerList]:
    with closing(sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)) as conn:
        rows = conn.execute("SELECT ticker, peers_json, fetched_at FROM bloomberg_peer_lists").fetchall()
    return {t: peers_mod.PeerList(tuple(json.loads(names)), pd.Timestamp(stamp).to_pydatetime())
            for t, names, stamp in rows}


def load_inputs(db_path: str, start, end, values: dict, fetch: bool):
    lists = _peer_lists(db_path)
    targets = sorted(lists)
    members = sorted({m for entry in lists.values() for m in entry.tickers} - set(targets))
    ref = refdata.read_reference(targets + members, ["ID_BB_GLOBAL_COMPANY", "FUND_TYP"], db_path=db_path)

    def ref_series(name, ids):
        return pd.Series({i: ref.get((i.casefold(), name)) for i in ids}, dtype=object)

    funds = md_mod._fund_tickers(pd.DataFrame({"FUND_TYP": ref_series("FUND_TYP", targets + members)}))
    groups = md_mod.build_peer_groups(lists, ref_series("ID_BB_GLOBAL_COMPANY", targets + members), funds, targets)
    used = sorted({m for g in groups.values() for m in g} - set(targets))
    stocks = targets + used
    bench = str(P.get(values, "risk.benchmark")).strip()
    price_ids = stocks + [b for b in dict.fromkeys([bench, OUTCOME_BENCHMARK]) if b not in stocks]

    if fetch:
        history = md_mod.load_history(stocks, SIGNAL_FIELDS, start, end, db_path=db_path)
        history["PX_LAST"] = md_mod.load_history(price_ids, ["PX_LAST"], start, end, db_path=db_path,
                                                 split_adjusted=True)["PX_LAST"]
    else:
        history = {f: price_store.read_history(stocks, f, start, end, db_path=db_path) for f in SIGNAL_FIELDS}
        history["PX_LAST"] = price_store.read_history(price_ids, PRICE_FIELD, start, end, db_path=db_path)
    return targets, groups, funds, history


def _point_in_time(history: dict, ids, date: pd.Timestamp) -> md_mod.MarketData:
    hist = {f: p.loc[:date] for f, p in history.items() if not p.empty}
    pe = hist.get("BEST_PE_RATIO")
    recent = pe.loc[pe.index >= date - pd.Timedelta(days=PE_MAX_AGE_DAYS)] if pe is not None else pd.DataFrame()
    snapshot = pd.DataFrame({"BEST_PE_RATIO": recent.ffill().iloc[-1] if len(recent) else pd.Series(dtype=float)})
    # Analyst fields are left out so raw_metrics derives rating and changes from dated history.
    return md_mod.MarketData(snapshot=snapshot.reindex(ids), history=hist)


def build_reviews(targets, groups, funds, history, values, dates) -> list[Review]:
    peers_used = sorted({m for g in groups.values() for m in g} - set(targets))
    px = history["PX_LAST"]
    reviews = []
    for date in dates:
        md = _point_in_time(history, targets + peers_used, date)
        raw = sig.raw_metrics(md, targets + peers_used, values, today=date)
        raw_t, raw_p = raw.loc[targets], raw.loc[peers_used]
        review = Review(date, sig.absolute_scores(raw_t), sig.peer_scores(raw_t, groups, raw_p), funds & set(targets))
        for h, months in HORIZONS.items():
            fwd = forward_returns(px[[c for c in targets + [OUTCOME_BENCHMARK] if c in px.columns]], date, months)
            review.excess[h] = fwd.reindex(targets) - fwd.get(OUTCOME_BENCHMARK, np.nan)
        reviews.append(review)
        print(f"  scored {date:%Y-%m-%d}: {int(review.absolute.notna().any(axis=1).sum())} stocks with data")
    return reviews


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:+.2f}%"


def _weights_text(w: dict) -> str:
    return "/".join(str(w[g.name]) for g in sig.GROUPS)


def run(reviews: list[Review], values: dict) -> tuple[pd.DataFrame, dict]:
    complete = [r for r in reviews if r.excess["6m"].notna().any()]
    selection, evaluation = split_reviews([r.date for r in complete])
    sel = [r for r in reviews if r.date in selection]
    ev = [r for r in reviews if r.date in evaluation]

    ratings = [r.absolute["analyst_rating"].notna().mean() for r in sel]
    partial = not ratings or min(ratings) < 0.5
    grid = weight_grid(FALLBACK_ANALYSTS if partial else None)
    rows = []
    for w in grid:
        v = with_weights(values, w)
        s, e = summarize(evaluate(sel, v)), summarize(evaluate(ev, v))
        rows.append({"weights": _weights_text(w), **{f"sel_{k}": x for k, x in s.items()},
                     **{f"eval_{k}": x for k, x in e.items()}})
    table = pd.DataFrame(rows).sort_values("sel_excess_6m", ascending=False, na_position="last")
    info = {"selection": selection, "evaluation": evaluation, "partial": partial, "grid": len(grid)}
    return table, info


def report(table: pd.DataFrame, info: dict, values: dict) -> str:
    default = _weights_text({g.name: int(P.get(values, g.weight_key)) for g in sig.GROUPS})
    sel, ev = info["selection"], info["evaluation"]
    span = lambda d: f"{d[0]:%Y-%m-%d} .. {d[-1]:%Y-%m-%d} ({len(d)} reviews)" if d else "none"  # noqa: E731
    lines = [
        "Score weight backtest (EXPLORATORY)",
        "Weights are Fundamentals/Momentum/Risk/Analysts. Excess = average over reviews of the top-20% picks' "
        f"forward return minus {OUTCOME_BENCHMARK}.",
        f"Selection: {span(sel)}   Evaluation: {span(ev)}   Grid points: {info['grid']}",
    ]
    if info["partial"]:
        lines.append(f"PARTIAL: analyst rating history is too thin; Analysts fixed at {FALLBACK_ANALYSTS}.")
    lines += ["Limitations: today's peer lists and universe used for all dates; local-currency price returns, gross "
              "of costs; picks without a complete window are counted as missing, not as zero.", ""]
    cols = ["weights", "sel_excess_6m", "sel_excess_3m", "eval_excess_6m", "eval_excess_3m"]
    shown = pd.concat([table.head(10), table[table["weights"] == default]]).drop_duplicates("weights")
    fmt = shown[cols].copy()
    for c in cols[1:]:
        fmt[c] = fmt[c].map(_pct)
    lines.append("Top 10 on the selection period (plus the current default):")
    lines.append(fmt.rename(columns={"sel_excess_6m": "sel 6m", "sel_excess_3m": "sel 3m",
                                     "eval_excess_6m": "eval 6m", "eval_excess_3m": "eval 3m"}).to_string(index=False))
    best = table.iloc[0]
    lines += ["",
              f"All rated stocks (same reviews): selection 6m {_pct(best['sel_all_rated_6m'])}, "
              f"evaluation 6m {_pct(best['eval_all_rated_6m'])}",
              f"Missing 6m outcomes for the best weights: selection {best['sel_missing_6m']}, "
              f"evaluation {best['eval_missing_6m']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=price_store.DB_PATH, help="Market cache (default db/portviz.db).")
    parser.add_argument("--start", default="2023-11-01", help="First history date to load.")
    parser.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    parser.add_argument("--fetch", action="store_true", help="Backfill missing history from Bloomberg first.")
    parser.add_argument("--csv", help="Write the full grid table to this CSV file.")
    args = parser.parse_args(argv)

    values = P.defaults()
    print("Loading history...")
    targets, groups, funds, history = load_inputs(args.db, args.start, args.end, values, args.fetch)
    px = history["PX_LAST"]
    if px.empty:
        print("No price history in the cache.")
        return 1
    # A review needs a year of prices (52-week drawdown) before it.
    first = px.index.min() + pd.DateOffset(years=1)
    dates = review_dates(px.index, first, px.index.max())
    print(f"{len(targets)} stocks, {len(dates)} quarterly reviews")
    reviews = build_reviews(targets, groups, funds, history, values, dates)
    table, info = run(reviews, values)
    if args.csv:
        table.to_csv(args.csv, index=False)
    print()
    print(report(table, info, values))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
