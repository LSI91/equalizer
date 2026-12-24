"""Daily screening and snapshot storage over Equalizer's existing analytics."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd

from . import market_data, params, price_store, runtime, signals, vol

MARKETS = {
    "SPX Index": "S&P 500", "NDX Index": "Nasdaq 100", "SX5E Index": "Euro Stoxx 50", "SMI Index": "SMI",
    "VIX Index": "VIX", "VXN Index": "VXN", "USGG10YR Index": "US 10Y yield",
    "EURUSD Curncy": "EUR/USD", "USDCHF Curncy": "USD/CHF", "XAUUSD Curncy": "Gold", "CO1 Comdty": "Brent",
}
SECTORS = {f"{code} US Equity": name for code, name in (
    ("XLC", "Communication services"), ("XLY", "Consumer discretionary"), ("XLP", "Consumer staples"),
    ("XLE", "Energy"), ("XLF", "Financials"), ("XLV", "Health care"), ("XLI", "Industrials"),
    ("XLB", "Materials"), ("XLRE", "Real estate"), ("XLK", "Technology"), ("XLU", "Utilities"),
)}
PULSE_TICKERS = tuple(MARKETS) + tuple(SECTORS)
PULSE_FIELD = "PX_LAST_SPLIT_ADJ"
SCORE_MOVE = 10.0  # score points
VALUATION_Z = 1.5
REVERSAL_MOVE = 0.02
EPS_MOVE = 0.02
VRP_MOVE = 5.0
SNAPSHOT_METRICS = ("Score", "IV 3M", "Put skew 3M", "VRP (IV1M-RV20)")
NUMERIC_FIELDS = (*SNAPSHOT_METRICS, "Fwd P/E", "Fwd P/E z (own hist)", "Momentum 6m", "EPS revision",
                  "Peer signals available", "Coverage", "IV pct", "Skew pct", "Return 1D", "Return 1W", "Prior week",
                  "EPS 1D", "EPS 1W")
_SNAPSHOT_SCHEMA = """
    CREATE TABLE IF NOT EXISTS daily_signal_snapshots (
        scope TEXT NOT NULL, day TEXT NOT NULL, captured_at TEXT NOT NULL,
        metrics TEXT NOT NULL, PRIMARY KEY (scope, day)
    )
"""


def pulse_history(day, *, refresh=False, session=None, db_path=None):
    day = pd.Timestamp(day).normalize()
    start = day - pd.Timedelta(days=365)
    if refresh and not runtime.is_stored():
        return market_data.load_history(PULSE_TICKERS, ["PX_LAST"], start, day, session, db_path,
                                        split_adjusted=True)["PX_LAST"]
    return price_store.read_history(PULSE_TICKERS, PULSE_FIELD, start, day, db_path)


def _move(series: pd.Series, lag: int, skip: int = 0, scale: float | None = None) -> float:
    if scale is None:
        return signals.trailing_return(series, lag + skip, skip)
    if len(series) <= lag + skip:
        return np.nan
    latest, prior = series.iloc[-1 - skip], series.iloc[-1 - skip - lag]
    return (latest - prior) * scale


def pulse_tables(history: pd.DataFrame, values: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    def row(ticker, label):
        closes = history.get(ticker, pd.Series(dtype=float)).dropna().sort_index()
        scale = 100 if ticker == "USGG10YR Index" else 1 if ticker in ("VIX Index", "VXN Index") else None
        level = closes.iloc[-1] if len(closes) else np.nan
        regime = ""
        if scale == 1 and len(closes) >= 61:
            pct = vol.percentile_of_last(closes.iloc[:-1], level)
            classification = vol.classify_regime(pct, np.nan, True, values).removeprefix("IV ").capitalize()
            regime = f"{classification} ({pct:.0f}th pct)"
        return {"Market": label, "Latest": level, "As of": closes.index[-1].date() if len(closes) else None,
                "1D": _move(closes, 1, scale=scale), "1W": _move(closes, 5, scale=scale),
                "Move unit": "%" if scale is None else "bp" if scale == 100 else "pts", "Vol regime": regime}

    markets = pd.DataFrame([row(t, label) for t, label in MARKETS.items()])
    percent = markets["Move unit"] == "%"
    markets.loc[percent, ["1D", "1W"]] *= 100
    sectors = pd.DataFrame([row(t, label) for t, label in SECTORS.items()])
    return markets, sectors.rename(columns={"Market": "US sector"})[["US sector", "As of", "1D", "1W"]]


def scope_key(tickers: dict, values: dict) -> str:
    # Keep screen comparisons independent of filters, position sizing and trade parameters.
    config = {k: v for k, v in params.normalize(values).items()
              if k.startswith("signals.") or k in ("risk.benchmark", "vol.history_years", "vol.min_open_interest")}
    material = json.dumps([1, config, tickers], sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


def universe(positions: pd.DataFrame, values: dict) -> dict[str, str]:
    held = positions.get("Ticker", pd.Series(dtype=str)).dropna().astype(str).str.strip()
    names = {t: "Watchlist" for raw in params.get(values, "portfolio.watchlist") if (t := raw.strip())}
    names.update({t: "Holdings" for t in held if t})
    return names


def _close_on(series: pd.Series, date):
    previous = series.loc[:date]
    if previous.empty or previous.index[-1] < date - pd.Timedelta(days=4):
        return np.nan
    return previous.iloc[-1]


def capture(ctx: dict, names: dict) -> pd.DataFrame:
    """Keep only screen data, never holdings quantities, notionals or trade instructions."""
    h, sig, vt, md = (ctx[k] for k in ("holdings", "signals", "vol", "md"))
    if h.empty:
        return pd.DataFrame()
    funds = md.snapshot.get("FUND_TYP", pd.Series(dtype=str)).astype("string").fillna("").str.strip().ne("")
    ix = h.index[h["Kind"].eq("Equity") & h.index.isin(names) & ~funds.reindex(h.index, fill_value=False)]
    frame = h.loc[ix, ["Description", "Sector"]].copy()
    frame["Universe"] = frame.index.map(names)
    frame["Sector"] = frame["Sector"].fillna("Other")
    frame = frame.join(sig.reindex(columns=["Score", "Fwd P/E", "Fwd P/E z (own hist)", "Momentum 6m",
                                            "EPS revision", "Peer signals available", "Coverage"]))
    frame = frame.join(vt.reindex(columns=["IV 3M", "IV pct", "Put skew 3M", "Skew pct", "VRP (IV1M-RV20)",
                                           "Options liquid", "Next earnings"]))
    frame["Next earnings"] = pd.to_datetime(frame["Next earnings"], errors="coerce").dt.strftime("%Y-%m-%d")
    px, eps = md.px(), md.history.get("BEST_EPS", pd.DataFrame())
    metrics = {}
    for t in ix:
        closes = px.get(t, pd.Series(dtype=float)).dropna().sort_index()
        estimates = eps.get(t, pd.Series(dtype=float)).dropna().sort_index()
        eps_changes = []
        for lag in (1, 5):
            if len(closes) <= lag:
                eps_changes.append(np.nan)
            else:
                eps_changes.append(signals.estimate_revision(_close_on(estimates, closes.index[-1]),
                                                             _close_on(estimates, closes.index[-1 - lag])))
        # A change in the contributing inputs or peer set can move the composite without a market move.
        score_inputs = [col for col in sig if col.startswith(("Absolute ", "Peer ")) and pd.notna(sig.at[t, col])]
        basis = json.dumps([score_inputs, sorted(md.peer_groups.get(t, ()))])
        price_day = closes.index[-1].date().isoformat() if len(closes) else None
        metrics[t] = [_move(closes, 1), _move(closes, 5), _move(closes, 5, skip=5), *eps_changes, basis, price_day]
    frame = frame.join(pd.DataFrame.from_dict(
        metrics, orient="index",
        columns=["Return 1D", "Return 1W", "Prior week", "EPS 1D", "EPS 1W", "Score basis", "Price as of"]))
    frame["Score model"] = signals.MODEL_VERSION
    frame["Score params"] = signals.fingerprint(ctx["values"])
    return frame


def _snapshot_db(db_path):
    """Writable store for captures: the session workspace in stored mode (the dataset is read-only)."""
    if db_path is None and runtime.is_stored():
        return runtime.user_path("session_db", price_store.DB_PATH)
    return db_path


def save_snapshot(scope: str, captured_at, frame: pd.DataFrame, db_path=None) -> None:
    if frame.empty or not frame[list(SNAPSHOT_METRICS)].notna().any().any():
        return
    timestamp = pd.Timestamp(captured_at)
    with closing(price_store.connect(_snapshot_db(db_path))) as conn, conn:
        conn.execute(_SNAPSHOT_SCHEMA)
        conn.execute("""
            INSERT INTO daily_signal_snapshots VALUES (?, ?, ?, ?)
            ON CONFLICT(scope, day) DO UPDATE SET captured_at=excluded.captured_at, metrics=excluded.metrics
            WHERE excluded.captured_at >= daily_signal_snapshots.captured_at
            """, (scope, timestamp.date().isoformat(), timestamp.isoformat(), frame.to_json(orient="split")))


def _snapshot_rows(conn, scope: str, day: str, create: bool) -> list:
    if create:
        conn.execute(_SNAPSHOT_SCHEMA)
    try:
        return conn.execute("""
            SELECT day, captured_at, metrics FROM daily_signal_snapshots WHERE scope=? AND day<=?
            ORDER BY day DESC LIMIT 16
            """, (scope, day)).fetchall()
    except sqlite3.OperationalError:  # read-only dataset without captures
        return []


def load_snapshots(scope: str, as_of, db_path=None) -> dict[pd.Timestamp, tuple[pd.Timestamp, pd.DataFrame]]:
    day = pd.Timestamp(as_of).date().isoformat()
    with closing(price_store.connect(_snapshot_db(db_path))) as conn:
        rows = _snapshot_rows(conn, scope, day, create=True)
    if db_path is None and runtime.is_stored():
        # Captures shipped with the dataset, overridden by this session's own captures.
        with closing(price_store.connect()) as conn:
            shipped = _snapshot_rows(conn, scope, day, create=False)
        mine = {r[0] for r in rows}
        rows = sorted(rows + [r for r in shipped if r[0] not in mine], reverse=True)[:16]
    out = {}
    for day, ts, payload in rows:
        frame = pd.DataFrame(**json.loads(payload))
        frame = frame.reindex(columns=frame.columns.union(NUMERIC_FIELDS, sort=False))
        frame[list(NUMERIC_FIELDS)] = frame[list(NUMERIC_FIELDS)].apply(pd.to_numeric, errors="coerce")
        out[pd.Timestamp(day)] = pd.Timestamp(ts), frame
    return out


def _score_stamp(frame: pd.DataFrame) -> pd.Series:
    """Model version and parameter fingerprint per row; missing (never comparable) in older captures."""
    if not {"Score model", "Score params"} <= set(frame.columns):
        return pd.Series(pd.NA, index=frame.index, dtype="string")
    return frame["Score model"].astype("string") + "|" + frame["Score params"].astype("string")


def add_changes(frame: pd.DataFrame, day, snapshots: dict) -> tuple[pd.DataFrame, dict]:
    """Changes against earlier captures. Score changes need the same inputs, model version and parameters;
    ``frame.attrs["score_incomparable"]`` lists horizons whose baseline was scored differently."""
    frame = frame.copy()
    day = pd.Timestamp(day).normalize()
    dates, incomparable = {}, []
    stamp = _score_stamp(frame)
    for label, days in (("1D", 1), ("1W", 7)):
        target = day - pd.Timedelta(days=days)
        prior = max((d for d in snapshots if target - pd.Timedelta(days=3) <= d <= target), default=None)
        dates[label] = prior
        old = snapshots[prior][1].reindex(frame.index) if prior is not None else None
        same_model = (stamp.eq(_score_stamp(old)).fillna(False).astype(bool)
                      if old is not None else pd.Series(False, index=frame.index))
        if old is not None and len(frame) and not same_model.any():
            incomparable.append(label)
        for col in SNAPSHOT_METRICS:
            delta = pd.Series(np.nan, index=frame.index)
            if old is not None:
                delta = pd.to_numeric(frame[col]) - pd.to_numeric(old[col])
                if col == "Score":
                    delta = delta.where(frame["Score basis"].eq(old["Score basis"]) & same_model)
            frame[f"{col} {label}"] = delta
    frame.attrs["score_incomparable"] = incomparable
    return frame, dates


def screen(frame: pd.DataFrame, horizon: str, as_of, values: dict) -> pd.DataFrame:
    """Flag opportunities; the recommendation engine is not used to invent trades."""
    out = frame.copy()
    out["Momentum reversal"] = ""
    week, prior = out["Return 1W"], out["Prior week"]
    out.loc[(week >= REVERSAL_MOVE) & (prior <= -REVERSAL_MOVE), "Momentum reversal"] = "Upward"
    out.loc[(week <= -REVERSAL_MOVE) & (prior >= REVERSAL_MOVE), "Momentum reversal"] = "Downward"
    out["Valuation dislocation"] = ""
    z = out["Fwd P/E z (own hist)"]
    out.loc[z <= -VALUATION_Z, "Valuation dislocation"] = "Discount"
    out.loc[z >= VALUATION_Z, "Valuation dislocation"] = "Premium"
    out["Score mover"] = out[f"Score {horizon}"].abs() >= SCORE_MOVE
    out["Score flag"] = np.select(
        [out["Score"] <= params.get(values, "portfolio.exit_score_pts"),
         out["Score"] >= params.get(values, "portfolio.entry_score_pts")],
        ["Below exit threshold", "Above entry threshold"], default="",
    )
    out["EPS mover"] = out[f"EPS {horizon}"].abs() >= EPS_MOVE
    out["Days to earnings"] = (pd.to_datetime(out["Next earnings"], errors="coerce") -
                               pd.Timestamp(as_of).normalize()).dt.days
    out["Vol flag"] = [
        ", ".join(label for label, flag in (
            ("Rich IV", pd.notna(iv) and iv >= params.get(values, "vol.iv_rich_pct")),
            ("Cheap IV", pd.notna(iv) and iv <= params.get(values, "vol.iv_cheap_pct")),
            ("Steep put skew", pd.notna(skew) and skew >= params.get(values, "vol.skew_steep_pct")),
            ("Positive VRP", pd.notna(vrp) and vrp >= VRP_MOVE),
            ("Negative VRP", pd.notna(vrp) and vrp <= -VRP_MOVE),
        ) if flag)
        for iv, skew, vrp in zip(out["IV pct"], out["Skew pct"], out["VRP (IV1M-RV20)"])
    ]
    return out


def attach_implementations(frame: pd.DataFrame, result: dict | None) -> pd.DataFrame:
    """Attach existing eligible structures and on-sheet share trades without modifying either."""
    out = frame.copy()
    result = result or {}
    trades = result.get("trades", pd.DataFrame())
    on_sheet = trades.loc[trades["On sheet"]].set_index("Ticker") if not trades.empty else pd.DataFrame()
    alternatives = {}
    for alt in result.get("alternatives", []):
        ticker = alt["Ticker"]
        if alt["Eligible"] and (alt["Linked to"] != "trade" or ticker in on_sheet.index):
            alternatives.setdefault(ticker, []).append(alt)

    rows = {}
    for t, r in out.iterrows():
        eligible = alternatives.get(t, [])
        structures = "; ".join(dict.fromkeys(f"{a['Structure']} ({a['Intent']}, {a['Tenor (d)']}d)" for a in eligible))
        warnings = "; ".join(dict.fromkeys(a["Warnings"] for a in eligible if a["Warnings"]))
        liquid = pd.notna(r["Options liquid"]) and bool(r["Options liquid"])
        if not structures and r["Vol flag"]:
            if not liquid:
                structures = "Share-only: option liquidity not confirmed"
            elif "Steep put skew" in r["Vol flag"] and r["Universe"] == "Holdings":
                structures = "Research: compare protective put spread vs outright put"
            elif "Rich IV" in r["Vol flag"] and r["Universe"] == "Holdings":
                structures = "Research: compare covered-call terms against existing shares"
            elif "Cheap IV" in r["Vol flag"] or "Negative VRP" in r["Vol flag"]:
                structures = "Research: compare debit spreads if there is a directional thesis"
            else:
                structures = "Check listed chain and event risk; no eligible structure"
        trade = on_sheet.loc[t] if t in on_sheet.index else None
        rows[t] = {
            "Engine rank": trade["Rank"] if trade is not None else np.nan,
            "Share trade": f"{trade['Action']} {trade['Quantity']:,} shares ({trade['Intent']})" if trade is not None else "",
            "Engine rationale": trade["Rationale"] if trade is not None else "",
            "Options implementation": structures,
            "Option alerts": warnings,
        }
    return out.join(pd.DataFrame.from_dict(rows, orient="index", columns=[
        "Engine rank", "Share trade", "Engine rationale", "Options implementation", "Option alerts"]))


def top_ideas(frame: pd.DataFrame, horizon: str, earnings_days: int) -> pd.DataFrame:
    ideas = []
    for t, r in frame.iterrows():
        drivers = []
        if r["Score mover"]:
            drivers.append(f"Score {r[f'Score {horizon}']:+.0f} {horizon}")
        elif r["Score flag"]:
            drivers.append(f"{r['Score flag']}: {r['Score']:+.0f}")
        if r["Valuation dislocation"]:
            drivers.append(f"{r['Valuation dislocation']}: P/E z {r['Fwd P/E z (own hist)']:+.1f}")
        if r["Momentum reversal"]:
            drivers.append(f"{r['Momentum reversal']} reversal ({r['Return 1W']:+.1%} vs {r['Prior week']:+.1%})")
        if r["EPS mover"]:
            drivers.append(f"EPS {r[f'EPS {horizon}']:+.1%} {horizon}")
        if r["Vol flag"]:
            drivers.append(r["Vol flag"])
        has_trade = pd.notna(r["Engine rank"])
        if not has_trade and not drivers:
            continue
        event = f"Earnings in {int(r['Days to earnings'])}d" if 0 <= r["Days to earnings"] <= earnings_days else ""
        idea = r["Share trade"] or r["Options implementation"] or "Research: reassess entry or trim; no engine trade"
        ideas.append({
            "Ticker": t, "Type": "Engine trade" if has_trade else "Research",
            "Rationale": "; ".join(part for part in (r["Engine rationale"], *drivers) if part),
            "Potential trade": idea, "Event / option alerts": "; ".join(filter(None, (event, r["Option alerts"]))),
            "Score": r["Score"], f"Score {horizon}": r[f"Score {horizon}"], "Engine rank": r["Engine rank"],
            "drivers": len(drivers), "strength": abs(r["Score"]) if pd.notna(r["Score"]) else 0.0,
        })
    if not ideas:
        return pd.DataFrame()
    return (pd.DataFrame(ideas).sort_values(["Engine rank", "drivers", "strength", "Ticker"],
                                          ascending=[True, False, False, True], na_position="last")
            .drop(columns=["drivers", "strength"]).reset_index(drop=True))
