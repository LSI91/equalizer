"""Local SQLite historical price store for the Pre-Trade workflow.

The store keeps one raw observation per (identifier, field, date) so repeated
analyses read from disk and only fetch genuinely missing data from Bloomberg.

Schema (table ``price_history``):
    identifier  TEXT  -- stable id used by the app (e.g. 'IWDC SW Equity', '/isin/...')
    bbg_ticker  TEXT  -- normalized Bloomberg identifier
    field       TEXT  -- e.g. 'PX_LAST'
    date        TEXT  -- ISO date 'YYYY-MM-DD'
    value       REAL
    fetched_at  TEXT  -- ISO timestamp of the write
    PRIMARY KEY (identifier, field, date)
"""

import os
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import PortfolioHelpers as ph
from . import runtime

_BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(_BASE_DIR, "db", "portviz.db")

DEFAULT_FIELD = "PX_LAST"
REFRESH_BUSINESS_DAYS = 5


def _ensure_dir_for(path: str) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)


def connect(db_path: str | None = None) -> sqlite3.Connection:
    """Open a connection to the store, creating the schema if needed.

    In stored mode the default store is the dataset's ``market.db``, opened
    read-only and shared by every session (an explicit ``db_path`` is honoured).
    """
    if db_path is None and runtime.is_stored():
        path = runtime.market_db_path(DB_PATH)
        return sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True, check_same_thread=False)
    path = db_path or DB_PATH
    _ensure_dir_for(path)
    conn = sqlite3.connect(path)
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS price_history (
            identifier TEXT NOT NULL,
            bbg_ticker TEXT NOT NULL,
            field      TEXT NOT NULL,
            date       TEXT NOT NULL,
            value      REAL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (identifier, field, date)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_price_history_lookup "
        "ON price_history (field, identifier, date)"
    )
    # Earliest start ever requested per series, so short or empty histories
    # (recent listings, ETFs without implied vol) are not refetched each call.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fetch_coverage (
            identifier TEXT NOT NULL,
            field      TEXT NOT NULL,
            start      TEXT NOT NULL,
            PRIMARY KEY (identifier, field)
        )
        """
    )
    # Latest Bloomberg reference value per (identifier, field), recorded in live mode so
    # stored mode can serve snapshots (values are JSON: number, string or null).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reference_snapshot (
            identifier TEXT NOT NULL COLLATE NOCASE,
            field      TEXT NOT NULL,
            value      TEXT,
            as_of      TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (identifier, field)
        )
        """
    )
    # Resolved ISIN -> Bloomberg ticker mapping.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS identifier_map (
            identifier TEXT PRIMARY KEY COLLATE NOCASE,
            ticker     TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS bloomberg_peer_lists ("
        "ticker TEXT PRIMARY KEY, peers_json TEXT NOT NULL, fetched_at TEXT NOT NULL)"
    )
    conn.commit()


def read_coverage(identifiers, field, db_path: str | None = None) -> dict:
    identifiers = list(identifiers)
    if not identifiers:
        return {}
    conn = connect(db_path)
    try:
        placeholders = ",".join(["?"] * len(identifiers))
        rows = conn.execute(
            f"SELECT identifier, start FROM fetch_coverage WHERE field = ? AND identifier IN ({placeholders})",
            [field] + identifiers,
        ).fetchall()
    finally:
        conn.close()
    return {ident: pd.Timestamp(start) for ident, start in rows}


def record_coverage(identifiers, field, start, db_path: str | None = None) -> None:
    start_s = pd.to_datetime(start).strftime("%Y-%m-%d")
    conn = connect(db_path)
    try:
        conn.executemany(
            "INSERT INTO fetch_coverage (identifier, field, start) VALUES (?, ?, ?) "
            "ON CONFLICT(identifier, field) DO UPDATE SET start = MIN(start, excluded.start)",
            [(str(i), field, start_s) for i in identifiers],
        )
        conn.commit()
    finally:
        conn.close()


def read_history(identifiers, field, start, end, db_path: str | None = None) -> pd.DataFrame:
    """Return a wide DataFrame (index=date, columns=identifier) from the store."""
    if isinstance(identifiers, str):
        identifiers = [identifiers]
    identifiers = [str(t).strip() for t in identifiers if str(t).strip()]
    if not identifiers:
        return pd.DataFrame()

    start_s = pd.to_datetime(start).strftime("%Y-%m-%d")
    end_s = pd.to_datetime(end).strftime("%Y-%m-%d")

    conn = connect(db_path)
    try:
        placeholders = ",".join(["?"] * len(identifiers))
        query = (
            "SELECT identifier, date, value FROM price_history "
            f"WHERE field = ? AND identifier IN ({placeholders}) "
            "AND date >= ? AND date <= ?"
        )
        params = [field] + identifiers + [start_s, end_s]
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()

    if df.empty:
        return pd.DataFrame()

    df["date"] = pd.to_datetime(df["date"])
    panel = df.pivot_table(index="date", columns="identifier", values="value", aggfunc="last")
    return panel.sort_index()


def upsert_observations(long_df: pd.DataFrame, db_path: str | None = None) -> int:
    """Insert or replace observations.

    ``long_df`` must have columns: identifier, bbg_ticker, field, date, value.
    Rows with a missing value are skipped. Returns the number of rows written.
    """
    if long_df is None or long_df.empty:
        return 0

    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    rows = []
    for r in long_df.itertuples(index=False):
        value = getattr(r, "value")
        if pd.isna(value):
            continue
        rows.append(
            (
                str(r.identifier).strip(),
                str(r.bbg_ticker).strip(),
                str(r.field).strip(),
                pd.to_datetime(r.date).strftime("%Y-%m-%d"),
                float(value),
                fetched_at,
            )
        )

    if not rows:
        return 0

    conn = connect(db_path)
    try:
        conn.executemany(
            "INSERT OR REPLACE INTO price_history "
            "(identifier, bbg_ticker, field, date, value, fetched_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()

    return len(rows)


def _wide_to_long(panel: pd.DataFrame, field: str) -> pd.DataFrame:
    """Convert a wide price panel (index=date, columns=identifier) to long rows."""
    empty_cols = ["identifier", "bbg_ticker", "field", "date", "value"]
    if panel is None or panel.empty:
        return pd.DataFrame(columns=empty_cols)

    tmp = panel.copy()
    tmp.index.name = "date"
    long_df = tmp.reset_index().melt(
        id_vars="date", var_name="identifier", value_name="value"
    )
    long_df["field"] = field
    long_df["bbg_ticker"] = long_df["identifier"].map(ph._normalize_bbg_identifier)
    long_df = long_df.dropna(subset=["value"])
    return long_df[empty_cols]


def _business_days_back(end, n: int):
    return pd.bdate_range(end=pd.to_datetime(end), periods=max(1, n))[0]


def _restated(old: pd.Series, new: pd.Series, end: pd.Timestamp) -> bool:
    overlap = pd.concat([old.rename("old"), new.rename("new")], axis=1).dropna()
    overlap = overlap.loc[overlap.index < end]
    if len(overlap) > 1:
        # The newest cached bar may have been written before that day's close.
        overlap = overlap.loc[overlap.index != old.index.max()]
    return not np.isclose(overlap["old"], overlap["new"], rtol=1e-5, atol=1e-8).all()


def get_history_panel(
    identifiers,
    start,
    end,
    field: str = DEFAULT_FIELD,
    fetch_fn=None,
    db_path: str | None = None,
    refresh_days: int = REFRESH_BUSINESS_DAYS,
    *,
    restatement_aware: bool = False,
) -> pd.DataFrame:
    """Read local history, fetch only missing ranges, refresh the most recent
    ``refresh_days`` business days, upsert, and return the combined panel.

    ``fetch_fn(tickers, start, end)`` performs the Bloomberg fetch and returns a
    wide DataFrame (index=date, columns=identifier). Defaults to the Bloomberg
    historical helper. Injecting a custom ``fetch_fn`` allows testing without
    Bloomberg.
    """
    if isinstance(identifiers, str):
        identifiers = [identifiers]
    identifiers = [str(t).strip() for t in identifiers if str(t).strip()]
    if not identifiers:
        return pd.DataFrame()

    start_ts = pd.to_datetime(start)
    end_ts = pd.to_datetime(end)

    if runtime.is_stored():
        # Stored datasets are read-only snapshots: never fetch, never write.
        panel = read_history(identifiers, field, start_ts, end_ts, db_path=db_path)
        cols = [c for c in identifiers if c in panel.columns]
        return panel[cols] if cols else panel

    if fetch_fn is None:
        fetch_fn = ph.fetch_data_from_yahoo

    coverage = read_coverage(identifiers, field, db_path=db_path)
    cache_start = min([start_ts, *coverage.values()]) if restatement_aware else start_ts
    existing = read_history(identifiers, field, cache_start, end_ts, db_path=db_path)
    refresh_start = _business_days_back(end_ts, refresh_days)

    # Determine, per identifier, the earliest date we must (re)fetch.
    fetch_start_per: dict[str, pd.Timestamp] = {}
    for ident in identifiers:
        covered = ident in coverage and coverage[ident] <= start_ts
        col = existing[ident] if (not existing.empty and ident in existing.columns) else None
        if col is None or col.dropna().empty:
            # No local data: fetch the full window unless it was already tried.
            fetch_start_per[ident] = refresh_start if covered else start_ts
            continue

        present = col.dropna()
        first = present.index.min()
        last = present.index.max()

        need_start = start_ts if (first > start_ts and not covered) else None  # backfill the head gap
        # A stale adjusted series needs overlap with old closes, not just its newest cached point.
        anchor = _business_days_back(last, refresh_days) if restatement_aware and last <= refresh_start else last
        recent = min(refresh_start, anchor)
        need_start = recent if need_start is None else min(need_start, recent)
        fetch_start_per[ident] = need_start

    def fetch(tickers, since):
        try:
            result = fetch_fn(tickers, since.strftime("%Y-%m-%d"), end_ts.strftime("%Y-%m-%d"))
        except Exception as exc:  # pragma: no cover - depends on Bloomberg
            print(f"price_store: Bloomberg fetch failed: {exc}")
            return pd.DataFrame()
        return result if result is not None else pd.DataFrame()

    batches = defaultdict(list)
    to_fetch = [t for t, s in fetch_start_per.items() if s <= end_ts]
    if restatement_aware:
        for ticker in to_fetch:
            batches[fetch_start_per[ticker]].append(ticker)
    elif to_fetch:
        batches[min(fetch_start_per[t] for t in to_fetch)] = to_fetch

    for since, tickers in batches.items():
        fetched = fetch(tickers, since)
        if fetched.empty:
            continue
        if restatement_aware:
            accepted = {}
            for ticker in tickers:
                if ticker not in fetched:
                    continue
                new = fetched[ticker].dropna()
                old = existing[ticker].dropna() if ticker in existing else pd.Series(dtype=float)
                if not old.empty and _restated(old, new, end_ts):
                    rebuild_start = min(start_ts, old.index.min(), coverage.get(ticker, start_ts))
                    if since > rebuild_start:
                        rebuilt = fetch([ticker], rebuild_start)
                        new = rebuilt[ticker].dropna() if ticker in rebuilt else pd.Series(dtype=float)
                    # Do not stitch different adjustment bases if the rebuild is incomplete.
                    if not old.index.union(fetched[ticker].dropna().index).isin(new.index).all():
                        continue
                accepted[ticker] = new
            fetched = pd.DataFrame(accepted)
        upsert_observations(_wide_to_long(fetched, field), db_path=db_path)
        # For adjusted series, an absent/failed ticker must not be marked covered.
        full = [t for t in tickers if fetch_start_per[t] <= start_ts
                and (not restatement_aware or (t in fetched and fetched[t].notna().any()))]
        if full:
            record_coverage(full, field, start_ts, db_path=db_path)

    panel = read_history(identifiers, field, start_ts, end_ts, db_path=db_path)

    # Preserve the requested column order where available.
    cols = [c for c in identifiers if c in panel.columns]
    if cols:
        panel = panel[cols]
    return panel
