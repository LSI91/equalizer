"""Decision log: what was recommended, what was decided, and what happened since.

Each logged share decision stores the reference price, so the P&L of acting
(or of not acting, for rejected ideas) can be tracked against doing nothing.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone

import pandas as pd

from . import runtime

_BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DB_PATH = os.path.join(_BASE_DIR, "db", "equalizer.db")

STATUSES = ("Proposed", "Accepted", "Rejected")


def connect(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or runtime.user_path("decision_log", DB_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            ticker TEXT NOT NULL,
            intent TEXT,
            implementation TEXT,
            action TEXT,
            quantity REAL,
            ref_price REAL,
            currency TEXT,
            fx_to_chf REAL,
            notional_chf REAL,
            status TEXT,
            rationale TEXT,
            params TEXT
        )
        """
    )
    conn.commit()
    return conn


def log_trades(trades: pd.DataFrame, status: str, params: dict, db_path: str | None = None,
               implementation: str = "Shares") -> int:
    """Log engine trades. ``fx_to_chf`` stores CHF per quoted price unit (FX x price multipliers)."""
    if trades is None or trades.empty:
        return 0
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload = json.dumps(params, default=str)
    rows = []
    for _, r in trades.iterrows():
        qty = float(r.get("Quantity", 0) or 0)
        spot = float(r.get("Spot", float("nan")))
        notional = float(r.get("Notional CHF", 0.0))
        unit_fx = abs(notional) / qty / spot if qty and spot else float("nan")
        rows.append((now, r["Ticker"], r.get("Intent"), implementation, r.get("Action"), qty, spot, r.get("Currency"),
                     unit_fx, notional, status, r.get("Rationale"), payload))
    conn = connect(db_path)
    try:
        conn.executemany(
            "INSERT INTO decisions (logged_at, ticker, intent, implementation, action, quantity, ref_price, currency, "
            "fx_to_chf, notional_chf, status, rationale, params) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.commit()
    finally:
        conn.close()
    return len(rows)


def read(db_path: str | None = None) -> pd.DataFrame:
    conn = connect(db_path)
    try:
        return pd.read_sql_query(
            "SELECT id, logged_at, ticker, intent, implementation, action, quantity, ref_price, currency, fx_to_chf, "
            "notional_chf, status, rationale FROM decisions ORDER BY id DESC",
            conn,
        )
    finally:
        conn.close()


def update_status(ids, status: str, db_path: str | None = None) -> None:
    conn = connect(db_path)
    try:
        conn.executemany("UPDATE decisions SET status = ? WHERE id = ?", [(status, int(i)) for i in ids])
        conn.commit()
    finally:
        conn.close()


def performance(log: pd.DataFrame, spot_now: dict, unit_fx_now: dict) -> pd.DataFrame:
    """P&L since logging of each decision vs doing nothing (CHF).

    Accepted: P&L earned by the trade. Rejected/Proposed: P&L that acting would
    have produced (positive = the idea would have helped).
    """
    if log is None or log.empty:
        return pd.DataFrame()
    out = log.copy()
    sign = out["action"].map({"BUY": 1.0, "SELL": -1.0}).fillna(0.0)
    out["spot_now"] = out["ticker"].map(spot_now)
    out["fx_now"] = out["ticker"].map(unit_fx_now).fillna(out["fx_to_chf"])
    out["P&L vs do-nothing CHF"] = sign * out["quantity"] * (out["spot_now"] * out["fx_now"] - out["ref_price"] * out["fx_to_chf"])
    out["Move %"] = out["spot_now"] / out["ref_price"] - 1.0
    return out
