"""Portfolio-independent peer lists supplied by Bloomberg."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from . import PortfolioHelpers as ph
from . import price_store, runtime

FIELD = "BLOOMBERG_PEERS"
MAX_AGE = timedelta(days=30)


@dataclass(frozen=True)
class PeerList:
    tickers: tuple[str, ...]
    fetched_at: datetime


def fetch_bbg_peers(tickers: list[str], session=None) -> dict[str, list[str]]:
    """Return successful bulk responses only; a present, empty list is valid."""
    blpapi = ph.blpapi
    if blpapi is None or not tickers:
        return {}
    labels = {ph._normalize_bbg_identifier(t).casefold(): t for t in tickers}
    own_session = session is None
    if own_session:
        session = blpapi.Session()
        if not session.start():
            return {}
    try:
        if own_session and not session.openService("//blp/refdata"):
            return {}
        request = session.getService("//blp/refdata").createRequest("ReferenceDataRequest")
        for ticker in tickers:
            request.append("securities", ph._normalize_bbg_identifier(ticker))
        request.append("fields", FIELD)
        queue = blpapi.EventQueue()
        session.sendRequest(request, eventQueue=queue)
        result = {}
        while True:
            event = queue.nextEvent(15_000)
            for msg in event:
                if not msg.hasElement("securityData"):
                    continue
                for sec in msg.getElement("securityData").values():
                    if sec.hasElement("securityError"):
                        continue
                    ticker = labels.get(sec.getElementAsString("security").casefold())
                    data = sec.getElement("fieldData")
                    if ticker is None or not data.hasElement(FIELD, True):
                        continue
                    rows = data.getElement(FIELD)
                    result[ticker] = [row.getElementAsString("Peer Ticker") for row in rows.values()
                                      if row.hasElement("Peer Ticker", True)]
                    if rows.numValues() and not result[ticker]:
                        del result[ticker]
            if event.eventType() in (blpapi.Event.RESPONSE, blpapi.Event.TIMEOUT, blpapi.Event.REQUEST_STATUS):
                return result
    finally:
        if own_session:
            session.stop()


def _normalize_peers(ticker: str, candidates: list[str]) -> tuple[str, ...]:
    unique = []
    seen = {ticker.casefold()}
    for candidate in candidates:
        name = " ".join(candidate.upper().split())
        if not name:
            continue
        name = (name[:-7] if name.endswith(" EQUITY") else name) + " Equity"
        if name.casefold() not in seen:
            unique.append(name)
            seen.add(name.casefold())
    return tuple(unique)


def _stored_peer_lists(tickers) -> dict[str, PeerList]:
    """Peer lists from the read-only dataset; never refreshed."""
    with closing(price_store.connect()) as conn:
        rows = conn.execute(
            f"SELECT ticker, peers_json, fetched_at FROM bloomberg_peer_lists WHERE ticker IN "
            f"({', '.join('?' for _ in tickers)})", tickers
        ).fetchall()
    return {ticker: PeerList(tuple(json.loads(names)), datetime.fromisoformat(stamp)) for ticker, names, stamp in rows}


def load_peer_lists(tickers, session=None, db_path=None, *, force=False, now=None) -> dict[str, PeerList]:
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        return {}
    now = now or datetime.now(timezone.utc)
    if runtime.is_stored():
        return _stored_peer_lists(tickers)
    with closing(price_store.connect(db_path)) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS bloomberg_peer_lists (
                ticker TEXT PRIMARY KEY, peers_json TEXT NOT NULL, fetched_at TEXT NOT NULL
            )"""
        )
        placeholders = ", ".join("?" for _ in tickers)
        rows = conn.execute(
            f"SELECT ticker, peers_json, fetched_at FROM bloomberg_peer_lists WHERE ticker IN ({placeholders})", tickers
        )
        cached = {ticker: PeerList(tuple(json.loads(names)), datetime.fromisoformat(stamp))
                  for ticker, names, stamp in rows}

    due = [t for t in tickers if force or t not in cached or now - cached[t].fetched_at >= MAX_AGE]
    if due:
        try:
            response = fetch_bbg_peers(due, session)
        except Exception as exc:
            print(f"peers: Bloomberg refresh failed: {exc}")
            response = {}
        updates = {t: PeerList(_normalize_peers(t, response[t]), now) for t in due if t in response}
        if updates:
            with closing(price_store.connect(db_path)) as conn, conn:
                conn.executemany(
                    """INSERT INTO bloomberg_peer_lists (ticker, peers_json, fetched_at) VALUES (?, ?, ?)
                       ON CONFLICT (ticker) DO UPDATE SET peers_json = excluded.peers_json,
                           fetched_at = excluded.fetched_at
                       WHERE excluded.fetched_at >= bloomberg_peer_lists.fetched_at""",
                    [(t, json.dumps(entry.tickers), entry.fetched_at.isoformat()) for t, entry in updates.items()],
                )
            cached.update(updates)
    return cached
