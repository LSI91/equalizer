"""The data seam for Bloomberg reference requests.

Every public ``PortfolioHelpers`` reference helper is routed through ``route``:

* live mode: the original Bloomberg call runs unchanged; non-empty results are
  recorded in the price store (``reference_snapshot`` / ``identifier_map``) so a
  stored dataset can be exported later.
* stored mode: the call is answered from the dataset only. Values missing from
  the snapshot are derived from stored closes where that is well defined
  (last price, n-day % change, n-day moving average); everything else is NaN.
  Nothing external is ever contacted.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import math
import re
from contextlib import closing

import numpy as np
import pandas as pd

from . import price_store, runtime

CLOSE_FIELDS = ("PX_LAST", "PX_LAST_SPLIT_ADJ")
ANALYSIS_DEFAULT_FIELDS = ("GICS_SECTOR_NAME", "GICS_INDUSTRY_GROUP_NAME", "PE_RATIO", "MOV_AVG_200D",
                           "MOV_AVG_100D", "MOV_AVG_50D", "3MTH_IMPVOL_100.0%MNY_DF")
_CHG = re.compile(r"CHG_PCT_(\d+)D$")
_MA = re.compile(r"MOV_AVG_(\d+)D$")
_ISIN = re.compile(r"[A-Z]{2}[A-Z0-9]{9}[0-9]")


def _ph():
    from . import PortfolioHelpers as ph

    return ph


def _key(identifier) -> str:
    return _ph()._normalize_bbg_identifier(str(identifier).strip())


def _clean(items) -> list[str]:
    if isinstance(items, str):
        items = [items]
    out = []
    for it in items:
        s = str(it).strip()
        if s and s.lower() != "nan" and s not in out:
            out.append(s)
    return out


def _is_isin(value) -> bool:
    return bool(_ISIN.fullmatch(str(value).strip().upper()))


def _encode(value):
    if value is None:
        return None
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (pd.Timestamp, dt.date, dt.datetime)):
        value = pd.Timestamp(value).date().isoformat()
    if not isinstance(value, (int, float, str, bool)):
        value = str(value)
    return json.dumps(value)


def _decode(text):
    if text is None:
        return np.nan
    value = json.loads(text)
    return np.nan if value is None else value


# ---------------------------------------------------------------------------
# Recording (live mode)
# ---------------------------------------------------------------------------

def record_values(values: dict[str, dict], db_path: str | None = None) -> int:
    """Upsert ``{identifier: {field: value}}``; missing values never erase a known one."""
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    day = dt.date.today().isoformat()
    rows = []
    for ident, fields in values.items():
        if not str(ident).strip() or str(ident).strip().lower() == "nan":
            continue
        for f, v in fields.items():
            enc = _encode(v)
            if enc is not None and not (isinstance(v, str) and not v.strip()):
                rows.append((_key(ident), str(f), enc, day, now))
    if not rows:
        return 0
    with closing(price_store.connect(db_path)) as conn, conn:
        conn.executemany(
            "INSERT INTO reference_snapshot (identifier, field, value, as_of, fetched_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(identifier, field) DO UPDATE SET value=excluded.value, as_of=excluded.as_of, "
            "fetched_at=excluded.fetched_at",
            rows,
        )
    return len(rows)


def record_frame(df: pd.DataFrame, db_path: str | None = None) -> int:
    if df is None or df.empty or "Ticker" not in df.columns:
        return 0
    fields = [c for c in df.columns if c != "Ticker"]
    return record_values({r["Ticker"]: {f: r[f] for f in fields} for _, r in df.iterrows()}, db_path)


def record_identifier_map(pairs: dict[str, str], db_path: str | None = None) -> int:
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    rows = [(str(k).strip().upper(), str(v).strip(), now) for k, v in pairs.items()
            if _is_isin(k) and str(v).strip() and str(v).strip().upper() != str(k).strip().upper()]
    if not rows:
        return 0
    with closing(price_store.connect(db_path)) as conn, conn:
        conn.executemany(
            "INSERT INTO identifier_map (identifier, ticker, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(identifier) DO UPDATE SET ticker=excluded.ticker, updated_at=excluded.updated_at",
            rows,
        )
    return len(rows)


def _record_px_last(result, args, kwargs):
    if result is not None and not result.empty:
        record_values({c: {"PX_LAST": result.iloc[0][c]} for c in result.columns})


def _record_frame(result, args, kwargs):
    record_frame(result)


def _record_isins(result, args, kwargs):
    ids = args[0] if args else kwargs.get("identifiers")
    ids = [ids] if isinstance(ids, str) else list(ids or [])
    if isinstance(result, list) and len(result) == len(ids):
        record_identifier_map(dict(zip(ids, result)))


# ---------------------------------------------------------------------------
# Serving (stored mode)
# ---------------------------------------------------------------------------

def read_reference(identifiers, fields, db_path: str | None = None) -> dict[tuple[str, str], object]:
    """``{(identifier.casefold(), field): value}`` from the snapshot table."""
    keys = list(dict.fromkeys(_key(i) for i in identifiers))
    fields = list(dict.fromkeys(fields))
    if not keys or not fields:
        return {}
    out = {}
    with closing(price_store.connect(db_path)) as conn:
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            rows = conn.execute(
                f"SELECT identifier, field, value FROM reference_snapshot WHERE identifier IN "
                f"({','.join('?' * len(chunk))}) AND field IN ({','.join('?' * len(fields))})",
                [*chunk, *fields],
            ).fetchall()
            out.update({(ident.casefold(), f): _decode(v) for ident, f, v in rows})
    return out


def read_identifier_map(identifiers, db_path: str | None = None) -> dict[str, str]:
    isins = list(dict.fromkeys(str(i).strip().upper() for i in identifiers if _is_isin(i)))
    if not isins:
        return {}
    with closing(price_store.connect(db_path)) as conn:
        rows = conn.execute(
            f"SELECT identifier, ticker FROM identifier_map WHERE identifier IN ({','.join('?' * len(isins))})",
            isins,
        ).fetchall()
    return {k.upper(): v for k, v in rows}


def _closes(labels: list[str]) -> dict[str, pd.Series]:
    """Stored daily closes up to the dataset as-of date, by label (unadjusted preferred)."""
    end = runtime.today()
    start = end - pd.Timedelta(days=400)
    out: dict[str, pd.Series] = {}
    for field in CLOSE_FIELDS:
        missing = [lab for lab in labels if lab not in out]
        if not missing:
            break
        panel = price_store.read_history(missing, field, start, end)
        for lab in missing:
            if not panel.empty and lab in panel.columns and panel[lab].notna().any():
                out[lab] = panel[lab].dropna()
    return out


def _derive(field: str, closes: pd.Series | None):
    if closes is None or closes.empty:
        return np.nan
    if field == "PX_LAST":
        return float(closes.iloc[-1])
    m = _CHG.fullmatch(field)
    if m:
        n = int(m.group(1))
        return float((closes.iloc[-1] / closes.iloc[-1 - n] - 1.0) * 100.0) if len(closes) > n else np.nan
    m = _MA.fullmatch(field)
    if m:
        n = int(m.group(1))
        return float(closes.iloc[-n:].mean()) if len(closes) >= n else np.nan
    return np.nan


def _derivable(field: str) -> bool:
    return field == "PX_LAST" or bool(_CHG.fullmatch(field) or _MA.fullmatch(field))


def stored_values(labels: list[str], fields: list[str]) -> dict[str, dict]:
    """``{label: {field: value}}`` from the snapshot, with history-derived fallbacks."""
    snap = read_reference(labels, fields)
    out = {lab: {f: snap.get((_key(lab).casefold(), f), np.nan) for f in fields} for lab in labels}
    need = [lab for lab in labels
            if any(_derivable(f) and pd.isna(out[lab][f]) for f in fields)]
    if need:
        mapping = read_identifier_map(need)
        aliases = {lab: mapping.get(lab.upper(), lab) for lab in need}
        closes = _closes(list(dict.fromkeys([*need, *aliases.values()])))
        for lab in need:
            series = closes.get(lab, closes.get(aliases[lab]))
            for f in fields:
                if _derivable(f) and pd.isna(out[lab][f]):
                    out[lab][f] = _derive(f, series)
    return out


def serve_px_last(tickers):
    labels = [tickers] if isinstance(tickers, str) else list(tickers)
    norm = [_key(t) for t in labels]
    request = [n for n in dict.fromkeys(norm) if n != "CHFCHF Curncy"]
    values = stored_values(request, ["PX_LAST"])
    row = [1.0 if n == "CHFCHF Curncy" else values[n]["PX_LAST"] for n in norm]
    return pd.DataFrame([row], columns=norm)


def serve_reference_fields(tickers, fields):
    fields = [str(f).strip() for f in ([fields] if isinstance(fields, str) else fields) if str(f).strip()]
    labels = [_key(t) for t in _clean(tickers)]
    values = stored_values(labels, fields)
    return pd.DataFrame([{"Ticker": lab, **values[lab]} for lab in labels], columns=["Ticker", *fields])


def serve_portfolio_analysis(tickers, fields=None):
    fields = list(fields) if fields else list(ANALYSIS_DEFAULT_FIELDS)
    labels = [_key(t) for t in _clean(tickers)]
    values = stored_values(labels, [*fields, "PARSEKYABLE_DES"])
    rows = []
    for lab in labels:
        v = values[lab]
        label = v.pop("PARSEKYABLE_DES")
        rows.append({"Ticker": label if isinstance(label, str) and label.strip() else lab, **v})
    return pd.DataFrame(rows, columns=["Ticker", *fields])


def serve_fund_type(tickers, fields=None):
    fields = list(fields) if fields else ["FUND_TYP"]
    labels = _clean(tickers)
    mapping = read_identifier_map(labels)
    resolved = [mapping.get(lab.upper(), lab) for lab in labels]
    values = stored_values(resolved, fields)
    return pd.DataFrame([{"Ticker": r, **values[r]} for r in resolved], columns=["Ticker", *fields])


def serve_full_tickers(identifiers):
    items = [identifiers] if isinstance(identifiers, str) else list(identifiers)
    mapping = read_identifier_map(items)
    return [mapping.get(str(it).strip().upper(), str(it).strip()) for it in items]


def serve_ticker_and_exch(identifiers, add_equity: bool = True):
    single = isinstance(identifiers, str)
    out = serve_full_tickers(identifiers)
    return out[0] if single else out


SERVE = {
    "get_px_last": serve_px_last,
    "get_bbg_reference_fields": serve_reference_fields,
    "get_portfolio_analysis": serve_portfolio_analysis,
    "get_fund_type": serve_fund_type,
    "get_full_bbg_tickers_from_isins": serve_full_tickers,
    "get_ticker_and_exch_from_isins": serve_ticker_and_exch,
}
RECORD = {
    "get_px_last": _record_px_last,
    "get_bbg_reference_fields": _record_frame,
    "get_portfolio_analysis": _record_frame,
    "get_fund_type": _record_frame,
    "get_full_bbg_tickers_from_isins": _record_isins,
}
ROUTED = tuple(SERVE)


def route(name: str, live_fn):
    serve, record = SERVE[name], RECORD.get(name)

    @functools.wraps(live_fn)
    def wrapper(*args, **kwargs):
        if runtime.is_stored():
            return serve(*args, **kwargs)
        result = live_fn(*args, **kwargs)
        # Only Bloomberg responses are recorded (never a yfinance fallback).
        if record is not None and runtime.recording_enabled() and getattr(_ph(), "blpapi", None) is not None:
            try:
                record(result, args, kwargs)
            except Exception as exc:  # recording must never break a live request
                print(f"refdata: could not record {name}: {exc}")
        return result

    wrapper.live = live_fn
    return wrapper
