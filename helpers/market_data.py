"""Bloomberg market data for the recommendation engine.

Reference snapshot (spot, implied vol surface points, realised vol, earnings and
dividend dates, liquidity, valuation) plus daily histories persisted in the
SQLite price store, so implied-vol and valuation percentiles are computed from
stored history and every refresh only fetches the missing tail.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import PortfolioHelpers as ph
from . import price_store

IV_FIELDS = (
    "30DAY_IMPVOL_90.0%MNY_DF",
    "30DAY_IMPVOL_100.0%MNY_DF",
    "30DAY_IMPVOL_110.0%MNY_DF",
    "3MTH_IMPVOL_90.0%MNY_DF",
    "3MTH_IMPVOL_100.0%MNY_DF",
    "3MTH_IMPVOL_110.0%MNY_DF",
    "6MTH_IMPVOL_100.0%MNY_DF",
)

SNAPSHOT_FIELDS = IV_FIELDS + (
    "PX_LAST",
    "CRNCY",
    "SECURITY_NAME",
    "GICS_SECTOR_NAME",
    "FUND_TYP",
    "VOLATILITY_20D",
    "VOLATILITY_60D",
    "EXPECTED_REPORT_DT",
    "BDVD_NEXT_EST_EX_DT",
    "BDVD_PROJ_12M_YLD",
    "EQY_DVD_YLD_IND",
    "OPEN_INT_TOTAL_CALL",
    "OPEN_INT_TOTAL_PUT",
    "VOLUME_AVG_30D",
    "MOV_AVG_200D",
    "BEST_PE_RATIO",
    "PE_RATIO",
    "BEST_EV_TO_BEST_EBITDA",
    "FREE_CASH_FLOW_YIELD",
    "CUR_MKT_CAP",
)

HIST_ATM = "3MTH_IMPVOL_100.0%MNY_DF"
HIST_PUT = "3MTH_IMPVOL_90.0%MNY_DF"
HIST_CALL = "3MTH_IMPVOL_110.0%MNY_DF"
HISTORY_FIELDS = ("PX_LAST", HIST_ATM, HIST_PUT, HIST_CALL, "BEST_PE_RATIO", "BEST_EPS")


@dataclass
class MarketData:
    snapshot: pd.DataFrame                      # index = ticker
    history: dict = field(default_factory=dict)  # field -> wide panel (date x identifier)
    fx_history: pd.DataFrame = field(default_factory=pd.DataFrame)  # date x currency (CHF per unit)
    as_of: str = ""

    def px(self) -> pd.DataFrame:
        return self.history.get("PX_LAST", pd.DataFrame())


def fetch_bbg_history(tickers, fields, start, end, session=None) -> dict:
    """HistoricalDataRequest for several fields; returns {field: wide DataFrame}.

    Columns are labelled with the identifiers as passed in (ISINs included).
    """
    tickers = [str(t).strip() for t in tickers if str(t).strip()]
    fields = list(fields)
    out = {f: pd.DataFrame() for f in fields}
    blpapi = getattr(ph, "blpapi", None)
    if blpapi is None or not tickers:
        return out

    norm = {ph._normalize_bbg_identifier(t): t for t in tickers}
    own = session is None
    if own:
        session = blpapi.Session()
        if not session.start():
            raise RuntimeError("Failed to start Bloomberg API session")
        if not session.openService("//blp/refdata"):
            session.stop()
            raise RuntimeError("Failed to open Bloomberg service //blp/refdata")

    try:
        service = session.getService("//blp/refdata")
        request = service.createRequest("HistoricalDataRequest")
        for t in norm:
            request.getElement("securities").appendValue(t)
        for f in fields:
            request.getElement("fields").appendValue(f)
        request.set("periodicityAdjustment", "ACTUAL")
        request.set("periodicitySelection", "DAILY")
        request.set("startDate", pd.to_datetime(start).strftime("%Y%m%d"))
        request.set("endDate", pd.to_datetime(end).strftime("%Y%m%d"))
        request.set("nonTradingDayFillOption", "ACTIVE_DAYS_ONLY")
        session.sendRequest(request)

        series = {f: {} for f in fields}
        while True:
            ev = session.nextEvent()
            for msg in ev:
                if not msg.hasElement("securityData"):
                    continue
                sec = msg.getElement("securityData")
                name = sec.getElementAsString("security")
                if sec.hasElement("securityError"):
                    continue
                ident = norm.get(name, name)
                fd = sec.getElement("fieldData")
                for i in range(fd.numValues()):
                    item = fd.getValueAsElement(i)
                    date = pd.Timestamp(item.getElementAsDatetime("date"))
                    for f in fields:
                        if item.hasElement(f):
                            try:
                                val = item.getElementAsFloat(f)
                            except Exception:
                                continue
                            series[f].setdefault(ident, {})[date] = val
            if ev.eventType() == blpapi.Event.RESPONSE:
                break
    finally:
        if own:
            session.stop()

    for f, by_ident in series.items():
        if by_ident:
            out[f] = pd.DataFrame({k: pd.Series(v) for k, v in by_ident.items()}).sort_index()
    return out


def load_history(identifiers, fields, start, end, session=None, db_path=None) -> dict:
    """Disk-backed multi-field history via ``price_store`` (only gaps hit Bloomberg)."""
    identifiers = list(dict.fromkeys(str(i).strip() for i in identifiers if str(i).strip()))
    out = {}
    for f in fields:
        def _fetch(tickers, s, e, _f=f):
            return fetch_bbg_history(tickers, [_f], s, e, session=session).get(_f, pd.DataFrame())

        out[f] = price_store.get_history_panel(identifiers, start, end, field=f, fetch_fn=_fetch, db_path=db_path)
    return out


def currency_info(raw_ccy) -> tuple[str, float]:
    """Map a Bloomberg CRNCY to (ISO currency, price multiplier). GBp -> (GBP, 0.01)."""
    ccy = str(raw_ccy or "").strip()
    if ccy in ("GBp", "GBX"):
        return "GBP", 0.01
    if ccy in ("ZAc", "ZAX"):
        return "ZAR", 0.01
    if ccy in ("ILs", "ILA"):
        return "ILS", 0.01
    return ccy.upper(), 1.0


def fx_tickers(currencies) -> dict:
    return {c: f"{c}CHF Curncy" for c in sorted(set(currencies)) if c and c != "CHF"}


def load_market_data(tickers, extra_px_tickers, start, end, session=None, db_path=None, snapshot_only=()) -> MarketData:
    """Snapshot + histories for ``tickers``; PX_LAST history also for benchmarks/factors.

    ``snapshot_only`` identifiers (e.g. structured notes without listed prices)
    get the reference snapshot but no history requests.
    """
    tickers = list(dict.fromkeys(t for t in tickers if t))
    extra = [t for t in dict.fromkeys(extra_px_tickers) if t and t not in tickers]
    snap_ids = tickers + extra

    snap = ph.get_bbg_reference_fields(snap_ids, list(SNAPSHOT_FIELDS))
    if not snap.empty:
        # Bloomberg labels ISIN requests as '/isin/...'; map back to the input ids.
        back = {ph._normalize_bbg_identifier(t): t for t in snap_ids}
        snap["Ticker"] = snap["Ticker"].map(lambda x: back.get(x, x))
        snap = snap.drop_duplicates("Ticker").set_index("Ticker")
    snap = snap.reindex(snap_ids)

    skip = set(snapshot_only)
    hist_ids = [t for t in tickers if t not in skip]
    history = load_history(hist_ids, [f for f in HISTORY_FIELDS if f != "PX_LAST"], start, end, session, db_path)
    history["PX_LAST"] = load_history(hist_ids + extra, ["PX_LAST"], start, end, session, db_path)["PX_LAST"]

    currencies = {currency_info(c)[0] for c in snap.get("CRNCY", pd.Series(dtype=object)).dropna()}
    fxt = fx_tickers(currencies | {"USD", "EUR"})
    fx_hist = pd.DataFrame()
    if fxt:
        panel = load_history(list(fxt.values()), ["PX_LAST"], start, end, session, db_path)["PX_LAST"]
        inv = {v: k for k, v in fxt.items()}
        fx_hist = panel.rename(columns=inv)
    return MarketData(snapshot=snap, history=history, fx_history=fx_hist, as_of=pd.Timestamp(end).strftime("%Y-%m-%d"))


def chf_price_panel(md: MarketData, currency_by_ticker: dict, multiplier_by_ticker: dict | None = None) -> pd.DataFrame:
    """PX_LAST converted to CHF with daily FX (forward-filled)."""
    px = md.px()
    if px.empty:
        return px
    multiplier_by_ticker = multiplier_by_ticker or {}
    fx = md.fx_history.reindex(px.index).ffill().bfill() if not md.fx_history.empty else pd.DataFrame(index=px.index)
    out = {}
    for col in px.columns:
        ccy = currency_by_ticker.get(col, "CHF")
        mult = multiplier_by_ticker.get(col, 1.0)
        if ccy == "CHF":
            out[col] = px[col] * mult
        elif ccy in fx.columns:
            out[col] = px[col] * mult * fx[ccy]
        else:
            out[col] = px[col] * mult
    return pd.DataFrame(out, index=px.index)


def latest_fx(md: MarketData) -> dict:
    out = {"CHF": 1.0}
    if md.fx_history is not None and not md.fx_history.empty:
        last = md.fx_history.ffill().iloc[-1]
        out.update({k: float(v) for k, v in last.items() if pd.notna(v)})
    return out


def as_float(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")
