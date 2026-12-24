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
from . import peers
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

# Bloomberg consensus rating (5 = buy .. 1 = sell) and its changes in rating points.
ANALYST_FIELDS = (
    "BEST_ANALYST_RATING",
    "BEST_ANALYST_REC_1WK_CHG",
    "BEST_ANALYST_REC_4WK_CHG",
    "BEST_ANALYST_REC_3MO_CHG",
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
    "ID_BB_GLOBAL_COMPANY",
) + ANALYST_FIELDS

HIST_ATM = "3MTH_IMPVOL_100.0%MNY_DF"
HIST_PUT = "3MTH_IMPVOL_90.0%MNY_DF"
HIST_CALL = "3MTH_IMPVOL_110.0%MNY_DF"
HISTORY_FIELDS = ("PX_LAST", HIST_ATM, HIST_PUT, HIST_CALL, "BEST_PE_RATIO", "BEST_EPS", "BEST_ANALYST_RATING")


@dataclass
class MarketData:
    snapshot: pd.DataFrame                      # index = ticker
    history: dict = field(default_factory=dict)  # field -> wide panel (date x identifier)
    fx_history: pd.DataFrame = field(default_factory=pd.DataFrame)  # date x currency (CHF per unit)
    as_of: str = ""
    peer_lists: dict[str, peers.PeerList] = field(default_factory=dict)
    peer_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    peer_data: MarketData | None = None

    def px(self) -> pd.DataFrame:
        return self.history.get("PX_LAST", pd.DataFrame())


def fetch_bbg_history(tickers, fields, start, end, session=None, *, split_adjusted=False) -> dict:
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
        if split_adjusted:
            request.set("adjustmentFollowDPDF", False)
            request.set("adjustmentSplit", True)
            request.set("adjustmentNormal", False)
            request.set("adjustmentAbnormal", False)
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


def load_history(identifiers, fields, start, end, session=None, db_path=None, *, split_adjusted=False) -> dict:
    """Disk-backed multi-field history via ``price_store`` (only gaps hit Bloomberg)."""
    identifiers = list(dict.fromkeys(str(i).strip() for i in identifiers if str(i).strip()))
    out = {}
    for f in fields:
        adjusted = split_adjusted and f == "PX_LAST"

        def _fetch(tickers, s, e, _f=f, _adjusted=adjusted):
            return fetch_bbg_history(tickers, [_f], s, e, session=session,
                                     split_adjusted=_adjusted).get(_f, pd.DataFrame())

        cache_field = "PX_LAST_SPLIT_ADJ" if adjusted else f
        out[f] = price_store.get_history_panel(identifiers, start, end, field=cache_field, fetch_fn=_fetch,
                                               db_path=db_path, restatement_aware=adjusted)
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


def _snapshot(tickers, fields) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame(columns=fields)
    snap = ph.get_bbg_reference_fields(tickers, list(fields))
    if not snap.empty:
        back = {ph._normalize_bbg_identifier(t).casefold(): t for t in tickers}
        snap["Ticker"] = snap["Ticker"].map(lambda t: back.get(t.casefold(), t))
        snap = snap.drop_duplicates("Ticker").set_index("Ticker")
    return snap.reindex(tickers)


def _fund_tickers(snapshot):
    fields = snapshot.get("FUND_TYP", pd.Series(index=snapshot.index, dtype="string"))
    return set(fields.index[fields.astype("string").str.strip().fillna("").ne("")])


def build_peer_groups(peer_lists: dict, identity: pd.Series, funds, loaded) -> dict[str, tuple[str, ...]]:
    """Bloomberg peer lists -> usable peers: no funds and one listing per issuer (``ID_BB_GLOBAL_COMPANY``)."""
    by_label = {t.casefold(): t for t in loaded}

    def issuer(ticker):
        company = identity.get(ticker)
        return company.strip() if isinstance(company, str) and company.strip() else ticker.casefold()

    groups = {}
    for ticker, entry in peer_lists.items():
        seen = {issuer(ticker)}
        group = []
        for member in entry.tickers:
            member = by_label.get(member.casefold(), member)
            company = issuer(member)
            if member not in funds and company not in seen:
                group.append(member)
                seen.add(company)
        groups[ticker] = tuple(group)
    return groups


def _load_peer_data(md, tickers, loaded, start, end, session, db_path, force):
    funds = _fund_tickers(md.snapshot)
    targets = [t for t in tickers if t not in funds]
    md.peer_lists = peers.load_peer_lists(targets, session, db_path, force=force)
    members = list(dict.fromkeys(t for entry in md.peer_lists.values() for t in entry.tickers))
    if not members:
        return
    by_label = {t.casefold(): t for t in loaded}
    external = [t for t in members if t.casefold() not in by_label]
    try:
        ext_snap = _snapshot(external, ("ID_BB_GLOBAL_COMPANY", "FUND_TYP", "BEST_PE_RATIO") + ANALYST_FIELDS)
    except RuntimeError as exc:
        print(f"peers: Bloomberg reference refresh failed: {exc}")
        return
    identity = pd.concat([
        md.snapshot.get("ID_BB_GLOBAL_COMPANY", pd.Series(dtype=str)),
        ext_snap.get("ID_BB_GLOBAL_COMPANY", pd.Series(dtype=str)),
    ])
    identity = identity.loc[~identity.index.duplicated(keep="last")]
    funds |= _fund_tickers(ext_snap)
    md.peer_groups = build_peer_groups(md.peer_lists, identity, funds, loaded)
    used = {t for group in md.peer_groups.values() for t in group}
    external = [t for t in external if t in used]
    if external:
        # Peers only need enough history for the longest signal, not the portfolio risk/IV lookback.
        since = max(pd.Timestamp(start), pd.Timestamp(end) - pd.DateOffset(months=18))
        history = load_history(external, ["BEST_EPS", "BEST_ANALYST_RATING"], since, end, session, db_path)
        history.update(load_history(external, ["PX_LAST"], since, end, session, db_path, split_adjusted=True))
        md.peer_data = MarketData(snapshot=ext_snap.reindex(external), history=history, as_of=md.as_of)


def load_market_data(tickers, extra_px_tickers, start, end, session=None, db_path=None, snapshot_only=(), *,
                     peer_tickers=(), refresh_peers=False) -> MarketData:
    """Snapshot + histories for ``tickers``; PX_LAST history also for benchmarks/factors.

    ``snapshot_only`` identifiers (e.g. structured notes without listed prices)
    get the reference snapshot but no history requests.
    """
    tickers = list(dict.fromkeys(t for t in tickers if t))
    extra = [t for t in dict.fromkeys(extra_px_tickers) if t and t not in tickers]
    snap = _snapshot(tickers + extra, SNAPSHOT_FIELDS)

    skip = set(snapshot_only)
    hist_ids = [t for t in tickers if t not in skip]
    history = load_history(hist_ids, [f for f in HISTORY_FIELDS if f != "PX_LAST"], start, end, session, db_path)
    history["PX_LAST"] = load_history(hist_ids + extra, ["PX_LAST"], start, end, session, db_path,
                                      split_adjusted=True)["PX_LAST"]

    currencies = {currency_info(c)[0] for c in snap.get("CRNCY", pd.Series(dtype=object)).dropna()}
    fxt = fx_tickers(currencies | {"USD", "EUR"})
    fx_hist = pd.DataFrame()
    if fxt:
        panel = load_history(list(fxt.values()), ["PX_LAST"], start, end, session, db_path)["PX_LAST"]
        inv = {v: k for k, v in fxt.items()}
        fx_hist = panel.rename(columns=inv)
    md = MarketData(snapshot=snap, history=history, fx_history=fx_hist, as_of=pd.Timestamp(end).strftime("%Y-%m-%d"))
    if peer_tickers:
        _load_peer_data(md, peer_tickers, hist_ids, start, end, session, db_path, refresh_peers)
    return md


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
