"""Bloomberg BLPAPI historical/reference retrieval with explicit error capture.

Unlike ``PortfolioHelpers.fetch_data_from_yahoo`` this module never falls back
to another data source: every request returns the data *and* the errors
(response errors, security errors, field exceptions, entitlement failures).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

try:  # blpapi is optional so that tests and offline backtests run without it
    import blpapi  # type: ignore
except Exception:  # pragma: no cover - environment dependent
    blpapi = None

HOST = "localhost"
PORT = 8194
REFDATA = "//blp/refdata"
APIFLDS = "//blp/apiflds"


class BloombergUnavailable(RuntimeError):
    pass


@dataclass
class HistResult:
    security: str
    fields: list[str]
    overrides: dict[str, str]
    data: dict[str, dict[dt.date, float]] = field(default_factory=dict)  # field -> {date: value}
    errors: list[str] = field(default_factory=list)
    entitlement_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.entitlement_errors


_session = None


def get_session():
    """Return a started session with refdata/apiflds services (module singleton)."""
    global _session
    if blpapi is None:
        raise BloombergUnavailable("blpapi is not installed")
    if _session is not None:
        return _session
    opts = blpapi.SessionOptions()
    opts.setServerHost(HOST)
    opts.setServerPort(PORT)
    s = blpapi.Session(opts)
    if not s.start():
        raise BloombergUnavailable(f"Cannot start Bloomberg session on {HOST}:{PORT}")
    for svc in (REFDATA, APIFLDS):
        if not s.openService(svc):
            s.stop()
            raise BloombergUnavailable(f"Cannot open Bloomberg service {svc}")
    _session = s
    return s


def is_available() -> bool:
    try:
        get_session()
        return True
    except Exception:
        return False


def _value(el):
    try:
        return el.getValueAsFloat()
    except Exception:
        try:
            return float(el.getValueAsString())
        except Exception:
            return None


def _to_date(v) -> dt.date:
    if isinstance(v, dt.datetime):
        return v.date()
    if isinstance(v, dt.date):
        return v
    return dt.date.fromisoformat(str(v)[:10])


def _collect(session, timeout_ms: int = 60000):
    """Yield messages until RESPONSE (raises on timeout)."""
    while True:
        ev = session.nextEvent(timeout_ms)
        et = ev.eventType()
        if et == blpapi.Event.TIMEOUT:
            raise TimeoutError("Bloomberg request timed out")
        for msg in ev:
            yield msg
        if et == blpapi.Event.RESPONSE:
            return


def _is_entitlement(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in ("entitle", "not authorized", "no permission", "restricted"))


def historical(
    security: str,
    fields_: list[str],
    start: dt.date,
    end: dt.date,
    overrides: dict[str, str] | None = None,
    periodicity: str = "DAILY",
    session=None,
) -> HistResult:
    overrides = dict(overrides or {})
    res = HistResult(security, list(fields_), overrides, {f: {} for f in fields_})
    s = session or get_session()
    svc = s.getService(REFDATA)
    req = svc.createRequest("HistoricalDataRequest")
    req.getElement("securities").appendValue(security)
    for f in fields_:
        req.getElement("fields").appendValue(f)
    req.set("startDate", start.strftime("%Y%m%d"))
    req.set("endDate", end.strftime("%Y%m%d"))
    req.set("periodicitySelection", periodicity)
    req.set("nonTradingDayFillOption", "ACTIVE_DAYS_ONLY")
    if overrides:
        ovs = req.getElement("overrides")
        for k, v in overrides.items():
            o = ovs.appendElement()
            o.setElement("fieldId", k)
            o.setElement("value", str(v))
    s.sendRequest(req)
    for msg in _collect(s):
        if msg.hasElement("responseError"):
            txt = str(msg.getElement("responseError"))
            (res.entitlement_errors if _is_entitlement(txt) else res.errors).append(f"responseError: {txt.strip()}")
            continue
        if not msg.hasElement("securityData"):
            continue
        sd = msg.getElement("securityData")
        if sd.hasElement("securityError"):
            txt = str(sd.getElement("securityError"))
            (res.entitlement_errors if _is_entitlement(txt) else res.errors).append(f"securityError: {txt.strip()}")
        if sd.hasElement("fieldExceptions"):
            fe = sd.getElement("fieldExceptions")
            for i in range(fe.numValues()):
                ex = fe.getValueAsElement(i)
                fid = ex.getElementAsString("fieldId")
                info = str(ex.getElement("errorInfo")).strip() if ex.hasElement("errorInfo") else ""
                txt = f"fieldException {fid}: {info}"
                (res.entitlement_errors if _is_entitlement(info) else res.errors).append(txt)
        if sd.hasElement("fieldData"):
            fd = sd.getElement("fieldData")
            for i in range(fd.numValues()):
                row = fd.getValueAsElement(i)
                d = _to_date(row.getElementAsDatetime("date"))
                for f in fields_:
                    if row.hasElement(f):
                        v = _value(row.getElement(f))
                        if v is not None:
                            res.data[f][d] = v
    return res


def reference(securities: list[str], fields_: list[str], overrides: dict[str, str] | None = None, session=None):
    """Return ({security: {field: value}}, errors)."""
    s = session or get_session()
    req = s.getService(REFDATA).createRequest("ReferenceDataRequest")
    for sec in securities:
        req.getElement("securities").appendValue(sec)
    for f in fields_:
        req.getElement("fields").appendValue(f)
    if overrides:
        ovs = req.getElement("overrides")
        for k, v in overrides.items():
            o = ovs.appendElement()
            o.setElement("fieldId", k)
            o.setElement("value", str(v))
    s.sendRequest(req)
    out, errors = {}, []
    for msg in _collect(s):
        if msg.hasElement("responseError"):
            errors.append(str(msg.getElement("responseError")).strip())
            continue
        if not msg.hasElement("securityData"):
            continue
        arr = msg.getElement("securityData")
        for i in range(arr.numValues()):
            sd = arr.getValueAsElement(i)
            sec = sd.getElementAsString("security")
            if sd.hasElement("securityError"):
                errors.append(f"{sec}: {str(sd.getElement('securityError')).strip()}")
                continue
            vals = {}
            if sd.hasElement("fieldData"):
                fd = sd.getElement("fieldData")
                for f in fields_:
                    if fd.hasElement(f):
                        el = fd.getElement(f)
                        if el.isArray():
                            vals[f] = [str(el.getValueAsElement(j)) for j in range(el.numValues())]
                        else:
                            try:
                                vals[f] = el.getValueAsString()
                            except Exception:
                                vals[f] = str(el)
            if sd.hasElement("fieldExceptions"):
                fe = sd.getElement("fieldExceptions")
                for j in range(fe.numValues()):
                    ex = fe.getValueAsElement(j)
                    errors.append(f"{sec} fieldException {ex.getElementAsString('fieldId')}: {str(ex.getElement('errorInfo')).strip()}")
            out[sec] = vals
    return out, errors


def field_search(text: str, max_results: int = 50, session=None) -> list[dict]:
    """Bloomberg API field discovery (//blp/apiflds FieldSearchRequest)."""
    s = session or get_session()
    req = s.getService(APIFLDS).createRequest("FieldSearchRequest")
    req.set("searchSpec", text)
    req.set("returnFieldDocumentation", False)
    s.sendRequest(req)
    out = []
    for msg in _collect(s):
        if not msg.hasElement("fieldData"):
            continue
        fd = msg.getElement("fieldData")
        for i in range(fd.numValues()):
            f = fd.getValueAsElement(i)
            if f.hasElement("fieldError") or not f.hasElement("fieldInfo"):
                continue
            info = f.getElement("fieldInfo")
            out.append(
                {
                    "id": f.getElementAsString("id"),
                    "mnemonic": info.getElementAsString("mnemonic") if info.hasElement("mnemonic") else "",
                    "description": info.getElementAsString("description") if info.hasElement("description") else "",
                }
            )
            if len(out) >= max_results:
                break
    return out


def field_info(mnemonics: list[str], session=None) -> dict[str, dict]:
    s = session or get_session()
    req = s.getService(APIFLDS).createRequest("FieldInfoRequest")
    for m in mnemonics:
        req.getElement("id").appendValue(m)
    req.set("returnFieldDocumentation", True)
    s.sendRequest(req)
    out = {}
    for msg in _collect(s):
        if not msg.hasElement("fieldData"):
            continue
        fd = msg.getElement("fieldData")
        for i in range(fd.numValues()):
            f = fd.getValueAsElement(i)
            fid = f.getElementAsString("id") if f.hasElement("id") else f"#{i}"
            if f.hasElement("fieldError"):
                out[fid] = {"error": str(f.getElement("fieldError")).strip()}
                continue
            info = f.getElement("fieldInfo")
            doc = info.getElementAsString("documentation") if info.hasElement("documentation") else ""
            out[info.getElementAsString("mnemonic")] = {
                "description": info.getElementAsString("description") if info.hasElement("description") else "",
                "datatype": str(info.getElementAsString("datatype")) if info.hasElement("datatype") else "",
                "documentation": doc[:600],
            }
    return out
