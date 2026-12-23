"""Historical market data catalogue, persistent cache and offline loader.

Storage: SQLite file ``db/overlay_market_data.db`` (same technology as
``helpers/price_store.py`` but a separate file so the overlay never changes the
Scenario factor universe that is derived from ``price_history``).

Tables
------
series_meta  one row per series (security, field, overrides, units, source)
obs          (series_key, date, value, fetched_at) — finite values only
coverage     successfully requested date ranges per series (merged intervals)
fetch_log    every Bloomberg request with status / error message

Rules
-----
* Retrieval (``update_cache``) is separate from backtesting (``load_market_data``
  only reads SQLite and never calls Bloomberg).
* Incremental: only date ranges not yet covered are requested.
* A failed or erroneous response never writes observations or coverage.
* ``refresh=True`` re-requests a range and replaces existing values only when
  the new response succeeded and returned data for that range.
* The end date is capped at the last completed session (yesterday) so an
  intraday partial value is never cached as a close.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .. import runtime
from . import bloomberg as bbg

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DB_PATH = os.path.join(_BASE_DIR, "db", "overlay_market_data.db")

IV_TENORS_DAYS = (30, 60, 90, 180, 360, 540, 720)
IV_MONEYNESS_LEVELS = (
    50.0, 60.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 97.5, 100.0,
    102.5, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 140.0, 150.0,
)
USD_RATE_TICKERS = {  # tenor in years -> Bloomberg US Treasury constant maturity yield (percent, bond equivalent)
    0.25: "USGG3M Index",
    0.5: "USGG6M Index",
    1.0: "USGG12M Index",
    2.0: "USGG2YR Index",
}
CASH_RATE_TICKERS = {  # overnight reference for the overlay cash account, by base currency
    "CHF": "SSARON Index",
    "USD": "FDTR Index",
    "EUR": "ESTRON Index",
    "GBP": "SONIO/N Index",
}
EARLIEST_SURFACE_DATE = dt.date(2005, 1, 3)


def _mny_code(level: float) -> str:
    whole = int(level)
    frac = int(round((level - whole) * 10))
    return f"MONEY_LVL_{whole}_{frac}"


@dataclass(frozen=True)
class SeriesSpec:
    key: str
    security: str
    field: str
    overrides: tuple = ()
    units: str = ""
    role: str = ""

    @property
    def overrides_dict(self) -> dict:
        return dict(self.overrides)


def iv_key(tenor_days: int, level: float) -> str:
    return f"SPX_IV_{tenor_days}D_{level:g}"


def fwd_key(tenor_days: int) -> str:
    return f"SPX_FWD_{tenor_days}D"


def series_catalog(base_currency: str = "CHF", underlying: str = "SPX Index", signal: str = "VIX Index",
                   cash_rate_ticker: str | None = None) -> list[SeriesSpec]:
    specs = [
        SeriesSpec("SPX_SPOT", underlying, "PX_LAST", (), "index points", "spot"),
        SeriesSpec("VIX", signal, "PX_LAST", (), "vol points", "signal"),
    ]
    base = base_currency.upper()
    if base != "USD":
        specs.append(SeriesSpec(f"FX_USD{base}", f"USD{base} Curncy", "PX_LAST", (), f"{base} per USD", "fx"))
    for tenor, tkr in USD_RATE_TICKERS.items():
        specs.append(SeriesSpec(f"USD_RATE_{tenor:g}Y", tkr, "PX_LAST", (), "percent (bond equivalent)", "usd_rate"))
    cash = cash_rate_ticker or CASH_RATE_TICKERS.get(base)
    if cash:
        specs.append(SeriesSpec(f"CASH_RATE_{base}", cash, "PX_LAST", (), "percent p.a.", "cash_rate"))
    for t in IV_TENORS_DAYS:
        mat = f"MATURITY_{t}D"
        specs.append(SeriesSpec(fwd_key(t), underlying, "IVOL_IMPLIED_FORWARD", (("IVOL_MATURITY", mat),),
                                "index points", "forward"))
        for lvl in IV_MONEYNESS_LEVELS:
            specs.append(
                SeriesSpec(iv_key(t, lvl), underlying, "IVOL_MONEYNESS",
                           (("IVOL_MATURITY", mat), ("IVOL_MONEYNESS_LEVEL", _mny_code(lvl))),
                           "vol percent; moneyness = strike/spot", "iv")
            )
    return specs


# ----------------------------------------------------------------------
class MarketDataCache:
    def __init__(self, db_path: str | None = None):
        # Resolved at call time: in stored mode the default is the dataset's read-only overlay DB.
        self.db_path = db_path or runtime.overlay_db_path(DEFAULT_DB_PATH)
        # A file that does not exist yet cannot be the dataset copy; skipping the lookup also keeps the
        # demo builder (which creates this cache while the dataset is still missing) from re-entering itself.
        self.read_only = runtime.is_stored() and os.path.isfile(self.db_path) and \
            self.db_path == runtime.dataset().path("overlay_db", required=False)
        if self.read_only:
            return
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS series_meta(
                    series_key TEXT PRIMARY KEY, security TEXT, field TEXT, overrides_json TEXT,
                    units TEXT, role TEXT, source TEXT, conventions TEXT, last_fetched_at TEXT);
                CREATE TABLE IF NOT EXISTS obs(
                    series_key TEXT, date TEXT, value REAL, fetched_at TEXT,
                    PRIMARY KEY(series_key, date));
                CREATE TABLE IF NOT EXISTS coverage(
                    series_key TEXT, start TEXT, end TEXT, PRIMARY KEY(series_key, start));
                CREATE TABLE IF NOT EXISTS fetch_log(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, series_key TEXT, start TEXT, end TEXT,
                    fetched_at TEXT, n_obs INTEGER, status TEXT, message TEXT);
                """
            )

    @contextlib.contextmanager
    def _conn(self):
        """Connection that commits on success, rolls back on error and is always closed."""
        if self.read_only:
            c = sqlite3.connect(f"file:{os.path.abspath(self.db_path)}?mode=ro", uri=True)
        else:
            c = sqlite3.connect(self.db_path)
        try:
            with c:
                yield c
        finally:
            c.close()

    # -- coverage helpers ------------------------------------------------
    def covered_ranges(self, key: str) -> list[tuple[dt.date, dt.date]]:
        with self._conn() as c:
            rows = c.execute("SELECT start, end FROM coverage WHERE series_key=? ORDER BY start", (key,)).fetchall()
        return [(dt.date.fromisoformat(a), dt.date.fromisoformat(b)) for a, b in rows]

    def missing_ranges(self, key: str, start: dt.date, end: dt.date) -> list[tuple[dt.date, dt.date]]:
        gaps, cur = [], start
        for a, b in self.covered_ranges(key):
            if b < cur:
                continue
            if a > end:
                break
            if a > cur:
                gaps.append((cur, min(end, a - dt.timedelta(days=1))))
            cur = max(cur, b + dt.timedelta(days=1))
            if cur > end:
                break
        if cur <= end:
            gaps.append((cur, end))
        return gaps

    def _add_coverage(self, c, key: str, start: dt.date, end: dt.date) -> None:
        ranges = self.covered_ranges(key) + [(start, end)]
        ranges.sort()
        merged: list[list[dt.date]] = []
        for a, b in ranges:
            if merged and a <= merged[-1][1] + dt.timedelta(days=1):
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        c.execute("DELETE FROM coverage WHERE series_key=?", (key,))
        c.executemany("INSERT INTO coverage VALUES(?,?,?)", [(key, a.isoformat(), b.isoformat()) for a, b in merged])

    # -- writes -----------------------------------------------------------
    def upsert_meta(self, spec: SeriesSpec, source: str = "Bloomberg BLPAPI HistoricalDataRequest") -> None:
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self._conn() as c:
            c.execute(
                "INSERT INTO series_meta VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(series_key) DO UPDATE SET "
                "security=excluded.security, field=excluded.field, overrides_json=excluded.overrides_json, "
                "units=excluded.units, role=excluded.role, source=excluded.source, conventions=excluded.conventions",
                (spec.key, spec.security, spec.field, json.dumps(spec.overrides_dict), spec.units, spec.role,
                 source, "end-of-day close, nonTradingDayFillOption=ACTIVE_DAYS_ONLY", now),
            )

    def store(self, key: str, start: dt.date, end: dt.date, values: dict[dt.date, float], *,
              ok: bool, message: str = "", replace: bool = False) -> int:
        """Persist a Bloomberg response. Returns the number of rows written."""
        now = dt.datetime.now().isoformat(timespec="seconds")
        clean = {d: float(v) for d, v in values.items()
                 if v is not None and np.isfinite(v) and start <= d <= end}
        with self._conn() as c:
            if not ok:
                c.execute("INSERT INTO fetch_log(series_key,start,end,fetched_at,n_obs,status,message) VALUES(?,?,?,?,?,?,?)",
                          (key, start.isoformat(), end.isoformat(), now, len(clean), "ERROR", message[:1000]))
                return 0
            if replace:
                if not clean:
                    c.execute("INSERT INTO fetch_log(series_key,start,end,fetched_at,n_obs,status,message) VALUES(?,?,?,?,?,?,?)",
                              (key, start.isoformat(), end.isoformat(), now, 0, "REFRESH_EMPTY_KEPT",
                               "refresh returned no data; existing observations kept"))
                    return 0
                c.execute("DELETE FROM obs WHERE series_key=? AND date BETWEEN ? AND ?",
                          (key, start.isoformat(), end.isoformat()))
                sql = "INSERT OR REPLACE INTO obs VALUES(?,?,?,?)"
            else:
                sql = "INSERT OR IGNORE INTO obs VALUES(?,?,?,?)"
            c.executemany(sql, [(key, d.isoformat(), v, now) for d, v in sorted(clean.items())])
            self._add_coverage(c, key, start, end)
            c.execute("UPDATE series_meta SET last_fetched_at=? WHERE series_key=?", (now, key))
            c.execute("INSERT INTO fetch_log(series_key,start,end,fetched_at,n_obs,status,message) VALUES(?,?,?,?,?,?,?)",
                      (key, start.isoformat(), end.isoformat(), now, len(clean), "OK", message[:1000]))
        return len(clean)

    def invalidate(self, keys: Iterable[str] | None = None) -> None:
        """Drop cached observations and coverage (all series when ``keys`` is None)."""
        with self._conn() as c:
            if keys is None:
                c.execute("DELETE FROM obs")
                c.execute("DELETE FROM coverage")
            else:
                for k in keys:
                    c.execute("DELETE FROM obs WHERE series_key=?", (k,))
                    c.execute("DELETE FROM coverage WHERE series_key=?", (k,))

    # -- reads ------------------------------------------------------------
    def read(self, keys: list[str], start: dt.date, end: dt.date) -> pd.DataFrame:
        if not keys:
            return pd.DataFrame()
        with self._conn() as c:
            q = ",".join("?" * len(keys))
            df = pd.read_sql_query(
                f"SELECT series_key, date, value FROM obs WHERE series_key IN ({q}) AND date BETWEEN ? AND ?",
                c, params=[*keys, start.isoformat(), end.isoformat()])
        if df.empty:
            return pd.DataFrame(columns=keys, dtype=float)
        df["date"] = pd.to_datetime(df["date"])
        wide = df.pivot(index="date", columns="series_key", values="value").sort_index()
        return wide.reindex(columns=keys)

    def status(self) -> pd.DataFrame:
        with self._conn() as c:
            meta = pd.read_sql_query("SELECT series_key, security, field, overrides_json, role, last_fetched_at FROM series_meta", c)
            agg = pd.read_sql_query("SELECT series_key, MIN(date) first_date, MAX(date) last_date, COUNT(*) n_obs FROM obs GROUP BY series_key", c)
            cov = pd.read_sql_query("SELECT series_key, MIN(start) covered_from, MAX(end) covered_to, COUNT(*) n_ranges FROM coverage GROUP BY series_key", c)
        out = meta.merge(agg, on="series_key", how="left").merge(cov, on="series_key", how="left")
        return out.sort_values("series_key").reset_index(drop=True)

    def fetch_log(self, limit: int = 200) -> pd.DataFrame:
        with self._conn() as c:
            return pd.read_sql_query("SELECT * FROM fetch_log ORDER BY id DESC LIMIT ?", c, params=[limit])


def last_completed_session(today: dt.date | None = None) -> dt.date:
    if today is None and runtime.is_stored():
        # The dataset as-of date is itself a completed session.
        d = runtime.as_of().date()
        while d.weekday() >= 5:
            d -= dt.timedelta(days=1)
        return d
    d = (today or dt.date.today()) - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def update_cache(
    cache: MarketDataCache,
    specs: list[SeriesSpec],
    start: dt.date,
    end: dt.date,
    *,
    refresh: bool = False,
    progress: Callable[[int, int, str], None] | None = None,
    fetcher: Callable[..., "bbg.HistResult"] | None = None,
) -> pd.DataFrame:
    """Download missing ranges from Bloomberg into the cache. Returns a per-series log."""
    end = min(end, last_completed_session())
    fetch = fetcher or bbg.historical
    rows = []
    for i, spec in enumerate(specs):
        if progress:
            progress(i, len(specs), spec.key)
        cache.upsert_meta(spec)
        ranges = [(start, end)] if refresh else cache.missing_ranges(spec.key, start, end)
        for a, b in ranges:
            if a > b:
                continue
            t0 = time.perf_counter()
            try:
                res = fetch(spec.security, [spec.field], a, b, spec.overrides_dict)
                ok = res.ok
                msg = "; ".join(res.errors + res.entitlement_errors)
                values = res.data.get(spec.field, {})
            except Exception as exc:  # network / session errors: nothing is written
                ok, msg, values = False, f"{type(exc).__name__}: {exc}", {}
            n = cache.store(spec.key, a, b, values, ok=ok, message=msg, replace=refresh)
            rows.append({"series_key": spec.key, "start": a, "end": b, "status": "OK" if ok else "ERROR",
                         "n_obs": n, "message": msg, "seconds": round(time.perf_counter() - t0, 2)})
    if progress:
        progress(len(specs), len(specs), "done")
    return pd.DataFrame(rows, columns=["series_key", "start", "end", "status", "n_obs", "message", "seconds"])


# ----------------------------------------------------------------------
@dataclass
class MarketData:
    """Point-in-time aligned market data on the SPX trading calendar.

    All series are indexed on ``calendar`` (days with a valid SPX close).
    Non-calendar series are aligned *as-of* (last observation on or before the
    date, at most ``max_stale`` trading days old). ``*_age`` frames hold the
    staleness in trading days (0 = observed that day).
    """

    calendar: pd.DatetimeIndex
    spot: pd.Series
    vix: pd.Series
    fx: pd.Series  # base currency units per 1 USD
    usd_rates: pd.DataFrame  # columns tenor years, decimal continuous-compounding
    cash_rate: pd.Series  # decimal p.a. (NaN when unavailable)
    iv: dict[int, pd.DataFrame]  # tenor days -> DataFrame[date, moneyness (strike/spot, decimal)] decimal vol
    iv_age: dict[int, pd.DataFrame]
    forwards: pd.DataFrame  # columns tenor days, index points
    base_currency: str = "CHF"
    source: str = "bloomberg_cache"
    diagnostics: dict = field(default_factory=dict)

    def slice(self, start, end) -> "MarketData":
        m = (self.calendar >= pd.Timestamp(start)) & (self.calendar <= pd.Timestamp(end))
        cal = self.calendar[m]
        return MarketData(
            cal, self.spot.reindex(cal), self.vix.reindex(cal), self.fx.reindex(cal),
            self.usd_rates.reindex(cal), self.cash_rate.reindex(cal),
            {t: df.reindex(cal) for t, df in self.iv.items()},
            {t: df.reindex(cal) for t, df in self.iv_age.items()},
            self.forwards.reindex(cal), self.base_currency, self.source, dict(self.diagnostics),
        )


def _asof(series: pd.DataFrame | pd.Series, cal: pd.DatetimeIndex, max_stale: int):
    """Align to ``cal`` using only observations on or before each date.

    Returns (values, age) where age is the number of calendar trading days since
    the observation (0 = observed that day). Values older than ``max_stale``
    trading days are NaN. Future observations are never used.
    """
    is_df = isinstance(series, pd.DataFrame)
    frame = series if is_df else series.to_frame("v")
    n = len(cal)
    vals = pd.DataFrame(np.nan, index=cal, columns=frame.columns)
    age = pd.DataFrame(np.nan, index=cal, columns=frame.columns)
    cal_ns = cal.values.astype("datetime64[ns]")
    for c in frame.columns:
        s = frame[c].dropna().sort_index()
        if s.empty or n == 0:
            continue
        obs_ns = s.index.values.astype("datetime64[ns]")
        idx = np.searchsorted(obs_ns, cal_ns, side="right") - 1
        valid = idx >= 0
        safe = np.clip(idx, 0, None)
        lp = np.searchsorted(cal_ns, obs_ns[safe], side="left")
        a = np.where(valid, np.arange(n) - lp, np.nan)
        v = np.where(valid & (a <= max_stale), s.values[safe], np.nan)
        vals[c] = v
        age[c] = a
    if not is_df:
        return vals["v"], age["v"]
    return vals, age

DEFAULT_MAX_ABS_FORWARD_CARRY = 0.12
FORWARD_CHECK_MIN_TENOR_DAYS = 180


def _implausible_forward_dates(fwd_raw: pd.DataFrame, spot_raw: pd.Series, bound: float | None) -> pd.DatetimeIndex:
    """Dates whose Bloomberg implied-forward curve implies an implausible annualised carry.

    Observed SPX carry r - q on clean data (2005-2026) stays within about +/-8% p.a. at tenors of 180D or more.
    Corrupt prints (e.g. 2022-05-11 with +64% p.a. on every tenor and 2023-05-23 with +16% p.a.) shift
    the whole curve, so the day is rejected as a unit. Long tenors are used because short-tenor carry is
    legitimately noisy (dividend timing, crisis funding stress).
    """
    if bound is None or fwd_raw.empty:
        return pd.DatetimeIndex([])
    s = spot_raw.reindex(fwd_raw.index)
    long_cols = [t for t in fwd_raw.columns if t >= FORWARD_CHECK_MIN_TENOR_DAYS]
    with np.errstate(divide="ignore", invalid="ignore"):
        carry = pd.DataFrame({t: np.log(fwd_raw[t] / s) / (t / 365.0) for t in long_cols})
    bad = (carry.abs() > bound).any(axis=1)
    return pd.DatetimeIndex(fwd_raw.index[bad.to_numpy()])


def load_market_data(
    start: dt.date,
    end: dt.date,
    base_currency: str = "CHF",
    cache: MarketDataCache | None = None,
    *,
    max_stale_trading_days: int = 3,
    underlying: str = "SPX Index",
    signal: str = "VIX Index",
    cash_rate_ticker: str | None = None,
    max_abs_forward_carry: float | None = DEFAULT_MAX_ABS_FORWARD_CARRY,
) -> MarketData:
    """Build aligned market data from the cache only (no Bloomberg calls).

    ``max_abs_forward_carry``: implied forwards are rejected for a whole day when any
    tenor >= ``FORWARD_CHECK_MIN_TENOR_DAYS`` implies |ln(F/S)|/T above this bound
    (``None`` disables the check). See ``_implausible_forward_dates``.
    """
    cache = cache or MarketDataCache()
    specs = series_catalog(base_currency, underlying, signal, cash_rate_ticker)
    # include a look-back buffer so as-of alignment at ``start`` can use prior observations
    lb = start - dt.timedelta(days=14)
    raw = cache.read([s.key for s in specs], lb, end)
    base = base_currency.upper()
    if raw.empty or "SPX_SPOT" not in raw or raw["SPX_SPOT"].dropna().empty:
        raise ValueError("No cached SPX data for the requested period. Load market data from Bloomberg first.")
    spot_raw = raw["SPX_SPOT"].dropna()
    cal = spot_raw.index[(spot_raw.index >= pd.Timestamp(start)) & (spot_raw.index <= pd.Timestamp(end))]
    cal = pd.DatetimeIndex(cal, name="date")
    ms = max_stale_trading_days

    def col(key):
        return raw[key] if key in raw else pd.Series(dtype=float)

    spot = spot_raw.reindex(cal)
    vix, _ = _asof(col("VIX").dropna(), cal, 0)  # signal must be same-day
    if base == "USD":
        fx = pd.Series(1.0, index=cal)
    else:
        fx, _ = _asof(col(f"FX_USD{base}").dropna(), cal, ms)
    rates = {}
    for tenor in USD_RATE_TICKERS:
        v, _ = _asof(col(f"USD_RATE_{tenor:g}Y").dropna(), cal, max(ms, 5))
        rates[tenor] = 2.0 * np.log1p(v / 200.0)  # semi-annual bond-equivalent percent -> continuous decimal
    usd_rates = pd.DataFrame(rates, index=cal)
    cash_key = f"CASH_RATE_{base}"
    cash_rate = (_asof(col(cash_key).dropna(), cal, max(ms, 5))[0] / 100.0) if cash_key in raw else pd.Series(np.nan, index=cal)

    iv, iv_age = {}, {}
    for t in IV_TENORS_DAYS:
        keys = [iv_key(t, lvl) for lvl in IV_MONEYNESS_LEVELS]
        frame = raw.reindex(columns=keys)
        frame.columns = [lvl / 100.0 for lvl in IV_MONEYNESS_LEVELS]
        frame = frame.dropna(how="all")
        if frame.empty:
            iv[t] = pd.DataFrame(index=cal, columns=frame.columns, dtype=float)
            iv_age[t] = iv[t].copy()
            continue
        v, a = _asof(frame / 100.0, cal, ms)
        iv[t], iv_age[t] = v, a
    fwd_raw = pd.DataFrame({t: col(fwd_key(t)) for t in IV_TENORS_DAYS}).reindex(raw.index)
    rejected_fwd_dates = _implausible_forward_dates(fwd_raw, raw["SPX_SPOT"], max_abs_forward_carry)
    if len(rejected_fwd_dates):
        # whole-day rejection: the curve is treated as missing and falls back as-of (stale) to the prior valid day
        fwd_raw = fwd_raw.drop(index=rejected_fwd_dates)
    # as-of fill the carry ratio F/S (not the level) so a stale forward stays consistent with today's spot
    spot_on_raw = raw["SPX_SPOT"].reindex(fwd_raw.index)
    fwd = {}
    for t in IV_TENORS_DAYS:
        ratio = (fwd_raw[t] / spot_on_raw).dropna()
        fwd[t] = _asof(ratio, cal, ms)[0] * spot
    forwards = pd.DataFrame(fwd, index=cal)

    diag = {
        "n_trading_days": len(cal),
        "missing_vix_days": int(vix.isna().sum()),
        "missing_fx_days": int(fx.isna().sum()),
        "missing_cash_rate_days": int(cash_rate.isna().sum()),
        "missing_forward_days": {t: int(forwards[t].isna().sum()) for t in IV_TENORS_DAYS},
        "rejected_forward_dates": [d.date().isoformat() for d in rejected_fwd_dates
                                   if pd.Timestamp(start) <= d <= pd.Timestamp(end)],
        "surface_points_available_pct": {
            t: float(iv[t].notna().to_numpy().mean() * 100) if len(cal) else 0.0 for t in IV_TENORS_DAYS
        },
    }
    return MarketData(cal, spot, vix, fx, usd_rates, cash_rate, iv, iv_age, forwards, base, "bloomberg_cache", diag)


def cache_completeness(cache: MarketDataCache, specs: list[SeriesSpec], start: dt.date, end: dt.date) -> pd.DataFrame:
    """Per-series missing ranges (not yet requested) and observation counts within [start, end]."""
    end = min(end, last_completed_session())
    st = cache.status().set_index("series_key") if not cache.status().empty else pd.DataFrame()
    rows = []
    for s in specs:
        miss = cache.missing_ranges(s.key, start, end)
        rows.append({
            "series_key": s.key, "role": s.role,
            "missing_ranges": "; ".join(f"{a}→{b}" for a, b in miss),
            "fully_requested": not miss,
            "first_date": st["first_date"].get(s.key) if "first_date" in st else None,
            "last_date": st["last_date"].get(s.key) if "last_date" in st else None,
        })
    return pd.DataFrame(rows)
