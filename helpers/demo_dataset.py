"""Deterministic synthetic demo dataset (no Bloomberg data, CC0).

Every security, ISIN, price, estimate and volatility surface is generated from a
seeded random factor model, so the dataset can be published and rebuilt anywhere
(``python tools/build_demo_dataset.py``). Market tickers such as ``SPX Index`` are
used only as labels the app expects; their values are synthetic.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import warnings
from contextlib import closing

import numpy as np
import pandas as pd

from . import dataset as ds
from . import price_store
from .daily_dashboard import PULSE_TICKERS
from .put_spread_overlay import market_data as omd

DATASET_ID = "equalizer-demo"
VERSION = "2"
HISTORY_YEARS = 5
OVERLAY_YEARS = 6
PROVENANCE = {
    "source": "synthetic",
    "license": "CC0-1.0",
    "redistribution": "unrestricted",
    "generator": "helpers/demo_dataset.py",
    "notes": "Seeded random factor model; no vendor data. Index/FX/sector labels carry synthetic values.",
}

# ticker, name, sector, industry group, currency, beta, start price, forward EPS, ISIN index
EQUITIES = [
    ("ZNVL US Equity", "Novalux Semiconductors (demo)", "Information Technology", "Semiconductors", "USD", 1.5, 120.0, 4.0),
    ("ZCLW US Equity", "Cloudweave Software (demo)", "Information Technology", "Software & Services", "USD", 1.3, 260.0, 9.5),
    ("ZQBT US Equity", "Qubitron Systems (demo)", "Information Technology", "Technology Hardware", "USD", 1.2, 85.0, 4.2),
    ("ZMDQ US Equity", "Medaquila Therapeutics (demo)", "Health Care", "Pharmaceuticals & Biotech", "USD", 0.8, 150.0, 8.0),
    ("ZHLV SW Equity", "Helvex Pharma (demo)", "Health Care", "Pharmaceuticals & Biotech", "CHF", 0.7, 95.0, 6.1),
    ("ZBKL US Equity", "Bankalis Financial (demo)", "Financials", "Banks", "USD", 1.1, 55.0, 5.0),
    ("ZASR SW Equity", "Assurgen Holding (demo)", "Financials", "Insurance", "CHF", 0.9, 430.0, 32.0),
    ("ZFRM GY Equity", "Ferromark Industrie (demo)", "Industrials", "Capital Goods", "EUR", 1.1, 70.0, 4.8),
    ("ZAER FP Equity", "Aerona Systems (demo)", "Industrials", "Capital Goods", "EUR", 1.0, 140.0, 7.5),
    ("ZLUX FP Equity", "Luxara Maison (demo)", "Consumer Discretionary", "Consumer Durables & Apparel", "EUR", 1.1, 620.0, 28.0),
    ("ZNUT SW Equity", "Nutrivest (demo)", "Consumer Staples", "Food Beverage & Tobacco", "CHF", 0.6, 100.0, 5.4),
    ("ZSHP US Equity", "Shopnexa (demo)", "Consumer Discretionary", "Consumer Discretionary Distribution", "USD", 1.3, 140.0, 4.6),
    ("ZPTR US Equity", "Petroluna Energy (demo)", "Energy", "Energy", "USD", 0.9, 95.0, 8.9),
    ("ZSTR US Equity", "Streamora Media (demo)", "Communication Services", "Media & Entertainment", "USD", 1.2, 330.0, 12.0),
    ("ZCHM GY Equity", "Chemaxis (demo)", "Materials", "Materials", "EUR", 1.0, 48.0, 3.1),
    ("ZVLT US Equity", "Voltaris Utilities (demo)", "Utilities", "Utilities", "USD", 0.5, 65.0, 3.6),
]
# Peers that are not held (served for the peer-relative signals only).
EXTERNAL_PEERS = [
    ("ZSGN US Equity", "Signalis Semiconductor (demo)", "Information Technology", "Semiconductors", "USD", 1.4, 75.0, 2.9),
    ("ZCDX US Equity", "Codexa Software (demo)", "Information Technology", "Software & Services", "USD", 1.2, 180.0, 6.0),
    ("ZBIO US Equity", "Biorica (demo)", "Health Care", "Pharmaceuticals & Biotech", "USD", 0.9, 60.0, 3.4),
    ("ZINS GY Equity", "Insurion (demo)", "Financials", "Insurance", "EUR", 0.9, 210.0, 17.0),
    ("ZGRD FP Equity", "Gridex (demo)", "Industrials", "Capital Goods", "EUR", 1.0, 90.0, 5.2),
    ("ZFOD SW Equity", "Foodara (demo)", "Consumer Staples", "Food Beverage & Tobacco", "CHF", 0.6, 80.0, 4.4),
    ("ZWAF US Equity", "Waferion (demo)", "Information Technology", "Semiconductors", "USD", 1.5, 140.0, 5.5),
    ("ZGEN SW Equity", "Genovia (demo)", "Health Care", "Pharmaceuticals & Biotech", "CHF", 0.7, 210.0, 12.0),
    ("ZCRD US Equity", "Creditra (demo)", "Financials", "Banks", "USD", 1.1, 45.0, 4.1),
    ("ZMCH GY Equity", "Machina Werke (demo)", "Industrials", "Capital Goods", "EUR", 1.1, 115.0, 6.8),
    ("ZRTL US Equity", "Retailon (demo)", "Consumer Discretionary", "Consumer Discretionary Distribution", "USD", 1.2, 95.0, 4.0),
    ("ZCOS FP Equity", "Cosmelle (demo)", "Consumer Discretionary", "Consumer Durables & Apparel", "EUR", 1.0, 310.0, 13.0),
    ("ZBEV SW Equity", "Bevalpine (demo)", "Consumer Staples", "Food Beverage & Tobacco", "CHF", 0.5, 60.0, 3.3),
    ("ZOIL US Equity", "Oileon (demo)", "Energy", "Energy", "USD", 1.0, 70.0, 6.5),
    ("ZGAS US Equity", "Gasparta (demo)", "Energy", "Energy", "USD", 0.9, 40.0, 3.6),
    ("ZNET US Equity", "Netquill Media (demo)", "Communication Services", "Media & Entertainment", "USD", 1.2, 85.0, 3.5),
    ("ZTEL US Equity", "Telvanta (demo)", "Communication Services", "Telecommunication Services", "USD", 0.6, 35.0, 2.4),
    ("ZMET GY Equity", "Metallon (demo)", "Materials", "Materials", "EUR", 1.2, 62.0, 4.6),
    ("ZPLY GY Equity", "Polyra (demo)", "Materials", "Materials", "EUR", 0.9, 38.0, 2.5),
    ("ZPWR US Equity", "Powerlis (demo)", "Utilities", "Utilities", "USD", 0.5, 55.0, 3.2),
    ("ZHYD SW Equity", "Hydrava (demo)", "Utilities", "Utilities", "CHF", 0.4, 90.0, 5.0),
    ("ZGRN US Equity", "Greenvolt Power (demo)", "Utilities", "Utilities", "USD", 0.6, 30.0, 1.6),
    ("ZALU GY Equity", "Alumetra (demo)", "Materials", "Materials", "EUR", 1.1, 27.0, 1.9),
    ("ZSNK SW Equity", "Snackhorn (demo)", "Consumer Staples", "Food Beverage & Tobacco", "CHF", 0.6, 120.0, 6.2),
    ("ZRIG US Equity", "Rigmora Drilling (demo)", "Energy", "Energy", "USD", 1.2, 25.0, 2.2),
    ("ZADS US Equity", "Adspring Media (demo)", "Communication Services", "Media & Entertainment", "USD", 1.3, 150.0, 6.1),
]
ETFS = [
    ("ZTEC US Equity", "Demo Technology Equity ETF", "Information Technology", "USD", 1.25, 200.0),
    ("ZWLD SW Equity", "Demo World Equity ETF", None, "CHF", 1.0, 110.0),
]
# Labels the app requests by default: benchmark/factors, FX and the Daily Dashboard pulse.
INDEX_LEVELS = {
    "MXWO Index": (3300.0, 1.0, None), "SOX Index": (4500.0, 1.6, "Information Technology"),
    "NDX Index": (18000.0, 1.25, "Information Technology"), "MXEF Index": (1050.0, 0.9, None),
    "SPX Index": (5000.0, 1.0, None), "SX5E Index": (4800.0, 0.9, None), "SMI Index": (11500.0, 0.7, None),
}
FX_START = {"USDCHF Curncy": 0.90, "EURCHF Curncy": 0.97, "EURUSD Curncy": 1.08}
ISIN_PREFIX = "QQ"  # not an ISO country code, so these ISINs can never collide with real ones

_build_lock = threading.Lock()
_building = threading.local()


def default_as_of(today: dt.date | None = None) -> dt.date:
    """Last completed weekday before ``today``."""
    d = (today or dt.date.today()) - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def _isin(i: int) -> str:
    return f"{ISIN_PREFIX}{i:09d}{i % 10}"


class _Model:
    """Seeded factor model producing every synthetic series on one business-day calendar."""

    def __init__(self, as_of: dt.date, years: int, seed: int):
        self.rng = np.random.default_rng(seed)
        start = pd.Timestamp(as_of) - pd.DateOffset(years=years)
        self.dates = pd.bdate_range(start, pd.Timestamp(as_of), name="date")
        n = len(self.dates)
        # Market vol regime (annualised) with a mean-reverting log process and two stress episodes.
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.98 * x[i - 1] + 0.12 * self.rng.standard_normal()
        for frac in (0.3, 0.72):
            c = int(n * frac)
            x[c:c + 40] += np.linspace(1.0, 0.0, len(x[c:c + 40]))
        self.mkt_vol = 0.15 * np.exp(x - x.mean() * 0.5)
        shocks = self.rng.standard_normal(n) * self.mkt_vol / np.sqrt(252)
        self.mkt = shocks + 0.07 / 252 - 0.5 * (self.mkt_vol ** 2) / 252
        sectors = sorted({e[2] for e in EQUITIES + EXTERNAL_PEERS} | {"Real Estate"})
        self.sector = {s: self.rng.standard_normal(n) * 0.10 / np.sqrt(252) for s in sectors}

    def vix(self) -> np.ndarray:
        """Implied-vol index: a base level plus the vol regime (~12-45), rarely touching the floor."""
        noise = self.rng.standard_normal(len(self.dates)) * 0.6
        return np.clip(9.5 + self.mkt_vol * 75.0 + noise, 9.0, None)

    def path(self, start: float, beta: float, sector: str | None, idio: float, drift: float = 0.0) -> np.ndarray:
        n = len(self.dates)
        r = beta * self.mkt + (self.sector[sector] if sector else 0.0)
        r = r + self.rng.standard_normal(n) * idio / np.sqrt(252) + drift / 252
        return start * np.exp(np.cumsum(r) - r[0])

    def walk(self, start: float, daily_sd: float, lo: float | None = None, hi: float | None = None,
             revert: float = 0.0) -> np.ndarray:
        n = len(self.dates)
        out = np.empty(n)
        out[0] = start
        for i in range(1, n):
            out[i] = out[i - 1] + revert * (start - out[i - 1]) + daily_sd * self.rng.standard_normal()
        return np.clip(out, lo, hi)

    def realised_vol(self, prices: np.ndarray, window: int) -> np.ndarray:
        r = pd.Series(np.log(prices)).diff()
        return r.rolling(window, min_periods=5).std().bfill().to_numpy() * np.sqrt(252) * 100.0


def _write_series(conn, rows: list, ident: str, field: str, dates: pd.DatetimeIndex, values, stamp: str) -> None:
    key = ident
    for d, v in zip(dates.strftime("%Y-%m-%d"), np.asarray(values, dtype=float)):
        if np.isfinite(v):
            rows.append((ident, key, field, d, float(v), stamp))
    conn.execute("INSERT OR REPLACE INTO fetch_coverage (identifier, field, start) VALUES (?, ?, ?)",
                 (ident, field, dates[0].strftime("%Y-%m-%d")))


def _snapshot_rows(values: dict[str, dict], as_of: str, stamp: str) -> list:
    rows = []
    for ident, fields in values.items():
        for f, v in fields.items():
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                continue
            rows.append((ident, f, json.dumps(v), as_of, stamp))
    return rows


def _analyst_ratings(rng: np.random.Generator, dates: pd.DatetimeIndex) -> pd.Series:
    """Consensus rating (5 = buy .. 1 = sell) that changes on a few days, stored only on change days like Bloomberg."""
    level = float(rng.uniform(3.3, 4.7))
    values = {dates[0]: round(level, 2)}
    for d in dates[1:]:
        if rng.random() < 0.04:
            level = float(np.clip(level + rng.normal(0.0, 0.08), 1.0, 5.0))
            values[d] = round(level, 2)
    return pd.Series(values)


def _build_market_db(path: str, model: _Model, as_of: dt.date, analyst_seed: int = 0) -> dict:
    """Write market.db; returns ``(holdings, fx)`` describing held securities and as-of CHF rates."""
    dates = model.dates
    stamp = f"{as_of.isoformat()}T18:00:00+00:00"
    rng = model.rng
    analyst_rng = np.random.default_rng(analyst_seed)  # separate stream: the other series stay unchanged
    rows: list = []
    snap: dict[str, dict] = {}
    holdings: dict[str, dict] = {}
    with closing(price_store.connect(path)) as conn:
        # Listed equities (held + external peers).
        for i, (tkr, name, sector, group, ccy, beta, px0, eps0) in enumerate(EQUITIES + EXTERNAL_PEERS, start=1):
            px = model.path(px0, beta, sector, idio=0.22 + 0.04 * rng.random(), drift=0.03 * rng.standard_normal())
            # Valuation mean-reverts around the starting multiple; earnings absorb the rest of the price move.
            pe = (px0 / eps0) * np.exp(model.walk(0.0, 0.01, -0.6, 0.6, revert=0.004))
            eps = px / pe
            rv = model.realised_vol(px, 21)
            atm = np.clip(0.7 * rv + 0.3 * model.mkt_vol * 100 * beta + 3.0, 8.0, None)
            skew = 2.0 + 0.08 * atm
            iv = {"3MTH_IMPVOL_100.0%MNY_DF": atm, "3MTH_IMPVOL_90.0%MNY_DF": atm + skew,
                  "3MTH_IMPVOL_110.0%MNY_DF": atm - 0.4 * skew}
            external = i > len(EQUITIES)
            series = {"PX_LAST": px, "PX_LAST_SPLIT_ADJ": px, "BEST_EPS": eps}
            if not external:
                series.update({"BEST_PE_RATIO": pe, **iv})
            for field, vals in series.items():
                _write_series(conn, rows, tkr, field, dates, vals, stamp)
            ratings = _analyst_ratings(analyst_rng, dates)
            _write_series(conn, rows, tkr, "BEST_ANALYST_RATING", pd.DatetimeIndex(ratings.index), ratings.values, stamp)

            def rating_on(day: pd.Timestamp, _r=ratings) -> float:
                return float(_r[_r.index <= day].iloc[-1])

            today_ts = pd.Timestamp(as_of)
            analyst = {"BEST_ANALYST_RATING": rating_on(today_ts)}
            for field, lag in (("BEST_ANALYST_REC_1WK_CHG", 7), ("BEST_ANALYST_REC_4WK_CHG", 28),
                               ("BEST_ANALYST_REC_3MO_CHG", 91)):
                analyst[field] = round(rating_on(today_ts) - rating_on(today_ts - pd.Timedelta(days=lag)), 2)
            last = float(px[-1])
            next_earn = as_of + dt.timedelta(days=int(10 + rng.integers(0, 80)))
            next_ex = as_of + dt.timedelta(days=int(5 + rng.integers(0, 120)))
            yld = round(float(rng.uniform(0.0, 3.5)), 2)
            snap[tkr] = {
                "PX_LAST": last, "CRNCY": ccy, "SECURITY_NAME": name, "PARSEKYABLE_DES": tkr,
                "GICS_SECTOR_NAME": sector, "GICS_INDUSTRY_GROUP_NAME": group,
                "VOLATILITY_20D": float(rv[-1]), "VOLATILITY_60D": float(model.realised_vol(px, 63)[-1]),
                "30DAY_IMPVOL_100.0%MNY_DF": float(atm[-1] * 0.95), "30DAY_IMPVOL_90.0%MNY_DF": float(atm[-1] * 0.95 + skew[-1] * 1.2),
                "30DAY_IMPVOL_110.0%MNY_DF": float(atm[-1] * 0.95 - skew[-1] * 0.5),
                "3MTH_IMPVOL_100.0%MNY_DF": float(atm[-1]), "3MTH_IMPVOL_90.0%MNY_DF": float(atm[-1] + skew[-1]),
                "3MTH_IMPVOL_110.0%MNY_DF": float(atm[-1] - 0.4 * skew[-1]),
                "6MTH_IMPVOL_100.0%MNY_DF": float(atm[-1] * 1.03),
                "EXPECTED_REPORT_DT": next_earn.isoformat(), "BDVD_NEXT_EST_EX_DT": next_ex.isoformat(),
                "BDVD_PROJ_12M_YLD": yld, "EQY_DVD_YLD_IND": yld,
                "OPEN_INT_TOTAL_CALL": float(rng.integers(5_000, 400_000)),
                "OPEN_INT_TOTAL_PUT": float(rng.integers(5_000, 400_000)),
                "VOLUME_AVG_30D": float(rng.integers(200_000, 20_000_000)),
                "MOV_AVG_200D": float(px[-200:].mean()), "MOV_AVG_100D": float(px[-100:].mean()),
                "MOV_AVG_50D": float(px[-50:].mean()),
                "BEST_PE_RATIO": float(pe[-1]), "PE_RATIO": float(pe[-1] * rng.uniform(1.0, 1.3)),
                "BEST_EV_TO_BEST_EBITDA": float(pe[-1] * rng.uniform(0.5, 0.8)),
                "FREE_CASH_FLOW_YIELD": round(float(rng.uniform(0.5, 7.0)), 2),
                "CUR_MKT_CAP": float(rng.uniform(5e9, 4e11)),
                "ID_BB_GLOBAL_COMPANY": str(9_000_000 + i),
                **analyst,
            }
            if not external:
                holdings[tkr] = {"currency": ccy, "price": last, "isin": _isin(i), "name": name, "category": "Actions"}

        # ETFs: fund type marks them as funds (excluded from peers, eligible for look-through).
        for j, (tkr, name, sector, ccy, beta, px0) in enumerate(ETFS, start=100):
            px = model.path(px0, beta, sector, idio=0.03)
            rv = model.realised_vol(px, 21)
            atm = np.clip(rv * 0.9 + 4.0, 8.0, None)
            for field, vals in {"PX_LAST": px, "PX_LAST_SPLIT_ADJ": px, "3MTH_IMPVOL_100.0%MNY_DF": atm,
                                "3MTH_IMPVOL_90.0%MNY_DF": atm + 4.0, "3MTH_IMPVOL_110.0%MNY_DF": atm - 1.5}.items():
                _write_series(conn, rows, tkr, field, dates, vals, stamp)
            snap[tkr] = {"PX_LAST": float(px[-1]), "CRNCY": ccy, "SECURITY_NAME": name, "PARSEKYABLE_DES": tkr,
                         "FUND_TYP": "ETF", "GICS_SECTOR_NAME": sector, "VOLATILITY_20D": float(rv[-1]),
                         "3MTH_IMPVOL_100.0%MNY_DF": float(atm[-1]), "MOV_AVG_200D": float(px[-200:].mean()),
                         "VOLUME_AVG_30D": float(rng.integers(100_000, 2_000_000)),
                         "ID_BB_GLOBAL_COMPANY": str(9_100_000 + j)}
            holdings[tkr] = {"currency": ccy, "price": float(px[-1]), "isin": _isin(j), "name": name,
                             "category": "Fonds actions"}

        # Indices, sector ETFs of the pulse, rates, commodities and FX.
        levels: dict[str, np.ndarray] = {}
        for tkr, (lvl, beta, sector) in INDEX_LEVELS.items():
            levels[tkr] = model.path(lvl, beta, sector, idio=0.03)
        sector_names = {"XLC": "Communication Services", "XLY": "Consumer Discretionary", "XLP": "Consumer Staples",
                        "XLE": "Energy", "XLF": "Financials", "XLV": "Health Care", "XLI": "Industrials",
                        "XLB": "Materials", "XLRE": "Real Estate", "XLK": "Information Technology", "XLU": "Utilities"}
        for code, sector in sector_names.items():
            levels[f"{code} US Equity"] = model.path(80.0, 1.0, sector, idio=0.04)
        vix = model.vix()
        levels["VIX Index"] = vix
        levels["VXN Index"] = vix * 1.2
        levels["USGG10YR Index"] = model.walk(4.2, 0.05, 0.5, 7.0, revert=0.002)
        levels["XAUUSD Curncy"] = model.path(2000.0, 0.1, None, idio=0.14)
        levels["CO1 Comdty"] = model.path(80.0, 0.6, "Energy", idio=0.28)
        for tkr, lvl in FX_START.items():
            levels[tkr] = lvl * np.exp(np.cumsum(rng.standard_normal(len(dates)) * 0.06 / np.sqrt(252)))
        levels["EURUSD Curncy"] = levels["EURCHF Curncy"] / levels["USDCHF Curncy"]
        for tkr in set(PULSE_TICKERS) - set(levels):
            levels[tkr] = model.path(100.0, 1.0, None, idio=0.05)
        for tkr, vals in levels.items():
            for field in ("PX_LAST", "PX_LAST_SPLIT_ADJ"):
                _write_series(conn, rows, tkr, field, dates, vals, stamp)
            ccy = "CHF" if tkr.endswith("CHF Curncy") else "USD"
            if tkr in ("SX5E Index",):
                ccy = "EUR"
            elif tkr == "SMI Index":
                ccy = "CHF"
            snap[tkr] = {"PX_LAST": float(vals[-1]), "CRNCY": ccy, "SECURITY_NAME": f"{tkr} (synthetic)"}

        conn.executemany(
            "INSERT OR REPLACE INTO price_history (identifier, bbg_ticker, field, date, value, fetched_at) "
            "VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.executemany(
            "INSERT OR REPLACE INTO reference_snapshot (identifier, field, value, as_of, fetched_at) VALUES (?, ?, ?, ?, ?)",
            _snapshot_rows(snap, as_of.isoformat(), stamp))
        conn.executemany(
            "INSERT OR REPLACE INTO identifier_map (identifier, ticker, updated_at) VALUES (?, ?, ?)",
            [(h["isin"], tkr, stamp) for tkr, h in holdings.items()])
        by_sector: dict[str, list[str]] = {}
        for tkr, _, sector, *_ in EQUITIES + EXTERNAL_PEERS:
            by_sector.setdefault(sector, []).append(tkr)
        conn.executemany(
            "INSERT OR REPLACE INTO bloomberg_peer_lists (ticker, peers_json, fetched_at) VALUES (?, ?, ?)",
            [(tkr, json.dumps([p for p in by_sector[sector] if p != tkr]), stamp)
             for tkr, _, sector, *_ in EQUITIES])
        conn.commit()
        conn.execute("VACUUM")
    fx = {"CHF": 1.0, "USD": float(levels["USDCHF Curncy"][-1]), "EUR": float(levels["EURCHF Curncy"][-1])}
    return holdings, fx


def _build_overlay_db(path: str, as_of: dt.date, seed: int) -> None:
    model = _Model(as_of, OVERLAY_YEARS, seed + 1)
    dates = [d.date() for d in model.dates]
    rng = model.rng
    spot = model.path(4000.0, 1.0, None, idio=0.0)
    vix = model.vix()
    usd = model.walk(3.5, 0.02, 0.05, 6.0, revert=0.003)
    values: dict[str, np.ndarray] = {
        "SPX_SPOT": spot, "VIX": vix, "FX_USDCHF": 0.9 * np.exp(np.cumsum(rng.standard_normal(len(dates)) * 0.004)),
        "CASH_RATE_CHF": np.clip(usd - 2.5, -0.75, None),
    }
    for tenor in omd.USD_RATE_TICKERS:
        values[f"USD_RATE_{tenor:g}Y"] = usd + 0.1 * tenor
    atm = vix / 100.0 * 0.9
    for t in omd.IV_TENORS_DAYS:
        term = 1.0 + 0.1 * np.log(t / 30.0)
        carry = (usd / 100.0 - 0.015) * t / 365.0
        values[omd.fwd_key(t)] = spot * np.exp(carry)
        for lvl in omd.IV_MONEYNESS_LEVELS:
            m = lvl / 100.0
            vol = atm * term + 0.35 * (1.0 - m) / np.sqrt(t / 30.0) * 0.6 + 0.25 * (1.0 - m) ** 2
            values[omd.iv_key(t, lvl)] = np.maximum(vol, 0.05) * 100.0
    cache = omd.MarketDataCache(path)
    specs = {s.key: s for s in omd.series_catalog("CHF")}
    for key, vals in values.items():
        cache.upsert_meta(specs[key], source="synthetic demo generator (helpers/demo_dataset.py)")
        cache.store(key, dates[0], dates[-1], dict(zip(dates, vals)), ok=True, message="synthetic")
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("VACUUM")


def _write_seed(seed_dir: str, holdings: dict, fx: dict, as_of: dt.date, seed: int) -> None:
    """Two bank-format portfolio exports, positions marked at the as-of close."""
    rng = np.random.default_rng(seed + 2)
    header = ["ISIN", "Nom du titre", "Monnaie", "Quantité", "Prix du marché", "Montant",
              "Montant (référence) CHF", "Secteur"]
    stamp = as_of.strftime("%d.%m.%Y")
    books = {
        f"DEMO01_{stamp}.xlsx": [t for t in holdings if t != "ZTEC US Equity"],
        f"DEMO02_{stamp}.xlsx": ["ZNVL US Equity", "ZCLW US Equity", "ZQBT US Equity", "ZSHP US Equity",
                                 "ZSTR US Equity", "ZMDQ US Equity", "ZTEC US Equity"],
    }
    folder = os.path.join(seed_dir, "uploads", "portfolios")
    os.makedirs(folder, exist_ok=True)
    sector = {t: s for t, _, s, *_ in EQUITIES}

    def blank(**values):
        row = dict.fromkeys(header)
        row.update(values)
        return row

    for filename, tickers in books.items():
        rows = [blank(ISIN="Liquidité"), blank(**{"Nom du titre": "Liquidité"}),
                blank(**{"Nom du titre": "Compte courant CHF (demo)", "Monnaie": "CHF", "Quantité": 250_000,
                         "Montant": 250_000, "Montant (référence) CHF": 250_000}),
                blank(ISIN="Obligations"), blank(**{"Nom du titre": "Obligations"}),
                blank(ISIN=_isin(900), **{"Nom du titre": "Demo Treasury 2.5% 2031", "Monnaie": "USD",
                                          "Quantité": 400_000, "Prix du marché": 98.5, "Montant": 394_000,
                                          "Montant (référence) CHF": round(394_000 * fx["USD"], 2)})]
        for category in ("Actions", "Fonds actions"):
            members = [t for t in tickers if holdings[t]["category"] == category]
            if not members:
                continue
            if category == "Actions":
                rows.append(blank(ISIN="Actions"))
            rows.append(blank(**{"Nom du titre": category}))
            for t in members:
                h = holdings[t]
                target_chf = float(rng.uniform(80_000, 260_000))
                qty = max(1, int(target_chf / (h["price"] * fx[h["currency"]])))
                local = round(qty * h["price"], 2)
                rows.append(blank(ISIN=h["isin"], **{
                    "Nom du titre": h["name"], "Monnaie": h["currency"], "Quantité": qty,
                    "Prix du marché": round(h["price"], 4), "Montant": local,
                    "Montant (référence) CHF": round(local * fx[h["currency"]], 2), "Secteur": sector.get(t)}))
        rows.append(blank(ISIN="TOTAL"))
        pd.DataFrame(rows, columns=header).to_excel(os.path.join(folder, filename), index=False)


def build(root: str, as_of: dt.date | str | None = None, *, seed: int = 20240607, overlay: bool = True) -> dict:
    """Build the demo dataset into ``root`` (replaced atomically); returns the manifest."""
    as_of = dt.date.fromisoformat(as_of) if isinstance(as_of, str) else (as_of or default_as_of())
    root = os.path.abspath(root)
    parent = os.path.dirname(root)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".building-", dir=parent)
    try:
        holdings, fx = _build_market_db(os.path.join(tmp, "market.db"), _Model(as_of, HISTORY_YEARS, seed), as_of,
                                        analyst_seed=seed + 3)
        files = {"market_db": "market.db"}
        if overlay:
            _build_overlay_db(os.path.join(tmp, "overlay_market_data.db"), as_of, seed)
            files["overlay_db"] = "overlay_market_data.db"
        _write_seed(os.path.join(tmp, "seed"), holdings, fx, as_of, seed)
        manifest = ds.write_manifest(
            tmp, dataset_id=DATASET_ID, version=f"{VERSION}+{as_of:%Y%m%d}", as_of=as_of.isoformat(),
            provenance=PROVENANCE, files=files, seed="seed",
            description="Synthetic demo portfolios and market data for offline review (not real prices).")
        problems = ds.validate(tmp, cloud=False)
        if problems:
            raise ds.DatasetError(tmp, problems)
        if os.path.isdir(root):
            # Move the old copy aside first so a locked file (sync client, open reader) cannot leave a half-deleted dataset.
            old = tempfile.mkdtemp(prefix=".replaced-", dir=parent)
            os.replace(root, os.path.join(old, "dataset"))
            shutil.rmtree(old, ignore_errors=True)
        os.replace(tmp, root)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


_outdated_cache: dict = {}


def _manifest(root: str) -> dict | None:
    try:
        with open(os.path.join(root, ds.MANIFEST), "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def is_outdated(root: str) -> bool:
    """True only for a synthetic demo built by an older generator; any other dataset is never ours to replace."""
    path = os.path.join(root, ds.MANIFEST)
    try:
        key = (os.path.abspath(path), os.stat(path).st_mtime_ns)
    except OSError:
        return False
    if key not in _outdated_cache:
        manifest = _manifest(root) or {}
        provenance = manifest.get("provenance")
        ours = (manifest.get("dataset_id") == DATASET_ID and isinstance(provenance, dict)
                and provenance.get("source") == PROVENANCE["source"])
        _outdated_cache.clear()
        _outdated_cache[key] = ours and str(manifest.get("version", "")).split("+", 1)[0] != VERSION
    return _outdated_cache[key]


def ensure_built(root: str, as_of: dt.date | str | None = None) -> bool:
    """Build the demo dataset if ``root`` has no manifest or holds an outdated synthetic demo; True when built.

    An outdated demo is rebuilt for its previous as-of date unless ``as_of`` is given.
    """
    if getattr(_building, "active", False):
        raise RuntimeError("demo dataset build re-entered itself (it must not resolve the active dataset)")
    with _build_lock:
        outdated = False
        if os.path.isfile(os.path.join(root, ds.MANIFEST)):
            if not is_outdated(root):
                return False
            outdated = True
            as_of = as_of or (_manifest(root) or {}).get("as_of") or None
        _building.active = True
        try:
            build(root, as_of)
        except OSError as exc:
            if not outdated:
                raise
            # e.g. another process holds the old files open; keep serving the previous demo.
            warnings.warn(f"Could not rebuild the outdated demo dataset in {root}: {exc}", RuntimeWarning)
            _outdated_cache.update({k: False for k in _outdated_cache})  # don't retry until the manifest changes
            return False
        finally:
            _building.active = False
        return True


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Build the synthetic Equalizer demo dataset.")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                      "datasets", "demo"))
    parser.add_argument("--as-of", default=None, help="ISO date (default: last completed weekday)")
    parser.add_argument("--seed", type=int, default=20240607)
    parser.add_argument("--no-overlay", action="store_true", help="skip the put spread overlay database")
    args = parser.parse_args(argv)
    m = build(args.out, args.as_of, seed=args.seed, overlay=not args.no_overlay)
    sizes = ", ".join(f"{k} {v['bytes'] / 1e6:.1f} MB" for k, v in m["files"].items())
    print(f"Built {m['dataset_id']} {m['version']} as of {m['as_of']} in {args.out} ({sizes})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
