"""Synthetic market data fixtures for overlay tests (never used in production backtests)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from helpers.put_spread_overlay.engine import PortfolioInputs
from helpers.put_spread_overlay.market_data import IV_MONEYNESS_LEVELS, IV_TENORS_DAYS, MarketData


def make_market_data(spot, vix, start="2020-01-02", atm_vol=None, skew=0.4, fx=0.9, rate=0.02, carry=0.0,
                     cash_rate=0.01, wing_floor=0.5, dates=None) -> MarketData:
    """Business-day calendar with a simple skewed smile: vol(m) = atm + skew * (1 - m), floored at 5%.

    ``atm_vol`` defaults to VIX/100 (fixtures only; the engine never reads VIX as a vol).
    """
    spot = np.asarray(spot, dtype=float)
    n = len(spot)
    cal = pd.DatetimeIndex(dates) if dates is not None else pd.bdate_range(start, periods=n)
    cal = cal.rename("date")
    vix = np.broadcast_to(np.asarray(vix, dtype=float), (n,)).copy()
    atm = vix / 100.0 if atm_vol is None else np.broadcast_to(np.asarray(atm_vol, float), (n,))
    lv = np.array(IV_MONEYNESS_LEVELS) / 100.0
    iv, age = {}, {}
    for t in IV_TENORS_DAYS:
        vals = np.maximum(atm[:, None] + skew * (1.0 - lv[None, :]), 0.05)
        vals[:, lv < wing_floor - 1e-12] = np.nan
        iv[t] = pd.DataFrame(vals, index=cal, columns=lv)
        age[t] = pd.DataFrame(0.0, index=cal, columns=lv)
    forwards = pd.DataFrame({t: spot * np.exp(carry * t / 365.0) for t in IV_TENORS_DAYS}, index=cal)
    rates = pd.DataFrame({k: np.full(n, rate) for k in (0.25, 0.5, 1.0, 2.0)}, index=cal)
    return MarketData(cal, pd.Series(spot, index=cal), pd.Series(vix, index=cal),
                      pd.Series(np.broadcast_to(fx, (n,)).astype(float), index=cal), rates,
                      pd.Series(cash_rate, index=cal, dtype=float), iv, age, forwards, "CHF", "synthetic_test_fixture")


def flat_portfolio(md: MarketData, nav=100_000_000.0) -> PortfolioInputs:
    s = pd.Series(float(nav), index=md.calendar)
    return PortfolioInputs(nav=s, sizing_basis=s, description="synthetic flat NAV")
