"""Option pricing engine interface, synthetic surface engine and execution costs.

Strategy logic only depends on :class:`OptionPricingEngine`; a listed-option
engine (historical Bloomberg bid/ask of actual SPX contracts) can be added
later by implementing the same interface (``is_synthetic = False`` and
``candidate_strikes`` returning listed strikes).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from . import vol_surface as vs
from .market_data import IV_TENORS_DAYS, MarketData


def year_fraction(start, end) -> float:
    """ACT/365 between two dates (option time to expiry)."""
    return (pd.Timestamp(end) - pd.Timestamp(start)).days / 365.0


@dataclass
class PutQuotes:
    strikes: np.ndarray
    mid: np.ndarray  # USD index points per unit of underlying
    vol: np.ndarray
    status: np.ndarray  # pricing quality status per strike
    forward: float
    discount_factor: float
    tau: float
    spot: float
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray

    def one(self, i: int = 0) -> dict:
        return {
            "strike": float(self.strikes[i]), "mid": float(self.mid[i]), "vol": float(self.vol[i]),
            "status": str(self.status[i]), "forward": self.forward, "df": self.discount_factor,
            "tau": self.tau, "spot": self.spot, "delta": float(self.delta[i]),
            "gamma": float(self.gamma[i]), "vega": float(self.vega[i]),
        }


class OptionPricingEngine(Protocol):
    name: str
    is_synthetic: bool

    def quote_puts(self, date, strikes, expiry) -> PutQuotes: ...

    def reliable_strike_floor(self, date, expiry) -> float: ...

    def candidate_strikes(self, date, expiry, upper: float, lower: float, step: float) -> np.ndarray: ...

    def surface_warnings(self, date) -> list[str]: ...


class SurfacePricingEngine:
    """Synthetic European SPX puts from the historical Bloomberg IV surface (Black-76)."""

    name = "historical_volatility_surface"
    is_synthetic = True

    def __init__(self, md: MarketData, *, band: float = 0.05, min_vol: float = 0.01, max_vol: float = 3.0,
                 cache_size: int = 64, itm_vol_sensitivity_tolerance: float = 0.02):
        self.md = md
        self.itm_tol = itm_vol_sensitivity_tolerance
        self.band = band
        self.min_vol = min_vol
        self.max_vol = max_vol
        self._cache: dict = {}
        self._order: list = []
        self._cache_size = cache_size
        self._pos = {d: i for i, d in enumerate(md.calendar)}
        self._iv = {t: md.iv[t].to_numpy(dtype=float) for t in IV_TENORS_DAYS if t in md.iv}
        self._iv_age = {t: md.iv_age[t].to_numpy(dtype=float) for t in IV_TENORS_DAYS if t in md.iv_age}
        self._mny = {t: np.asarray(md.iv[t].columns, dtype=float) for t in self._iv}
        self._fwd = md.forwards
        self._rate_tenors = np.asarray(md.usd_rates.columns, dtype=float)
        self._rates = md.usd_rates.to_numpy(dtype=float)

    @classmethod
    def from_config(cls, pricing_cfg, md: MarketData, cache_size: int = 64) -> "SurfacePricingEngine":
        p = pricing_cfg
        return cls(md, band=p.controlled_extrapolation_moneyness_band, min_vol=p.min_vol, max_vol=p.max_vol,
                   cache_size=cache_size, itm_vol_sensitivity_tolerance=p.itm_vol_sensitivity_tolerance)

    def surface(self, date) -> vs.VolSurface:
        d = pd.Timestamp(date)
        if d in self._cache:
            return self._cache[d]
        i = self._pos.get(d)
        if i is None:
            surf = vs.VolSurface(d, float("nan"), [], np.array([]), np.array([]), self.band, self.min_vol,
                                 self.max_vol, ["date not in market data calendar"], vs.MISSING_DATA)
        else:
            iv_rows = {t: dict(zip(self._mny[t], self._iv[t][i])) for t in self._iv}
            age_rows = {t: dict(zip(self._mny[t], self._iv_age[t][i])) for t in self._iv_age}
            fwd = {t: float(self._fwd.iloc[i][t]) for t in self._fwd.columns}
            surf = vs.build_surface(d, float(self.md.spot.iloc[i]), iv_rows, age_rows, fwd,
                                    self._rate_tenors, self._rates[i], band=self.band,
                                    min_vol=self.min_vol, max_vol=self.max_vol)
        self._cache[d] = surf
        self._order.append(d)
        if len(self._order) > self._cache_size:
            self._cache.pop(self._order.pop(0), None)
        return surf

    def surface_warnings(self, date) -> list[str]:
        return list(self.surface(date).warnings)

    def quote_puts(self, date, strikes, expiry) -> PutQuotes:
        K = np.atleast_1d(np.asarray(strikes, dtype=float))
        surf = self.surface(date)
        tau = year_fraction(date, expiry)
        vol, status, F = surf.implied_vol(K, tau)
        DF = surf.discount_factor(tau) if surf.status != vs.MISSING_DATA else float("nan")
        S = surf.spot
        if surf.status == vs.MISSING_DATA or not np.isfinite(DF):
            n = len(K)
            nan = np.full(n, np.nan)
            return PutQuotes(K, nan, nan, np.array([vs.MISSING_DATA] * n, dtype=object), F, DF, tau, S, nan, nan, nan)
        mid = vs.black76_put(F, K, DF, np.nan_to_num(vol, nan=0.0), tau)
        mid = np.where(np.isfinite(vol), mid, np.nan)
        delta, gamma, vega = vs.black76_put_greeks(S, F, K, DF, np.nan_to_num(vol, nan=1e-9), tau)
        status = status.copy()
        lower = DF * np.maximum(K - F, 0.0)
        upper = DF * K
        for j in range(len(K)):
            if status[j] == vs.ITM_CANDIDATE:
                # deep ITM beyond the grid: accept only if a +/-50% relative vol error moves the price by <= tol
                hi = vs.black76_put(F, K[j], DF, vol[j] * 1.5, tau)
                lo_ = vs.black76_put(F, K[j], DF, vol[j] * 0.5, tau)
                ok = np.isfinite(mid[j]) and mid[j] > 0 and (hi - lo_) <= self.itm_tol * mid[j]
                status[j] = vs.CONTROLLED_EXTRAPOLATION if ok else vs.INVALID
            if status[j] in (vs.INVALID, vs.MISSING_DATA):
                continue
            p = mid[j]
            if not np.isfinite(p) or p < -1e-9 or p < lower[j] - 1e-6 * K[j] or p > upper[j] + 1e-9:
                status[j] = vs.INVALID
        return PutQuotes(K, mid, vol, status, F, DF, tau, S, delta, gamma, vega)

    def reliable_strike_floor(self, date, expiry) -> float:
        surf = self.surface(date)
        m = surf.reliable_spot_moneyness_floor(year_fraction(date, expiry))
        return float(m * surf.spot) if np.isfinite(m) else float("nan")

    def candidate_strikes(self, date, expiry, upper: float, lower: float, step: float) -> np.ndarray:
        """Synthetic strike grid from ``upper`` (inclusive) down to ``lower`` in ``step`` points."""
        if not (np.isfinite(upper) and np.isfinite(lower)) or upper < lower:
            return np.array([upper]) if np.isfinite(upper) else np.array([])
        n = int(np.floor((upper - lower) / step + 1e-9)) + 1
        return upper - step * np.arange(n)


# ----------------------------------------------------------------------
@dataclass
class TransactionCostModel:
    """Conservative synthetic execution: buy at mid + half-spread, sell at mid - half-spread."""

    mode: str = "conservative"
    half_spread_pct_of_mid: float = 0.02
    min_half_spread_points: float = 0.05
    commission_per_contract_usd: float = 0.0
    fx_conversion_cost_bps: float = 0.0

    @classmethod
    def from_config(cls, ex) -> "TransactionCostModel":
        return cls(ex.cost_mode, ex.half_spread_pct_of_mid, ex.min_half_spread_points,
                   ex.commission_per_contract_usd, ex.fx_conversion_cost_bps)

    @property
    def is_research(self) -> bool:
        return self.mode == "research"

    def half_spread(self, mid):
        if self.is_research:
            return np.zeros_like(np.asarray(mid, dtype=float))
        mid = np.asarray(mid, dtype=float)
        return np.maximum(self.half_spread_pct_of_mid * mid, self.min_half_spread_points)

    def bid(self, mid):
        return np.maximum(np.asarray(mid, dtype=float) - self.half_spread(mid), 0.0)

    def ask(self, mid):
        return np.asarray(mid, dtype=float) + self.half_spread(mid)

    def commission_points(self, multiplier: float) -> float:
        """Commission per contract expressed in index points per unit of underlying."""
        return 0.0 if self.is_research else self.commission_per_contract_usd / multiplier

    def fx_cost(self, base_amount: float) -> float:
        """Base-currency FX conversion cost (always >= 0) on a converted cash flow."""
        return 0.0 if self.is_research else abs(base_amount) * self.fx_conversion_cost_bps / 1e4
