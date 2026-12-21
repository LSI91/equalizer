"""Option and note pricing used to evaluate implementation alternatives.

Pure numpy/scipy (no Bloomberg). Black-Scholes-Merton with a continuous
dividend yield, delta-to-strike inversion, a down-and-in put for barrier
reverse convertibles, and a small volatility surface built from Bloomberg's
90/100/110 moneyness implied vols.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


class _Norm:
    """Scalar standard normal; math.erfc is far faster than scipy.stats for scalars."""

    _SQRT2 = math.sqrt(2.0)
    _INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

    @staticmethod
    def cdf(x):
        if isinstance(x, np.ndarray):
            from scipy.special import ndtr
            return ndtr(x)
        return 0.5 * math.erfc(-float(x) / _Norm._SQRT2)

    @staticmethod
    def pdf(x):
        if isinstance(x, np.ndarray):
            return np.exp(-0.5 * x * x) * _Norm._INV_SQRT_2PI
        x = float(x)
        return math.exp(-0.5 * x * x) * _Norm._INV_SQRT_2PI


norm = _Norm()

MIN_T = 1.0 / 365.0
MIN_VOL = 0.01


def _d1_d2(S, K, T, r, q, vol):
    T = max(float(T), MIN_T)
    vol = max(float(vol), MIN_VOL)
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * vol * vol) * T) / (vol * sqrt_t)
    return d1, d1 - vol * sqrt_t


def bs_price(kind: str, S, K, T, r, q, vol) -> float:
    """European option price. kind is 'call' or 'put'."""
    if T <= 0:
        return max(0.0, S - K) if kind == "call" else max(0.0, K - S)
    d1, d2 = _d1_d2(S, K, T, r, q, vol)
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    if kind == "call":
        return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
    return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)


def bs_greeks(kind: str, S, K, T, r, q, vol) -> dict:
    """Delta (per unit), gamma, vega (per 1 vol point), theta (per calendar day)."""
    T_eff = max(float(T), MIN_T)
    d1, d2 = _d1_d2(S, K, T_eff, r, q, vol)
    df_q, df_r = math.exp(-q * T_eff), math.exp(-r * T_eff)
    pdf = norm.pdf(d1)
    sqrt_t = math.sqrt(T_eff)
    vol = max(float(vol), MIN_VOL)
    if kind == "call":
        delta = df_q * norm.cdf(d1)
        theta = (-S * df_q * pdf * vol / (2 * sqrt_t) - r * K * df_r * norm.cdf(d2) + q * S * df_q * norm.cdf(d1))
    else:
        delta = -df_q * norm.cdf(-d1)
        theta = (-S * df_q * pdf * vol / (2 * sqrt_t) + r * K * df_r * norm.cdf(-d2) - q * S * df_q * norm.cdf(-d1))
    gamma = df_q * pdf / (S * vol * sqrt_t)
    vega = S * df_q * pdf * sqrt_t / 100.0
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta / 365.0}


def strike_from_delta(kind: str, target_delta: float, S, T, r, q, vol_fn) -> float:
    """Strike whose BS delta equals ``target_delta`` (absolute value for puts).

    ``vol_fn(K)`` returns the implied vol for strike K so skew is respected.
    Solved by bisection on the strike (delta is monotonic in K).
    """
    target = abs(float(target_delta))
    lo, hi = S * 0.2, S * 3.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        d = abs(bs_greeks(kind, S, mid, T, r, q, vol_fn(mid))["delta"])
        # Call delta falls as K rises; put |delta| rises as K rises.
        if kind == "call":
            lo, hi = (mid, hi) if d > target else (lo, mid)
        else:
            lo, hi = (lo, mid) if d > target else (mid, hi)
    return 0.5 * (lo + hi)


def down_and_in_put(S, K, H, T, r, q, vol) -> float:
    """Continuously monitored down-and-in put (H <= K), Hull's closed form."""
    if H >= S:
        return bs_price("put", S, K, T, r, q, vol)
    T = max(float(T), MIN_T)
    vol = max(float(vol), MIN_VOL)
    sqrt_t = math.sqrt(T)
    lam = (r - q + 0.5 * vol * vol) / (vol * vol)
    x1 = math.log(S / H) / (vol * sqrt_t) + lam * vol * sqrt_t
    y = math.log(H * H / (S * K)) / (vol * sqrt_t) + lam * vol * sqrt_t
    y1 = math.log(H / S) / (vol * sqrt_t) + lam * vol * sqrt_t
    df_q, df_r = math.exp(-q * T), math.exp(-r * T)
    value = (
        -S * df_q * norm.cdf(-x1)
        + K * df_r * norm.cdf(-x1 + vol * sqrt_t)
        + S * df_q * (H / S) ** (2 * lam) * (norm.cdf(y) - norm.cdf(y1))
        - K * df_r * (H / S) ** (2 * lam - 2) * (norm.cdf(y - vol * sqrt_t) - norm.cdf(y1 - vol * sqrt_t))
    )
    return max(0.0, min(value, bs_price("put", S, K, T, r, q, vol)))


def european_barrier_put(S, K, H, T, r, q, vol_at_h) -> float:
    """Put on K that only pays if S_T < H (barrier observed at expiry only)."""
    if H >= K:
        return bs_price("put", S, K, T, r, q, vol_at_h)
    _, d2 = _d1_d2(S, H, T, r, q, vol_at_h)
    digital = math.exp(-r * T) * norm.cdf(-d2)
    return bs_price("put", S, H, T, r, q, vol_at_h) + (K - H) * digital


# --- Volatility surface ---------------------------------------------------------
@dataclass
class VolSurface:
    """Implied vols (decimals) by tenor (years) -> {moneyness K/S: vol}."""

    points: dict = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not any(self.points.values())

    def _smile(self, tenor: float, m: float) -> float | None:
        smile = self.points.get(tenor) or {}
        xs = sorted(k for k, v in smile.items() if v is not None and np.isfinite(v))
        if not xs:
            return None
        ys = [smile[x] for x in xs]
        if len(xs) == 1:
            return ys[0]
        # Linear interpolation; linear extrapolation damped by half, then floored.
        if m < xs[0]:
            slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
            return max(MIN_VOL, ys[0] + 0.5 * slope * (m - xs[0]))
        if m > xs[-1]:
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            return max(MIN_VOL, ys[-1] + 0.5 * slope * (m - xs[-1]))
        return float(np.interp(m, xs, ys))

    def vol(self, moneyness: float, T: float) -> float:
        tenors = sorted(t for t in self.points if self._smile(t, 1.0) is not None)
        if not tenors:
            return float("nan")
        T = max(float(T), MIN_T)
        if T <= tenors[0]:
            return self._smile(tenors[0], moneyness)
        if T >= tenors[-1]:
            return self._smile(tenors[-1], moneyness)
        # Linear in total variance between bracketing tenors.
        for t0, t1 in zip(tenors[:-1], tenors[1:]):
            if t0 <= T <= t1:
                v0 = self._smile(t0, moneyness) ** 2 * t0
                v1 = self._smile(t1, moneyness) ** 2 * t1
                w = (T - t0) / (t1 - t0)
                return math.sqrt(max((v0 + w * (v1 - v0)) / T, MIN_VOL ** 2))
        return self._smile(tenors[-1], moneyness)


def surface_from_fields(row: dict) -> VolSurface:
    """Build a surface from Bloomberg fields (values in vol points)."""

    def _v(name):
        value = row.get(name)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value / 100.0 if np.isfinite(value) and value > 0 else None

    one_m = {0.9: _v("30DAY_IMPVOL_90.0%MNY_DF"), 1.0: _v("30DAY_IMPVOL_100.0%MNY_DF"), 1.1: _v("30DAY_IMPVOL_110.0%MNY_DF")}
    three_m = {0.9: _v("3MTH_IMPVOL_90.0%MNY_DF"), 1.0: _v("3MTH_IMPVOL_100.0%MNY_DF"), 1.1: _v("3MTH_IMPVOL_110.0%MNY_DF")}
    six_atm = _v("6MTH_IMPVOL_100.0%MNY_DF")
    points = {}
    if any(v is not None for v in one_m.values()):
        points[30 / 365] = {k: v for k, v in one_m.items() if v is not None}
    if any(v is not None for v in three_m.values()):
        points[91 / 365] = {k: v for k, v in three_m.items() if v is not None}
    if six_atm is not None:
        # Only ATM is observed at 6M: carry the 3M skew scaled by sqrt(3/6).
        smile = {1.0: six_atm}
        base = points.get(91 / 365, {})
        if base.get(1.0) is not None:
            scale = math.sqrt(0.5)
            for m in (0.9, 1.1):
                if base.get(m) is not None:
                    smile[m] = six_atm + scale * (base[m] - base[1.0])
        points[182 / 365] = smile
    return VolSurface(points)


# --- Structures -------------------------------------------------------------------
@dataclass
class Leg:
    kind: str           # call | put | stock | note
    side: int           # +1 long, -1 short
    units: float        # underlying units (shares) or note nominal in local ccy for notes
    strike: float = float("nan")
    barrier: float = float("nan")
    T: float = 0.0
    vol: float = float("nan")
    price: float = 0.0  # per unit, local ccy


@dataclass
class MarketInputs:
    spot: float
    r: float
    q: float
    surface: VolSurface
    fx_to_chf: float = 1.0
    flat_vol: float = float("nan")  # fallback when no surface

    def vol(self, K: float, T: float) -> float:
        if not self.surface.is_empty():
            v = self.surface.vol(K / self.spot, T)
            if v is not None and np.isfinite(v):
                return v
        return self.flat_vol


def reverse_convertible_terms(mkt: MarketInputs, T: float, barrier_pct: float, barrier_type: str,
                              funding_spread: float, fee_pa: float) -> dict:
    """Indicative fair coupon of a barrier reverse convertible struck at 100%.

    Investor = zero-coupon issuer bond + coupons - down-and-in put. Priced per
    1 unit of notional (= spot). The put is valued with the implied vol at the
    barrier strike, which is conservative given equity skew.
    """
    S = mkt.spot
    K = S
    H = S * barrier_pct / 100.0
    vol_h = mkt.vol(H, T)
    vol_k = mkt.vol(K, T)
    if barrier_type == "at_expiry":
        put_value = european_barrier_put(S, K, H, T, mkt.r, mkt.q, vol_h)
    else:
        put_value = down_and_in_put(S, K, H, T, mkt.r, mkt.q, 0.5 * (vol_h + vol_k))
    df_credit = math.exp(-(mkt.r + funding_spread) * T)
    put_pct = put_value / S
    coupon_pa = ((1.0 - df_credit) + put_pct) / (T * df_credit) - fee_pa
    # Delta of the note per unit notional ~ - delta of the embedded put.
    bump = S * 0.01
    up = (down_and_in_put(S + bump, K, H, T, mkt.r, mkt.q, 0.5 * (vol_h + vol_k)) if barrier_type != "at_expiry"
          else european_barrier_put(S + bump, K, H, T, mkt.r, mkt.q, vol_h))
    dn = (down_and_in_put(S - bump, K, H, T, mkt.r, mkt.q, 0.5 * (vol_h + vol_k)) if barrier_type != "at_expiry"
          else european_barrier_put(S - bump, K, H, T, mkt.r, mkt.q, vol_h))
    put_delta = (up - dn) / (2 * bump)
    return {
        "strike": K,
        "barrier": H,
        "put_pct": put_pct,
        "coupon_pa": coupon_pa,
        "delta_per_unit": -put_delta,
        "vol_used": 0.5 * (vol_h + vol_k) if barrier_type != "at_expiry" else vol_h,
    }


def structure_metrics(legs: list[Leg], mkt: MarketInputs) -> dict:
    """Net premium, greeks (CHF) and payoff at expiry for a list of option/stock legs."""
    premium = 0.0
    delta = gamma = vega = theta = 0.0
    for leg in legs:
        if leg.kind == "stock":
            delta += leg.side * leg.units
            continue
        vol = leg.vol if np.isfinite(leg.vol) else mkt.vol(leg.strike, leg.T)
        leg.vol = vol
        leg.price = bs_price(leg.kind, mkt.spot, leg.strike, leg.T, mkt.r, mkt.q, vol)
        g = bs_greeks(leg.kind, mkt.spot, leg.strike, leg.T, mkt.r, mkt.q, vol)
        premium += -leg.side * leg.units * leg.price  # positive = premium received
        delta += leg.side * leg.units * g["delta"]
        gamma += leg.side * leg.units * g["gamma"]
        vega += leg.side * leg.units * g["vega"]
        theta += leg.side * leg.units * g["theta"]
    fx = mkt.fx_to_chf
    return {
        "premium_local": premium,
        "premium_chf": premium * fx,
        "delta_units": delta,
        "delta_chf": delta * mkt.spot * fx,
        "gamma_chf_1pct": gamma * (mkt.spot * 0.01) * mkt.spot * fx,
        "vega_chf": vega * fx,
        "theta_chf_day": theta * fx,
    }


def payoff_at_expiry(legs: list[Leg], spots: np.ndarray) -> np.ndarray:
    """P&L at expiry per spot level (local ccy), including premiums paid/received.

    Stock legs are measured from the leg ``price`` (the entry spot).
    """
    pnl = np.zeros_like(spots, dtype=float)
    for leg in legs:
        if leg.kind == "stock":
            pnl += leg.side * leg.units * (spots - leg.price)
        elif leg.kind == "call":
            pnl += leg.side * leg.units * (np.maximum(spots - leg.strike, 0.0) - leg.price)
        elif leg.kind == "put":
            pnl += leg.side * leg.units * (np.maximum(leg.strike - spots, 0.0) - leg.price)
    return pnl


def breakevens(spots: np.ndarray, pnl: np.ndarray) -> list[float]:
    out = []
    for i in range(1, len(spots)):
        a, b = pnl[i - 1], pnl[i]
        if a == 0:
            out.append(float(spots[i - 1]))
        elif a * b < 0:
            out.append(float(spots[i - 1] + (spots[i] - spots[i - 1]) * (-a) / (b - a)))
    return sorted(set(round(x, 4) for x in out))


def _unit_value(leg: Leg, S: float, T: float, r: float, q: float, vol: float) -> float:
    if leg.kind == "stock":
        return S
    if leg.kind == "dip_put":
        if T <= 0:
            return max(0.0, leg.strike - S) if S < leg.barrier else 0.0
        return down_and_in_put(S, leg.strike, leg.barrier, T, r, q, vol)
    return bs_price(leg.kind, S, leg.strike, T, r, q, vol)


def _leg_vol(leg: Leg, mkt: MarketInputs) -> float:
    if np.isfinite(leg.vol):
        return leg.vol
    K = leg.barrier if leg.kind == "dip_put" else leg.strike
    if leg.kind == "stock" or not np.isfinite(K):
        return mkt.flat_vol
    return mkt.vol(K, max(leg.T, MIN_T))


def reprice_legs(legs: list[Leg], mkt: MarketInputs, spot_shock: float, vol_shift: float, days_forward: float = 0.0) -> float:
    """Mark-to-market value (local) of legs after a spot (relative) and vol (decimal) shock."""
    S = mkt.spot * (1.0 + spot_shock)
    value = 0.0
    for leg in legs:
        T = max(leg.T - days_forward / 365.0, 0.0)
        vol = max(MIN_VOL, _leg_vol(leg, mkt) + vol_shift)
        value += leg.side * leg.units * _unit_value(leg, S, T, mkt.r, mkt.q, vol)
    return value


def leg_risk(leg: Leg, mkt: MarketInputs) -> dict:
    """Value, delta (units of underlying) and vega (per vol pt), local currency, signed by side."""
    vol = _leg_vol(leg, mkt)
    S, T = mkt.spot, max(leg.T, 0.0)
    if leg.kind == "stock":
        return {"value": leg.side * leg.units * S, "delta_units": leg.side * leg.units, "vega": 0.0}
    if leg.kind in ("call", "put"):
        g = bs_greeks(leg.kind, S, leg.strike, T, mkt.r, mkt.q, vol)
        price = bs_price(leg.kind, S, leg.strike, T, mkt.r, mkt.q, vol)
        return {"value": leg.side * leg.units * price, "delta_units": leg.side * leg.units * g["delta"],
                "vega": leg.side * leg.units * g["vega"]}
    h = S * 0.01
    base = _unit_value(leg, S, T, mkt.r, mkt.q, vol)
    d = (_unit_value(leg, S + h, T, mkt.r, mkt.q, vol) - _unit_value(leg, S - h, T, mkt.r, mkt.q, vol)) / (2 * h)
    v = (_unit_value(leg, S, T, mkt.r, mkt.q, vol + 0.01) - base)
    return {"value": leg.side * leg.units * base, "delta_units": leg.side * leg.units * d, "vega": leg.side * leg.units * v}
