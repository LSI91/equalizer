"""Daily SPX implied volatility surface in forward log-moneyness coordinates.

Input grid (Bloomberg ``IVOL_MONEYNESS``): constant maturities T_j (days/365)
and spot moneyness levels m_i = K/S. For each date and tenor:

    K_i = m_i * S,   k_i = ln(K_i / F(T_j)),   w_ij = sigma_ij^2 * T_j

Smile: monotone PCHIP of total variance ``w`` in ``k`` per tenor.
Term structure: linear in total variance between bracketing tenors at fixed k.
Short end (tau < first tenor): constant implied vol at the same k
(``CONTROLLED_EXTRAPOLATION``). Wings: flat vol at the edge node for at most
``band`` of spot-moneyness beyond the grid (``CONTROLLED_EXTRAPOLATION``),
``INVALID`` beyond that. Nothing is extrapolated beyond the last tenor.

Deep in-the-money puts beyond the *upper* grid edge (+band) are returned as
``ITM_CANDIDATE`` with the flat top-node vol. The pricer accepts them as
``CONTROLLED_EXTRAPOLATION`` only when the price is intrinsic-dominated (vol
sensitivity below a tolerance), otherwise ``INVALID``. The deep OTM (low
strike) wing is never extrapolated beyond the band.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import ndtr

OBSERVED = "OBSERVED"
INTERPOLATED = "INTERPOLATED"
CONTROLLED_EXTRAPOLATION = "CONTROLLED_EXTRAPOLATION"
STALE_MARK = "STALE_MARK"
INVALID = "INVALID"
MISSING_DATA = "MISSING_DATA"
ITM_CANDIDATE = "ITM_CANDIDATE"  # internal: resolved by the pricer, never exposed

STATUS_RANK = {OBSERVED: 0, INTERPOLATED: 1, CONTROLLED_EXTRAPOLATION: 2, ITM_CANDIDATE: 2, STALE_MARK: 3, INVALID: 4, MISSING_DATA: 5}
RELIABLE_FOR_OPTIMIZATION = (OBSERVED, INTERPOLATED)
USABLE_FOR_MARKING = (OBSERVED, INTERPOLATED, CONTROLLED_EXTRAPOLATION)

MIN_POINTS_PER_SMILE = 4
CALENDAR_ARB_TOL = 1e-4  # total-variance decrease tolerated between tenors
BUTTERFLY_TOL = 1e-6  # relative tolerance on discrete convexity of put prices


_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _npdf(x):
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


class Pchip:
    """Monotone piecewise cubic Hermite interpolant (Fritsch-Carlson), evaluated inside [x0, xn] only."""

    def __init__(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("Pchip requires at least two strictly increasing nodes")
        h = np.diff(x)
        delta = np.diff(y) / h
        d = np.zeros_like(y)
        if len(x) == 2:
            d[:] = delta[0]
        else:
            w1 = 2 * h[1:] + h[:-1]
            w2 = h[1:] + 2 * h[:-1]
            same = (delta[:-1] * delta[1:]) > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                hm = (w1 + w2) / (w1 / delta[:-1] + w2 / delta[1:])
            d[1:-1] = np.where(same, hm, 0.0)
            d[0] = self._edge(h[0], h[1], delta[0], delta[1])
            d[-1] = self._edge(h[-1], h[-2], delta[-1], delta[-2])
        self.x, self.y, self.d, self.h = x, y, d, h

    @staticmethod
    def _edge(h0, h1, m0, m1):
        d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if np.sign(d) != np.sign(m0):
            return 0.0
        if np.sign(m0) != np.sign(m1) and abs(d) > abs(3 * m0):
            return 3 * m0
        return d

    def __call__(self, xq):
        xq = np.asarray(xq, dtype=float)
        i = np.clip(np.searchsorted(self.x, xq, side="right") - 1, 0, len(self.x) - 2)
        h = self.h[i]
        t = (xq - self.x[i]) / h
        t2, t3 = t * t, t * t * t
        out = ((2 * t3 - 3 * t2 + 1) * self.y[i] + (t3 - 2 * t2 + t) * h * self.d[i]
               + (-2 * t3 + 3 * t2) * self.y[i + 1] + (t3 - t2) * h * self.d[i + 1])
        return np.where((xq < self.x[0] - 1e-12) | (xq > self.x[-1] + 1e-12), np.nan, out)

def worst_status(*statuses: str) -> str:
    return max(statuses, key=lambda s: STATUS_RANK.get(s, 99))


@dataclass
class Smile:
    T: float
    forward: float
    m_nodes: np.ndarray  # spot moneyness nodes (sorted)
    k_nodes: np.ndarray
    w_nodes: np.ndarray
    interp: "Pchip"
    stale: bool = False

    def total_variance(self, k: np.ndarray, spot: float, band: float):
        """Return (w, status_code): 0=node, 1=interp, 2=controlled extrap, 3=deep ITM candidate, 4=invalid."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        m_eq = np.exp(k) * self.forward / spot  # query strike expressed as spot moneyness at this tenor
        lo, hi = self.m_nodes[0], self.m_nodes[-1]
        w = np.empty_like(k)
        code = np.ones(k.shape, dtype=int)
        inside = (m_eq >= lo - 1e-12) & (m_eq <= hi + 1e-12)
        w[inside] = self.interp(np.clip(k[inside], self.k_nodes[0], self.k_nodes[-1]))
        on_node = inside & np.any(np.abs(m_eq[:, None] - self.m_nodes[None, :]) < 1e-9, axis=1)
        code[on_node] = 0
        low_ok = (m_eq < lo) & (m_eq >= lo - band - 1e-12)
        high_ok = (m_eq > hi) & (m_eq <= hi + band + 1e-12)
        w[low_ok] = self.w_nodes[0]  # flat vol at fixed T == flat total variance
        w[high_ok] = self.w_nodes[-1]
        code[low_ok | high_ok] = 2
        itm = m_eq > hi + band + 1e-12
        w[itm] = self.w_nodes[-1]
        code[itm] = 3
        bad = ~(inside | low_ok | high_ok | itm)
        w[bad] = np.nan
        code[bad] = 4
        return w, code


@dataclass
class VolSurface:
    date: object
    spot: float
    smiles: list[Smile]
    rate_tenors: np.ndarray
    rate_values: np.ndarray  # continuous-compounding decimals
    band: float
    min_vol: float
    max_vol: float
    warnings: list[str] = field(default_factory=list)
    status: str = INTERPOLATED  # MISSING_DATA when the surface could not be built

    # --- term structure helpers --------------------------------------------
    @property
    def tenors(self) -> np.ndarray:
        return np.array([s.T for s in self.smiles])

    def rate(self, tau: float) -> float:
        if len(self.rate_tenors) == 0:
            return float("nan")
        return float(np.interp(tau, self.rate_tenors, self.rate_values))

    def discount_factor(self, tau: float) -> float:
        return float(np.exp(-self.rate(tau) * max(tau, 0.0)))

    def forward(self, tau: float) -> float:
        """F(tau) = S exp(c(tau) tau), carry c linear between Bloomberg implied-forward tenors, flat outside."""
        if not self.smiles:
            return float("nan")
        Ts = self.tenors
        carry = np.array([np.log(s.forward / self.spot) / s.T for s in self.smiles])
        c = float(np.interp(tau, Ts, carry))
        return float(self.spot * np.exp(c * max(tau, 0.0)))

    # --- volatility query ----------------------------------------------------
    def implied_vol(self, strikes, tau: float):
        """Return (vol array, status array, forward)."""
        K = np.atleast_1d(np.asarray(strikes, dtype=float))
        n = K.shape[0]
        if self.status == MISSING_DATA or not self.smiles:
            return np.full(n, np.nan), np.array([MISSING_DATA] * n, dtype=object), float("nan")
        if tau <= 0:
            return np.full(n, np.nan), np.array([INVALID] * n, dtype=object), self.spot
        F = self.forward(tau)
        k = np.log(K / F)
        Ts = self.tenors
        stale = False
        if tau < Ts[0] - 1e-9:
            w0, code = self.smiles[0].total_variance(k, self.spot, self.band)
            vol = np.sqrt(w0 / Ts[0])
            code = np.where(code < 3, 2, code)
            stale = self.smiles[0].stale
        elif tau > Ts[-1] + 1e-9:
            return np.full(n, np.nan), np.array([INVALID] * n, dtype=object), F
        else:
            j = int(np.searchsorted(Ts, tau - 1e-9))
            if abs(Ts[j] - tau) < 0.5 / 365:
                w, code = self.smiles[j].total_variance(k, self.spot, self.band)
                vol = np.sqrt(w / Ts[j])
                stale = self.smiles[j].stale
            else:
                s1, s2 = self.smiles[j - 1], self.smiles[j]
                w1, c1 = s1.total_variance(k, self.spot, self.band)
                w2, c2 = s2.total_variance(k, self.spot, self.band)
                a = (tau - s1.T) / (s2.T - s1.T)
                w = (1 - a) * w1 + a * w2
                vol = np.sqrt(np.maximum(w, 0.0) / tau)
                code = np.maximum(np.maximum(c1, c2), 1)
                stale = s1.stale or s2.stale
        status = np.empty(n, dtype=object)
        for i in range(n):
            c = int(code[i])
            st = {0: OBSERVED, 1: INTERPOLATED, 2: CONTROLLED_EXTRAPOLATION, 3: ITM_CANDIDATE}.get(c, INVALID)
            v = vol[i]
            if st != INVALID and (not np.isfinite(v) or v < self.min_vol or v > self.max_vol):
                st = INVALID
            status[i] = st
        if stale:
            # stale inputs (within the allowed staleness) are flagged, never upgraded
            status = np.array([s if s in (INVALID, MISSING_DATA, ITM_CANDIDATE) else worst_status(s, INTERPOLATED) for s in status], dtype=object)
        return vol, status, F

    def reliable_spot_moneyness_floor(self, tau: float) -> float:
        """Lowest spot moneyness (K/S) priced as OBSERVED/INTERPOLATED at ``tau`` (nan if none)."""
        if not self.smiles:
            return float("nan")
        Ts = self.tenors
        if tau < Ts[0] - 1e-9 or tau > Ts[-1] + 1e-9:
            return float("nan")
        j = int(np.searchsorted(Ts, tau - 1e-9))
        used = [self.smiles[j]] if abs(Ts[j] - tau) < 0.5 / 365 else [self.smiles[j - 1], self.smiles[j]]
        F = self.forward(tau)
        floors = [s.m_nodes[0] * self.spot / s.forward * F / self.spot for s in used]  # K_min = m*S*F(tau)/F_T
        return float(max(floors))


def build_surface(date, spot, iv_rows: dict, iv_age_rows: dict | None, forwards: dict, rate_tenors, rate_values,
                  *, band: float = 0.05, min_vol: float = 0.01, max_vol: float = 3.0) -> VolSurface:
    """Construct the surface for one date.

    iv_rows: {tenor_days: {spot_moneyness (decimal): vol (decimal) or nan}}
    forwards: {tenor_days: forward level}
    """
    warnings: list[str] = []
    rt = np.asarray(rate_tenors, dtype=float)
    rv = np.asarray(rate_values, dtype=float)
    ok_r = np.isfinite(rv)
    rt, rv = rt[ok_r], rv[ok_r]
    if not np.isfinite(spot) or spot <= 0:
        return VolSurface(date, spot, [], rt, rv, band, min_vol, max_vol, ["invalid spot"], MISSING_DATA)
    if len(rt) == 0:
        return VolSurface(date, spot, [], rt, rv, band, min_vol, max_vol, ["missing discount rates"], MISSING_DATA)
    smiles = []
    for t_days in sorted(iv_rows):
        T = t_days / 365.0
        F = forwards.get(t_days, np.nan)
        if F is None or not np.isfinite(F) or F <= 0:
            warnings.append(f"{t_days}D: missing/invalid forward")
            continue
        if abs(np.log(F / spot)) > 0.25:
            warnings.append(f"{t_days}D: implausible forward {F:.2f} vs spot {spot:.2f}")
            continue
        row = iv_rows[t_days]
        m = np.array(sorted(row), dtype=float)
        v = np.array([row[x] for x in m], dtype=float)
        good = np.isfinite(v) & (v >= min_vol) & (v <= max_vol)
        if (~good & np.isfinite(v)).any():
            warnings.append(f"{t_days}D: {int((~good & np.isfinite(v)).sum())} vols outside [{min_vol}, {max_vol}] dropped")
        m, v = m[good], v[good]
        if len(m) < MIN_POINTS_PER_SMILE or not ((m <= 0.95).any() and (m >= 1.0).any()):
            if len(m):
                warnings.append(f"{t_days}D: insufficient smile points ({len(m)})")
            continue
        k = np.log(m * spot / F)
        w = v * v * T
        stale = False
        if iv_age_rows and t_days in iv_age_rows:
            ages = np.array([iv_age_rows[t_days].get(x, 0) for x in m], dtype=float)
            stale = bool(np.nanmax(ages) > 0) if len(ages) else False
        smiles.append(Smile(T, float(F), m, k, w, Pchip(k, w), stale))
    if not smiles:
        return VolSurface(date, spot, [], rt, rv, band, min_vol, max_vol, warnings + ["no valid smile"], MISSING_DATA)
    surf = VolSurface(date, float(spot), smiles, rt, rv, band, min_vol, max_vol, warnings, INTERPOLATED)
    _check_arbitrage(surf)
    return surf


def _check_arbitrage(surf: VolSurface) -> None:
    """Record calendar (total variance) and strike (monotonicity/convexity) violations as warnings."""
    sm = surf.smiles
    for a, b in zip(sm[:-1], sm[1:]):
        lo, hi = max(a.k_nodes[0], b.k_nodes[0]), min(a.k_nodes[-1], b.k_nodes[-1])
        if hi <= lo:
            continue
        kg = np.linspace(lo, hi, 25)
        d = b.interp(kg) - a.interp(kg)
        if np.nanmin(d) < -CALENDAR_ARB_TOL:
            surf.warnings.append(f"calendar arbitrage {round(a.T*365)}D→{round(b.T*365)}D (min Δw {np.nanmin(d):.5f})")
    for s in sm:
        K = np.exp(np.linspace(s.k_nodes[0], s.k_nodes[-1], 21)) * s.forward
        vol = np.sqrt(s.interp(np.log(K / s.forward)) / s.T)
        P = black76_put(s.forward, K, 1.0, vol, s.T)
        dP = np.diff(P)
        if (dP < -BUTTERFLY_TOL * s.forward).any():
            surf.warnings.append(f"{round(s.T*365)}D: put prices non-monotonic in strike")
        slopes = dP / np.diff(K)
        if (np.diff(slopes) < -1e-6).any():
            surf.warnings.append(f"{round(s.T*365)}D: strike convexity (butterfly) violation")


# ----------------------------------------------------------------------
def black76_put(F, K, DF, sigma, tau):
    """Black-76 European put on the forward: DF * [K N(-d2) - F N(-d1)]."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    tau = np.asarray(tau, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sqt = sigma * np.sqrt(tau)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * tau) / sqt
        d2 = d1 - sqt
        px = DF * (K * ndtr(-d2) - F * ndtr(-d1))
    intrinsic = DF * np.maximum(K - F, 0.0)
    return np.where((tau <= 0) | (sigma <= 0), intrinsic, px)


def black76_put_greeks(S, F, K, DF, sigma, tau):
    """Spot delta, spot gamma and vega (per 1.00 vol) of a Black-76 put with F = S exp(c tau)."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sqt = sigma * np.sqrt(tau)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * tau) / sqt
        fs = F / S
        delta = DF * (ndtr(d1) - 1.0) * fs
        gamma = DF * _npdf(d1) * fs * fs / (F * sqt)
        vega = DF * F * _npdf(d1) * np.sqrt(tau)
    bad = ~(np.isfinite(d1)) | (tau <= 0)
    return np.where(bad, 0.0, delta), np.where(bad, 0.0, gamma), np.where(bad, 0.0, vega)
