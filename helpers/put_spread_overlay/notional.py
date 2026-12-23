"""Pure functions: strike notionals, effective inventory, sizing and short-strike optimisation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .vol_surface import RELIABLE_FOR_OPTIMIZATION


def strike_notional(quantity: float, multiplier: float, strike: float, fx: float = 1.0) -> float:
    """Quantity x multiplier x strike, converted with ``fx`` (base units per USD)."""
    return float(quantity) * float(multiplier) * float(strike) * float(fx)


def capped_recovery(ratio: float | None, cap: float = 1.0) -> float:
    if ratio is None or not np.isfinite(ratio):
        return 0.0
    return float(min(max(ratio, 0.0), cap))


def effective_notional(long_notional: float, short_notional: float, recovery_ratio: float | None,
                       cap: float = 1.0, method: str = "premium_adjusted") -> float:
    """EffectiveNotional = LongStrikeNotional - ShortStrikeNotional x min(PremiumRecoveryRatio, cap)."""
    if method == "none":
        return float(long_notional)
    return float(long_notional - short_notional * capped_recovery(recovery_ratio, cap))


@dataclass
class AccumulationTarget:
    monthly_target: float
    minimum_target: float
    maximum_target: float
    minimum_deficit: float
    available_capacity: float
    target_purchase: float


def accumulation_target(sizing_basis: float, total_effective: float, min_cov: float, max_cov: float,
                        maturity_months: int) -> AccumulationTarget:
    monthly = max_cov * sizing_basis / maturity_months
    mn = min_cov * sizing_basis
    mx = max_cov * sizing_basis
    deficit = max(0.0, mn - total_effective)
    capacity = max(0.0, mx - total_effective)
    target = max(0.0, min(capacity, max(monthly, deficit)))
    return AccumulationTarget(monthly, mn, mx, deficit, capacity, target)


@dataclass
class StructuralSizing:
    """V1.1 split of a long put purchase into structural and opportunistic components."""

    minimum_target: float
    maximum_target: float
    monthly_target: float
    structural: float
    opportunistic: float

    @property
    def total(self) -> float:
        return self.structural + self.opportunistic


def structural_opportunistic_target(sizing_basis: float, effective: float, min_cov: float, max_cov: float,
                                    maturity_months: int, monthly_eligible: bool) -> StructuralSizing:
    """structural = max(0, min_target - eff);
    opportunistic = max(0, min(max_target - eff - structural, monthly_target - structural)) if eligible.

    ``monthly_eligible`` must already include the VIX entry condition and the unused-month rule.
    The total equals the V1 ``accumulation_target`` whenever the purchase is monthly eligible.
    """
    mn, mx = min_cov * sizing_basis, max_cov * sizing_basis
    monthly = mx / maturity_months
    structural = max(0.0, mn - effective)
    opp = max(0.0, min(mx - effective - structural, monthly - structural)) if monthly_eligible else 0.0
    return StructuralSizing(mn, mx, monthly, structural, opp)


def purchase_category(structural: float, opportunistic: float, eps: float = 1e-9) -> str | None:
    if structural > eps and opportunistic > eps:
        return "COMBINED_ACCUMULATION"
    if structural > eps:
        return "STRUCTURAL_REPLENISHMENT"
    if opportunistic > eps:
        return "OPPORTUNISTIC_MONTHLY_ACCUMULATION"
    return None


def remaining_life_fraction(entry_date, expiry_date, valuation_date) -> float:
    """(expiry - valuation) / (expiry - entry) in calendar days, clipped to [0, 1]."""
    e, x, v = pd.Timestamp(entry_date), pd.Timestamp(expiry_date), pd.Timestamp(valuation_date)
    life = (x - e).days
    if life <= 0:
        return 0.0
    return float(min(max((x - v).days / life, 0.0), 1.0))


def recovery_target(cfg, entry_date, expiry_date, valuation_date) -> float:
    """Dynamic premium recovery target (``cfg`` is a PremiumRecoveryTargetConfig).

    fixed mode or exponent 0 -> initial; at/after expiry (exponent > 0) -> minimum.
    """
    if cfg.mode == "fixed" or cfg.decay_exponent == 0:
        return float(cfg.initial_recovery)
    f = remaining_life_fraction(entry_date, expiry_date, valuation_date)
    if f <= 0.0:
        return float(cfg.minimum_recovery)
    return float(cfg.minimum_recovery + (cfg.initial_recovery - cfg.minimum_recovery) * f ** cfg.decay_exponent)


def contracts_for_notional(target_notional_base: float, strike: float, multiplier: float, fx: float,
                           fractional: bool = True) -> float:
    q = target_notional_base / (strike * multiplier * fx)
    if not fractional:
        q = float(np.floor(q + 1e-9))
    return max(q, 0.0)


def select_regime(vix: float, regimes) -> tuple[int, object] | tuple[None, None]:
    """Highest regime with vix >= min_vix (regimes sorted by increasing min_vix)."""
    chosen = (None, None)
    if vix is None or not np.isfinite(vix):
        return chosen
    for i, r in enumerate(regimes):
        if vix >= r.min_vix:
            chosen = (i, r)
    return chosen


@dataclass
class StrikeOptimization:
    ok: bool
    strike: float | None
    net_premium: float | None
    recovery_ratio: float | None
    reason: str
    max_allowed_strike: float
    target_net_premium: float
    candidates_evaluated: int
    optimized: bool
    target_met: bool = False


def optimize_short_strike(max_allowed_strike: float, strikes, net_premiums, statuses, all_in_long_premium: float,
                          target_recovery: float = 1.0, optimize: bool = True,
                          reliable=RELIABLE_FOR_OPTIMIZATION, regime_strike_statuses=None,
                          require_target: bool = False) -> StrikeOptimization:
    """Select the short strike.

    ``strikes`` must be sorted in decreasing order and start at the regime's
    maximum permissible strike. ``net_premiums`` are per-unit premiums net of
    selling costs (bid minus commission). The lowest strike in the contiguous,
    reliably priced region whose net premium meets the target is selected; if
    the target is not achievable at the maximum strike, the maximum strike is
    sold (``optimization_only``) or nothing is sold (``require_target=True``,
    minimum-recovery hurdle). Invalid pricing at the maximum strike skips the
    trade (the strike is never moved up).

    ``regime_strike_statuses`` optionally widens the statuses accepted at the
    regime strike itself (controlled extrapolation when explicitly allowed).
    """
    strikes = np.asarray(strikes, dtype=float)
    prem = np.asarray(net_premiums, dtype=float)
    target = target_recovery * all_in_long_premium
    base = dict(max_allowed_strike=float(max_allowed_strike), target_net_premium=float(target))
    if len(strikes) == 0 or strikes[0] > max_allowed_strike + 1e-9:
        return StrikeOptimization(False, None, None, None, "no candidate strike at or below the regime maximum",
                                  candidates_evaluated=0, optimized=False, **base)
    if np.any(np.diff(strikes) >= 0):
        raise ValueError("candidate strikes must be strictly decreasing")
    if all_in_long_premium <= 0:
        return StrikeOptimization(False, None, None, None, "original all-in long premium is not positive",
                                  candidates_evaluated=0, optimized=False, **base)
    ok0 = statuses[0] in (regime_strike_statuses or reliable)
    if not ok0 or not np.isfinite(prem[0]):
        return StrikeOptimization(False, None, None, None, f"pricing at regime strike is {statuses[0]}",
                                  candidates_evaluated=1, optimized=False, **base)
    if prem[0] <= 0:
        return StrikeOptimization(False, None, None, None, "no positive net premium at regime strike",
                                  candidates_evaluated=1, optimized=False, **base)
    idx = 0
    n_eval = 1
    met0 = prem[0] >= target - 1e-12
    if require_target and not met0:
        return StrikeOptimization(False, None, float(prem[0]), float(prem[0] / all_in_long_premium),
                                  "HURDLE: recovery target not achievable at regime strike",
                                  candidates_evaluated=1, optimized=False, **base)
    if optimize and met0:
        for j in range(1, len(strikes)):
            n_eval += 1
            if statuses[j] not in reliable or not np.isfinite(prem[j]) or prem[j] < target - 1e-12:
                break
            idx = j
    k = float(strikes[idx])
    p = float(prem[idx])
    reason = ("optimized: lowest reliable strike meeting target recovery" if idx > 0 else
              ("target recovery met only at regime strike" if p >= target - 1e-12 else
               "target recovery not achievable: sold at regime strike"))
    return StrikeOptimization(True, k, p, p / all_in_long_premium, reason, candidates_evaluated=n_eval,
                              optimized=idx > 0, target_met=p >= target - 1e-12, **base)
