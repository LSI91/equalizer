"""Benchmark strategies as configuration transforms of the same engine."""

from __future__ import annotations

from typing import Callable

from .config import StrategyConfig, _apply_legacy
from .engine import BacktestResult, run_backtest


def _static_long(c: StrategyConfig) -> StrategyConfig:
    return c.with_updates({"accumulation.vix_timing_enabled": False, "monetization.enabled": False,
                           "exit.early_exit_enabled": False})


def _vix_timed_long(c: StrategyConfig) -> StrategyConfig:
    return c.with_updates({"monetization.enabled": False, "exit.early_exit_enabled": False})


def _fixed_strike(c: StrategyConfig) -> StrategyConfig:
    return c.with_updates({"monetization.optimize_short_strike": False})


def _no_early_exit(c: StrategyConfig) -> StrategyConfig:
    return c.with_updates({"exit.early_exit_enabled": False})


def _no_premium_adjustment(c: StrategyConfig) -> StrategyConfig:
    return c.with_updates({"inventory.notional_offset_method": "none"})


def _static_spread(c: StrategyConfig) -> StrategyConfig:
    first = c.monetization.regimes[0].minimum_strike_discount if c.monetization.regimes else 0.15
    return c.with_updates({"monetization.enabled": False, "accumulation.entry_structure": "put_spread",
                           "accumulation.simultaneous_short_discount": first,
                           "accumulation.vix_timing_enabled": False})


def _legacy_v1(c: StrategyConfig) -> StrategyConfig:
    """V1 rules on the configured parameters: VIX-gated minimum coverage, no holding period,
    no regime-event restriction, fixed 100% recovery target, optimisation-only policy."""
    new = c.copy()
    _apply_legacy(new)
    return new


BENCHMARKS: dict[str, tuple[str, Callable[[StrategyConfig], StrategyConfig] | None]] = {
    "1_unhedged": ("Original portfolio, no overlay", None),
    "2_static_monthly_puts": ("Monthly long puts, no VIX timing, no monetisation", _static_long),
    "3_vix_timed_puts": ("VIX-timed monthly long puts, no monetisation", _vix_timed_long),
    "4_fixed_strike_monetization": ("Dynamic strategy, short strike fixed at regime maximum", _fixed_strike),
    "5_optimized_dynamic": ("Dynamic strategy with optimised short strike (configured)", lambda c: c.copy()),
    "6_no_early_exit": ("Dynamic strategy without early exit", _no_early_exit),
    "7_no_premium_adjustment": ("Dynamic strategy, spreads counted at gross long notional", _no_premium_adjustment),
    "8_static_put_spreads": ("Monthly put spreads at entry (short at first-regime discount), no VIX timing", _static_spread),
    "9_legacy_v1": ("Dynamic strategy with V1 rules (VIX-gated minimum, fixed 100% recovery, no holding period)",
                    _legacy_v1),
}


def benchmark_configs(cfg: StrategyConfig, names: list[str] | None = None) -> dict[str, StrategyConfig | None]:
    out = {}
    for key, (_, fn) in BENCHMARKS.items():
        if names and key not in names:
            continue
        out[key] = None if fn is None else fn(cfg).validated()
    return out


def run_benchmarks(cfg: StrategyConfig, md, portfolio, names: list[str] | None = None, pricer=None,
                   progress=None) -> dict[str, BacktestResult | None]:
    """Run benchmarks sharing the same market data and pricer (surfaces cached across runs)."""
    if pricer is None:
        from .pricing import SurfacePricingEngine
        pricer = SurfacePricingEngine.from_config(cfg.pricing, md, cache_size=len(md.calendar) + 1)
    out = {}
    cfgs = benchmark_configs(cfg, names)
    for i, (key, c) in enumerate(cfgs.items()):
        if progress:
            progress(i, len(cfgs), key)
        out[key] = None if c is None else run_backtest(c, md, portfolio, pricer)
    return out
