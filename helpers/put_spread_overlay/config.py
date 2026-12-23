"""Strategy configuration, validation and persistence.

Configurations are plain dataclasses. ``from_dict`` rejects unknown keys and
``validate`` returns every violation; nothing is silently corrected.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from typing import Any

from .. import runtime

SIZING_BASES = ("portfolio_nav", "gross_equity_exposure", "beta_adjusted_equity_exposure")
ENTRY_STRUCTURES = ("long_put", "put_spread")
NOTIONAL_OFFSET_METHODS = ("premium_adjusted", "none")
COST_MODES = ("conservative", "research")
RATE_SOURCES = ("bloomberg", "fixed")
END_OF_BACKTEST_MODES = ("mark_to_market", "liquidate")
RECOVERY_TARGET_MODES = ("fixed", "time_decay")
RECOVERY_EXECUTION_POLICIES = ("optimization_only", "minimum_recovery_hurdle")
STRUCTURAL_FREQUENCIES = ("daily",)
CONFIG_VERSION = "1.1"


class ConfigValidationError(ValueError):
    """Raised when a strategy configuration is invalid."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("Invalid overlay configuration:\n- " + "\n- ".join(self.errors))


@dataclass
class Regime:
    min_vix: float
    minimum_strike_discount: float


@dataclass
class AccumulationConfig:
    frequency: str = "monthly"
    long_put_moneyness: float = 0.90
    maturity_months: int = 6
    vix_timing_enabled: bool = True
    max_entry_vix: float = 16.0
    minimum_effective_coverage: float = 0.15
    maximum_effective_coverage: float = 0.50
    sizing_basis: str = "portfolio_nav"
    # V1.1: True = minimum coverage is restored daily regardless of VIX / monthly limits
    # (structural replenishment). False reproduces V1 (minimum coverage subject to the VIX gate).
    minimum_coverage_override: bool = True
    structural_replenishment_frequency: str = "daily"
    # Structural deficits below this fraction of the sizing basis are tolerated (no dust trades
    # from NAV/FX drift); they are classified as ROUNDING undercoverage.
    structural_minimum_trade_coverage: float = 0.005
    # Benchmark support: "put_spread" sells the short leg in the same execution.
    entry_structure: str = "long_put"
    simultaneous_short_discount: float = 0.15


@dataclass
class PremiumRecoveryTargetConfig:
    """Required short premium as a fraction of the original all-in long premium.

    time_decay: target = minimum + (initial - minimum) * remaining_fraction ** decay_exponent,
    remaining_fraction = (expiry - valuation) / (expiry - entry) in calendar days, clipped to [0, 1].
    """

    mode: str = "time_decay"
    initial_recovery: float = 1.0
    minimum_recovery: float = 0.20
    decay_exponent: float = 1.0


@dataclass
class MonetizationConfig:
    enabled: bool = True
    regimes: list[Regime] = field(
        default_factory=lambda: [
            Regime(25.0, 0.15),
            Regime(30.0, 0.175),
            Regime(35.0, 0.20),
        ]
    )
    optimize_short_strike: bool = True
    minimum_allowed_strike_discount: float = 0.10
    premium_recovery_target: PremiumRecoveryTargetConfig = field(default_factory=PremiumRecoveryTargetConfig)
    recovery_execution_policy: str = "optimization_only"
    premium_recovery_offset_cap: float = 1.0
    short_quantity_ratio: float = 1.0
    minimum_remaining_maturity_days: int | None = None
    strike_grid_step_points: float = 5.0
    minimum_long_holding_period_trading_days: int = 20
    require_new_vix_regime_event_after_entry: bool = False


@dataclass
class ExitConfig:
    hold_until_maturity: bool = True
    early_exit_enabled: bool = True
    early_exit_spread_value_ratio: float = 0.90


@dataclass
class RiskLimitsConfig:
    maximum_gross_long_coverage: float | None = 1.50
    maximum_rolling_12m_premium_expenditure: float | None = None


@dataclass
class InventoryConfig:
    # "premium_adjusted": EffectiveNotional = Long - Short x CappedRecovery (V1 rule).
    # "none": spreads count at gross long notional (benchmark only).
    notional_offset_method: str = "premium_adjusted"


@dataclass
class CashManagementConfig:
    policy: str = "cash_accumulation"
    currency_policy: str = "portfolio_base_currency"
    accrue_positive_cash_interest: bool = True
    accrue_negative_cash_funding: bool = True
    rate_source: str = "bloomberg"
    fixed_annual_rate: float = 0.0
    deposit_spread: float = 0.0
    funding_spread: float = 0.01
    day_count_basis: int = 360


@dataclass
class ExecutionConfig:
    signal_frequency: str = "daily"
    execution_lag_trading_days: int = 1
    allow_fractional_contracts: bool = True
    cost_mode: str = "conservative"
    half_spread_pct_of_mid: float = 0.02
    min_half_spread_points: float = 0.05
    commission_per_contract_usd: float = 0.0
    fx_conversion_cost_bps: float = 0.0


@dataclass
class PricingConfig:
    engine: str = "historical_volatility_surface"
    allow_uncontrolled_extrapolation: bool = False
    controlled_extrapolation_moneyness_band: float = 0.05
    allow_controlled_extrapolation_for_trading: bool = False
    max_stale_trading_days: int = 3
    max_stale_mark_trading_days: int = 5
    itm_vol_sensitivity_tolerance: float = 0.02
    min_vol: float = 0.01
    max_vol: float = 3.0


@dataclass
class AnalysisConfig:
    scenario_shocks: list[float] = field(
        default_factory=lambda: [-0.05, -0.10, -0.15, -0.20, -0.30, -0.40, -0.50]
    )
    scenario_vol_shift_points: float = 0.0
    scenario_frequency: str = "monthly"
    beta_window_days: int = 252
    beta_min_observations: int = 126
    end_of_backtest: str = "mark_to_market"


@dataclass
class StrategyConfig:
    name: str = "dynamic_put_spread_overlay"
    config_version: str = CONFIG_VERSION
    enabled: bool = False
    underlying: str = "SPX Index"
    signal_index: str = "VIX Index"
    contract_multiplier: float = 100.0
    accumulation: AccumulationConfig = field(default_factory=AccumulationConfig)
    monetization: MonetizationConfig = field(default_factory=MonetizationConfig)
    exit: ExitConfig = field(default_factory=ExitConfig)
    risk_limits: RiskLimitsConfig = field(default_factory=RiskLimitsConfig)
    inventory: InventoryConfig = field(default_factory=InventoryConfig)
    cash_management: CashManagementConfig = field(default_factory=CashManagementConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"strategy": asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "StrategyConfig":
        if "strategy" in data and isinstance(data["strategy"], dict):
            data = data["strategy"]
        return _build(cls, _migrate(data), "strategy")

    @classmethod
    def legacy_v1(cls, **kwargs) -> "StrategyConfig":
        """V1.1 schema configured to reproduce V1 behaviour exactly."""
        cfg = cls(**kwargs)
        _apply_legacy(cfg)
        return cfg

    def copy(self) -> "StrategyConfig":
        return copy.deepcopy(self)

    def with_updates(self, updates: dict[str, Any]) -> "StrategyConfig":
        """Return a copy with dotted-path updates, e.g. {"exit.early_exit_enabled": False}."""
        new = self.copy()
        for path, value in updates.items():
            set_path(new, path, value)
        return new

    def validate(self) -> list[str]:
        return validate_config(self)

    def validated(self) -> "StrategyConfig":
        errors = self.validate()
        if errors:
            raise ConfigValidationError(errors)
        return self

    def monthly_target_fraction(self) -> float:
        a = self.accumulation
        return a.maximum_effective_coverage / a.maturity_months


_LEGACY_V1_VALUES = {
    "accumulation.minimum_coverage_override": False,
    "monetization.minimum_long_holding_period_trading_days": 0,
    "monetization.require_new_vix_regime_event_after_entry": False,
    "monetization.recovery_execution_policy": "optimization_only",
    "monetization.premium_recovery_target.mode": "fixed",
    "monetization.premium_recovery_target.initial_recovery": 1.0,
}


def _apply_legacy(cfg: "StrategyConfig") -> None:
    for path, value in _LEGACY_V1_VALUES.items():
        set_path(cfg, path, value)


def _migrate(data: Any) -> Any:
    """Map V1 dictionaries (no ``config_version``) onto the V1.1 schema.

    A V1 dictionary is recognised by the absence of ``config_version``. Missing V1.1 keys are
    filled with the legacy values that reproduce V1, and the V1 key
    ``monetization.target_premium_recovery`` becomes a fixed recovery target.
    """
    if not isinstance(data, dict):
        return data
    d = copy.deepcopy(data)
    mon = d.get("monetization")
    if isinstance(mon, dict) and "target_premium_recovery" in mon:
        if "premium_recovery_target" in mon:
            raise ConfigValidationError([
                "monetization: specify either the legacy 'target_premium_recovery' or "
                "'premium_recovery_target', not both"])
        mon["premium_recovery_target"] = {"mode": "fixed", "initial_recovery": mon.pop("target_premium_recovery")}
    if "config_version" in d:
        return d
    d["config_version"] = CONFIG_VERSION
    for path, value in _LEGACY_V1_VALUES.items():
        node = d
        parts = path.split(".")
        for p in parts[:-1]:
            nxt = node.get(p)
            if nxt is None:
                nxt = node[p] = {}
            if not isinstance(nxt, dict):
                node = None
                break
            node = nxt
        if node is not None and parts[-1] not in node:
            node[parts[-1]] = value
    return d


def _build(cls, data: Any, path: str):
    if not isinstance(data, dict):
        raise ConfigValidationError([f"{path}: expected a mapping, got {type(data).__name__}"])
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ConfigValidationError([f"{path}: unknown key(s) {unknown}"])
    kwargs = {}
    defaults = None if cls is Regime else cls()
    for name, f in known.items():
        if name not in data:
            continue
        value = data[name]
        default_value = getattr(defaults, name, None)
        if is_dataclass(default_value):
            kwargs[name] = _build(type(default_value), value, f"{path}.{name}")
        elif name == "regimes":
            if not isinstance(value, list):
                raise ConfigValidationError([f"{path}.regimes: expected a list"])
            kwargs[name] = [
                r if isinstance(r, Regime) else _build(Regime, r, f"{path}.regimes[{i}]")
                for i, r in enumerate(value)
            ]
        else:
            kwargs[name] = value
    if cls is Regime:
        missing = [n for n in known if n not in data]
        if missing:
            raise ConfigValidationError([f"{path}: missing key(s) {missing}"])
    return cls(**kwargs)


def set_path(obj, path: str, value) -> None:
    if path.endswith("monetization.target_premium_recovery"):  # V1 alias -> fixed recovery target
        set_path(obj, path.replace("target_premium_recovery", "premium_recovery_target.mode"), "fixed")
        path = path.replace("target_premium_recovery", "premium_recovery_target.initial_recovery")
    parts = path.split(".")
    target = obj
    for p in parts[:-1]:
        if not hasattr(target, p):
            raise ConfigValidationError([f"Unknown configuration path '{path}'"])
        target = getattr(target, p)
    if not hasattr(target, parts[-1]):
        raise ConfigValidationError([f"Unknown configuration path '{path}'"])
    if parts[-1] == "regimes":
        value = [r if isinstance(r, Regime) else Regime(**r) for r in value]
    setattr(target, parts[-1], value)


def get_path(obj, path: str):
    target = obj
    for p in path.split("."):
        target = getattr(target, p)
    return target


# ----------------------------------------------------------------------
def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_config(cfg: StrategyConfig) -> list[str]:
    e: list[str] = []
    a, m, x, r = cfg.accumulation, cfg.monetization, cfg.exit, cfg.risk_limits
    c, ex, p, an = cfg.cash_management, cfg.execution, cfg.pricing, cfg.analysis

    if not _num(cfg.contract_multiplier) or cfg.contract_multiplier <= 0:
        e.append("contract_multiplier must be a positive number")
    if not str(cfg.underlying).strip():
        e.append("underlying must be set")

    # --- accumulation
    if a.frequency != "monthly":
        e.append("accumulation.frequency: only 'monthly' is supported in V1")
    if not _num(a.long_put_moneyness) or not (0 < a.long_put_moneyness < 1):
        e.append("accumulation.long_put_moneyness must be strictly between 0 and 1")
    if not isinstance(a.maturity_months, int) or isinstance(a.maturity_months, bool) or not (1 <= a.maturity_months <= 12):
        e.append("accumulation.maturity_months must be an integer between 1 and 12")
    if not _num(a.max_entry_vix) or a.max_entry_vix <= 0:
        e.append("accumulation.max_entry_vix must be positive")
    for nm in ("minimum_effective_coverage", "maximum_effective_coverage"):
        v = getattr(a, nm)
        if not _num(v) or v < 0:
            e.append(f"accumulation.{nm} must be a non-negative number")
    if _num(a.minimum_effective_coverage) and _num(a.maximum_effective_coverage):
        if a.minimum_effective_coverage > a.maximum_effective_coverage:
            e.append("accumulation.minimum_effective_coverage must be <= maximum_effective_coverage")
        if a.maximum_effective_coverage <= 0:
            e.append("accumulation.maximum_effective_coverage must be positive")
    if a.sizing_basis not in SIZING_BASES:
        e.append(f"accumulation.sizing_basis must be one of {SIZING_BASES}")
    if not isinstance(a.minimum_coverage_override, bool):
        e.append("accumulation.minimum_coverage_override must be true or false")
    if a.structural_replenishment_frequency not in STRUCTURAL_FREQUENCIES:
        e.append(f"accumulation.structural_replenishment_frequency must be one of {STRUCTURAL_FREQUENCIES}")
    if not _num(a.structural_minimum_trade_coverage) or not (0 <= a.structural_minimum_trade_coverage < 0.05):
        e.append("accumulation.structural_minimum_trade_coverage must be within [0, 5%)")
    if a.entry_structure not in ENTRY_STRUCTURES:
        e.append(f"accumulation.entry_structure must be one of {ENTRY_STRUCTURES}")
    if a.entry_structure == "put_spread":
        if not _num(a.simultaneous_short_discount) or not (0 < a.simultaneous_short_discount < 1):
            e.append("accumulation.simultaneous_short_discount must be strictly between 0 and 1")
        if m.enabled:
            e.append("monetization must be disabled when accumulation.entry_structure is 'put_spread'")

    # --- monetization
    if m.enabled:
        if not m.regimes:
            e.append("monetization.regimes must contain at least one regime when monetization is enabled")
        prev_vix, prev_disc = None, None
        for i, reg in enumerate(m.regimes):
            if not _num(reg.min_vix) or reg.min_vix <= 0:
                e.append(f"monetization.regimes[{i}].min_vix must be positive")
            if not _num(reg.minimum_strike_discount):
                e.append(f"monetization.regimes[{i}].minimum_strike_discount must be a number")
            else:
                if reg.minimum_strike_discount < m.minimum_allowed_strike_discount - 1e-12:
                    e.append(
                        f"monetization.regimes[{i}].minimum_strike_discount must be >= "
                        f"minimum_allowed_strike_discount ({m.minimum_allowed_strike_discount:.2%})"
                    )
                if reg.minimum_strike_discount >= 1:
                    e.append(f"monetization.regimes[{i}].minimum_strike_discount must be < 100%")
            if prev_vix is not None and _num(reg.min_vix) and reg.min_vix <= prev_vix:
                e.append("monetization.regimes min_vix thresholds must be strictly increasing")
            if prev_disc is not None and _num(reg.minimum_strike_discount) and reg.minimum_strike_discount < prev_disc:
                e.append("monetization.regimes strike discounts must be non-decreasing across increasing VIX regimes")
            prev_vix = reg.min_vix if _num(reg.min_vix) else prev_vix
            prev_disc = reg.minimum_strike_discount if _num(reg.minimum_strike_discount) else prev_disc
        if a.vix_timing_enabled and m.regimes and _num(m.regimes[0].min_vix) and _num(a.max_entry_vix):
            if not a.max_entry_vix < m.regimes[0].min_vix:
                e.append("accumulation.max_entry_vix must be strictly below the first monetization VIX threshold")
    if not _num(m.minimum_allowed_strike_discount) or m.minimum_allowed_strike_discount < 0.10:
        e.append("monetization.minimum_allowed_strike_discount must be >= 10%")
    rt = m.premium_recovery_target
    if rt.mode not in RECOVERY_TARGET_MODES:
        e.append(f"monetization.premium_recovery_target.mode must be one of {RECOVERY_TARGET_MODES}")
    if not _num(rt.initial_recovery) or rt.initial_recovery <= 0:
        e.append("monetization.premium_recovery_target.initial_recovery must be positive")
    if not _num(rt.minimum_recovery) or rt.minimum_recovery < 0:
        e.append("monetization.premium_recovery_target.minimum_recovery must be >= 0")
    elif _num(rt.initial_recovery) and rt.minimum_recovery > rt.initial_recovery:
        e.append("monetization.premium_recovery_target.minimum_recovery must be <= initial_recovery")
    if not _num(rt.decay_exponent) or rt.decay_exponent < 0:
        e.append("monetization.premium_recovery_target.decay_exponent must be a finite number >= 0")
    if m.recovery_execution_policy not in RECOVERY_EXECUTION_POLICIES:
        e.append(f"monetization.recovery_execution_policy must be one of {RECOVERY_EXECUTION_POLICIES}")
    hp = m.minimum_long_holding_period_trading_days
    if not isinstance(hp, int) or isinstance(hp, bool) or hp < 0:
        e.append("monetization.minimum_long_holding_period_trading_days must be an integer >= 0")
    if not isinstance(m.require_new_vix_regime_event_after_entry, bool):
        e.append("monetization.require_new_vix_regime_event_after_entry must be true or false")
    if not _num(m.premium_recovery_offset_cap) or not (0 < m.premium_recovery_offset_cap <= 1):
        e.append("monetization.premium_recovery_offset_cap must be in (0, 1]")
    if m.short_quantity_ratio != 1.0:
        e.append("monetization.short_quantity_ratio must equal 1.0 (100%) in V1")
    if m.minimum_remaining_maturity_days is not None and (
        not isinstance(m.minimum_remaining_maturity_days, int) or m.minimum_remaining_maturity_days < 0
    ):
        e.append("monetization.minimum_remaining_maturity_days must be null or a non-negative integer")
    if not _num(m.strike_grid_step_points) or m.strike_grid_step_points <= 0:
        e.append("monetization.strike_grid_step_points must be positive")

    # --- exit
    if not x.hold_until_maturity:
        e.append("exit.hold_until_maturity must be true: maturity settlement is mandatory in V1")
    if not _num(x.early_exit_spread_value_ratio) or not (0 < x.early_exit_spread_value_ratio <= 1):
        e.append("exit.early_exit_spread_value_ratio must be in (0, 1]")

    # --- risk limits
    if r.maximum_gross_long_coverage is not None and (
        not _num(r.maximum_gross_long_coverage) or r.maximum_gross_long_coverage <= 0
    ):
        e.append("risk_limits.maximum_gross_long_coverage must be positive when enabled")
    if r.maximum_rolling_12m_premium_expenditure is not None and (
        not _num(r.maximum_rolling_12m_premium_expenditure) or r.maximum_rolling_12m_premium_expenditure <= 0
    ):
        e.append("risk_limits.maximum_rolling_12m_premium_expenditure must be positive when enabled")

    if cfg.inventory.notional_offset_method not in NOTIONAL_OFFSET_METHODS:
        e.append(f"inventory.notional_offset_method must be one of {NOTIONAL_OFFSET_METHODS}")

    # --- cash
    if c.policy != "cash_accumulation":
        e.append("cash_management.policy: only 'cash_accumulation' is supported in V1")
    if c.currency_policy != "portfolio_base_currency":
        e.append("cash_management.currency_policy: only 'portfolio_base_currency' is supported in V1")
    if c.rate_source not in RATE_SOURCES:
        e.append(f"cash_management.rate_source must be one of {RATE_SOURCES}")
    for nm in ("fixed_annual_rate", "deposit_spread", "funding_spread"):
        if not _num(getattr(c, nm)):
            e.append(f"cash_management.{nm} must be a number")
    if c.day_count_basis not in (360, 365):
        e.append("cash_management.day_count_basis must be 360 or 365")

    # --- execution
    if ex.signal_frequency != "daily":
        e.append("execution.signal_frequency: only 'daily' is supported in V1")
    if not isinstance(ex.execution_lag_trading_days, int) or ex.execution_lag_trading_days < 1:
        e.append("execution.execution_lag_trading_days must be an integer >= 1 for close-based signals")
    if ex.cost_mode not in COST_MODES:
        e.append(f"execution.cost_mode must be one of {COST_MODES}")
    for nm in ("half_spread_pct_of_mid", "min_half_spread_points", "commission_per_contract_usd", "fx_conversion_cost_bps"):
        v = getattr(ex, nm)
        if not _num(v) or v < 0:
            e.append(f"execution.{nm} must be a non-negative number")

    # --- pricing
    if p.engine != "historical_volatility_surface":
        e.append("pricing.engine: only 'historical_volatility_surface' is implemented in V1")
    if p.allow_uncontrolled_extrapolation:
        e.append("pricing.allow_uncontrolled_extrapolation must be false: uncontrolled deep-OTM extrapolation is prohibited")
    if not _num(p.controlled_extrapolation_moneyness_band) or not (0 <= p.controlled_extrapolation_moneyness_band <= 0.10):
        e.append("pricing.controlled_extrapolation_moneyness_band must be within [0, 0.10]")
    for nm in ("max_stale_trading_days", "max_stale_mark_trading_days"):
        v = getattr(p, nm)
        if not isinstance(v, int) or v < 0:
            e.append(f"pricing.{nm} must be a non-negative integer")
    if not (_num(p.min_vol) and _num(p.max_vol) and 0 < p.min_vol < p.max_vol):
        e.append("pricing.min_vol/max_vol must satisfy 0 < min_vol < max_vol")
    if not (_num(p.itm_vol_sensitivity_tolerance) and 0 <= p.itm_vol_sensitivity_tolerance <= 0.10):
        e.append("pricing.itm_vol_sensitivity_tolerance must be within [0, 0.10]")

    # --- analysis
    if not an.scenario_shocks or any((not _num(s)) or s <= -1 or s >= 0 for s in an.scenario_shocks):
        e.append("analysis.scenario_shocks must be a non-empty list of negative shocks greater than -100%")
    if an.scenario_frequency not in ("daily", "weekly", "monthly"):
        e.append("analysis.scenario_frequency must be daily, weekly or monthly")
    if an.end_of_backtest not in END_OF_BACKTEST_MODES:
        e.append(f"analysis.end_of_backtest must be one of {END_OF_BACKTEST_MODES}")
    if not isinstance(an.beta_window_days, int) or an.beta_window_days < 20:
        e.append("analysis.beta_window_days must be an integer >= 20")
    if not isinstance(an.beta_min_observations, int) or not (10 <= an.beta_min_observations <= an.beta_window_days if isinstance(an.beta_window_days, int) else True):
        e.append("analysis.beta_min_observations must be an integer between 10 and beta_window_days")
    return e


# ----------------------------------------------------------------------
# Named configuration persistence (local, git-ignored like other db/ state)
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_DIR = os.path.join(_BASE_DIR, "db", "put_spread_overlay_configs")
_NAME_RE = re.compile(r"^[A-Za-z0-9 _\-.]{1,64}$")


def _config_path(name: str, directory: str | None) -> str:
    if not _NAME_RE.match(name or "") or name.strip(" .") != name.strip():
        raise ValueError("Configuration names may contain letters, digits, space, '_', '-', '.' (max 64)")
    return os.path.join(directory or runtime.user_path("overlay_configs", CONFIG_DIR), f"{name.strip()}.json")


def save_named_config(cfg: StrategyConfig, name: str, directory: str | None = None) -> str:
    cfg.validated()
    path = _config_path(name, directory)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg.to_dict(), fh, indent=2)
    return path


def load_named_config(name: str, directory: str | None = None) -> StrategyConfig:
    with open(_config_path(name, directory), encoding="utf-8") as fh:
        return StrategyConfig.from_dict(json.load(fh))


def list_named_configs(directory: str | None = None) -> list[str]:
    d = directory or runtime.user_path("overlay_configs", CONFIG_DIR)
    if not os.path.isdir(d):
        return []
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


def delete_named_config(name: str, directory: str | None = None) -> None:
    path = _config_path(name, directory)
    if os.path.exists(path):
        os.remove(path)
