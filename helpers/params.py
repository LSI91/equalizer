"""Central parameter registry for the Equalizer recommendation engine.

Every tunable value used by the engine is declared once in ``PARAM_SPECS``. The
Parameters tab renders widgets from these specs, and the engine reads values
through ``get``. Values persist to ``config/equalizer_params.json`` with a
``params_version``; missing keys fall back to the defaults declared here, and
``migrate`` resets settings whose meaning changed in a newer version.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from . import runtime

_BASE_DIR = os.path.dirname(os.path.dirname(__file__))
PARAMS_PATH = os.path.join(_BASE_DIR, "config", "equalizer_params.json")


@dataclass(frozen=True)
class ParamSpec:
    key: str
    section: str
    label: str
    kind: str  # float | int | bool | select | text | list
    default: object
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: tuple = field(default_factory=tuple)
    help: str = ""


S_PORT = "Portfolio & targets"
S_RISK = "Risk limits"
S_EXEC = "Execution & costs"
S_SIG = "Signals"
S_VOL = "Volatility & structures"
S_GUARD = "Overlay guardrails"
S_ROLL = "Monitoring & roll rules"
S_STRESS = "Stress"

SECTIONS = (S_PORT, S_RISK, S_EXEC, S_SIG, S_VOL, S_GUARD, S_ROLL, S_STRESS)

PARAM_SPECS: tuple[ParamSpec, ...] = (
    # --- Portfolio & targets -------------------------------------------------
    ParamSpec("portfolio.cash_available_chf", S_PORT, "Cash available to deploy (CHF)", "float", 0.0, 0.0, None, 10000.0,
              help="Cash outside the equity sleeve that buys and cash-secured puts may use."),
    ParamSpec("portfolio.cash_buffer_pct", S_PORT, "Cash buffer (% of sleeve)", "float", 1.0, 0.0, 50.0, 0.5,
              help="Share of the equity sleeve (equities + cash available) kept uninvested."),
    ParamSpec("portfolio.target_mode", S_PORT, "Target anchor", "select", "current", options=("current", "equal", "inverse_vol"),
              help="Starting point before signal tilts: current weights, equal weight, or inverse volatility."),
    ParamSpec("portfolio.tilt_at_full_score", S_PORT, "Signal tilt at a score of +/-100", "float", 1.0, 0.0, 2.0, 0.05,
              help="Target = anchor x (1 + tilt x Score / 100), capped by the max relative tilt."),
    ParamSpec("portfolio.max_tilt_pct", S_PORT, "Max relative tilt (%)", "float", 50.0, 0.0, 100.0, 5.0,
              help="Caps the signal tilt relative to the anchor weight."),
    ParamSpec("portfolio.rebalance_band_pct", S_PORT, "Rebalancing band (weight pts)", "float", 1.0, 0.0, 10.0, 0.25,
              help="Trade when |current - target| exceeds this many percentage points..."),
    ParamSpec("portfolio.rebalance_band_rel_pct", S_PORT, "Relative rebalancing band (% of target)", "float", 25.0, 0.0,
              100.0, 5.0, help="...or exceeds this share of the target weight (0 disables the relative band)."),
    ParamSpec("portfolio.rebalance_to", S_PORT, "Rebalance to", "select", "target", options=("target", "band_edge"),
              help="Trade all the way to target, or only back inside the band."),
    ParamSpec("portfolio.exit_score_pts", S_PORT, "Exit score threshold (points)", "float", -40.0, -100.0, 0.0, 5.0,
              help="Holdings with a Score below this get a target of zero. Unrated stocks count as 0."),
    ParamSpec("portfolio.entry_score_pts", S_PORT, "Entry score threshold (watchlist, points)", "float", 25.0, -100.0,
              100.0, 5.0, help="Watchlist names with a Score at or above this are proposed as new entries."),
    ParamSpec("portfolio.new_position_pct", S_PORT, "New position size (%)", "float", 1.5, 0.1, 10.0, 0.1),
    ParamSpec("portfolio.lock_structured_products", S_PORT, "Never trade structured products in the engine", "bool", True,
              help="Existing notes are kept at their current weight (they cannot be traded in shares)."),
    ParamSpec("portfolio.watchlist", S_PORT, "Watchlist (Bloomberg tickers)", "list", [],
              help="Candidate new names, e.g. 'ASML NA Equity'. One per line."),
    ParamSpec("portfolio.do_not_trade", S_PORT, "Do-not-trade tickers", "list", [],
              help="Held at current weight; excluded from recommendations."),
    ParamSpec("portfolio.target_overrides", S_PORT, "Manual target weights", "list", [],
              help="Rows of {Ticker, Target %}. Overrides the model target."),

    # --- Risk limits -----------------------------------------------------------
    ParamSpec("risk.benchmark", S_RISK, "Benchmark", "text", "MXWO Index", help="Used for beta and relative strength."),
    ParamSpec("risk.factors", S_RISK, "Factor proxies (comma separated)", "text",
              "MXWO Index, SOX Index, NDX Index, MXEF Index, USDCHF Curncy",
              help="Univariate betas of each holding to these series (CHF weekly returns)."),
    ParamSpec("risk.lookback_weeks", S_RISK, "Risk lookback (weeks)", "int", 104, 26, 520, 1),
    ParamSpec("risk.max_single_name_pct", S_RISK, "Max single-name weight (%)", "float", 6.0, 0.5, 100.0, 0.5),
    ParamSpec("risk.max_sector_pct", S_RISK, "Max sector weight (%)", "float", 40.0, 5.0, 100.0, 1.0),
    ParamSpec("risk.max_beta", S_RISK, "Max portfolio beta", "float", 1.30, 0.3, 3.0, 0.05),
    ParamSpec("risk.max_risk_ratio", S_RISK, "Max risk contribution / weight", "float", 2.0, 1.0, 10.0, 0.1,
              help="Names whose share of risk exceeds this multiple of their weight are cut back."),
    ParamSpec("risk.max_portfolio_vol_pct", S_RISK, "Max portfolio volatility (% ann.)", "float", 30.0, 5.0, 100.0, 1.0,
              help="Above this, the highest risk contributors get 'Reduce risk' trims."),
    ParamSpec("risk.cluster_corr", S_RISK, "Correlation cluster threshold", "float", 0.70, 0.3, 0.99, 0.01),
    ParamSpec("risk.max_cluster_pct", S_RISK, "Max correlation-cluster weight (%)", "float", 45.0, 5.0, 100.0, 1.0),

    # --- Execution & costs -----------------------------------------------------
    ParamSpec("exec.min_ticket_chf", S_EXEC, "Minimum ticket (CHF)", "float", 25000.0, 0.0, None, 5000.0),
    ParamSpec("exec.commission_bps", S_EXEC, "Commission (bps)", "float", 10.0, 0.0, 200.0, 1.0),
    ParamSpec("exec.spread_bps", S_EXEC, "Half-spread / impact (bps)", "float", 5.0, 0.0, 200.0, 1.0),
    ParamSpec("exec.fx_bps", S_EXEC, "FX cost for non-CHF trades (bps)", "float", 5.0, 0.0, 100.0, 1.0),
    ParamSpec("exec.max_adv_pct", S_EXEC, "Max % of 30d ADV per trade", "float", 10.0, 0.1, 100.0, 0.5),
    ParamSpec("exec.max_trades", S_EXEC, "Max trades on the sheet", "int", 15, 1, 100, 1),

    # --- Signals -----------------------------------------------------------------
    ParamSpec("signals.w_fundamentals", S_SIG, "Weight: fundamentals (%)", "float", 40.0, 0.0, 100.0, 5.0,
              help="Valuation (forward P/E vs own history) and EPS revisions, half each."),
    ParamSpec("signals.w_momentum", S_SIG, "Weight: momentum (%)", "float", 30.0, 0.0, 100.0, 5.0,
              help="6-month return, relative strength vs the benchmark and trend vs the 6-month average, a third each."),
    ParamSpec("signals.w_risk", S_SIG, "Weight: risk (%)", "float", 10.0, 0.0, 100.0, 5.0,
              help="Drawdown from the 52-week high. Penalty only: never adds points."),
    ParamSpec("signals.w_analysts", S_SIG, "Weight: analysts (%)", "float", 20.0, 0.0, 100.0, 5.0,
              help="Consensus rating (half) and its 1W / 4W / 3M changes (a sixth each)."),
    ParamSpec("signals.min_coverage_pct", S_SIG, "Minimum coverage to rate a stock (%)", "float", 60.0, 0.0, 100.0, 5.0,
              help="Weighted share of inputs available (own and peer halves). Below this the stock gets no Score."),
    ParamSpec("signals.price_days", S_SIG, "Momentum window (trading days)", "int", 126, 21, 260, 1,
              help="Window for the return, relative strength and moving average (126 = about 6 months)."),
    ParamSpec("signals.valuation_years", S_SIG, "Valuation history (years)", "int", 3, 1, 10, 1),
    ParamSpec("signals.revisions_days", S_SIG, "Revisions window (days)", "int", 90, 20, 365, 5),
    ParamSpec("signals.drawdown_alert_pct", S_SIG, "Drawdown review alert (%)", "float", 25.0, 5.0, 90.0, 1.0),
    ParamSpec("signals.stale_days", S_SIG, "Warn when market data is older than (days)", "int", 7, 1, 60, 1),

    # --- Volatility & structures ---------------------------------------------------
    ParamSpec("vol.history_years", S_VOL, "Vol percentile history (years)", "int", 2, 1, 10, 1),
    ParamSpec("vol.iv_rich_pct", S_VOL, "IV rich percentile", "float", 70.0, 50.0, 100.0, 1.0,
              help="3M ATM IV percentile at/above which selling vol is considered."),
    ParamSpec("vol.iv_cheap_pct", S_VOL, "IV cheap percentile", "float", 30.0, 0.0, 50.0, 1.0,
              help="At/below this, buying optionality (calls, put spreads) is considered."),
    ParamSpec("vol.skew_steep_pct", S_VOL, "Put-skew steep percentile", "float", 70.0, 50.0, 100.0, 1.0),
    ParamSpec("vol.min_open_interest", S_VOL, "Min total open interest", "float", 20000.0, 0.0, None, 1000.0,
              help="Below this the name is treated as share-only."),
    ParamSpec("vol.earnings_buffer_days", S_VOL, "Earnings warning window (days)", "int", 10, 0, 60, 1),
    ParamSpec("vol.tenor_days", S_VOL, "Default option tenor (days)", "int", 90, 7, 730, 1),
    ParamSpec("vol.put_delta", S_VOL, "Short put delta", "float", 0.25, 0.05, 0.5, 0.01),
    ParamSpec("vol.call_delta", S_VOL, "Covered call delta", "float", 0.25, 0.05, 0.5, 0.01),
    ParamSpec("vol.rr_call_delta", S_VOL, "Risk reversal call delta", "float", 0.50, 0.2, 0.8, 0.01),
    ParamSpec("vol.rr_put_delta", S_VOL, "Risk reversal put delta", "float", 0.25, 0.05, 0.5, 0.01),
    ParamSpec("vol.collar_put_delta", S_VOL, "Collar put delta", "float", 0.25, 0.05, 0.5, 0.01),
    ParamSpec("vol.collar_call_delta", S_VOL, "Collar call delta", "float", 0.20, 0.05, 0.5, 0.01),
    ParamSpec("vol.put_spread_width_pct", S_VOL, "Put spread width (% of spot)", "float", 15.0, 2.0, 50.0, 1.0),
    ParamSpec("vol.replacement_call_delta", S_VOL, "Stock replacement call delta", "float", 0.70, 0.4, 0.95, 0.01),
    ParamSpec("vol.max_hold_ideas", S_VOL, "Max held names with replacement/overwrite ideas", "int", 8, 0, 100, 1,
              help="Ranked by IV percentile + put-skew percentile; 0 disables hold ideas."),
    ParamSpec("vol.max_replace_pct", S_VOL, "Max % of a holding proposed for replacement", "float", 30.0, 5.0, 100.0, 5.0),
    ParamSpec("vol.rate_usd", S_VOL, "Rate USD (%)", "float", 4.0, -2.0, 20.0, 0.05),
    ParamSpec("vol.rate_eur", S_VOL, "Rate EUR (%)", "float", 2.0, -2.0, 20.0, 0.05),
    ParamSpec("vol.rate_chf", S_VOL, "Rate CHF (%)", "float", 0.0, -2.0, 20.0, 0.05),
    ParamSpec("vol.rate_gbp", S_VOL, "Rate GBP (%)", "float", 4.0, -2.0, 20.0, 0.05),
    ParamSpec("vol.rate_other", S_VOL, "Rate other currencies (%)", "float", 3.0, -2.0, 30.0, 0.05),
    ParamSpec("vol.allow_cash_secured_put", S_VOL, "Allow: cash-secured put (add)", "bool", True),
    ParamSpec("vol.allow_risk_reversal", S_VOL, "Allow: risk reversal long call / short put", "bool", True),
    ParamSpec("vol.allow_long_call", S_VOL, "Allow: long call stock replacement", "bool", True),
    ParamSpec("vol.allow_covered_call", S_VOL, "Allow: covered call (trim/exit)", "bool", True),
    ParamSpec("vol.allow_collar", S_VOL, "Allow: collar (reduce risk)", "bool", True),
    ParamSpec("vol.allow_put_spread", S_VOL, "Allow: put spread (reduce risk)", "bool", True),
    ParamSpec("vol.allow_notes", S_VOL, "Allow: reverse convertible notes", "bool", True),
    ParamSpec("vol.note_tenor_days", S_VOL, "Note tenor (days)", "int", 365, 30, 1825, 30),
    ParamSpec("vol.note_barrier_pct", S_VOL, "Note barrier (% of spot)", "float", 70.0, 30.0, 100.0, 1.0),
    ParamSpec("vol.note_barrier_type", S_VOL, "Note barrier monitoring", "select", "continuous", options=("continuous", "at_expiry")),
    ParamSpec("vol.note_funding_spread_bps", S_VOL, "Issuer funding spread (bps)", "float", 75.0, 0.0, 1000.0, 5.0),
    ParamSpec("vol.note_fee_pct", S_VOL, "Note fee / margin (% p.a.)", "float", 1.0, 0.0, 10.0, 0.1),

    # --- Overlay guardrails --------------------------------------------------------
    ParamSpec("guard.delta_min_pct", S_GUARD, "Min equity delta (% of sleeve)", "float", 85.0, 0.0, 200.0, 1.0),
    ParamSpec("guard.delta_max_pct", S_GUARD, "Max equity delta (% of sleeve)", "float", 100.0, 0.0, 200.0, 1.0),
    ParamSpec("guard.max_option_notional_pct", S_GUARD, "Max gross option notional (% of sleeve)", "float", 25.0, 0.0, 200.0, 1.0),
    ParamSpec("guard.max_vega_pct", S_GUARD, "Max |vega| per vol pt (% of sleeve)", "float", 0.30, 0.0, 5.0, 0.05),
    ParamSpec("guard.max_notes_pct", S_GUARD, "Max structured notes (% of sleeve)", "float", 15.0, 0.0, 100.0, 1.0),
    ParamSpec("guard.max_issuer_pct", S_GUARD, "Max per note issuer (% of sleeve)", "float", 5.0, 0.0, 100.0, 0.5),
    ParamSpec("guard.max_name_overlay_pct", S_GUARD, "Max % of a name via options/notes", "float", 30.0, 0.0, 100.0, 5.0),
    ParamSpec("guard.min_dte", S_GUARD, "Min days to expiry", "int", 21, 0, 365, 1),
    ParamSpec("guard.max_dte", S_GUARD, "Max days to expiry", "int", 400, 7, 1825, 1),
    ParamSpec("guard.short_puts_cash_secured", S_GUARD, "Short puts must be cash-secured", "bool", True),
    ParamSpec("guard.no_naked_calls", S_GUARD, "Short calls must be covered by shares", "bool", True),
    ParamSpec("guard.require_linked_holding", S_GUARD, "Options/notes must link to a holding or a share trade", "bool", True),

    # --- Monitoring & roll rules ------------------------------------------------------
    ParamSpec("roll.dte", S_ROLL, "Roll when DTE below", "int", 21, 0, 180, 1),
    ParamSpec("roll.delta_high", S_ROLL, "Review when |delta| above", "float", 0.80, 0.5, 1.0, 0.01),
    ParamSpec("roll.delta_low", S_ROLL, "Close/roll when |delta| below", "float", 0.10, 0.0, 0.5, 0.01),
    ParamSpec("roll.take_profit_pct", S_ROLL, "Take profit on short options at (% of max)", "float", 60.0, 10.0, 100.0, 5.0),
    ParamSpec("roll.barrier_alert_pct", S_ROLL, "Barrier distance alert (%)", "float", 10.0, 1.0, 50.0, 1.0),

    # --- Stress ---------------------------------------------------------------------
    ParamSpec("stress.spot_shocks", S_STRESS, "Spot shocks (%)", "text", "-30, -20, -10, -5, 0, 5, 10, 20"),
    ParamSpec("stress.vol_shocks", S_STRESS, "Vol shocks (vol pts)", "text", "-10, 0, 10, 20"),
    ParamSpec("stress.beta_scaled", S_STRESS, "Scale spot shocks by beta", "bool", True,
              help="Each name moves by beta x shock instead of the raw shock."),
)

SPECS_BY_KEY = {s.key: s for s in PARAM_SPECS}


def defaults() -> dict:
    return {s.key: _copy(s.default) for s in PARAM_SPECS}


def _copy(value):
    return json.loads(json.dumps(value))


def coerce(spec: ParamSpec, value):
    """Coerce a raw (e.g. JSON) value to the spec type; fall back to default."""
    try:
        if spec.kind == "float":
            out = float(value)
            if spec.min is not None:
                out = max(float(spec.min), out)
            if spec.max is not None:
                out = min(float(spec.max), out)
            return out
        if spec.kind == "int":
            out = int(round(float(value)))
            if spec.min is not None:
                out = max(int(spec.min), out)
            if spec.max is not None:
                out = min(int(spec.max), out)
            return out
        if spec.kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in ("1", "true", "yes", "on")
            return bool(value)
        if spec.kind == "select":
            return value if value in spec.options else _copy(spec.default)
        if spec.kind == "text":
            return str(value)
        if spec.kind == "list":
            return list(value) if isinstance(value, (list, tuple)) else _copy(spec.default)
    except (TypeError, ValueError):
        pass
    return _copy(spec.default)


def normalize(values: dict | None) -> dict:
    """Return a complete, type-checked parameter dict (unknown keys dropped)."""
    out = defaults()
    for key, value in (values or {}).items():
        spec = SPECS_BY_KEY.get(key)
        if spec is not None:
            out[key] = coerce(spec, value)
    return out


def load(path: str | None = None, notes: list | None = None) -> dict:
    """Saved parameters (migrated from older versions); ``notes`` collects keys reset by the migration."""
    path = path or runtime.user_path("params", PARAMS_PATH)
    if not os.path.exists(path):
        return defaults()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError):
        return defaults()
    return from_saved(raw if isinstance(raw, dict) else {}, notes)


def save(values: dict, path: str | None = None) -> str:
    path = path or runtime.user_path("params", PARAMS_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_saved(values), fh, indent=2, ensure_ascii=False)
    return path


def get(values: dict, key: str):
    if key in values:
        return values[key]
    return _copy(SPECS_BY_KEY[key].default)


# ---------------------------------------------------------------------------
# Saved-file versions
# ---------------------------------------------------------------------------
# 1 (unversioned): blended z-score signals. 2: simple Score in points (helpers/signals.py).
PARAMS_VERSION = 2
VERSION_KEY = "params_version"
# Signal settings whose meaning survived the v2 Score model; every other scoring key is reset.
_V2_KEPT_SIGNAL_KEYS = frozenset({"signals.valuation_years", "signals.revisions_days", "signals.drawdown_alert_pct"})
_V2_SCORE_UNIT_KEYS = frozenset({"portfolio.tilt_strength", "portfolio.exit_score", "portfolio.entry_score",
                                 "portfolio.tilt_at_full_score", "portfolio.exit_score_pts",
                                 "portfolio.entry_score_pts"})


def _saved_version(raw: dict) -> int:
    try:
        return int(raw.get(VERSION_KEY, 1))
    except (TypeError, ValueError):
        return 1


def migrate(raw: dict | None) -> tuple[dict, list[str]]:
    """Saved values -> current keys; also returns the legacy keys reset to defaults.

    Scoring settings from an older model are discarded rather than reinterpreted: ``signals.w_momentum``
    kept its name but changed meaning, and score thresholds changed units.
    """
    raw = dict(raw or {})
    version = _saved_version(raw)
    raw.pop(VERSION_KEY, None)
    reset = []
    if version < 2:
        reset = sorted(k for k in raw if (k.startswith("signals.") and k not in _V2_KEPT_SIGNAL_KEYS)
                       or k in _V2_SCORE_UNIT_KEYS)
        for key in reset:
            del raw[key]
    return raw, reset


def from_saved(raw: dict | None, notes: list | None = None) -> dict:
    """Normalised values from a saved file, upload or bundle (any version); ``notes`` collects reset keys."""
    values, reset = migrate(raw)
    if notes is not None:
        notes.extend(reset)
    return normalize(values)


def to_saved(values: dict) -> dict:
    """Versioned form written to files, downloads and bundles."""
    return {VERSION_KEY: PARAMS_VERSION, **normalize(values)}


def reset_notice(reset_keys, *, ask_to_save: bool = True) -> str:
    if not reset_keys:
        return ""
    text = ("Saved scoring settings from an earlier scoring model were reset to the current defaults: "
            + ", ".join(reset_keys) + ".")
    return text + (" Save the parameters to keep this migration." if ask_to_save else "")


def parse_number_list(text: str) -> list[float]:
    out = []
    for token in str(text or "").replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            out.append(float(token))
        except ValueError:
            continue
    return out


def parse_text_list(text: str) -> list[str]:
    return [t.strip() for t in str(text or "").replace(";", ",").split(",") if t.strip()]


def rate_for_currency(values: dict, currency: str) -> float:
    """Continuously-compounded rate (decimal) used for option pricing."""
    key = {
        "USD": "vol.rate_usd",
        "EUR": "vol.rate_eur",
        "CHF": "vol.rate_chf",
        "GBP": "vol.rate_gbp",
    }.get(str(currency or "").upper().strip(), "vol.rate_other")
    return float(get(values, key)) / 100.0
