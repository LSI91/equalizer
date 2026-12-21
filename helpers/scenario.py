"""Phase 2 portfolio scenario analysis.

Pure statistical + SQLite logic for a factor-shock stress test. This module has
no Streamlit dependency so it can be reused and unit tested in isolation.

Approach
--------
For every portfolio security we fit a simple multivariate linear regression on
aligned daily returns pulled from the local SQLite price store::

    security_return = intercept + factor_betas . factor_returns + residual

The user supplies a percentage shock per factor. The scenario return of a
security is the sensitivity implied by its estimated betas::

    scenario_return = sum_f (beta_f * shock_f)

(The intercept/drift and the residual are intentionally dropped: a stress test
asks "given a move in the risk factors, how does the position react", not "what
is the expected return".)

Fallbacks for thin history keep the tool robust:
    * ``direct``       - the security *is* a selected factor -> apply its own shock.
    * ``multivariate`` - enough aligned observations -> full OLS on all factors.
    * ``single_factor``- limited history -> univariate beta on the single most
                         correlated factor.
    * ``no_data``      - no usable history -> zero scenario impact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import PortfolioHelpers as ph
from . import price_store

DEFAULT_FIELD = "PX_LAST"

# Minimum aligned daily observations required for each estimation method.
MIN_MULTIVARIATE_OBS = 30
MIN_SINGLE_OBS = 10

BETA_PREFIX = "beta_"


# --------------------------------------------------------------------------- #
# Database helpers
# --------------------------------------------------------------------------- #
def list_db_securities(field: str = DEFAULT_FIELD, db_path: str | None = None) -> list[str]:
    """Distinct identifiers available in the SQLite price store for ``field``."""
    conn = price_store.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT DISTINCT identifier FROM price_history WHERE field = ? "
            "ORDER BY identifier",
            (field,),
        ).fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]


def latest_observation(field: str = DEFAULT_FIELD, db_path: str | None = None) -> str | None:
    """Most recent stored date for ``field`` (used as a cache-busting key)."""
    conn = price_store.connect(db_path)
    try:
        row = conn.execute(
            "SELECT MAX(date) FROM price_history WHERE field = ?", (field,)
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def _resolve_ids(requested, available) -> dict:
    """Map requested identifiers to the exact identifier stored in the DB.

    Handles ISIN normalization (``US...`` -> ``/isin/US...``) and simple casing
    differences so portfolio tickers line up with stored series.
    """
    avail = set(available)
    mapping: dict = {}
    for raw in requested:
        s = str(raw).strip()
        if s in avail:
            mapping[raw] = s
            continue
        norm = ph._normalize_bbg_identifier(s)
        if norm in avail:
            mapping[raw] = norm
            continue
        upper = s.upper()
        if upper in avail:
            mapping[raw] = upper
            continue
        mapping[raw] = None
    return mapping


def load_returns(
    identifiers,
    start,
    end,
    field: str = DEFAULT_FIELD,
    db_path: str | None = None,
) -> pd.DataFrame:
    """Aligned daily returns (wide, index=date) read only from SQLite.

    Columns are labelled with the *requested* identifier so downstream joins use
    the portfolio's own ticker vocabulary. Rows/columns that are entirely empty
    are dropped and the panel is de-duplicated on date before differencing.
    """
    if isinstance(identifiers, str):
        identifiers = [identifiers]
    requested = [str(i).strip() for i in identifiers if str(i).strip()]
    requested = list(dict.fromkeys(requested))
    if not requested:
        return pd.DataFrame()

    available = list_db_securities(field, db_path)
    mapping = _resolve_ids(requested, available)

    db_ids = [dbid for dbid in mapping.values() if dbid]
    if not db_ids:
        return pd.DataFrame()

    panel = price_store.read_history(db_ids, field, start, end, db_path=db_path)
    if panel is None or panel.empty:
        return pd.DataFrame()

    # Rename DB identifiers back to the requested labels (first request wins).
    rev: dict = {}
    for req, dbid in mapping.items():
        if dbid and dbid not in rev:
            rev[dbid] = req
    panel = panel.rename(columns=rev)

    panel = panel[~panel.index.duplicated(keep="last")].sort_index()
    panel = panel.dropna(how="all").dropna(axis=1, how="all")
    if panel.empty:
        return pd.DataFrame()

    returns = panel.pct_change().dropna(how="all")
    return returns


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #
def _ols(y: np.ndarray, x: np.ndarray):
    """Ordinary least squares with an intercept.

    Returns ``(intercept, betas, r2)`` where ``betas`` aligns with the columns
    of ``x``.
    """
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    intercept = float(coef[0])
    betas = coef[1:]

    resid = y - design @ coef
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return intercept, betas, r2


def estimate_betas(
    universe,
    factors,
    start,
    end,
    field: str = DEFAULT_FIELD,
    db_path: str | None = None,
    min_multivariate_obs: int = MIN_MULTIVARIATE_OBS,
    min_single_obs: int = MIN_SINGLE_OBS,
) -> pd.DataFrame:
    """Estimate factor betas for every security in ``universe``.

    The result is deterministic in ``(universe, factors, start, end, field)`` and
    the current DB contents, which makes it safe to memoize. One row per
    security with columns::

        security, method, n_obs, r2, intercept, beta_<factor>...
    """
    universe = list(dict.fromkeys(str(u).strip() for u in universe if str(u).strip()))
    factors = list(dict.fromkeys(str(f).strip() for f in factors if str(f).strip()))
    factor_set = set(factors)

    beta_cols = [f"{BETA_PREFIX}{f}" for f in factors]

    all_ids = list(dict.fromkeys(universe + factors))
    returns = load_returns(all_ids, start, end, field=field, db_path=db_path)

    usable_factors = [f for f in factors if f in returns.columns]

    def _empty_betas() -> dict:
        return {f"{BETA_PREFIX}{f}": 0.0 for f in factors}

    rows = []
    for sec in universe:
        base = {"security": sec, "intercept": 0.0, "r2": np.nan, "n_obs": 0}
        betas = _empty_betas()

        # A portfolio security that is itself a selected factor gets its own shock.
        if sec in factor_set:
            betas[f"{BETA_PREFIX}{sec}"] = 1.0
            rows.append({**base, **betas, "method": "direct"})
            continue

        if sec not in returns.columns or not usable_factors:
            rows.append({**base, **betas, "method": "no_data"})
            continue

        cols = [sec] + usable_factors
        sub = returns[cols].dropna()
        n = len(sub)
        y = sub[sec].to_numpy(dtype=float)

        if n >= min_multivariate_obs and n > len(usable_factors) + 1:
            x = sub[usable_factors].to_numpy(dtype=float)
            intercept, coefs, r2 = _ols(y, x)
            for f, b in zip(usable_factors, coefs):
                betas[f"{BETA_PREFIX}{f}"] = float(b)
            rows.append(
                {**base, **betas, "method": "multivariate",
                 "intercept": intercept, "r2": r2, "n_obs": n}
            )
            continue

        if n >= min_single_obs:
            # Pick the single most correlated factor and fit a univariate beta.
            corrs = {f: abs(sub[sec].corr(sub[f])) for f in usable_factors}
            corrs = {f: c for f, c in corrs.items() if pd.notna(c)}
            if corrs:
                best = max(corrs, key=corrs.get)
                x = sub[[best]].to_numpy(dtype=float)
                intercept, coefs, r2 = _ols(y, x)
                betas[f"{BETA_PREFIX}{best}"] = float(coefs[0])
                rows.append(
                    {**base, **betas, "method": "single_factor",
                     "intercept": intercept, "r2": r2, "n_obs": n}
                )
                continue

        rows.append({**base, **betas, "method": "no_data", "n_obs": n})

    ordered = ["security", "method", "n_obs", "r2", "intercept"] + beta_cols
    df = pd.DataFrame(rows)
    for col in ordered:
        if col not in df.columns:
            df[col] = 0.0 if col.startswith(BETA_PREFIX) else np.nan
    return df[ordered]


# --------------------------------------------------------------------------- #
# Positions + scenario application
# --------------------------------------------------------------------------- #
def positions_from_dataframe(
    df_positions: pd.DataFrame,
    security_col: str = "Ticker",
    value_col: str = "Market value in CHF",
) -> pd.DataFrame:
    """Aggregate raw positions into ``[security, position_value]`` rows.

    Preference for the value: ``Market value in CHF`` (absolute), else
    ``% of net assets`` (treated as a weight with unit notional). Rows without a
    security identifier are dropped; identical securities are summed.
    """
    if df_positions is None or df_positions.empty or security_col not in df_positions.columns:
        return pd.DataFrame(columns=["security", "position_value"])

    df = df_positions.copy()
    df["security"] = df[security_col].astype(str).str.strip()
    df = df[df["security"].ne("") & df["security"].str.lower().ne("nan")]

    if value_col in df.columns and pd.to_numeric(df[value_col], errors="coerce").notna().any():
        df["position_value"] = pd.to_numeric(df[value_col], errors="coerce")
    elif "% of net assets" in df.columns:
        pct = (
            df["% of net assets"].astype(str).str.replace("%", "", regex=False).str.strip()
        )
        df["position_value"] = pd.to_numeric(pct, errors="coerce") / 100.0
    else:
        df["position_value"] = np.nan

    df = df.dropna(subset=["position_value"])
    grouped = (
        df.groupby("security", as_index=False)["position_value"].sum()
        .sort_values("position_value", ascending=False)
        .reset_index(drop=True)
    )
    return grouped


def apply_shocks(
    beta_frame: pd.DataFrame,
    positions: pd.DataFrame,
    factor_shocks: dict,
) -> dict:
    """Combine estimated betas with position values and user factor shocks.

    ``factor_shocks`` maps a factor identifier to a fractional shock (0.05 = +5%).
    Returns a dict with the per-position ``result`` DataFrame and a ``summary``.
    """
    if positions is None or positions.empty:
        return {
            "result": pd.DataFrame(
                columns=[
                    "security", "position_value", "scenario_return",
                    "scenario_value", "pnl", "pnl_contribution",
                    "method", "n_obs", "r2",
                ]
            ),
            "summary": {"total_value": 0.0, "total_pnl": 0.0, "scenario_return": np.nan},
        }

    positions = positions.copy()
    positions["security"] = positions["security"].astype(str).str.strip()

    if beta_frame is None or beta_frame.empty:
        merged = positions.copy()
        for col in ("method", "n_obs", "r2", "intercept"):
            merged[col] = np.nan if col != "method" else "no_data"
        beta_cols: list[str] = []
    else:
        beta_frame = beta_frame.copy()
        beta_frame["security"] = beta_frame["security"].astype(str).str.strip()
        merged = positions.merge(beta_frame, on="security", how="left")
        beta_cols = [c for c in beta_frame.columns if c.startswith(BETA_PREFIX)]
        merged["method"] = merged["method"].fillna("no_data")

    # scenario_return = sum_f beta_f * shock_f (residual and drift dropped).
    shocks = {str(f).strip(): float(s) for f, s in (factor_shocks or {}).items()}
    scenario_return = pd.Series(0.0, index=merged.index)
    for factor, shock in shocks.items():
        col = f"{BETA_PREFIX}{factor}"
        if col in merged.columns:
            scenario_return = scenario_return.add(
                pd.to_numeric(merged[col], errors="coerce").fillna(0.0) * shock,
                fill_value=0.0,
            )

    merged["scenario_return"] = scenario_return
    merged["position_value"] = pd.to_numeric(merged["position_value"], errors="coerce").fillna(0.0)
    merged["scenario_value"] = merged["position_value"] * (1.0 + merged["scenario_return"])
    merged["pnl"] = merged["position_value"] * merged["scenario_return"]

    total_value = float(merged["position_value"].sum())
    merged["pnl_contribution"] = (
        merged["pnl"] / total_value if total_value else np.nan
    )

    total_pnl = float(merged["pnl"].sum())
    summary = {
        "total_value": total_value,
        "total_pnl": total_pnl,
        "scenario_return": (total_pnl / total_value) if total_value else np.nan,
    }

    display_cols = [
        "security", "position_value", "method", "n_obs", "r2",
        "scenario_return", "scenario_value", "pnl", "pnl_contribution",
    ] + beta_cols
    display_cols = [c for c in display_cols if c in merged.columns]

    return {"result": merged[display_cols], "summary": summary}
