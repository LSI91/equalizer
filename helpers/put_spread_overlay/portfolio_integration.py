"""Bridge between the app's historical portfolio analysis and the overlay engine.

Convention (V1): the sizing reference is the *original* portfolio (excluding
the overlay), rebuilt point-in-time from the existing analysis' cumulative
return series:  NAV_t = InitialNAV x (1 + CumulativeReturn_t).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import PortfolioInputs


def nav_from_cumulative_returns(cumulative_returns: pd.Series, initial_nav: float) -> pd.Series:
    cr = pd.Series(cumulative_returns, dtype=float).dropna()
    cr.index = pd.to_datetime(cr.index)
    return (initial_nav * (1.0 + cr)).sort_index().rename("original_nav")


def equity_weight(positions: pd.DataFrame | None) -> tuple[float | None, str]:
    """Static equity share of exposure (consistent with the analysis' static weights)."""
    if positions is None or positions.empty:
        return None, "no positions available"
    if "Asset class" not in positions.columns or "ExpoCHF" not in positions.columns:
        return None, "positions lack 'Asset class'/'ExpoCHF' columns: gross equity exposure unavailable"
    expo = pd.to_numeric(positions["ExpoCHF"], errors="coerce")
    total = expo.sum()
    if not np.isfinite(total) or total <= 0:
        return None, "total exposure is not positive"
    eq = expo[positions["Asset class"].astype(str).str.strip().str.casefold().eq("equities")].sum()
    return float(eq / total), f"equity share {eq / total:.1%} of exposure (static, as in the historical analysis)"


def point_in_time_beta(port_returns: pd.Series, spx: pd.Series, window: int = 252, min_obs: int = 126) -> pd.Series:
    """Rolling Dimson beta (lag-0 + lag-1 SPX) estimated with data strictly before t.

    The lag-1 term captures asynchronous closes (European holdings close before
    the US). The estimate for date t only uses returns up to t-1.
    """
    spx_ret = spx.sort_index().pct_change()
    df = pd.concat({"p": port_returns, "m0": spx_ret}, axis=1).dropna(subset=["p"])
    df["m0"] = spx_ret.reindex(df.index)
    df["m1"] = spx_ret.shift(1).reindex(df.index)
    df = df.dropna()
    betas = pd.Series(np.nan, index=df.index)
    p, m0, m1 = df["p"].to_numpy(), df["m0"].to_numpy(), df["m1"].to_numpy()
    for i in range(len(df)):
        lo = max(0, i - window)
        if i - lo < min_obs:
            continue
        y = p[lo:i]
        X = np.column_stack([np.ones(i - lo), m0[lo:i], m1[lo:i]])
        try:
            coef = np.linalg.lstsq(X, y, rcond=None)[0]
            betas.iloc[i] = coef[1] + coef[2]
        except np.linalg.LinAlgError:
            continue
    return betas.rename("beta_spx")


def build_portfolio_inputs(cumulative_returns: pd.Series, initial_nav: float, sizing_basis: str,
                           positions: pd.DataFrame | None = None, spx: pd.Series | None = None,
                           beta_window: int = 252, beta_min_obs: int = 126,
                           external_flows: pd.Series | None = None, description: str = "",
                           *, fully_invested_in_equity: bool = False) -> tuple[PortfolioInputs | None, str]:
    """Return (inputs, message). ``inputs`` is None if the sizing basis is unavailable (never substituted)."""
    if initial_nav is None or not np.isfinite(initial_nav) or initial_nav <= 0:
        return None, "initial NAV must be positive"
    nav = nav_from_cumulative_returns(cumulative_returns, initial_nav)
    if nav.empty:
        return None, "the historical analysis produced no portfolio return series"
    returns = nav.pct_change()
    returns.iloc[0] = float(pd.Series(cumulative_returns).dropna().iloc[0])
    beta = None
    if spx is not None and not spx.dropna().empty:
        beta = point_in_time_beta(returns, spx, beta_window, beta_min_obs).reindex(nav.index)
    msg = "sizing basis: original portfolio NAV (excluding overlay)"
    if sizing_basis == "portfolio_nav":
        basis = nav
    elif sizing_basis == "gross_equity_exposure":
        w, m = ((1.0, "100% equity exposure (index)") if fully_invested_in_equity else equity_weight(positions))
        if w is None:
            return None, f"gross equity exposure unavailable: {m}"
        if w <= 0:
            return None, "portfolio has no equity exposure: gross equity exposure sizing is not meaningful"
        basis = nav * w
        msg = f"sizing basis: gross equity exposure = NAV x {m}"
    elif sizing_basis == "beta_adjusted_equity_exposure":
        if beta is None:
            return None, "SPX history unavailable: beta-adjusted sizing disabled"
        valid = beta.dropna()
        if valid.empty:
            return None, f"insufficient history for a point-in-time beta (needs {beta_min_obs} observations): beta-adjusted sizing disabled"
        basis = (nav * beta).where(beta > 0)
        msg = (f"sizing basis: NAV x rolling {beta_window}d Dimson beta to SPX (portfolio level, estimated with data "
               f"before t); no trading before {valid.index[0].date()} (beta warm-up) or where beta <= 0")
    else:
        return None, f"unknown sizing basis {sizing_basis}"
    return PortfolioInputs(nav=nav, sizing_basis=basis.rename("sizing_basis"), sizing_basis_name=sizing_basis,
                           external_flows=external_flows, equity_beta=beta, description=description), msg


def index_cumulative_returns(index: str, closes: pd.Series, fx: pd.Series) -> pd.Series:
    """Rebase USD price-index closes to the first session in the selected base currency."""
    if closes.empty:
        raise ValueError(f"No trading sessions available to build the {index} NAV for the selected dates.")
    for label, series in ((f"{index} closes", closes), ("USD/base currency FX rates", fx)):
        invalid = ~np.isfinite(series) | (series <= 0)
        if invalid.any():
            first = series.index[invalid][0].date()
            raise ValueError(f"Missing or invalid cached {label} on {invalid.sum()} trading session(s), "
                             f"starting {first}. Use Download / update from Bloomberg (Force refresh if needed), "
                             "or choose a date range with complete data.")
    values = closes * fx
    return values / values.iloc[0] - 1.0
