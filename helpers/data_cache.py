"""Streamlit caching layer.

Separates Bloomberg-backed *data loading* (cached with ``st.cache_data`` and a
shared ``st.cache_resource`` session) from weight-dependent *analytics* (pure
Python compute). Re-running analytics after a weight change therefore reuses the
cached price panels and never triggers a new Bloomberg call.

All Bloomberg work here reuses the existing helpers in ``PortfolioHelpers`` and
the SQLite store in ``price_store``.
"""

import pandas as pd
import streamlit as st

from . import PortfolioHelpers as ph
from . import price_store
from . import runtime
from . import scenario

# --- Cache TTLs (seconds) -------------------------------------------------
TTL_HISTORY = 60 * 60          # historical price panels (also disk-backed)
TTL_PRICES = 15 * 60           # intraday last prices
TTL_REFERENCE = 15 * 60        # short-term performance reference fields
TTL_IV = 60 * 60               # implied volatility
TTL_PE = 6 * 60 * 60           # P/E and other slow-moving fundamentals
TTL_RETURNS = 60 * 60          # derived returns
TTL_POSITIONS = 60 * 60        # concatenated portfolio positions
TTL_SCENARIO = 60 * 60         # scenario regression (betas)


# --- Shared Bloomberg session (cached resource) ---------------------------
@st.cache_resource(show_spinner=False)
def _bloomberg_session():
    blp = getattr(ph, "blpapi", None)
    if blp is None:
        return None
    try:
        session = blp.Session()
        if not session.start():
            return None
        if not session.openService("//blp/refdata"):
            session.stop()
            return None
        return session
    except Exception:
        return None


def bloomberg_session():
    """Return a single, long-lived Bloomberg session reused across reruns.

    Returns ``None`` when Bloomberg is unavailable (always in stored mode) so
    callers can fall back to the per-call session logic inside the helpers.
    """
    if runtime.is_stored():
        return None
    return _bloomberg_session()


def bloomberg_available() -> bool:
    return not runtime.is_stored() and getattr(ph, "blpapi", None) is not None


def _history_fetcher():
    """Build a history fetch function that reuses the cached session if present."""
    session = bloomberg_session()
    if session is None:
        return ph.fetch_data_from_yahoo

    def _fetch(tickers, start, end):
        return ph.fetch_data_from_yahoo(tickers, start, end, session=session)

    return _fetch


# --- Data loaders (cached) ------------------------------------------------
@st.cache_data(ttl=TTL_HISTORY, show_spinner=False)
def load_price_panel(identifiers: tuple, start: str, end: str, field: str = "PX_LAST") -> pd.DataFrame:
    """Disk-backed historical price panel. Only missing data hits Bloomberg."""
    return price_store.get_history_panel(
        list(identifiers), start, end, field=field, fetch_fn=_history_fetcher()
    )


@st.cache_data(ttl=TTL_PRICES, show_spinner=False)
def load_px_last(tickers: tuple) -> pd.DataFrame:
    return ph.get_px_last(list(tickers))


@st.cache_data(ttl=TTL_REFERENCE, show_spinner=False)
def load_reference_fields(tickers: tuple, fields: tuple) -> pd.DataFrame:
    """Bulk Bloomberg reference fields (short-term performance tab)."""
    return ph.get_bbg_reference_fields(list(tickers), list(fields))


@st.cache_data(ttl=TTL_PE, show_spinner=False)
def load_portfolio_analysis(tickers: tuple, fields: tuple | None = None) -> pd.DataFrame:
    """Bulk Bloomberg analysis fields (P/E, IV, GICS, moving averages)."""
    return ph.get_portfolio_analysis(list(tickers), list(fields) if fields else None)


@st.cache_data(ttl=TTL_POSITIONS, show_spinner=False)
def _load_positions_cached(lookthrough_enabled: bool, portfolios: tuple | None, files_signature: tuple,
                           portfolios_dir: str = "") -> pd.DataFrame:
    return ph.concatenate_portfolio_csvs(
        lookthrough_enabled=lookthrough_enabled,
        portfolios=list(portfolios) if portfolios is not None else None,
    )


def load_positions(lookthrough_enabled: bool = False, portfolios: tuple | None = None) -> pd.DataFrame:
    """Equity positions of the selected portfolio files (None = all), summed by ticker.

    The cache key includes the portfolio folder (per-session workspace in stored
    mode) and each file's mtime/size so replaced uploads are re-read.
    """
    portfolios = tuple(sorted(portfolios)) if portfolios is not None else None
    signature = ph.portfolio_files_signature(portfolios)
    return _load_positions_cached(bool(lookthrough_enabled), portfolios, signature, ph.default_portfolios_dir())


@st.cache_data(ttl=TTL_POSITIONS, show_spinner=False)
def _load_combined_tickers_cached(lookthrough_enabled: bool, portfolios: tuple | None, files_signature: tuple,
                                  portfolios_dir: str) -> list:
    return ph.get_combined_portfolio_tickers(
        lookthrough_enabled,
        portfolios=list(portfolios) if portfolios is not None else None,
    )


def load_combined_tickers(lookthrough_enabled: bool = False, portfolios: tuple | None = None) -> list:
    signature = ph.portfolio_files_signature(portfolios)
    return _load_combined_tickers_cached(bool(lookthrough_enabled), portfolios, signature,
                                         ph.default_portfolios_dir())


# --- Analytics (pure compute, weight-independent price math) ---------------
@st.cache_data(ttl=TTL_RETURNS, show_spinner=False)
def compute_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily returns from a price panel. No Bloomberg access."""
    if panel is None or panel.empty:
        return pd.DataFrame()
    return ph.calculate_returns(panel)


# --- Scenario analysis (SQLite-only, no Bloomberg) -------------------------
def scenario_securities() -> list:
    """Identifiers available in the SQLite price store (risk-factor universe)."""
    return scenario.list_db_securities()


def scenario_latest_observation() -> str | None:
    """Latest stored price date, used to invalidate cached regressions."""
    return scenario.latest_observation()


@st.cache_data(ttl=TTL_SCENARIO, show_spinner=False)
def load_scenario_betas(
    universe: tuple,
    factors: tuple,
    start: str,
    end: str,
    latest_obs: str | None,
) -> pd.DataFrame:
    """Cached factor-beta regression.

    Keyed on the security universe, factor set, calibration window and the latest
    database observation (``latest_obs``) so the expensive regression is only
    recomputed when one of those inputs changes. User-defined shocks are applied
    downstream and are intentionally *not* part of the cache key.
    """
    return scenario.estimate_betas(list(universe), list(factors), start, end)
