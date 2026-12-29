"""Freeze report inputs and adapt the existing portfolio analysis outputs."""

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from helpers import equalizer_context, risk


@dataclass
class ReportSnapshot:
    portfolios: tuple
    captured_at: datetime
    valuation_date: str | None
    market_generation: int | None
    parameters: dict
    positions: pd.DataFrame
    holdings: pd.DataFrame
    sleeve: float | None
    risk_summary: dict
    notice: str


def capture(portfolios, positions, values, overlays, md=None, generation=None, captured_at=None):
    """Analyse copies of compatible inputs; no market loading occurs here."""
    positions = positions.copy(deep=True)
    values = deepcopy(values)
    overlays = overlays.copy(deep=True)
    md = deepcopy(md)
    captured_at = captured_at or datetime.now()
    if md is None or positions.empty:
        return ReportSnapshot(tuple(portfolios), captured_at, None, None, values, positions,
                              pd.DataFrame(), None, {},
                              "Market analysis unavailable. Load compatible market data for valuations and risk."
                              if not positions.empty else "No equity positions available for this selection.")
    ctx = equalizer_context.analyse(md, positions.copy(deep=True), deepcopy(values),
                                    None, overlays.copy(deep=True))
    holdings = ctx["holdings"].copy(deep=True)
    sleeve = ctx["sleeve"]
    summary = {}
    if not ctx["cov"].empty and sleeve:
        weights = holdings["MV CHF"].fillna(0.0) / sleeve
        _, summary = risk.decompose(weights, ctx["cov"], ctx["betas"])
    return ReportSnapshot(tuple(portfolios), captured_at, str(md.as_of), generation, values,
                          positions, holdings, sleeve, deepcopy(summary),
                          "Market valuation uses existing holdings; bank values may be retained when quotes are missing or inconsistent.")
