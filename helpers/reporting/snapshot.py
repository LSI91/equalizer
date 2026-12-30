"""Freeze report inputs and adapt the existing portfolio analysis outputs."""

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from helpers import equalizer_context, risk
from . import opportunities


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
    discovery: pd.DataFrame = field(default_factory=pd.DataFrame)
    ideas: pd.DataFrame = field(default_factory=pd.DataFrame)
    recommendation: dict | None = None
    analysis: pd.DataFrame = field(default_factory=pd.DataFrame)
    horizon: str = "1D"
    opportunity_notice: str = ""
    overlays: pd.DataFrame = field(default_factory=pd.DataFrame)
    betas: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    market: object = None
    comparison_day: object = None


def capture(portfolios, positions, values, overlays, md=None, generation=None, captured_at=None,
            *, recommendation=None, recommendation_key=None, context_key=None,
            horizon="1D", day=None, earnings_days=14, analysis_data=None, lookthrough=False):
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
    if horizon not in ("1D", "1W"):
        raise ValueError("Discovery horizon must be 1D or 1W.")
    result = (deepcopy(recommendation) if context_key is not None and recommendation_key == context_key
              and isinstance(recommendation, dict) else None)
    ctx = equalizer_context.analyse(md, positions.copy(deep=True), deepcopy(values),
                                    None, overlays.copy(deep=True))
    holdings = ctx["holdings"].copy(deep=True)
    sleeve = ctx["sleeve"]
    summary = {}
    if not ctx["cov"].empty and sleeve:
        weights = holdings["MV CHF"].fillna(0.0) / sleeve
        weights = weights[weights != 0]
        _, summary = risk.decompose(weights, ctx["cov"], ctx["betas"])
    screen, ideas = pd.DataFrame(), pd.DataFrame()
    notice = "Recommendations unavailable for this capture." if result is None else ""
    try:
        screen, ideas = opportunities.build(ctx, positions, values, result, horizon, day or md.as_of, earnings_days)
    except Exception as exc:  # noqa: BLE001 - discovery must not suppress the holdings review
        notice = f"Discovery unavailable: {exc}"
        if result is not None:
            try:
                screen, ideas = opportunities.build(ctx, positions, values, None, horizon, day or md.as_of,
                                                     earnings_days)
            except Exception as screen_exc:  # noqa: BLE001 - surfaced in the report
                notice += f"; independent screen unavailable: {screen_exc}"
    analysis = opportunities.compatible_analysis(analysis_data, positions, md, lookthrough)
    return ReportSnapshot(tuple(portfolios), captured_at, str(md.as_of), generation, values,
                          positions, holdings, sleeve, deepcopy(summary),
                          "Market valuation uses existing holdings; bank values may be retained when quotes are missing or inconsistent.",
                          screen, ideas, result, analysis, horizon, notice,
                          overlays, ctx["betas"].copy(deep=True), md, day or captured_at.date())
