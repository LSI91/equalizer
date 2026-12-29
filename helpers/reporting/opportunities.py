"""Adapt the existing discovery screen without reading or writing historical captures."""

from copy import deepcopy

import pandas as pd

from helpers import daily_dashboard as daily


def build(ctx, positions, values, result, horizon, day, earnings_days):
    names = daily.universe(positions, values)
    frame = daily.capture(ctx, names)
    if frame.empty:
        return frame, pd.DataFrame()
    quotes = ctx["md"].snapshot.get("PX_LAST", pd.Series(dtype=float)).dropna().index
    frame = frame.loc[frame.index.intersection(quotes)]
    if frame.empty:
        return frame, pd.DataFrame()
    # No saved baselines are loaded: score and vol changes remain unavailable.
    frame, _ = daily.add_changes(frame, day, {})
    frame = daily.screen(frame, horizon, day, values)
    frame = daily.attach_implementations(frame, deepcopy(result))
    return frame, daily.top_ideas(frame, horizon, earnings_days)


def compatible_analysis(data, positions, md, lookthrough=False):
    """Keep only values independently verifiable against this market capture."""
    if not isinstance(data, dict) or data.get("analysis_scope") != "current":
        return pd.DataFrame()
    if lookthrough or data.get("lookthrough_enabled") is not False:
        return pd.DataFrame()
    old_positions = data.get("df_positions")
    analysis = data.get("df_analysis")
    if (not isinstance(old_positions, pd.DataFrame) or not old_positions.equals(positions)
            or not isinstance(analysis, pd.DataFrame) or "Ticker" not in analysis):
        return pd.DataFrame()
    # Portfolio Analysis has no capture timestamp. A value is usable only when
    # that very field agrees with the current market snapshot for that ticker.
    fields = [f for f in ("PE_RATIO", "GICS_SECTOR_NAME") if f in analysis and f in md.snapshot]
    if not fields or not md.snapshot.index.is_unique:
        return pd.DataFrame()
    rows = []
    for _, row in analysis.iterrows():
        ticker = str(row["Ticker"]).strip()
        if ticker not in md.snapshot.index:
            continue
        verified = {"Ticker": ticker}
        for field in fields:
            value, current = row[field], md.snapshot.at[ticker, field]
            if pd.notna(value) and pd.notna(current) and value == current:
                verified[field] = value
        if len(verified) > 1:
            rows.append(verified)
    return pd.DataFrame(rows)
