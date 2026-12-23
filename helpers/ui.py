"""Shared look and feel: palette, table styles and the app header status."""

from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import plotly.io as pio
import streamlit as st
import streamlit.elements.plotly_chart  # noqa: F401 - registers Streamlit's template before we override the default

from . import runtime

# Mirrors .streamlit/config.toml so Plotly traces and pandas stylers match the theme.
BLUE = "#60A5FA"
AMBER = "#F59E0B"
GREEN = "#34D399"
RED = "#F87171"
YELLOW = "#FBBF24"
MUTED = "#64748B"
CHART_COLORS = [BLUE, AMBER, GREEN, "#A78BFA", RED, "#38BDF8", "#94A3B8", "#FB923C"]

LOGO_PATH = Path(__file__).resolve().parent.parent / "static" / "equalizer_logo.svg"

BLOOMBERG_HOST = "localhost"
BLOOMBERG_PORT = 8194

# Streamlit's own Plotly template leaves Plotly.js's default palette in place for this theme, so layer the
# app palette on top of it.
pio.templates["equalizer"] = go.layout.Template(layout=go.Layout(colorway=CHART_COLORS))
pio.templates.default = "streamlit+equalizer"


def status_style(value) -> str:
    return {
        "BREACH": f"background-color: rgba(248, 113, 113, 0.18); color: {RED}; font-weight: 600",
        "WARN": f"background-color: rgba(251, 191, 36, 0.14); color: {YELLOW}; font-weight: 600",
    }.get(value, "")


def _plain_number(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    text = f"{value:,.4f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def styled(df: pd.DataFrame, side_col: str | None = None):
    """Styler for st.dataframe / st.data_editor: compact float text (the Styler default is 6 decimals)
    and optional buy/sell colouring. Columns with a column_config format keep that format."""
    sty = df.style.format(_plain_number, subset=list(df.select_dtypes("float").columns))
    if side_col is not None and side_col in df.columns:
        sty = sty.map(side_style, subset=[side_col])
    return sty


def side_style(value) -> str:
    """Green buys, red sells; for Styler.map on an Action column."""
    side = str(value).strip().upper()
    if side.startswith("BUY"):
        return f"color: {GREEN}; font-weight: 600"
    if side.startswith("SELL"):
        return f"color: {RED}; font-weight: 600"
    return ""


def bar_column(values, fmt: str, *, signed: bool = False, color: str = BLUE, help: str | None = None):
    """In-cell bar scaled to the largest magnitude in ``values`` (a Series or DataFrame sharing one scale).

    Signed columns use a symmetric scale centred on zero: green above, red below, bar length = position.
    """
    data = pd.DataFrame(values).apply(pd.to_numeric, errors="coerce").abs()
    top = data.max().max()
    top = float(top) if pd.notna(top) and top > 0 else 1.0
    if signed:
        return st.column_config.ProgressColumn(format=fmt, min_value=-top, max_value=top, color="auto", help=help)
    return st.column_config.ProgressColumn(format=fmt, min_value=0.0, max_value=top, color=color, help=help)


def pnl_style(value) -> str:
    if isinstance(value, (int, float)) and np.isfinite(value):
        return f"color: {RED}" if value < 0 else f"color: {GREEN}"
    return ""


@st.cache_data(ttl=30, show_spinner=False)
def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def bloomberg_reachable(host: str = BLOOMBERG_HOST, port: int = BLOOMBERG_PORT) -> bool:
    """Cheap check that the local Bloomberg Desktop API is listening (no session is opened).

    Always False in stored mode, without touching the network."""
    if runtime.is_stored():
        return False
    return _port_open(host, port)


def status_badges(loaded_at, bloomberg_ok: bool) -> str:
    """Inline markdown badges for the header: data source and market-data time."""
    if runtime.is_stored():
        try:
            ds = runtime.dataset()
            bbg = f":violet-badge[Stored data as of {ds.as_of}] :gray-badge[{ds.label}]"
        except Exception:
            bbg = ":red-badge[Stored dataset unavailable]"
    else:
        bbg = ":green-badge[Bloomberg connected]" if bloomberg_ok else ":red-badge[Bloomberg offline]"
    data = ":gray-badge[Market data not loaded]" if loaded_at is None else f":blue-badge[Market data {loaded_at:%H:%M}]"
    return f"{bbg} {data}"
