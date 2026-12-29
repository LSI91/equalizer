"""Equalizer workflow tabs: recommendations, risk, vol, overlays, decision log, parameters.

The analytics live in ``helpers``; this module only wires them to Streamlit.
Market data is loaded once on demand (Bloomberg) and kept in session state;
the analysis and engine results are recomputed whenever the selection, the
parameters or the overlay book change.
"""

from __future__ import annotations

import hashlib
import io
import json
import traceback
from datetime import datetime
from decimal import Decimal

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import streamlit as st
from plotly.subplots import make_subplots

from helpers import alternatives as alt_mod
from helpers import data_cache as dc
from helpers import decision_log as dlog
from helpers import equalizer_context as ec
from helpers import guardrails as gr
from helpers import overlays as ov
from helpers import params as P
from helpers import recommendations as rec_mod
from helpers import risk as rk, runtime
from helpers import signals as signals_mod
from helpers import stress as stress_mod
from helpers import ui
from helpers import vol as vol_mod

# Cleared when the portfolio selection changes.
SELECTION_STATE_KEYS = ("eq_md", "eq_md_sig", "eq_md_loaded_at", "eq_md_portfolios",
                        "eq_ctx", "eq_ctx_key", "eq_res", "eq_res_key")
_DAILY_CAPTURE_KEYS = ("daily_live", "daily_live_key", "daily_saved_key")
_DASHBOARD_WIDGET_KEYS = ("daily_horizon", "daily_limit", "daily_source", "daily_sectors", "daily_search",
                          "daily_earnings", "daily_liquid", "daily_focus", "daily_full_package")
PARAM_WIDGET_PREFIX = "eqp_"

PCT = st.column_config.NumberColumn(format="percent")
CHF = st.column_config.NumberColumn(format="%,d")


def init_state():
    if "eq_params" not in st.session_state:
        reset = []
        st.session_state.eq_params = P.load(notes=reset)
        st.session_state.eq_params_notice = P.reset_notice(reset)
    if "eq_overlays" not in st.session_state:
        st.session_state.eq_overlays = ov.load()
    for key in SELECTION_STATE_KEYS:
        st.session_state.setdefault(key, None)
    st.session_state.setdefault("eq_md_generation", 0)
    # Keep dashboard widgets alive when a page switch interrupts their render.
    for key in (*_DASHBOARD_WIDGET_KEYS, "analytics_section", "eq_vol_regimes", "eq_vol_name"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


# ---------------------------------------------------------------------------
# Shared plumbing
# ---------------------------------------------------------------------------

def _values() -> dict:
    return st.session_state.eq_params


def _overlay_df() -> pd.DataFrame:
    return ov.clean(st.session_state.eq_overlays)


def _hash(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _market_signature(positions: pd.DataFrame, values: dict, overlay_df: pd.DataFrame) -> str:
    _, _, notes = ec.market_universe(positions, values, overlay_df)
    peers = list(dict.fromkeys(
        str(row["Ticker"]).strip()
        for _, row in positions.iterrows()
        if rec_mod._cat_kind(row.get("Category")) == "Equity"
        and pd.notna(row["Ticker"]) and str(row["Ticker"]).strip()
    ))
    return _hash(ec.data_signature(positions, values, overlay_df), sorted(set(notes)), sorted(peers))


def _positions(portfolios: tuple) -> pd.DataFrame:
    df = dc.load_positions(False, portfolios)
    return df.copy() if df is not None else pd.DataFrame()


def _show_error(prefix: str, exc: Exception):
    st.error(f"{prefix}: {exc}")
    with st.expander("Show details"):
        st.text(traceback.format_exc())


def invalidate_market():
    """Discard a capture and everything derived from it in this session."""
    for key in SELECTION_STATE_KEYS + _DAILY_CAPTURE_KEYS:
        st.session_state[key] = None


def _capture_matches_runtime_day(md, loaded_at) -> bool:
    if md is None or not isinstance(loaded_at, datetime) or getattr(md, "as_of", None) is None:
        return False
    try:
        day = pd.Timestamp(runtime.today()).normalize()
        for value in (md.as_of, loaded_at):
            timestamp = pd.Timestamp(value)
            if pd.isna(timestamp) or timestamp.tz is not None or timestamp.normalize() != day:
                return False
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _has_current_quotes(md, positions: pd.DataFrame, values: dict, overlay_df: pd.DataFrame) -> bool:
    snapshot = getattr(md, "snapshot", None)
    if not isinstance(snapshot, pd.DataFrame) or "PX_LAST" not in snapshot:
        return False
    tickers, _, notes = ec.market_universe(positions, values, overlay_df)
    investment_tickers = set(tickers).difference(notes)
    if not investment_tickers:
        return False
    prices = pd.to_numeric(snapshot["PX_LAST"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    prices = prices.loc[prices.index.isin(investment_tickers)]
    return bool(prices.gt(0).any())


def market_compatible(positions: pd.DataFrame, portfolios: tuple) -> bool:
    """A capture is usable only for its selection, data universe and runtime day."""
    state = st.session_state
    md = state.get("eq_md")
    loaded_at = state.get("eq_md_loaded_at")
    if md is None or state.get("eq_md_portfolios") != tuple(portfolios):
        return False
    values, odf = _values(), _overlay_df()
    return (_capture_matches_runtime_day(md, loaded_at) and _has_current_quotes(md, positions, values, odf)
            and state.get("eq_md_sig") == _market_signature(positions, values, odf))


def _reconcile_focus(names):
    valid = set(names)
    if st.session_state.get("eq_daily_focus") not in valid:
        st.session_state.pop("eq_daily_focus", None)
    saved = dict(st.session_state.get("eq_dashboard_widgets") or {})
    if saved.get("daily_focus") not in valid:
        saved.pop("daily_focus", None)
    st.session_state.eq_dashboard_widgets = saved
    for key in ("daily_focus", "daily_focus_rec", "daily_focus_risk", "daily_focus_vol", "daily_review_focus"):
        if st.session_state.get(key) not in valid:
            st.session_state.pop(key, None)


def _restore_dashboard_widgets(frame):
    saved = dict(st.session_state.get("eq_dashboard_widgets") or {})
    if not frame.empty:
        sectors = set(frame["Sector"].unique())
        if "daily_sectors" in saved:
            saved["daily_sectors"] = [s for s in saved["daily_sectors"] if s in sectors]
        if saved.get("daily_focus") not in frame.index:
            saved.pop("daily_focus", None)
        if "daily_sectors" in st.session_state:
            st.session_state.daily_sectors = [s for s in st.session_state.daily_sectors if s in sectors]
        if st.session_state.get("daily_focus") not in frame.index:
            st.session_state.pop("daily_focus", None)
    st.session_state.eq_dashboard_widgets = saved
    for key, value in saved.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _save_dashboard_widgets():
    saved = dict(st.session_state.get("eq_dashboard_widgets") or {})
    for key in _DASHBOARD_WIDGET_KEYS:
        if key in st.session_state:
            value = st.session_state[key]
            saved[key] = list(value) if isinstance(value, list) else value
    st.session_state.eq_dashboard_widgets = saved


def _refresh_market(positions, portfolios, *, refresh_peers=False):
    values, odf = _values(), _overlay_df()
    invalidate_market()
    md = ec.load_market(positions, values, odf, session=dc.bloomberg_session(), refresh_peers=refresh_peers)
    if md is None:
        raise ValueError("Market data loader returned no capture.")
    loaded_at = runtime.now()
    if not _capture_matches_runtime_day(md, loaded_at):
        raise ValueError("Market data capture date does not match the current runtime day.")
    if not _has_current_quotes(md, positions, values, odf):
        raise ValueError("Market data capture contains no usable current quotes for investment tickers.")
    st.session_state.eq_md = md
    st.session_state.eq_md_sig = _market_signature(positions, values, odf)
    st.session_state.eq_md_loaded_at = loaded_at
    st.session_state.eq_md_portfolios = tuple(portfolios)
    st.session_state.eq_md_generation += 1


def market_panel(positions: pd.DataFrame, key: str, portfolios: tuple):
    """Load / refresh button and status line; returns the MarketData or None."""
    md = st.session_state.eq_md
    if md is not None and not market_compatible(positions, portfolios):
        invalidate_market()
        md = None
        st.warning("Market data is no longer compatible with the selection or current day; load it again.")
    refresh_peers = False
    stored = runtime.is_stored()
    if key in ("rec", "risk"):
        c1, peer_control, c2 = st.columns([1, 1, 3])
        refresh_peers = peer_control.button("Refresh peer lists", key=f"eq_peers_{key}", width="stretch",
                                            disabled=md is None or stored,
                                            help="Stored data mode: peer lists come from the dataset." if stored
                                            else "Reload Bloomberg peer membership now and "
                                            "refresh market data. Existing lists are kept if Bloomberg fails.")
    else:
        c1, c2 = st.columns([1, 3])
    with c1:
        if stored:
            label = "Load stored market data" if md is None else "Reload stored market data"
        else:
            label = "Load market data" if md is None else "Refresh market data"
        clicked = st.button(label, key=f"eq_load_{key}",
                            type="primary" if md is None else "secondary", width="stretch")
    failed = False
    if clicked or refresh_peers:
        with st.spinner("Reading the stored dataset..." if stored else
                        "Loading Bloomberg data (a new universe can take about a minute)..."):
            try:
                _refresh_market(positions, portfolios, refresh_peers=refresh_peers)
            except Exception as exc:  # noqa: BLE001 - surfaced to the user
                invalidate_market()
                _show_error("Market data load failed", exc)
                failed = True
        if not failed:
            # The controls above were drawn before the load; redraw so they show the loaded state.
            st.rerun()
    with c2:
        if st.session_state.eq_md is None:
            if stored:
                st.info("Market data not loaded: click to read the stored dataset "
                        f"(as of {runtime.dataset().as_of}; no live connection).")
            else:
                st.info("Market data not loaded: click to fetch the Bloomberg snapshot (IVs, events, liquidity) "
                        "and the stored price / IV histories.")
        else:
            st.caption(f"Market data loaded at {st.session_state.eq_md_loaded_at:%H:%M:%S}.")
    if failed:
        return None
    return st.session_state.eq_md


def _context(positions: pd.DataFrame, portfolios: tuple):
    md = st.session_state.eq_md
    if not market_compatible(positions, portfolios):
        invalidate_market()
        return None
    values = _values()
    odf = _overlay_df()
    generation = st.session_state.eq_md_generation
    key = _hash(generation, st.session_state.eq_md_loaded_at, portfolios, positions.to_json(), values, odf.to_json())
    if st.session_state.eq_ctx_key != key or st.session_state.eq_ctx is None:
        with st.spinner("Analysing portfolio..."):
            st.session_state.eq_ctx = ec.analyse(md, positions, values, None, odf)
        st.session_state.eq_ctx_key = key
        st.session_state.eq_res_key = None
    return st.session_state.eq_ctx


def _result(ctx: dict):
    key = st.session_state.eq_ctx_key
    if st.session_state.eq_res_key != key or st.session_state.eq_res is None:
        with st.spinner("Running recommendation engine..."):
            with runtime.heavy_run():
                st.session_state.eq_res = ec.recommend(ctx, _values())
        st.session_state.eq_res_key = key
    return st.session_state.eq_res


def _prepare(portfolios: tuple, key: str, need_result: bool = False):
    """(positions, ctx, result) for the current selection; ctx/result None until data is loaded."""
    positions = _positions(portfolios)
    from helpers import daily_dashboard as daily
    _reconcile_focus(daily.universe(positions, _values()))
    if positions.empty and (key == "rec" or not P.get(_values(), "portfolio.watchlist")):
        if st.session_state.eq_md is not None and not market_compatible(positions, portfolios):
            invalidate_market()
        st.warning("No equity positions in the selected portfolios.")
        return positions, None, None
    if market_panel(positions, key, portfolios) is None or not market_compatible(positions, portfolios):
        invalidate_market()
        return positions, None, None
    try:
        ctx = _context(positions, portfolios)
        res = _result(ctx) if need_result and ctx is not None else None
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        _show_error("Analysis failed", exc)
        return positions, None, None
    return positions, ctx, res


def tab_daily_dashboard(portfolios: tuple, analytics_page):
    from helpers import daily_dashboard as daily
    from helpers import daily_dashboard_ui as view

    st.title("Opportunities")
    stored = runtime.is_stored()
    st.caption("Screen market moves and stock signals, then review an idea or open its supporting analytics. "
               + (f"Stored data as of {runtime.dataset().as_of}: refresh re-reads the dataset."
                  if stored else "Refresh for a Bloomberg capture; filters never fetch new data."))
    values = _values()
    day = runtime.today()
    positions = _positions(portfolios) if portfolios else pd.DataFrame()
    names = daily.universe(positions, values)
    _reconcile_focus(names)
    if st.session_state.eq_md is not None and not market_compatible(positions, portfolios):
        invalidate_market()
    if st.button("Refresh dashboard", type="primary", key="daily_refresh"):
        with st.spinner("Reading stored market and stock data..." if stored
                        else "Refreshing Bloomberg market and stock data..."):
            try:
                if not stored:
                    session = dc.bloomberg_session()
                    if session is None:
                        raise RuntimeError("Bloomberg session unavailable. Check that the Terminal is logged in.")
                    daily.pulse_history(day, refresh=True, session=session)
                view.cached_pulse.clear()
            except Exception as exc:
                invalidate_market()
                st.warning(f"Market refresh unavailable: {exc}")
            else:
                if names:
                    try:
                        _refresh_market(positions, portfolios)
                    except Exception as exc:
                        invalidate_market()
                        st.warning(f"Stock refresh unavailable: {exc}")
                else:
                    invalidate_market()
    history = view.cached_pulse(day)
    frame, result, captured, dates = pd.DataFrame(), None, None, {}
    ctx = None
    if names:
        scope = daily.scope_key(names, values)
        loaded_at = st.session_state.eq_md_loaded_at
        if market_compatible(positions, portfolios):
            try:
                ctx = _context(positions, portfolios)
                if ctx is not None:
                    key = (scope, st.session_state.eq_md_generation, st.session_state.eq_ctx_key)
                    if st.session_state.get("daily_live_key") != key:
                        live = daily.capture(ctx, names)
                        # The reference request can fail without raising. Don't stamp old history as a new capture.
                        live = live.loc[live.index.intersection(ctx["md"].snapshot.get(
                            "PX_LAST", pd.Series(dtype=float)).dropna().index)]
                        st.session_state.daily_live = live
                        st.session_state.daily_live_key = key
                    frame = st.session_state.daily_live
                    if not frame.empty:
                        captured = loaded_at
                        if not positions.empty:
                            result = _result(ctx)
                        if st.session_state.get("daily_saved_key") != key:
                            daily.save_snapshot(scope, captured, frame)
                            st.session_state.daily_saved_key = key
                    else:
                        st.warning("No current Bloomberg stock quotes were returned for this screen.")
            except Exception as exc:
                st.warning(f"Live stock screen or trades unavailable: {exc}")
        snapshots = daily.load_snapshots(scope, day)
        if captured is None and snapshots:
            captured, frame = next(iter(snapshots.values()))
            st.info("Showing the last saved signal capture. Refresh for current quotes"
                    + (" and engine-backed trades." if not positions.empty else "."))
        if captured is not None:
            frame, dates = daily.add_changes(frame, captured, snapshots)
    _restore_dashboard_widgets(frame)
    _save_dashboard_widgets()
    view.render(history, frame, captured, dates, ctx, result, values, analytics_page,
                recommendation_renderer=render_recommendations, can_recommend=result is not None and ctx is not None,
                watchlist_only=positions.empty and bool(names))
    _save_dashboard_widgets()


def _weights(ctx: dict) -> pd.Series:
    h = ctx["holdings"]
    w = h["MV CHF"].fillna(0.0) / ctx["sleeve"] if ctx["sleeve"] else h["MV CHF"] * 0.0
    return w[w != 0]


def _status_style(value):
    return ui.status_style(value)


def _pnl_style(value):
    return ui.pnl_style(value)


def _stress_table(df: pd.DataFrame):
    st.dataframe(df.style.format("{:,.0f}").map(_pnl_style), width="stretch")


def _metric(col, label, before, after, fmt, scale=1.0, unit="", inverse=True, help=None):
    if after is None or not np.isfinite(after):
        col.metric(label, "n/a", help=help, border=True)
        return
    delta = None
    if before is not None and np.isfinite(before):
        delta = f"{(after - before) * scale:+.2f}{unit}"
    col.metric(label, fmt.format(after), delta, delta_color="inverse" if inverse else "normal", help=help,
               border=True)


def _excel_bytes(sheets: list) -> bytes:
    """sheets: list of (name, DataFrame, write_index)."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df, index in sheets:
            if df is None or df.empty:
                continue
            df.to_excel(xw, sheet_name=name[:31], index=index)
    return buf.getvalue()


def params_frame(values: dict) -> pd.DataFrame:
    rows = []
    for spec in P.PARAM_SPECS:
        v = values.get(spec.key, spec.default)
        rows.append({"Section": spec.section, "Parameter": spec.label, "Key": spec.key,
                     "Value": json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v,
                     "Default": json.dumps(spec.default, ensure_ascii=False) if isinstance(spec.default, (list, dict))
                     else spec.default})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------

def push_to_trade_entry(share_trades: pd.DataFrame, h: pd.DataFrame) -> int:
    """Append package share trades to the Trading workflow."""
    rows = []
    for _, r in share_trades.iterrows():
        q = float(r["QtyDelta"])
        if q == 0:
            continue
        t = r["Ticker"]
        ccy = h.at[t, "Position currency"] if t in h.index and "Position currency" in h.columns else None
        if ccy is None or pd.isna(ccy) or not str(ccy).strip():
            ccy = h.at[t, "Currency"] if t in h.index else ""
        rows.append({"Action": "BUY" if q > 0 else "SELL", "Ticker": t, "Custom ticker": "", "Quantity": abs(q),
                     "Position currency": str(ccy or "").upper()})
    if not rows:
        return 0
    existing = st.session_state.get("trade_entries")
    incoming = pd.DataFrame(rows)
    columns = ["Action", "Ticker", "Custom ticker", "Quantity", "Position currency"]
    for column in columns:
        if column not in incoming.columns:
            incoming[column] = ""
    incoming = incoming[columns]
    if existing is None or existing.empty:
        combined = incoming.copy()
    else:
        current = existing.copy()
        for column in columns:
            if column not in current.columns:
                current[column] = ""
        combined = pd.concat([current, incoming], ignore_index=True)
    st.session_state.trade_entries = combined
    st.session_state.pop("trade_entry_editor", None)
    st.session_state["pre_trade_portfolio_data"] = None
    st.session_state["pre_trade_last_status"] = None
    st.session_state["pre_trade_input_signature"] = None
    st.session_state.eq_trading_handoff_requested = True
    return len(rows)


def log_decisions(trades: pd.DataFrame, selected_ranks, chosen: list, status: str, values: dict) -> int:
    sel = trades[trades["Rank"].astype(int).isin([int(r) for r in selected_ranks])]
    if sel.empty:
        return 0
    impl = {(a["Ticker"], a["Intent"]): a["Structure"] for a in chosen if a.get("Linked to") == "trade"}
    labels = [impl.get((t, i), "Shares") for t, i in zip(sel["Ticker"], sel["Intent"])]
    n = 0
    for label in dict.fromkeys(labels):
        grp = sel[[lab == label for lab in labels]]
        n += dlog.log_trades(grp, status, values, implementation=label)
    return n


def _payoff_chart(alt: dict):
    pc = alt_mod.payoff_curve(alt)
    fig = go.Figure()
    after_hit = "Barrier not hit CHF" in pc
    fig.add_trace(go.Scatter(x=pc["Spot %"], y=pc["Alternative CHF"], line=dict(color=ui.BLUE),
                             name="Alternative: barrier hit" if after_hit else "Alternative"))
    fig.add_trace(go.Scatter(x=pc["Spot %"], y=pc["Shares CHF"], name="Shares only",
                             line=dict(color=ui.AMBER, dash="dash")))
    if after_hit:
        fig.add_trace(go.Scatter(x=pc["Spot %"], y=pc["Barrier not hit CHF"], name="Alternative: barrier not hit",
                                 line=dict(color=ui.GREEN)))
    fig.update_xaxes(title_text="Spot move at expiry", tickformat=".0%")
    fig.update_yaxes(title_text="P&L from today (CHF)", zeroline=True)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=45, b=10), title="Payoff at expiry",
                      hovermode="x unified", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")


def _greeks_chart(alt: dict):
    gc = alt_mod.greeks_curve(alt)
    titles = ("Delta (shares)", "Gamma (shares per 1% move)", "Vega (CHF/vol pt)", "Theta (CHF/day)")
    fig = make_subplots(rows=2, cols=2, shared_xaxes="all", subplot_titles=titles,
                        horizontal_spacing=0.16, vertical_spacing=0.18)
    for i, title in enumerate(titles):
        row, col = i // 2 + 1, i % 2 + 1
        fig.add_trace(go.Scatter(x=gc["Spot %"], y=gc[title], name="Alternative", legendgroup="alt",
                                 showlegend=i == 0, line=dict(color=ui.BLUE)), row=row, col=col)
        shares = gc["Shares only delta"] if i == 0 else np.zeros(len(gc))
        fig.add_trace(go.Scatter(x=gc["Spot %"], y=shares, name="Shares only", legendgroup="shares",
                                 showlegend=i == 0, line=dict(color=ui.AMBER, dash="dash")), row=row, col=col)
        fig.update_xaxes(tickformat=".0%", title_text="Spot move" if row == 2 else None, row=row, col=col)
    fig.update_annotations(font_size=12)
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=75, b=10), title="Greeks across spot (today)",
                      hovermode="x unified", legend=dict(orientation="h", y=-0.24))
    st.plotly_chart(fig, width="stretch")


def _eligibility_help(values: dict) -> str:
    rich, cheap, steep, oi = (P.get(values, f"vol.{key}") for key in
                              ("iv_rich_pct", "iv_cheap_pct", "skew_steep_pct", "min_open_interest"))
    return (
        f"Listed options need 3M ATM IV and at least {oi:,.0f} total call + put open interest. "
        f"Rich IV is at or above percentile {rich:g}; cheap IV is at or below {cheap:g}; "
        f"steep put skew is at or above {steep:g}.\n\n"
        "Covered calls need rich IV; cash-secured puts need rich IV or steep skew; risk reversals need steep skew; "
        "long calls need cheap IV; collars must not be flagged as steep skew; put spreads must not be flagged "
        "as rich IV. Reverse convertibles need rich IV and an IV surface. Hold ideas also pass the listed-liquidity "
        "screen. Structures must be enabled and match the trade intent. Eligibility is not a guardrail pass."
    )


@st.fragment
def _alternative_charts(ids: list, by_id: dict, default: int, key: str):
    """Chart picker plus payoff / Greeks; a fragment so switching the charted idea skips a full rerun."""
    pid = st.selectbox("Alternative to chart", ids, index=ids.index(default), key=key,
                       format_func=lambda i: f"{i}: {by_id[i]['Ticker']} - {by_id[i]['Structure']} "
                                             f"({by_id[i]['Intent']})")
    alt = by_id[pid]
    payoff, greeks = st.columns(2)
    with payoff.container(border=True):
        _payoff_chart(alt)
        st.caption("P&L on the shares affected by this decision and any option or note legs. "
                   "The dashed line is what remains after the share trade (or holding without an overlay). "
                   "Excludes dividends, cash interest and trading costs.")
    with greeks.container(border=True):
        _greeks_chart(alt)
        st.caption("Spot scenarios keep today's tenor, strike IVs and FX fixed. For notes, these are option "
                   "sensitivities only, excluding issuer and funding risk; above a continuous barrier the "
                   "Greeks assume it has not yet been hit.")


def render_recommendations(ctx: dict, res: dict, *, focus: str | None = None, full_package: bool = False):
    """Render focused idea review and/or the complete recommendation package."""
    values = _values()
    h = ctx["holdings"]
    trades = res["trades"]
    alts = res["alternatives"]
    if focus:
        st.subheader(f"Focused review · {focus}")
        if focus in res["targets"].index:
            st.dataframe(res["targets"].loc[[focus]], width="stretch")
            if not trades.empty and focus in trades["Ticker"].values:
                st.dataframe(trades.loc[trades["Ticker"].eq(focus)], hide_index=True, width="stretch")
        focused_alts = [alt for alt in alts if alt["Ticker"] == focus]
        focused_frame = alt_mod.to_frame(focused_alts, eligible_only=False)
        if not focused_frame.empty:
            st.dataframe(focused_frame, hide_index=True, width="stretch")
            by_id = {alt["Id"]: alt for alt in focused_alts}
            ids = focused_frame["Id"].astype(int).tolist()
            _alternative_charts(ids, by_id, ids[0], f"eq_focused_payoff_{st.session_state.eq_res_key}")
        elif focus not in res["targets"].index and (trades.empty or focus not in trades["Ticker"].values):
            st.info("No engine target, share trade or implementation alternative is available for this ticker.")
    if not full_package:
        return
    st.header("Full recommendation package")
    st.caption("Share trades first. Option or structured-note alternatives are proposed only where the vol regime "
               "justifies them, and each one replaces its share trade when selected.")
    rb, ra = res["risk_before"] or {}, res["risk_after"] or {}
    rkey = st.session_state.eq_res_key

    c = st.columns(5)
    c[0].metric("Equity sleeve (CHF)", f"{ctx['sleeve']:,.0f}", border=True)
    _metric(c[1], "Realized vol (annualized)", rb.get("vol"), ra.get("vol"), "{:.1%}", 100, " pts",
            help="Annualized historical covariance of weekly CHF returns over the configured lookback, applied to "
                 "current and post-sheet weights. After is hypothetical. Holdings without price coverage are excluded.")
    _metric(c[2], "Beta", rb.get("beta"), ra.get("beta"), "{:.2f}")
    _metric(c[3], "Effective N", rb.get("effective_n"), ra.get("effective_n"), "{:.1f}", inverse=False,
            help="Equivalent number of equal-weight holdings: 1 / sum(weight squared), using positive weights "
                 "rescaled to sum to 100%. This measures concentration, not correlations.")
    c[4].metric("Cash after share sheet (CHF)", f"{res['cash_after']:,.0f}", border=True,
                help="Configured available cash + share sale proceeds - share purchases - estimated trading costs. "
                     "Uses rows marked On sheet, not your selections, option premiums or collateral.")
    st.caption("Current vs after all rows marked On sheet. The package check below reflects your selection.")

    score_help = ("Score from -100 to +100 (0 = no positive or negative evidence): Fundamentals, Momentum, Risk "
                  "and Analysts, judged on the stock's own numbers and against its Bloomberg peers. Missing data "
                  "counts as 0; stocks with too little data are not rated and treated as 0 here. "
                  "See Risk & signals for the breakdown.")
    _score_status(ctx, values)

    with st.expander("Targets and drift", expanded=False):
        tg = res["targets"].sort_values("Drift", key=abs, ascending=False)
        st.dataframe(tg, width="stretch",
                     column_config={"Weight": ui.bar_column(tg[["Weight", "Target"]], "percent"),
                                    "Target": ui.bar_column(tg[["Weight", "Target"]], "percent"),
                                    "Drift": ui.bar_column(tg["Drift"], "percent", signed=True),
                                    "Score": ui.bar_column(tg["Score"], "%+.0f", signed=True, help=score_help)})

    st.subheader("Trade sheet (shares)")
    selected_ranks = []
    if trades.empty:
        st.success("No trades: the portfolio is within its bands and limits.")
    else:
        view = trades.copy()
        view.insert(0, "Select", view["On sheet"].astype(bool))
        # Direction is carried by Action; the bar shows size.
        view["Notional CHF"] = view["Notional CHF"].abs()
        weights = view[["Weight now", "Target", "Weight after"]]
        amber = dict(color=ui.AMBER)
        edited = st.data_editor(
            ui.styled(view, "Action"), hide_index=True, width="stretch",
            key=f"eq_trades_{rkey}", disabled=[col for col in view.columns if col != "Select"],
            column_config={"Weight now": ui.bar_column(weights, "percent"),
                           "Target": ui.bar_column(weights, "percent"),
                           "Weight after": ui.bar_column(weights, "percent"),
                           "Notional CHF": ui.bar_column(view["Notional CHF"], "%,d",
                                                         help="Trade size in CHF; the direction is in Action."),
                           "Score": ui.bar_column(view["Score"], "%+.0f", signed=True, help=score_help),
                           "Cost CHF": ui.bar_column(view["Cost CHF"], "%,d", **amber),
                           "% ADV": ui.bar_column(view["% ADV"], "percent", **amber,
                                                  help="Trade quantity as a share of 30-day average daily volume."),
                           "Days to execute": ui.bar_column(view["Days to execute"], "%d", **amber),
                           "Quantity": st.column_config.NumberColumn(format="%,d")},
        )
        selected_ranks = edited.loc[edited["Select"], "Rank"].astype(int).tolist()
        st.caption(f"{len(selected_ranks)} of {len(trades)} trades selected. Rows with 'On sheet' unticked fall "
                   "below the ticket or priority limits.")

    st.subheader("Implementation alternatives")
    eligible_only = st.toggle("Eligible only", value=True, key="eq_alt_eligible", help=_eligibility_help(values))
    adf = alt_mod.to_frame(alts, eligible_only)
    by_id = {a["Id"]: a for a in alts}
    sel_ids = []
    if adf.empty:
        st.info("No alternatives for the current trades and vol regime: implement in shares.")
    else:
        adf.insert(0, "Select", False)
        edited_a = st.data_editor(
            adf, hide_index=True, width="stretch", key=f"eq_alts_{rkey}_{eligible_only}",
            disabled=[col for col in adf.columns if col != "Select"],
            column_config={"Option notional CHF": ui.bar_column(adf["Option notional CHF"], "%,d"),
                           "Premium CHF": ui.bar_column(adf["Premium CHF"], "%,d", signed=True,
                                                        help="Positive = premium received, negative = paid."),
                           "Delta-eq CHF": CHF, "Cash now CHF": CHF,
                           "Cash reserved CHF": CHF,
                           "Premium % p.a.": ui.bar_column(adf["Premium % p.a."], "percent", signed=True),
                           "Delta vs share trade": st.column_config.NumberColumn(format="%.2f"),
                           "Vega CHF/pt": CHF, "Theta CHF/day": CHF,
                           "Breakevens": st.column_config.TextColumn(help="Trade-level estimate; the chart also "
                                                                    "includes retained shares.")},
        )
        picked = edited_a[edited_a["Select"]]
        dup = picked[picked.duplicated(["Ticker", "Intent"], keep="first")]
        if not dup.empty:
            st.warning("Only one alternative per ticker and intent is used; ignored Id(s): "
                       + ", ".join(str(i) for i in dup["Id"]))
        sel_ids = picked.drop_duplicates(["Ticker", "Intent"])["Id"].astype(int).tolist()
        ids = adf["Id"].astype(int).tolist()
        default = sel_ids[0] if sel_ids else ids[0]
        _alternative_charts(ids, by_id, default, f"eq_payoff_{rkey}_{eligible_only}")

    st.subheader("Package check")
    include_book = st.toggle("Include the existing overlay book", value=True, key="eq_include_book")
    try:
        book_items = ov.to_items(_overlay_df(), h, ctx["md"], values) if include_book else []
        pkg = ec.build_package(h, trades, selected_ranks, alts, sel_ids, book_items)
        guard = gr.evaluate(h, pkg["share_trades"], pkg["items"], values, pkg["intent_tickers"])
        before = stress_mod.stress_grid(h, h["Qty"].astype(float), book_items, ctx["betas"], values)
        after = stress_mod.stress_grid(h, pkg["qty_after"], pkg["items"], ctx["betas"], values)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        _show_error("Package check failed", exc)
        return

    n_breach = int((guard["Status"] == "BREACH").sum())
    n_warn = int((guard["Status"] == "WARN").sum())
    if n_breach:
        st.error(f"{n_breach} guardrail breach(es), {n_warn} warning(s).")
    elif n_warn:
        st.warning(f"No breach, {n_warn} warning(s).")
    else:
        st.success("All guardrails OK.")
    only_issues = st.toggle("Breaches and warnings only", value=True, key="eq_guard_only")
    shown = guard[guard["Status"] != "OK"] if only_issues else guard
    if not shown.empty:
        st.dataframe(shown.style.map(_status_style, subset=["Status"]).format({"Value": "{:,.2f}"}, na_rep=""),
                     width="stretch", hide_index=True)

    st.markdown("**Stress P&L (CHF): spot shock x vol shift**")
    t_after, t_delta, t_before = st.tabs(["After package", "Change vs current", "Current"])
    with t_after:
        _stress_table(after)
    with t_delta:
        _stress_table(after - before)
    with t_before:
        _stress_table(before)

    st.subheader("Actions")
    a1, a2, a3 = st.columns(3)
    with a1:
        if st.button("Send share trades to Trading", width="stretch", disabled=pkg["share_trades"].empty,
                     help="Appends the package's share trades (alternatives excluded) and opens Trading to review "
                          "and evaluate them."):
            n = push_to_trade_entry(pkg["share_trades"], h)
            st.success(f"{n} trade(s) added to Trading.")
    with a2:
        status = st.selectbox("Log selected trades as", dlog.STATUSES, key="eq_log_status")
        if st.button("Log decisions", width="stretch", disabled=not selected_ranks):
            n = log_decisions(trades, selected_ranks, pkg["chosen"], status, values)
            st.success(f"{n} decision(s) logged as {status}.")
    with a3:
        chosen_df = alt_mod.to_frame(pkg["chosen"], eligible_only=False)
        xls = _excel_bytes([
            ("Trades", trades[trades["Rank"].isin(selected_ranks)] if selected_ranks else trades, False),
            ("Alternatives selected", chosen_df, False),
            ("Alternatives all", alt_mod.to_frame(alts, eligible_only=False), False),
            ("Guardrails", guard, False),
            ("Stress after", after, True),
            ("Stress change", after - before, True),
            ("Targets", res["targets"], True),
            ("Signals", ctx["signals"], True),
            ("Vol", ctx["vol"], True),
            ("Parameters", params_frame(values), False),
        ])
        st.download_button("Download Excel", data=xls, width="stretch",
                           file_name=f"equalizer_recommendations_{datetime.now():%Y%m%d}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ---------------------------------------------------------------------------
# Risk & signals
# ---------------------------------------------------------------------------

def _score_status(ctx: dict, values: dict):
    """Data-age warning and count of stocks without a score."""
    last, warning = signals_mod.data_age(ctx.get("md"), values)
    if warning:
        st.warning(warning)
    out = signals_mod.excluded(ctx.get("signals"))
    note = f"Market data last updated {last:%Y-%m-%d}." if last is not None else ""
    if not out.empty:
        note += (f" {len(out)} name(s) have no Score (too little data, or funds) and are treated as neutral: "
                 f"{', '.join(out.index)}. See Risk & signals.")
    if note:
        st.caption(note.strip())


def _signals_section(ctx: dict, h: pd.DataFrame):
    values = ctx["values"]
    weights = signals_mod.group_weights(values)
    last, warning = signals_mod.data_age(ctx["md"], values)
    if warning:
        st.warning(warning)
    st.caption(
        "Score runs from -100 to +100; 0 means no positive or negative evidence. It ranks names by attractiveness "
        "over the next 3-6 months; it is not a return forecast or a trading instruction. "
        f"Groups: Fundamentals {weights['fundamentals']:.0%}, Momentum {weights['momentum']:.0%}, "
        f"Risk {weights['risk']:.0%} (penalty only), Analysts {weights['analysts']:.0%}. Each input is judged on "
        "the stock's own numbers and against at least three Bloomberg peers, half each. Missing inputs count as 0. "
        f"Stocks below {P.get(values, 'signals.min_coverage_pct'):.0f}% coverage are not rated. "
        + (f"Market data last updated {last:%Y-%m-%d}." if last is not None else ""))
    sigs = ctx["signals"].join(h[["Description"]], how="left")
    groups = [g.label for g in signals_mod.GROUPS]
    first = ["Description", "Score", *groups, "Coverage", "Missing inputs", "Absolute score", "Peer score",
             "Bloomberg peer count", "Peer signals available", "Flags"]
    first = [c for c in first if c in sigs.columns]
    rated = sigs.loc[sigs["Rating status"].eq("Rated")]
    rated = rated[first + [c for c in rated.columns if c not in first and c != "Rating status"]]
    rated = rated.sort_values("Score", ascending=False)
    points = rated[["Score", *groups]]
    st.dataframe(rated, width="stretch",
                 column_config={**{k: PCT for k in ("Momentum 6m", "EPS revision", "Rel. strength", "vs 6m MA",
                                                    "Drawdown 52w")},
                                **{k: ui.bar_column(points, "%+.0f", signed=True) for k in points.columns},
                                "Absolute score": st.column_config.NumberColumn(format="%+.0f"),
                                "Peer score": st.column_config.NumberColumn(format="%+.0f"),
                                "Coverage": st.column_config.NumberColumn(format="%.0f%%"),
                                **{c: st.column_config.NumberColumn(format="%+.2f")
                                   for c in ("Analyst chg 1W", "Analyst chg 4W", "Analyst chg 3M")},
                                "Analyst rating": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Group columns add up to Score. Absolute and Peer score are the two halves (Score = their average).")
    out = signals_mod.excluded(sigs).join(h[["Description"]], how="left")
    st.markdown(f"**Not rated ({len(out)})**")
    if out.empty:
        st.caption("Every stock has enough data to be rated.")
    else:
        st.dataframe(out[["Description", "Rating status", "Coverage", "Missing inputs"]], width="stretch",
                     column_config={"Coverage": st.column_config.NumberColumn(format="%.0f%%")})
        st.caption("These names get no Score and are treated as neutral (0) by the trade engine: never an entry, "
                   "never an exit on score.")


def tab_risk(portfolios: tuple):
    st.header("Risk & signals")
    positions, ctx, _ = _prepare(portfolios, "risk")
    if ctx is None:
        return
    h = ctx["holdings"]
    focus = st.session_state.get("daily_focus_risk")
    if focus in ctx["signals"].index:
        with st.expander(f"Dashboard focus: {focus}", expanded=True):
            st.dataframe(ctx["signals"].loc[[focus]].T.rename(columns={focus: "Signal value"}).astype(str),
                         width="stretch")
    w = _weights(ctx)
    if ctx["cov"].empty:
        st.warning("Not enough price history to estimate risk.")
        return
    decomp, summ = rk.decompose(w, ctx["cov"], ctx["betas"])
    c = st.columns(4)
    c[0].metric("Realized vol (annualized)", f"{summ.get('vol', np.nan):.1%}", border=True,
                help="Annualized historical covariance of weekly CHF returns over the configured lookback.")
    c[1].metric("Beta", f"{summ.get('beta', np.nan):.2f}", border=True)
    c[2].metric("Effective N", f"{summ.get('effective_n', np.nan):.1f}", border=True)
    c[3].metric("Weight covered by history", f"{summ.get('covered_weight', np.nan):.1%}", border=True)

    decomp = decomp.join(h[["Description", "Sector"]], how="left").sort_values("Risk contrib", ascending=False)
    st.subheader("Risk decomposition")
    top = decomp.head(20)
    fig = go.Figure([go.Bar(x=top.index, y=top["Weight"] * 100, name="Weight %"),
                     go.Bar(x=top.index, y=top["% of risk"] * 100, name="% of risk")])
    fig.update_layout(barmode="group", height=360, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="%",
                      legend=dict(orientation="h", y=1.1))
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")
    shares = decomp[["Weight", "% of risk"]]
    st.dataframe(decomp[["Description", "Sector"] + [col for col in decomp.columns if col not in ("Description", "Sector")]],
                 width="stretch",
                 column_config={"Weight": ui.bar_column(shares, "percent"), "Vol": PCT, "MCR": PCT,
                                "Risk contrib": ui.bar_column(decomp["Risk contrib"], "percent", signed=True),
                                "% of risk": ui.bar_column(shares, "percent", color=ui.AMBER),
                                "Risk / weight": st.column_config.NumberColumn(format="%.2f"),
                                "Beta": st.column_config.NumberColumn(format="%.2f")})

    s1, s2 = st.columns(2)
    with s1:
        st.subheader("Sectors")
        sec = decomp.groupby("Sector", dropna=False)[["Weight", "% of risk"]].sum().sort_values("Weight", ascending=False)
        st.dataframe(sec, width="stretch", column_config={"Weight": ui.bar_column(sec, "percent"),
                                                          "% of risk": ui.bar_column(sec, "percent", color=ui.AMBER)})
    with s2:
        st.subheader("Correlation clusters")
        cs = rk.cluster_summary(ctx["clusters"], w, ctx["returns"], names=h["Description"].to_dict())
        cs = cs[cs["N"] > 1] if not cs.empty else cs
        if cs.empty:
            st.caption("No cluster above the correlation threshold.")
        else:
            st.dataframe(cs, width="stretch", hide_index=True,
                         column_config={"Weight": PCT, "Avg corr": st.column_config.NumberColumn(format="%.2f")})

    fb = ctx["factor_betas"]
    if fb is not None and not fb.empty:
        st.subheader("Factor betas")
        port = fb.mul(w.reindex(fb.index).fillna(0.0), axis=0).sum().to_frame("Portfolio").T
        st.dataframe(port, width="stretch")
        with st.expander("By name"):
            st.dataframe(fb.join(h["Description"], how="left"), width="stretch")

    st.subheader("Signals")
    _signals_section(ctx, h)
    with st.expander("Bloomberg peer lists"):
        md = ctx["md"]
        rows = [{"Ticker": t, "Fetched (UTC)": entry.fetched_at.strftime("%Y-%m-%d %H:%M"),
                 "Bloomberg list": ", ".join(entry.tickers) or "No peers returned",
                 "Scoring peer group": ", ".join(md.peer_groups.get(t, ())) or "None"}
                for t, entry in md.peer_lists.items()]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        else:
            st.caption("No Bloomberg peer lists available. Scores use the standalone signals.")

    st.subheader("ETF look-through overlap")
    if st.toggle("Compute overlap between funds and direct holdings", value=False, key="eq_overlap"):
        try:
            lt = dc.load_positions(True, portfolios)
            overlap = rk.etf_overlap(positions, lt, ctx["sleeve"])
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            _show_error("Look-through failed", exc)
            return
        if overlap is None or overlap.empty:
            st.caption("No overlap between fund constituents and direct holdings.")
        else:
            st.dataframe(overlap, width="stretch")


# ---------------------------------------------------------------------------
# Vol dashboard
# ---------------------------------------------------------------------------

def tab_vol_dashboard(portfolios: tuple):
    st.header("Vol dashboard")
    _, ctx, _ = _prepare(portfolios, "vol")
    if ctx is None:
        return
    h = ctx["holdings"]
    vt = ctx["vol"].copy()
    if vt.empty:
        st.info("No implied vol data.")
        return
    vt.insert(0, "Description", h["Description"].reindex(vt.index))
    vt.insert(1, "Weight", (h["MV CHF"] / ctx["sleeve"]).reindex(vt.index))
    regimes = sorted(vt["Vol regime"].dropna().unique().tolist())
    focus = st.session_state.get("daily_focus_vol")
    selected = st.session_state.get("eq_vol_regimes")
    if selected is not None:
        selected = [r for r in selected if r in regimes]
        st.session_state.eq_vol_regimes = selected
    if focus in vt.index:
        st.session_state.pop("daily_focus_vol")
        st.session_state.eq_vol_name = focus
        regime = vt.at[focus, "Vol regime"]
        if selected is not None:
            selected = [r for r in selected if r in regimes]
            if pd.notna(regime) and regime not in selected:
                selected.append(regime)
            st.session_state.eq_vol_regimes = selected
    pick = st.multiselect("Vol regime", regimes, default=regimes, key="eq_vol_regimes")
    shown = vt[vt["Vol regime"].isin(pick)]

    sc = shown.dropna(subset=["IV pct", "Skew pct"])
    if not sc.empty:
        fig = go.Figure()
        for regime, grp in sc.groupby("Vol regime"):
            size = (grp["Weight"].fillna(0.0).clip(lower=0.0) * 400 + 6).clip(upper=40)
            fig.add_trace(go.Scatter(x=grp["IV pct"], y=grp["Skew pct"], mode="markers", name=regime,
                                     marker=dict(size=size), text=grp.index,
                                     hovertemplate="%{text}<br>IV pct %{x:.0f}<br>Skew pct %{y:.0f}<extra></extra>"))
        v = _values()
        fig.add_vline(x=float(P.get(v, "vol.iv_rich_pct")), line_dash="dot", line_color=ui.MUTED)
        fig.add_vline(x=float(P.get(v, "vol.iv_cheap_pct")), line_dash="dot", line_color=ui.MUTED)
        fig.add_hline(y=float(P.get(v, "vol.skew_steep_pct")), line_dash="dot", line_color=ui.MUTED)
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="ATM IV percentile",
                          yaxis_title="Put skew percentile", xaxis_range=[0, 100], yaxis_range=[0, 100])
        with st.container(border=True):
            st.plotly_chart(fig, width="stretch")

    st.dataframe(shown, width="stretch",
                 column_config={"Weight": PCT, "Div yield": st.column_config.NumberColumn(format="%.2f%%"),
                                "Open interest": st.column_config.NumberColumn(format="%,d"),
                                **{k: st.column_config.NumberColumn(format="%.1f") for k in (
                                    "IV 1M", "IV 3M", "IV 6M", "Put skew 3M", "Call skew 3M", "Skew 90-110 3M",
                                    "Term slope 6M-1M", "RV 20D", "RV 60D", "VRP (IV1M-RV20)", "IV pct", "Skew pct")}})

    st.subheader("IV and skew history")
    names = shown.index.tolist() or vt.index.tolist()
    selected_name = st.session_state.get("eq_vol_name")
    if selected_name in vt.index and selected_name not in names and pd.isna(vt.at[selected_name, "Vol regime"]):
        names.append(selected_name)
    t = st.selectbox("Name", names, format_func=lambda x: f"{x} - {vt.at[x, 'Description']}", key="eq_vol_name")
    hist = vol_mod.iv_history(ctx["md"], t)
    if hist.empty:
        st.caption("No IV history stored for this name.")
        return
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.05)
    for col in ("90% 3M", "ATM 3M", "110% 3M"):
        if col in hist.columns:
            fig.add_trace(go.Scatter(x=hist.index, y=hist[col], name=col), row=1, col=1)
    if "Put skew" in hist.columns:
        fig.add_trace(go.Scatter(x=hist.index, y=hist["Put skew"], name="Put skew (90-ATM)"), row=2, col=1)
    fig.update_layout(height=480, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified")
    fig.update_yaxes(title_text="IV (vol pts)", row=1, col=1)
    fig.update_yaxes(title_text="Skew", row=2, col=1)
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Overlay book
# ---------------------------------------------------------------------------

def tab_overlays(portfolios: tuple):
    st.header("Overlay book")
    st.caption("Listed options and reverse convertibles held against the equity sleeve, saved to "
               + ("your session workspace" if runtime.is_stored() else "config/overlays.json")
               + ". Options: Quantity = number of underlying shares (contracts x multiplier). "
               "Reverse convertible: Quantity = nominal in the underlying's quote currency.")
    df = _overlay_df()
    df["Expiry"] = pd.to_datetime(df["Expiry"], errors="coerce")
    edited = st.data_editor(
        df, num_rows="dynamic", hide_index=True, width="stretch", key="eq_overlay_editor",
        column_config={
            "Underlying": st.column_config.TextColumn("Underlying", help="Bloomberg ticker, e.g. 'AAPL UW Equity'."),
            "Instrument": st.column_config.SelectboxColumn("Instrument", options=list(ov.INSTRUMENTS)),
            "Side": st.column_config.SelectboxColumn("Side", options=list(ov.SIDES)),
            "Quantity": st.column_config.NumberColumn("Quantity", format="%,d"),
            "Strike": st.column_config.NumberColumn("Strike", format="%.2f"),
            "Barrier": st.column_config.NumberColumn("Barrier", format="%.2f", help="Reverse convertibles only."),
            "Expiry": st.column_config.DateColumn("Expiry", format="YYYY-MM-DD"),
            "Entry price": st.column_config.NumberColumn("Entry price", format="%.4f",
                                                         help="Option premium per share at entry."),
        },
    )
    b1, b2, _ = st.columns([1, 1, 2])
    with b1:
        if st.button("Save overlay book", type="primary", width="stretch"):
            ov.save(edited)
            st.session_state.eq_overlays = ov.load()
            st.session_state.pop("eq_overlay_editor", None)
            st.rerun()
    with b2:
        if st.button("Discard edits", width="stretch"):
            st.session_state.eq_overlays = ov.load()
            st.session_state.pop("eq_overlay_editor", None)
            st.rerun()
    with st.expander("Export / import the overlay book (JSON)"):
        st.download_button("Download overlay book", file_name="overlays.json", mime="application/json",
                           data=json.dumps(ov.to_records(edited), indent=2, ensure_ascii=False,
                                           default=str).encode("utf-8"))
        up = st.file_uploader("Overlay book file", type=["json"], key="eq_overlay_upload")
        if up is not None and st.button("Load uploaded overlay book"):
            try:
                st.session_state.eq_overlays = ov.from_records(json.loads(up.getvalue()))
            except ValueError as exc:
                st.error(f"Invalid overlay book: {exc}")
            else:
                st.session_state.pop("eq_overlay_editor", None)
                st.toast("Overlay book loaded. Click *Save overlay book* to keep it.")
                st.rerun()

    if _overlay_df().empty:
        st.info("The overlay book is empty.")
        return
    _, ctx, _ = _prepare(portfolios, "ovl")
    if ctx is None:
        return
    values = _values()
    h = ctx["holdings"]
    try:
        mon = ov.monitor(_overlay_df(), h, ctx["md"], values)
        items = ov.to_items(_overlay_df(), h, ctx["md"], values)
        guard = gr.evaluate(h, None, items, values, set())
        with_book = stress_mod.stress_grid(h, h["Qty"].astype(float), items, ctx["betas"], values)
        without = stress_mod.stress_grid(h, h["Qty"].astype(float), [], ctx["betas"], values)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user
        _show_error("Overlay monitor failed", exc)
        return

    st.subheader("Monitor")
    n_alerts = int((mon.get("Alerts", pd.Series(dtype=str)).fillna("") != "").sum()) if not mon.empty else 0
    if n_alerts:
        st.warning(f"{n_alerts} overlay(s) need attention.")
    st.dataframe(mon, width="stretch", hide_index=True,
                 column_config={"Spot / strike": PCT, "Distance to barrier": PCT, "% max profit": PCT,
                                "Delta CHF": CHF, "Vega CHF/pt": CHF, "MTM CHF": CHF, "P&L CHF": CHF,
                                "|Delta|": st.column_config.NumberColumn(format="%.2f")})

    st.subheader("Guardrails (current book)")
    issues = guard[guard["Status"] != "OK"]
    if issues.empty:
        st.success("All guardrails OK.")
    else:
        st.dataframe(issues.style.map(_status_style, subset=["Status"]).format({"Value": "{:,.2f}"}, na_rep=""),
                     width="stretch", hide_index=True)

    st.subheader("Stress P&L (CHF)")
    t1, t2 = st.tabs(["With overlays", "Overlay contribution"])
    with t1:
        _stress_table(with_book)
    with t2:
        _stress_table(with_book - without)


# ---------------------------------------------------------------------------
# Decision log
# ---------------------------------------------------------------------------

def tab_decision_log():
    st.header("Decision log")
    st.caption("Logged recommendations with their reference price. P&L vs do-nothing: for accepted trades, what the "
               "trade earned; for rejected or proposed ideas, what acting would have earned.")
    log = dlog.read()
    if log.empty:
        st.info("No decisions logged yet. Open the full-package review in Opportunities to log decisions.")
        return
    ctx = st.session_state.get("eq_ctx")
    if ctx is not None:
        try:
            portfolios = tuple(st.session_state.get("eq_selected_portfolios") or ())
            positions = _positions(portfolios) if portfolios else pd.DataFrame()
            if not market_compatible(positions, portfolios):
                invalidate_market()
                ctx = None
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            invalidate_market()
            ctx = None
            st.warning(f"Market data status unavailable: {exc}")
    if ctx is not None:
        h = ctx["holdings"]
        spot = h["Spot"].dropna().to_dict()
        unit_fx = (h["Unit CHF"] / h["Spot"]).replace([np.inf, -np.inf], np.nan).dropna().to_dict()
        view = dlog.performance(log, spot, unit_fx)
    else:
        view = log
        st.caption("Load market data in another tab to compute performance.")

    statuses = st.multiselect("Status", dlog.STATUSES, default=list(dlog.STATUSES), key="eq_log_filter")
    view = view[view["status"].isin(statuses)]
    if "P&L vs do-nothing CHF" in view.columns:
        c = st.columns(len(dlog.STATUSES))
        for col, s in zip(c, dlog.STATUSES):
            val = view.loc[view["status"] == s, "P&L vs do-nothing CHF"].sum(min_count=1)
            col.metric(f"{s}: P&L vs do-nothing (CHF)", "n/a" if pd.isna(val) else f"{val:,.0f}", border=True)
    styled = ui.styled(view, "action")
    if "P&L vs do-nothing CHF" in view.columns:
        styled = styled.map(ui.pnl_style, subset=["P&L vs do-nothing CHF"])
    st.dataframe(styled, width="stretch", hide_index=True,
                 column_config={"notional_chf": CHF, "P&L vs do-nothing CHF": CHF, "Move %": PCT})

    u1, u2, u3 = st.columns([2, 1, 1])
    with u1:
        ids = st.multiselect("Decision ids", log["id"].tolist(), key="eq_log_ids")
    with u2:
        new_status = st.selectbox("New status", dlog.STATUSES, key="eq_log_new_status")
    with u3:
        st.write("")
        if st.button("Update status", width="stretch", disabled=not ids):
            dlog.update_status(ids, new_status)
            st.rerun()
    st.download_button("Download CSV", data=view.to_csv(index=False).encode("utf-8"),
                       file_name=f"equalizer_decisions_{datetime.now():%Y%m%d}.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def _decimals(step: float) -> int:
    return max(0, -Decimal(str(step)).normalize().as_tuple().exponent)


def _set_params(new: dict):
    st.session_state.eq_params = P.normalize(new)
    for key in list(st.session_state.keys()):
        if str(key).startswith(PARAM_WIDGET_PREFIX):
            del st.session_state[key]
    st.rerun()


def _overrides_editor(spec: P.ParamSpec, value, help_text):
    base_key = f"{PARAM_WIDGET_PREFIX}base_{spec.key}"
    # The editor needs a stable input frame; feeding its own output back would replay the edits.
    if base_key not in st.session_state:
        st.session_state[base_key] = pd.DataFrame(value or [], columns=["Ticker", "Target %"])
    st.markdown(f"**{spec.label}**", help=help_text or None)
    edited = st.data_editor(st.session_state[base_key], num_rows="dynamic", hide_index=True, width="stretch",
                            key=f"{PARAM_WIDGET_PREFIX}{spec.key}",
                            column_config={"Ticker": st.column_config.TextColumn("Ticker"),
                                           "Target %": st.column_config.NumberColumn("Target %", min_value=0.0,
                                                                                     max_value=100.0, format="%.2f")})
    out = []
    for _, r in edited.iterrows():
        t = str(r.get("Ticker") or "").strip()
        v = pd.to_numeric(r.get("Target %"), errors="coerce")
        if t and t.lower() not in ("nan", "none") and pd.notna(v):
            out.append({"Ticker": t, "Target %": float(v)})
    return out


def param_widget(spec: P.ParamSpec, value):
    key = f"{PARAM_WIDGET_PREFIX}{spec.key}"
    help_text = spec.help
    if spec.key in ec.DATA_PARAM_KEYS:
        help_text = (help_text + " " if help_text else "") + "Changing this requires a market-data refresh."
    help_text = help_text or None
    if spec.kind == "float":
        step = float(spec.step) if spec.step else 0.1
        kw = {k: float(v) for k, v in (("min_value", spec.min), ("max_value", spec.max)) if v is not None}
        return float(st.number_input(spec.label, value=float(value), step=step, format=f"%.{_decimals(step)}f",
                                     key=key, help=help_text, **kw))
    if spec.kind == "int":
        kw = {k: int(v) for k, v in (("min_value", spec.min), ("max_value", spec.max)) if v is not None}
        return int(st.number_input(spec.label, value=int(value), step=int(spec.step or 1), key=key, help=help_text,
                                   **kw))
    if spec.kind == "bool":
        return bool(st.toggle(spec.label, value=bool(value), key=key, help=help_text))
    if spec.kind == "select":
        options = list(spec.options)
        return st.selectbox(spec.label, options, index=options.index(value) if value in options else 0, key=key,
                            help=help_text)
    if spec.kind == "text":
        return st.text_input(spec.label, value=str(value), key=key, help=help_text)
    if spec.key == "portfolio.target_overrides":
        return _overrides_editor(spec, value, help_text)
    text = st.text_area(spec.label, value="\n".join(str(v) for v in (value or [])), key=key, help=help_text,
                        height=100)
    return [t.strip() for line in text.splitlines() for t in line.split(",") if t.strip()]


def tab_parameters():
    st.header("Parameters")
    values = dict(st.session_state.eq_params)
    saved = P.load()
    where = "your session workspace" if runtime.is_stored() else P.PARAMS_PATH
    st.caption(f"Changes apply immediately to this session. Save to persist them in {where}.")

    b = st.columns(4)
    save_clicked = b[0].button("Save", type="primary", width="stretch")
    if b[1].button("Revert to saved", width="stretch"):
        _set_params(saved)
    if b[2].button("Reset to defaults", width="stretch"):
        _set_params(P.defaults())
    b[3].download_button("Download JSON", width="stretch", file_name="equalizer_params.json", mime="application/json",
                         data=json.dumps(P.to_saved(values), indent=2, ensure_ascii=False).encode("utf-8"))
    notice = st.session_state.get("eq_params_notice")
    if notice:
        st.warning(notice)

    with st.expander("Load parameters from a JSON file"):
        up = st.file_uploader("Parameter file", type=["json"], key="eq_params_upload")
        if up is not None and st.button("Apply uploaded parameters"):
            try:
                raw = json.load(up)
            except ValueError as exc:
                st.error(f"Invalid JSON: {exc}")
            else:
                reset = []
                uploaded = P.from_saved(raw if isinstance(raw, dict) else {}, reset)
                st.session_state.eq_params_notice = P.reset_notice(reset)
                _set_params(uploaded)

    for i, section in enumerate(P.SECTIONS):
        specs = [s for s in P.PARAM_SPECS if s.section == section]
        with st.expander(section, expanded=(i == 0)):
            scalars = [s for s in specs if s.kind != "list"]
            cols = st.columns(2)
            for j, spec in enumerate(scalars):
                with cols[j % 2]:
                    values[spec.key] = param_widget(spec, values.get(spec.key, spec.default))
            for spec in (s for s in specs if s.kind == "list"):
                values[spec.key] = param_widget(spec, values.get(spec.key, spec.default))

    values = P.normalize(values)
    st.session_state.eq_params = values
    if save_clicked:
        P.save(values)
        saved = values
        st.session_state.eq_params_notice = ""
        st.success("Parameters saved.")
    if values != saved:
        st.info("Unsaved changes (active in this session only).")

    changed = params_frame(values)
    defaults = P.defaults()
    changed = changed[[values[k] != defaults[k] for k in changed["Key"]]]
    with st.expander(f"Differences from defaults ({len(changed)})"):
        if changed.empty:
            st.caption("All parameters at their defaults.")
        else:
            st.dataframe(changed.astype(str), width="stretch", hide_index=True)
