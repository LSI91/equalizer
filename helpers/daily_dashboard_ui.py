"""Compact dashboard views; all signal and implementation data comes from shared analytics."""

import pandas as pd
import streamlit as st

from . import daily_dashboard as daily
from . import params, runtime

PERCENT = st.column_config.NumberColumn(format="percent")
POINTS = st.column_config.NumberColumn(format="%+.2f")
SCORE = st.column_config.NumberColumn(format="%+.0f")
PERCENTILE = st.column_config.NumberColumn(format="%.0f")
COLUMNS = {
    **{c: PERCENT for c in ("Return 1D", "Return 1W", "Prior week", "Momentum 6m", "EPS 1D", "EPS 1W",
                           "EPS revision", "1D", "1W")},
    **{c: POINTS for c in ("Fwd P/E z (own hist)", "IV 3M", "Put skew 3M",
                          "VRP (IV1M-RV20)", *(f"{m} {h}" for m in daily.SNAPSHOT_METRICS for h in ("1D", "1W")))},
    **{c: SCORE for c in ("Score", "Score 1D", "Score 1W")},
    "Coverage": st.column_config.NumberColumn(format="%.0f%%"),
    "IV pct": PERCENTILE, "Skew pct": PERCENTILE,
    "EPS revision": st.column_config.NumberColumn("EPS revision (configured window)", format="percent"),
}

DISCOVERY_KEYS = ("daily_horizon", "daily_limit", "daily_source", "daily_sectors", "daily_search", "daily_earnings",
                  "daily_focus", "daily_idea", "daily_radar", "daily_liquid")

# Do not redraw the dashboard refresh control after discovery has switched to
# focused recommendation review. Standalone recommendation controls remain intact.
_original_st_button = st.button
def _opportunities_button(*args, **kwargs):
    if kwargs.get("key") == "daily_refresh" and st.session_state.get("daily_review"):
        return False
    return _original_st_button(*args, **kwargs)
st.button = _opportunities_button


@st.cache_data(ttl=60, max_entries=4, show_spinner=False)
def cached_pulse(day):
    return daily.pulse_history(day)


def _table(frame, columns, empty="No matching observations.", *, hide_index=False, overrides=None):
    if frame.empty:
        st.caption(empty)
        return
    st.dataframe(frame.loc[:, columns], width="stretch", hide_index=hide_index,
                 column_config={**COLUMNS, **(overrides or {})})


def _pulse_kpis(markets, horizon):
    with st.container(horizontal=True):
        for label in ("S&P 500", "Nasdaq 100", "Euro Stoxx 50", "VIX"):
            r = markets.loc[markets["Market"].eq(label)].iloc[0]
            unit = r["Move unit"]
            move = f"{r[horizon]:+.2f}{'%' if unit == '%' else ' ' + unit} {horizon}"
            st.metric(label, f"{r['Latest']:,.2f}" if pd.notna(r["Latest"])
                      else "N/A",
                      move if pd.notna(r[horizon]) else None,
                      delta_color="off" if label == "VIX" else "normal",
                      help=f"Latest cached observation: {r['As of'] or 'unavailable'}.", border=True)


def _market_pulse(markets, sectors, horizon):
    st.subheader("Market pulse")
    if markets is None:
        st.info("No cached market closes yet. Refresh dashboard to load them from Bloomberg.")
        return
    _pulse_kpis(markets, horizon)
    left, right = st.columns(2)
    with left:
        _table(markets, ["Market", "Latest", "1D", "1W", "Move unit", "Vol regime", "As of"], hide_index=True,
               overrides={"Latest": st.column_config.NumberColumn(format="%.2f"), "1D": POINTS, "1W": POINTS})
    with right:
        _table(sectors.sort_values(horizon, ascending=False), ["US sector", "1D", "1W", "As of"], hide_index=True)
    st.caption("Local-currency price moves: 1 and 5 observations back. Sector returns use US sector ETFs. "
               "Volatility regimes use the prior year's cached index levels and the configured percentile cutoffs. "
               "Latest observations may be provisional during market hours.")


def _radar(frame, horizon, limit):
    view = st.selectbox("Research screen", ["Score leaders", "Score laggards", "Score movers", "Valuation",
                                            "Momentum reversals"], key="daily_radar")
    base = ["Description", "Sector", "Score", "Score 1D", "Score 1W"]
    scored = frame.dropna(subset=["Score"])
    if view == "Score leaders":
        _table(scored.nlargest(limit, "Score"), base + ["Coverage", "Momentum 6m", "Fwd P/E"])
    elif view == "Score laggards":
        _table(scored.nsmallest(limit, "Score"), base + ["Coverage", "Momentum 6m", "Fwd P/E"])
    elif view == "Score movers":
        moved = frame.loc[frame["Score mover"]].sort_values(f"Score {horizon}", key=abs, ascending=False)
        _table(moved.head(limit), base + ["Return 1D", "Return 1W", "Price as of"],
               "No significant comparable score changes.")
    elif view == "Valuation":
        cheap_rich = frame.loc[frame["Valuation dislocation"].ne("")].sort_values("Fwd P/E z (own hist)", key=abs,
                                                                                  ascending=False)
        _table(cheap_rich.head(limit), base + ["Valuation dislocation", "Fwd P/E z (own hist)", "Fwd P/E"])
    else:
        reversal = frame.loc[frame["Momentum reversal"].ne("")].sort_values("Return 1W", key=abs, ascending=False)
        _table(reversal.head(limit), base + ["Momentum reversal", "Return 1W", "Prior week", "Price as of",
                                           "Momentum 6m"])


def _open_review(ticker=None):
    st.session_state.daily_discovery_state = {key: st.session_state[key] for key in DISCOVERY_KEYS
                                              if key in st.session_state}
    st.session_state.daily_focus_rec = ticker if ticker is not None else st.session_state.daily_idea
    st.session_state.daily_review_portfolios = tuple(st.session_state.get("selected_portfolios") or ())
    st.session_state.daily_review = True


def _return_to_discovery():
    st.session_state.daily_review = False
    st.session_state.pop("daily_focus_rec", None)
    for key, value in st.session_state.pop("daily_discovery_state", {}).items():
        st.session_state[key] = value


def _drilldown(frame, destinations, can_recommend):
    if frame.empty:
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        ticker = st.selectbox("Drill down by ticker", sorted(frame.index), key="daily_focus")
        st.button("Review recommendation", key="daily_review_ticker", disabled=not can_recommend,
                  on_click=_open_review, args=(ticker,), help="Open focused review for this screened ticker.")
        for code, label in (("risk", "Open Risk & signals"), ("vol", "Open Vol dashboard")):
            if code in destinations and st.button(label, key=f"daily_open_{code}"):
                st.session_state[f"daily_focus_{code}"] = ticker
                st.switch_page(destinations[code])


def _render_embedded_recommendations(portfolios):
    """Reuse the real recommendation renderer without redrawing market-load controls."""
    import equalizer_tabs as eqt
    original_market_panel = eqt.market_panel
    eqt.market_panel = lambda positions, key: st.session_state.get("eq_md")
    try:
        eqt.tab_recommendations(portfolios)
    finally:
        eqt.market_panel = original_market_panel


def render(history, frame, capture_time, dates, result, values, destinations, *, can_recommend):
    portfolios = tuple(st.session_state.get("selected_portfolios") or ())
    if st.session_state.get("daily_review"):
        if can_recommend and portfolios == st.session_state.get("daily_review_portfolios"):
            st.button("Back to opportunities", key="daily_back", on_click=_return_to_discovery)
            st.caption(f"Reviewing {st.session_state.daily_focus_rec}. The trade sheet and package cover the full portfolio.")
            _render_embedded_recommendations(portfolios)
            return
        _return_to_discovery()

    with st.container(horizontal=True):
        horizon = st.segmented_control("Highlight changes over", ["1D", "1W"], default="1D", required=True,
                                       key="daily_horizon")
        limit = st.selectbox("Rows per screen", [5, 10, 20, 50], index=1, key="daily_limit")
    markets, sector_returns = daily.pulse_tables(history, values) if not history.empty else (None, None)
    if frame.empty:
        _market_pulse(markets, sector_returns, horizon)
        st.info("No stock signals available. Select a portfolio or configure a watchlist in Parameters, then refresh.")
        return

    st.caption(f"Signal capture: {capture_time:%Y-%m-%d %H:%M}. "
               + " · ".join(f"{h} score/IV baseline: {d:%Y-%m-%d}" if d is not None
                            else f"{h} score/IV baseline: not yet available" for h, d in dates.items()))
    incomparable = frame.attrs.get("score_incomparable") or []
    if incomparable:
        st.caption(f"{' and '.join(incomparable)} score changes are hidden: the baseline was scored with a different "
                   "scoring model or scoring parameters. IV, skew and VRP changes are still shown.")
    with st.container(horizontal=True):
        source = st.selectbox("Stock universe", ["All", "Holdings", "Watchlist"], key="daily_source")
        sectors = st.multiselect("Sectors", sorted(frame["Sector"].unique()), key="daily_sectors",
                                 placeholder="All sectors")
        query = st.text_input("Ticker or company", key="daily_search").strip()
        earnings_days = st.selectbox("Earnings window", [7, 14, 30], index=1, key="daily_earnings",
                                     format_func=lambda days: f"{days} days")
    visible = frame
    if source != "All":
        visible = visible.loc[visible["Universe"].eq(source)]
    if sectors:
        visible = visible.loc[visible["Sector"].isin(sectors)]
    if query:
        match = visible.index.to_series().str.contains(query, case=False, regex=False)
        visible = visible.loc[match | visible["Description"].fillna("").str.contains(query, case=False, regex=False)]
    shown = daily.attach_implementations(daily.screen(visible, horizon, runtime.today(normalize=False), values), result)

    top, pulse, radar, volatility, catalysts = st.tabs(
        ["Top ideas", "Market pulse", "Opportunity radar", "Volatility opportunities", "Catalysts"])
    with top:
        st.caption("Current on-sheet engine trades keep their rank. Research ideas follow by number of flagged "
                   "signal families, then absolute score. Review live prices, liquidity and guardrails before trading.")
        ideas = daily.top_ideas(shown, horizon, earnings_days).head(limit)
        columns = ["Ticker", "Type", "Potential trade", "Rationale", "Score", f"Score {horizon}", "Engine rank",
                   "Event / option alerts"]
        _table(ideas, columns, "No engine trades or research flags for the current filters.", hide_index=True)
        if not ideas.empty:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                st.selectbox("Idea to review", ideas["Ticker"].tolist(), key="daily_idea")
                st.button("Review recommendation", type="primary", key="daily_review_open",
                          disabled=not can_recommend, on_click=_open_review)
            if not can_recommend:
                st.caption("Select a portfolio to review recommendations; watchlist research remains available below.")
    with pulse:
        _market_pulse(markets, sector_returns, horizon)
    with radar:
        _radar(shown, horizon, limit)
    with volatility:
        st.caption("IV and put-skew percentiles use each stock's own history. VRP is 1M IV minus 20D realized vol "
                   "(vol points), not an expected profit. Research structures are not engine-approved trades. "
                   "Verify quotes, liquidity and earnings before using any structure.")
        liquid_only = st.toggle("Liquid options only", value=True, key="daily_liquid")
        unusual = shown.loc[shown["Vol flag"].ne("")]
        if liquid_only:
            unusual = unusual.loc[unusual["Options liquid"].eq(True)]
        unusual = unusual.sort_values("VRP (IV1M-RV20)", key=abs, ascending=False)
        _table(unusual.head(limit), ["Vol flag", "IV 3M", "IV pct", "Put skew 3M", "Skew pct", "VRP (IV1M-RV20)",
                                    "Options implementation", "Option alerts", "Next earnings", "Options liquid"])
        with st.expander("Daily and weekly vol changes"):
            _table(unusual.head(limit), [f"{m} {h}" for m in daily.SNAPSHOT_METRICS[1:] for h in ("1D", "1W")])
    with catalysts:
        upcoming = shown.loc[shown["Days to earnings"].between(0, earnings_days)].sort_values("Days to earnings")
        st.markdown("**Upcoming earnings** · Bloomberg expected dates")
        _table(upcoming.head(limit), ["Description", "Next earnings", "Days to earnings", "EPS 1D", "EPS 1W", "Score"])
        revisions = shown.loc[shown["EPS mover"]].sort_values(f"EPS {horizon}", key=abs, ascending=False)
        days = params.get(values, "signals.revisions_days")
        st.markdown(f"**Consensus EPS revisions** · {horizon} estimate changes; {days}D is the configured scoring window")
        _table(revisions.head(limit), ["Description", "EPS 1D", "EPS 1W", "EPS revision", "Next earnings",
                                       "Price as of", "Score"])
    _drilldown(shown, destinations, can_recommend)
    with st.expander("Screen rules and timing"):
        st.markdown(
            f"- Show score changes of at least **{daily.SCORE_MOVE:.0f} points** and valuation dislocations at "
            f"**±{daily.VALUATION_Z:.1f}** standard deviations from the stock's own forward P/E history.\n"
            f"- A reversal is two opposite consecutive 5-observation returns, each at least "
            f"**{daily.REVERSAL_MOVE:.0%}** in magnitude. EPS flags start at **{daily.EPS_MOVE:.0%}** over "
            "1 or 5 price observations, using nearby Bloomberg estimate readings only.\n"
            f"- IV/skew flags use **Parameters → Volatility & structures**; VRP flags start at "
            f"**±{daily.VRP_MOVE:g} vol points**.\n"
            "- Score and vol changes use the nearest saved captures on or before 1 and 7 calendar days ago "
            "(up to 3 extra days). A missing or incomparable baseline is blank; no backfilled scores."
        )
