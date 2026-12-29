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
            st.metric(label, f"{r['Latest']:,.2f}" if pd.notna(r["Latest"]) else "N/A",
                      move if pd.notna(r[horizon]) else None, delta_color="off" if label == "VIX" else "normal",
                      help=f"Latest cached observation: {r['As of'] or 'unavailable'}. {r['Vol regime']}", border=True)


def _market_pulse(markets, sectors, horizon):
    st.subheader("Market pulse")
    if markets is None:
        st.info("No cached market closes yet. Refresh dashboard to load them from Bloomberg.")
        return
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
    views = st.tabs(["Score leaders", "Score laggards", "Score movers", "Valuation", "Momentum reversals"])
    base = ["Description", "Sector", "Score", "Score 1D", "Score 1W"]
    scored = frame.dropna(subset=["Score"])
    with views[0]:
        _table(scored.nlargest(limit, "Score"), base + ["Coverage", "Momentum 6m", "Fwd P/E"])
    with views[1]:
        _table(scored.nsmallest(limit, "Score"), base + ["Coverage", "Momentum 6m", "Fwd P/E"])
    with views[2]:
        moved = frame.loc[frame["Score mover"]].sort_values(f"Score {horizon}", key=abs, ascending=False)
        _table(moved.head(limit), base + ["Return 1D", "Return 1W", "Price as of"],
               "No significant comparable score changes.")
    with views[3]:
        cheap_rich = frame.loc[frame["Valuation dislocation"].ne("")].sort_values("Fwd P/E z (own hist)", key=abs,
                                                                                  ascending=False)
        _table(cheap_rich.head(limit), base + ["Valuation dislocation", "Fwd P/E z (own hist)", "Fwd P/E"])
    with views[4]:
        reversal = frame.loc[frame["Momentum reversal"].ne("")].sort_values("Return 1W", key=abs, ascending=False)
        _table(reversal.head(limit), base + ["Momentum reversal", "Return 1W", "Prior week", "Price as of",
                                           "Momentum 6m"])


def _restore_discovery_widgets(frame):
    saved = dict(st.session_state.get("eq_dashboard_widgets") or {})
    if not frame.empty:
        sectors = set(frame["Sector"].dropna())
        if "daily_sectors" in saved:
            saved["daily_sectors"] = [sector for sector in saved["daily_sectors"] if sector in sectors]
        if "daily_sectors" in st.session_state:
            st.session_state.daily_sectors = [sector for sector in st.session_state.daily_sectors
                                              if sector in sectors]
    st.session_state.eq_dashboard_widgets = saved
    for key, value in saved.items():
        if key not in st.session_state:
            st.session_state[key] = list(value) if isinstance(value, list) else value


def _discovery_filters(frame):
    _restore_discovery_widgets(frame)
    sectors = sorted(frame["Sector"].dropna().unique())
    with st.container(horizontal=True):
        source = st.selectbox("Stock universe", ["All", "Holdings", "Watchlist"], key="daily_source")
        selected_sectors = st.multiselect("Sectors", sectors, key="daily_sectors", placeholder="All sectors")
        query = st.text_input("Ticker or company", key="daily_search").strip()
        earnings_days = st.selectbox("Earnings window", [7, 14, 30], index=1, key="daily_earnings",
                                     format_func=lambda days: f"{days} days")
    visible = frame
    if source != "All":
        visible = visible.loc[visible["Universe"].eq(source)]
    if selected_sectors:
        visible = visible.loc[visible["Sector"].isin(selected_sectors)]
    if query:
        match = visible.index.to_series().str.contains(query, case=False, regex=False)
        visible = visible.loc[match | visible["Description"].fillna("").str.contains(query, case=False, regex=False)]
    return visible, earnings_days


def _drilldown(frame, universe, analytics_page, can_recommend):
    options = sorted(frame.index)
    focus = st.session_state.get("eq_daily_focus")
    if not options:
        st.caption("No tickers match these filters.")
        if focus not in universe.index:
            return
        st.caption(f"Previously selected: {focus}")
    elif st.session_state.get("daily_focus") not in options:
        st.session_state.daily_focus = focus if focus in options else options[0]
    with st.container(horizontal=True, vertical_alignment="bottom"):
        ticker = st.selectbox("Review ticker", options, key="daily_focus") if options else focus
        if ticker != st.session_state.get("eq_daily_focus"):
            for key in ("daily_focus_risk", "daily_focus_vol", "daily_review_focus"):
                if st.session_state.get(key) != ticker:
                    st.session_state.pop(key, None)
            st.session_state.eq_daily_focus = ticker
        for code, label in (("risk", "Open Risk & signals"), ("vol", "Open Vol dashboard")):
            if st.button(label, key=f"daily_open_{code}"):
                st.session_state[f"daily_focus_{code}"] = ticker
                st.session_state.analytics_section_request = "Risk & signals" if code == "risk" else "Vol dashboard"
                st.switch_page(analytics_page)
        if st.button("Review focused idea", key="daily_open_rec", type="primary", disabled=not can_recommend):
            st.session_state.daily_full_package = False
            st.session_state.daily_review_focus = ticker


def render(history, frame, capture_time, dates, ctx, result, values, analytics_page, *,
           recommendation_renderer, can_recommend, watchlist_only):
    with st.container(horizontal=True):
        horizon = st.segmented_control("Highlight changes over", ["1D", "1W"], default="1D", required=True,
                                       key="daily_horizon")
        limit = st.selectbox("Rows per screen", [5, 10, 20, 50], index=1, key="daily_limit")
    markets, sector_returns = daily.pulse_tables(history, values) if not history.empty else (None, None)
    if markets is not None:
        _pulse_kpis(markets, horizon)
    if frame.empty:
        _market_pulse(markets, sector_returns, horizon)
        st.info("No stock signals available. Select a portfolio or configure a watchlist in Parameters, then refresh.")
    else:
        st.caption(f"Signal capture: {capture_time:%Y-%m-%d %H:%M}. "
                   + " · ".join(f"{h} score/IV baseline: {d:%Y-%m-%d}" if d is not None
                                else f"{h} score/IV baseline: not yet available" for h, d in dates.items()))
        incomparable = frame.attrs.get("score_incomparable") or []
        if incomparable:
            st.caption(f"{' and '.join(incomparable)} score changes are hidden: the baseline was scored with a different "
                       "scoring model or scoring parameters. IV, skew and VRP changes are still shown.")
        visible, earnings_days = _discovery_filters(frame)
        shown = daily.attach_implementations(
            daily.screen(visible, horizon, runtime.today(normalize=False), values), result)
        _drilldown(shown, frame, analytics_page, can_recommend)

        top, pulse, radar, volatility, catalysts = st.tabs(
            ["Top ideas", "Market pulse", "Opportunity radar", "Volatility opportunities", "Catalysts"])
        with top:
            st.caption("Current on-sheet engine trades keep their rank. Research ideas follow by number of flagged "
                       "signal families, then absolute score. Review live prices, liquidity and guardrails before trading.")
            ideas = daily.top_ideas(shown, horizon, earnings_days)
            columns = ["Ticker", "Type", "Potential trade", "Rationale", "Score", f"Score {horizon}", "Engine rank",
                       "Event / option alerts"]
            _table(ideas.head(limit), columns, "No engine trades or research flags for the current filters.",
                   hide_index=True)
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
            _table(unusual.head(limit), ["Vol flag", "IV 3M", "IV pct", "Put skew 3M", "Skew pct",
                                        "VRP (IV1M-RV20)", "Options implementation", "Option alerts",
                                        "Next earnings", "Options liquid"])
            with st.expander("Daily and weekly vol changes"):
                _table(unusual.head(limit), [f"{m} {h}" for m in daily.SNAPSHOT_METRICS[1:] for h in ("1D", "1W")])
        with catalysts:
            upcoming = shown.loc[shown["Days to earnings"].between(0, earnings_days)].sort_values("Days to earnings")
            st.markdown("**Upcoming earnings** · Bloomberg expected dates")
            _table(upcoming.head(limit), ["Description", "Next earnings", "Days to earnings", "EPS 1D", "EPS 1W",
                                          "Score"])
            revisions = shown.loc[shown["EPS mover"]].sort_values(f"EPS {horizon}", key=abs, ascending=False)
            days = params.get(values, "signals.revisions_days")
            st.markdown(f"**Consensus EPS revisions** · {horizon} estimate changes; {days}D is the configured scoring window")
            _table(revisions.head(limit), ["Description", "EPS 1D", "EPS 1W", "EPS revision", "Next earnings",
                                           "Price as of", "Score"])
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

    full_package = False
    if can_recommend:
        full_package = st.toggle("Open full-package review", key="daily_full_package")
    elif watchlist_only:
        st.info("Watchlist signals remain available when a market capture is loaded, but recommendation packages "
                "require portfolio holdings. Select a portfolio with holdings to enable review.")
        if capture_time is None:
            st.info("No watchlist signal capture is available yet. Refresh the dashboard to load market data.")
    else:
        st.info("Recommendation review is unavailable until a compatible market capture and engine result are "
                "available. Refresh the dashboard to load current data.")
    focus = st.session_state.get("daily_review_focus")
    if full_package and result is not None and ctx is not None:
        recommendation_renderer(ctx, result, full_package=True)
    elif focus and result is not None and ctx is not None:
        recommendation_renderer(ctx, result, focus=focus)
