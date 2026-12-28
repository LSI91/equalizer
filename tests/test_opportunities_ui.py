from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import equalizer_tabs as eqt
from helpers import daily_dashboard as daily
from helpers import daily_dashboard_ui as view
from helpers import equalizer_context as ec
from helpers import params, price_store
from tests.test_equalizer import TICKERS, engine_values, synthetic_market, synthetic_positions


def test_idea_review_returns_to_discovery_filters_without_fetching(tmp_path):
    md, positions, values = synthetic_market(), synthetic_positions(), engine_values()
    ticker = list(TICKERS)[1]
    idea = pd.DataFrame([{"Ticker": ticker, "Type": "Research", "Potential trade": "Investigate",
                          "Rationale": "Synthetic signal", "Score": 10.0, "Score 1D": 1.0,
                          "Score 1W": 2.0, "Engine rank": float("nan"), "Event / option alerts": "Earnings"}])
    seen = []

    def review(portfolios):
        seen.append((portfolios, st.session_state.daily_focus_rec))
        st.header("Recommendation review")

    with patch.object(params, "load", return_value=values), \
            patch.object(price_store, "DB_PATH", str(tmp_path / "app.db")), \
            patch("helpers.PortfolioHelpers.list_portfolio_files", return_value=["portfolio.csv"]), \
            patch("helpers.ui.bloomberg_reachable", return_value=False), \
            patch("helpers.data_cache.load_positions", return_value=positions), \
            patch("helpers.data_cache.bloomberg_session", return_value=object()), \
            patch.object(ec, "load_market", return_value=md) as load, \
            patch.object(daily, "pulse_history", return_value=pd.DataFrame()), \
            patch.object(daily, "top_ideas", return_value=idea), \
            patch.object(eqt, "tab_recommendations", side_effect=review):
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        app.button(key="daily_refresh").click().run()
        app.text_input(key="daily_search").set_value(ticker.split()[0]).run()
        app.segmented_control(key="daily_horizon").set_value("1W").run()
        assert not app.exception
        assert not seen
        app.button(key="daily_review_open").click().run()
        assert not app.exception
        assert seen[-1] == (("portfolio.csv",), ticker)
        assert not any(w.key == "daily_search" for w in app.text_input)
        app.button(key="daily_back").click().run()
        assert not app.exception
        assert app.text_input(key="daily_search").value == ticker.split()[0]
        assert app.segmented_control(key="daily_horizon").value == "1W"
        assert app.selectbox(key="daily_idea").value == ticker
        assert load.call_count == 1
        view.cached_pulse.clear()


def test_watchlist_and_empty_ideas_do_not_open_review(tmp_path):
    md = synthetic_market()
    ticker = list(TICKERS)[0]
    values = engine_values(**{"portfolio.watchlist": [ticker]})
    idea = pd.DataFrame([{"Ticker": ticker, "Type": "Research", "Potential trade": "Investigate",
                          "Rationale": "Synthetic signal", "Score": 10.0, "Score 1D": 1.0,
                          "Engine rank": float("nan"), "Event / option alerts": ""}])
    with patch.object(params, "load", return_value=values), \
            patch.object(price_store, "DB_PATH", str(tmp_path / "watch.db")), \
            patch("helpers.PortfolioHelpers.list_portfolio_files", return_value=[]), \
            patch("helpers.ui.bloomberg_reachable", return_value=False), \
            patch("helpers.data_cache.bloomberg_session", return_value=object()), \
            patch.object(ec, "load_market", return_value=md) as load, \
            patch.object(daily, "pulse_history", return_value=pd.DataFrame()), \
            patch.object(daily, "top_ideas", return_value=idea) as ideas, \
            patch.object(eqt, "tab_recommendations") as review:
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        app.button(key="daily_refresh").click().run()
        assert not app.exception
        assert app.button(key="daily_review_open").disabled
        ideas.return_value = pd.DataFrame()
        app.text_input(key="daily_search").set_value("no matching ticker").run()
        assert not app.exception
        assert not any(b.key == "daily_review_open" for b in app.button)
        assert any("No engine trades or research flags" in c.value for c in app.caption)
        review.assert_not_called()
        assert load.call_count == 1
        view.cached_pulse.clear()
