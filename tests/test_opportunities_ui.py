from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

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

    with patch.object(params, "load", return_value=values), \
            patch.object(price_store, "DB_PATH", str(tmp_path / "app.db")), \
            patch("helpers.PortfolioHelpers.list_portfolio_files", return_value=["portfolio.csv"]), \
            patch("helpers.ui.bloomberg_reachable", return_value=False), \
            patch("helpers.data_cache.load_positions", return_value=positions), \
            patch("helpers.data_cache.bloomberg_session", return_value=object()), \
            patch.object(ec, "load_market", return_value=md) as load, \
            patch.object(daily, "pulse_history", return_value=pd.DataFrame()), \
            patch.object(daily, "top_ideas", return_value=idea):
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        app.button(key="daily_refresh").click().run()
        app.text_input(key="daily_search").set_value(ticker.split()[0]).run()
        app.segmented_control(key="daily_horizon").set_value("1W").run()
        assert not app.exception

        app.button(key="daily_review_open").click().run()
        assert not app.exception
        assert app.session_state["daily_focus_rec"] == ticker
        assert not any(w.key == "daily_search" for w in app.text_input)
        assert not any(w.key == "daily_refresh" for w in app.button)
        assert not any(w.key == "eq_load_rec" for w in app.button)
        assert any(w.key == "eq_include_book" for w in app.toggle)
        assert any(e.label == f"Dashboard focus: {ticker}" for e in app.expander)

        # The synthetic regime need not contain eligible alternatives; include all
        # alternatives to exercise the existing payoff and Greeks charts.
        trades = app.session_state["eq_res"]["trades"].copy(deep=True)
        app.toggle(key="eq_alt_eligible").set_value(False).run()
        assert not app.exception
        assert any(w.key and w.key.startswith("eq_payoff_") for w in app.selectbox)
        assert len(app.get("plotly_chart")) >= 2
        assert {"After package", "Change vs current", "Current"} <= {t.label for t in app.tabs}
        pd.testing.assert_frame_equal(app.session_state["eq_res"]["trades"], trades)

        app.button(key="daily_back").click().run()
        assert not app.exception
        assert app.text_input(key="daily_search").value == ticker.split()[0]
        assert app.segmented_control(key="daily_horizon").value == "1W"
        assert app.selectbox(key="daily_idea").value == ticker
        assert load.call_count == 1
        view.cached_pulse.clear()


def test_filtered_ticker_drilldown_opens_shared_recommendation_review(tmp_path):
    md, positions, values = synthetic_market(), synthetic_positions(), engine_values()
    ticker = list(TICKERS)[0]

    with patch.object(params, "load", return_value=values), \
            patch.object(price_store, "DB_PATH", str(tmp_path / "drill.db")), \
            patch("helpers.PortfolioHelpers.list_portfolio_files", return_value=["portfolio.csv"]), \
            patch("helpers.ui.bloomberg_reachable", return_value=False), \
            patch("helpers.data_cache.load_positions", return_value=positions), \
            patch("helpers.data_cache.bloomberg_session", return_value=object()), \
            patch.object(ec, "load_market", return_value=md) as load, \
            patch.object(daily, "pulse_history", return_value=pd.DataFrame()):
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        app.button(key="daily_refresh").click().run()
        app.selectbox(key="daily_focus").set_value(ticker).run()
        app.button(key="daily_review_ticker").click().run()
        assert not app.exception
        assert app.session_state["daily_focus_rec"] == ticker
        assert not any(w.key == "daily_refresh" for w in app.button)
        assert not any(w.key == "eq_load_rec" for w in app.button)
        assert any(w.key == "eq_include_book" for w in app.toggle)
        app.button(key="daily_back").click().run()
        assert app.selectbox(key="daily_focus").value == ticker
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
            patch.object(daily, "top_ideas", return_value=idea) as ideas:
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        app.button(key="daily_refresh").click().run()
        assert not app.exception
        assert app.button(key="daily_review_open").disabled
        assert app.button(key="daily_review_ticker").disabled
        ideas.return_value = pd.DataFrame()
        app.text_input(key="daily_search").set_value("no matching ticker").run()
        assert not app.exception
        assert not any(b.key == "daily_review_open" for b in app.button)
        assert any("No engine trades or research flags" in c.value for c in app.caption)
        assert load.call_count == 1
        view.cached_pulse.clear()
