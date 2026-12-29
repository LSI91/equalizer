from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from helpers import daily_dashboard as daily
from helpers import daily_dashboard_ui as view
from helpers import equalizer_context as ec
from helpers import overlays, params, price_store, runtime
from tests.test_equalizer import engine_values, synthetic_market, synthetic_positions


@pytest.fixture
def app_env(monkeypatch, tmp_path):
    md = synthetic_market()
    positions = synthetic_positions()
    values = engine_values()
    day = [pd.Timestamp(md.as_of)]
    files = ["one.csv", "two.csv"]
    monkeypatch.setattr(runtime, "is_stored", lambda: False)
    monkeypatch.setattr(runtime, "today", lambda normalize=True: day[0])
    monkeypatch.setattr(runtime, "now", lambda: (day[0] + pd.Timedelta(hours=12)).to_pydatetime())
    monkeypatch.setattr(params, "load", lambda **kwargs: values.copy())
    monkeypatch.setattr(overlays, "load", overlays.empty_frame)
    monkeypatch.setattr(price_store, "DB_PATH", str(tmp_path / "captures.db"))
    monkeypatch.setattr("helpers.PortfolioHelpers.list_portfolio_files", lambda: files.copy())
    monkeypatch.setattr("helpers.data_cache.load_positions", lambda *args: positions.copy())
    monkeypatch.setattr("helpers.data_cache.bloomberg_session", lambda: object())
    monkeypatch.setattr("helpers.ui.bloomberg_reachable", lambda: False)
    monkeypatch.setattr("socket.create_connection", Mock(side_effect=AssertionError("network access")))
    monkeypatch.setattr(daily, "pulse_history", lambda *args, **kwargs: pd.DataFrame())
    load = Mock(return_value=md)
    analyse = Mock(wraps=ec.analyse)
    recommend = Mock(wraps=ec.recommend)
    monkeypatch.setattr(ec, "load_market", load)
    monkeypatch.setattr(ec, "analyse", analyse)
    monkeypatch.setattr(ec, "recommend", recommend)
    view.cached_pulse.clear()
    yield day, files, load, analyse, recommend
    view.cached_pulse.clear()


def start():
    app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    assert not app.exception
    return app


def refresh(app):
    app.button(key="daily_refresh").click().run()
    assert not app.exception


def assert_not_current(app):
    assert app.session_state["eq_md"] is None
    assert any("Market data not loaded" in str(m.value) for m in app.markdown)


def test_compatible_reruns_and_same_timestamp_replacement(app_env):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)
    generation = app.session_state["eq_md_generation"]
    context_key = app.session_state["eq_ctx_key"]
    daily_key = app.session_state["daily_live_key"]
    saved_key = app.session_state["daily_saved_key"]
    app.text_input(key="daily_search").set_value("AAA").run()
    assert not app.exception
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)
    refresh(app)
    assert (load.call_count, analyse.call_count, recommend.call_count) == (2, 2, 2)
    assert app.text_input(key="daily_search").value == "AAA"
    assert app.session_state["eq_md_generation"] == generation + 1
    assert app.session_state["eq_ctx_key"] != context_key
    assert app.session_state["daily_live_key"] != daily_key
    assert app.session_state["daily_saved_key"] != saved_key


@pytest.mark.parametrize("change", ["watchlist", "history", "overlay", "day"])
def test_incompatible_capture_never_drives_analysis(app_env, change):
    day, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    if change == "day":
        day[0] += pd.Timedelta(days=1)
    elif change == "overlay":
        app.session_state["eq_overlays"] = pd.DataFrame([{"Underlying": "NEW US Equity"}])
    else:
        values = dict(app.session_state["eq_params"])
        if change == "watchlist":
            values["portfolio.watchlist"] = ["NEW US Equity"]
        else:
            values["vol.history_years"] = 20
        app.session_state["eq_params"] = values
    analyse.reset_mock()
    recommend.reset_mock()
    app.run()
    assert not app.exception
    assert_not_current(app)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert load.call_count == 1
    assert all(not table.value.get("Type", pd.Series(dtype=str)).eq("Engine trade").any()
               for table in app.dataframe)


def test_failed_refresh_uses_labelled_history_without_trades(app_env):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    load.side_effect = RuntimeError("synthetic failure")
    analyse.reset_mock()
    recommend.reset_mock()
    refresh(app)
    assert_not_current(app)
    assert any("Stock refresh unavailable" in w.value for w in app.warning)
    assert any("last saved signal capture" in notice.value for notice in app.info)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert all(not table.value.get("Type", pd.Series(dtype=str)).eq("Engine trade").any()
               for table in app.dataframe)


@pytest.mark.parametrize("response", ["empty", "missing", "missing_column"])
def test_unusable_reference_capture_is_rejected(app_env, response):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    bad = synthetic_market()
    if response == "empty":
        bad.snapshot = bad.snapshot.iloc[0:0]
    elif response == "missing":
        bad.snapshot["PX_LAST"] = float("nan")
    else:
        bad.snapshot = bad.snapshot.drop(columns=["PX_LAST"])
    load.return_value = bad
    analyse.reset_mock()
    recommend.reset_mock()
    refresh(app)
    assert_not_current(app)
    assert any("usable current quotes" in warning.value for warning in app.warning)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert all(not table.value.get("Type", pd.Series(dtype=str)).eq("Engine trade").any()
               for table in app.dataframe)


def test_capture_as_of_must_match_runtime_day(app_env):
    day, _, load, analyse, recommend = app_env
    day[0] += pd.Timedelta(days=1)
    app = start()
    analyse.reset_mock()
    recommend.reset_mock()
    refresh(app)
    assert_not_current(app)
    assert any("capture date does not match" in warning.value for warning in app.warning)
    assert load.call_count == 1
    analyse.assert_not_called()
    recommend.assert_not_called()


def test_failed_analysis_page_refresh_clears_loaded_status(app_env):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    app._page_hash = calc_hash("risk")
    app.run()
    assert not app.exception
    load.side_effect = RuntimeError("synthetic failure")
    analyse.reset_mock()
    recommend.reset_mock()
    app.button(key="eq_load_risk").click().run()
    assert not app.exception
    assert app.session_state["eq_md"] is None
    assert not any("Market data loaded at" in caption.value for caption in app.caption)
    assert any("Market data not loaded" in notice.value for notice in app.info)
    assert any("Market data load failed" in error.value for error in app.error)
    analyse.assert_not_called()
    recommend.assert_not_called()


def test_selection_disappearance_and_session_isolation(app_env):
    _, files, load, analyse, recommend = app_env
    first, second = start(), start()
    first.multiselect(key="selected_portfolios").set_value(["one.csv"]).run()
    assert not first.exception
    assert second.session_state["eq_selected_portfolios"] == ["one.csv", "two.csv"]
    refresh(first)
    analyse.reset_mock()
    recommend.reset_mock()
    files.remove("one.csv")
    first.run()
    assert not first.exception
    assert first.session_state["eq_selected_portfolios"] == []
    assert_not_current(first)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert load.call_count == 1
    files.clear()
    second.run()
    assert not second.exception
    assert second.session_state["eq_selected_portfolios"] == []


def test_dashboard_filters_survive_page_navigation(app_env):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    app.text_input(key="daily_search").set_value("AAA").run()
    assert not app.exception
    app._page_hash = calc_hash("risk")
    app.run()
    assert not app.exception
    app._page_hash = calc_hash("daily-dashboard")
    app.run()
    assert not app.exception
    assert app.text_input(key="daily_search").value == "AAA"
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)


def test_benchmark_only_quotes_cannot_validate_or_publish_market_capture(app_env):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)

    benchmark = app.session_state["eq_params"]["risk.benchmark"]
    benchmark_only = synthetic_market()
    benchmark_only.snapshot = benchmark_only.snapshot.reindex([benchmark])
    benchmark_only.snapshot["PX_LAST"] = 100.0

    app.session_state["eq_md"].snapshot = benchmark_only.snapshot
    analyse.reset_mock()
    recommend.reset_mock()
    app.run()
    assert not app.exception
    assert_not_current(app)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert all(not table.value.get("Type", pd.Series(dtype=str)).eq("Engine trade").any()
               for table in app.dataframe)

    load.return_value = benchmark_only
    refresh(app)
    assert_not_current(app)
    assert any("usable current quotes" in warning.value for warning in app.warning)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert all(not table.value.get("Type", pd.Series(dtype=str)).eq("Engine trade").any()
               for table in app.dataframe)


@pytest.mark.parametrize(("ticker", "category"), [
    ("AAA UW Equity", "Fonds actions"),
    ("BBB SE Equity", "Produit structuré action"),
])
def test_category_change_invalidates_peer_composition_until_explicit_refresh(app_env, monkeypatch, ticker, category):
    _, _, load, analyse, recommend = app_env
    positions = synthetic_positions()
    monkeypatch.setattr("helpers.data_cache.load_positions", lambda *args: positions.copy())
    app = start()
    refresh(app)
    generation = app.session_state["eq_md_generation"]
    positions.loc[positions["Ticker"].eq(ticker), "Category"] = category
    analyse.reset_mock()
    recommend.reset_mock()

    app.run()
    assert not app.exception
    assert_not_current(app)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert load.call_count == 1

    refresh(app)
    assert app.session_state["eq_md_generation"] == generation + 1
    assert load.call_count == 2
    assert analyse.call_count == 1


@pytest.mark.parametrize("parameter,value", [
    ("risk.benchmark", "OTHER Index"),
    ("risk.factors", "FACTOR A Index; FACTOR B Index"),
])
def test_benchmark_and_factor_changes_invalidate_capture(app_env, parameter, value):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    values = dict(app.session_state.eq_params)
    values[parameter] = value
    app.session_state.eq_params = values
    analyse.reset_mock()
    recommend.reset_mock()

    app.run()
    assert not app.exception
    assert_not_current(app)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert load.call_count == 1


@pytest.mark.parametrize("metadata", [
    "missing_loaded_at", "malformed_loaded_at", "same_day_string_loaded_at", "missing_as_of",
])
def test_incomplete_or_malformed_capture_metadata_is_rejected(app_env, metadata):
    day, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    if metadata == "missing_loaded_at":
        app.session_state["eq_md_loaded_at"] = None
    elif metadata == "malformed_loaded_at":
        app.session_state["eq_md_loaded_at"] = "not a timestamp"
    elif metadata == "same_day_string_loaded_at":
        app.session_state["eq_md_loaded_at"] = day[0].isoformat()
    else:
        app.session_state["eq_md"].as_of = None
    analyse.reset_mock()
    recommend.reset_mock()

    app.run()
    assert not app.exception
    assert_not_current(app)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert load.call_count == 1


@pytest.mark.parametrize("quotes", ["zero", "infinite", "extras_and_note_only"])
def test_invalid_or_noninvestment_quotes_cannot_publish_capture(app_env, quotes):
    _, _, load, analyse, recommend = app_env
    app = start()
    refresh(app)
    bad = synthetic_market()
    if quotes == "zero":
        bad.snapshot["PX_LAST"] = 0.0
    elif quotes == "infinite":
        bad.snapshot["PX_LAST"] = float("inf")
    else:
        benchmark = app.session_state["eq_params"]["risk.benchmark"]
        factors = params.parse_text_list(app.session_state["eq_params"]["risk.factors"])
        extras_and_note = list(dict.fromkeys(["XS0000000001", benchmark, *factors]))
        bad.snapshot = bad.snapshot.reindex(extras_and_note)
        bad.snapshot["PX_LAST"] = 100.0
    load.return_value = bad
    analyse.reset_mock()
    recommend.reset_mock()

    refresh(app)
    assert_not_current(app)
    assert any("usable current quotes" in warning.value for warning in app.warning)
    analyse.assert_not_called()
    recommend.assert_not_called()
    assert load.call_count == 2


def test_ticker_handoffs_clear_conflicts_but_keep_local_focus_and_isolate_sessions(app_env):
    _, _, _, _, _ = app_env
    app, other_session = start(), start()
    refresh(app)
    app.text_input(key="daily_search").set_value("Equity").run()
    assert not app.exception
    names = app.selectbox(key="daily_focus").options
    ticker_a, ticker_b = names[:2]
    app.selectbox(key="daily_focus").set_value(ticker_a).run()
    assert app.session_state["eq_daily_focus"] == ticker_a
    app.button(key="daily_open_risk").click().run()
    assert not app.exception
    assert app.session_state["daily_focus_risk"] == ticker_a
    assert app.session_state["eq_dashboard_widgets"]["daily_search"] == "Equity"

    app._page_hash = calc_hash("daily-dashboard")
    app.run()
    assert not app.exception
    assert app.text_input(key="daily_search").value == "Equity"
    app.selectbox(key="daily_focus").set_value(ticker_b).run()
    app.button(key="daily_open_vol").click().run()
    assert not app.exception
    assert app.session_state["eq_daily_focus"] == ticker_b
    assert "daily_focus_risk" not in app.session_state
    assert "daily_focus_vol" not in app.session_state
    assert app.session_state["eq_vol_name"] == ticker_b

    app._page_hash = calc_hash("daily-dashboard")
    app.run()
    app.session_state["daily_focus_risk"] = ticker_a
    app.run()
    assert app.session_state["daily_focus_risk"] == ticker_a
    app.session_state["daily_focus_vol"] = ticker_b
    app.selectbox(key="daily_focus").set_value(ticker_a).run()
    assert "daily_focus_vol" not in app.session_state
    assert app.session_state["daily_focus_risk"] == ticker_a
    app.button(key="daily_open_risk").click().run()
    assert app.session_state["daily_focus_risk"] == ticker_a

    assert "eq_daily_focus" not in other_session.session_state
    assert other_session.session_state["eq_md_generation"] == 0
