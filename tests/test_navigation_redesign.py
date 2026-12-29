from datetime import timedelta
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

import equalizer_tabs as eqt
from helpers import alternatives as alt_mod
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


@pytest.fixture
def trading_editor_spy(monkeypatch):
    original_data_editor = st.data_editor

    class EditorSpy:
        def __init__(self):
            self.edited_rows = None
            self.calls = []
            self.runs = []

        def data_editor(self, *args, **kwargs):
            key = kwargs.get("key")
            self.calls.append(key)
            rendered = original_data_editor(*args, **kwargs)
            if key == "trade_entry_editor" and self.edited_rows is not None:
                return self.edited_rows.copy()
            return rendered

        def run(self, app):
            self.calls = []
            app.run()
            self.runs.append(tuple(self.calls))
            return app

        def assert_single_trading_editor(self):
            assert len(self.calls) == 1
            assert self.calls.count("trade_entry_editor") == 1

    spy = EditorSpy()
    monkeypatch.setattr(st, "data_editor", spy.data_editor)
    return spy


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


def test_navigation_order_default_and_configuration_without_portfolios(app_env, monkeypatch):
    _, files, load, _, _ = app_env
    files.clear()
    monkeypatch.setattr("helpers.user_data.export_bundle", lambda *args: b"{}")
    registered = []
    metadata = {}
    original_page = st.Page
    original_navigation = st.navigation

    def record_page(*args, **kwargs):
        page = original_page(*args, **kwargs)
        metadata[id(page)] = (kwargs["title"], kwargs["url_path"], kwargs["default"])
        return page

    def record_navigation(pages, *args, **kwargs):
        registered[:] = [metadata[id(page)] for page in pages[""]]
        return original_navigation(pages, *args, **kwargs)

    monkeypatch.setattr(st, "Page", record_page)
    monkeypatch.setattr(st, "navigation", record_navigation)
    app = start()
    assert registered == [
        ("Opportunities", "opportunities", True),
        ("Trading", "trading", False),
        ("Analytics", "analytics", False),
        ("Decision log", "decisions", False),
        ("Data", "data", False),
        ("Parameters", "parameters", False),
    ]
    assert app.title[0].value == "Opportunities"
    for path, heading in (("data", "Data & workspace"), ("parameters", "Parameters")):
        app._page_hash = calc_hash(path)
        app.run()
        assert not app.exception
        assert any(header.value == heading for header in app.header)
        assert app.session_state["eq_selected_portfolios"] == []
    load.assert_not_called()


def test_discovery_review_trading_and_analytics_round_trip(app_env, trading_editor_spy):
    _, _, load, analyse, recommend = app_env
    app = start()
    load.assert_not_called()
    refresh(app)
    ticker = app.selectbox(key="daily_focus").value
    sector = app.session_state["daily_live"].loc[ticker, "Sector"]
    app.selectbox(key="daily_source").set_value("Holdings").run()
    app.multiselect(key="daily_sectors").set_value([sector]).run()
    app.text_input(key="daily_search").set_value(ticker.split()[0]).run()
    app.selectbox(key="daily_earnings").set_value(30).run()
    app.segmented_control(key="daily_horizon").set_value("1W").run()
    app.button(key="daily_open_rec").click().run()
    assert not app.exception
    assert any(f"Focused review · {ticker}" in item.value for item in app.subheader)
    assert len([item for item in app.selectbox if item.key == "daily_focus"]) == 1

    app._page_hash = calc_hash("trading")
    trading_editor_spy.run(app)
    assert not app.exception
    trading_editor_spy.assert_single_trading_editor()
    assert len([item for item in app.multiselect if item.key == "selected_portfolios"]) == 1
    assert len([item for item in app.button if item.key == "pre_trade_retrieve_button"]) == 1
    assert any("Market data 12:00" in str(item.value) for item in app.markdown)

    for code, section in (("risk", "Risk & signals"), ("vol", "Vol dashboard")):
        app._page_hash = calc_hash("opportunities")
        app.run()
        assert not app.exception
        assert app.selectbox(key="daily_focus").value == ticker
        assert app.selectbox(key="daily_source").value == "Holdings"
        assert app.multiselect(key="daily_sectors").value == [sector]
        assert app.text_input(key="daily_search").value == ticker.split()[0]
        assert app.selectbox(key="daily_earnings").value == 30
        assert app.segmented_control(key="daily_horizon").value == "1W"
        app.button(key=f"daily_open_{code}").click().run()
        assert not app.exception
        assert app.selectbox(key="analytics_section").value == section
        assert len([item for item in app.multiselect if item.key == "selected_portfolios"]) == 1
        assert any("Market data 12:00" in str(item.value) for item in app.markdown)
        if code == "risk":
            assert app.session_state["daily_focus_risk"] == ticker
        else:
            assert app.selectbox(key="eq_vol_name").value == ticker

    app._page_hash = calc_hash("opportunities")
    app.run()
    assert not app.exception
    assert app.selectbox(key="daily_focus").value == ticker
    assert app.text_input(key="daily_search").value == ticker.split()[0]
    assert app.multiselect(key="daily_sectors").value == [sector]
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)


def test_decision_log_does_not_use_stale_market_context(app_env, monkeypatch):
    day, _, load, _, _ = app_env
    log = pd.DataFrame([{"id": 1, "status": "Proposed", "action": "BUY"}])
    monkeypatch.setattr(eqt.dlog, "read", lambda: log.copy())
    performance = Mock(return_value=log.copy())
    monkeypatch.setattr(eqt.dlog, "performance", performance)
    app = start()
    refresh(app)
    app._page_hash = calc_hash("decisions")
    app.run()
    assert not app.exception
    performance.assert_called_once()
    performance.reset_mock()
    day[0] += pd.Timedelta(days=1)
    app.run()
    assert not app.exception
    performance.assert_not_called()
    assert_not_current(app)
    assert any("Load market data" in item.value for item in app.caption)
    load.assert_called_once()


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
    app._page_hash = calc_hash("analytics")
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
    app._page_hash = calc_hash("analytics")
    app.run()
    assert not app.exception
    app._page_hash = calc_hash("opportunities")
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

    app._page_hash = calc_hash("opportunities")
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

    app._page_hash = calc_hash("opportunities")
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


def test_opportunities_embeds_focused_and_full_package_review_without_extra_loads(app_env, monkeypatch):
    _, _, load, analyse, recommend = app_env
    rendered_figures = []
    plotly_chart = eqt.st.plotly_chart

    def record_chart(figure, *args, **kwargs):
        rendered_figures.append(figure)
        return plotly_chart(figure, *args, **kwargs)

    monkeypatch.setattr(eqt.st, "plotly_chart", record_chart)
    app = start()
    assert app.title[0].value == "Opportunities"
    refresh(app)
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)
    assert len([selector for selector in app.selectbox if selector.key == "daily_focus"]) == 1
    ctx = app.session_state["eq_ctx"]
    result = app.session_state["eq_res"]
    ticker = app.selectbox(key="daily_focus").value
    alternatives = alt_mod.alternatives_for_trade(
        pd.Series({"Ticker": ticker, "Quantity": 1, "Intent": "Trim"}),
        ctx["holdings"], ctx["md"], ctx["vol"], app.session_state["eq_params"])
    assert alternatives
    alternative = alternatives[0]
    alternative["Id"] = max((alt["Id"] for alt in result["alternatives"]), default=-1) + 1
    alternative["Eligible"] = True
    result["alternatives"].append(alternative)
    app.session_state["eq_res"] = result
    app.run()
    assert not app.exception

    app.segmented_control(key="daily_horizon").set_value("1W").run()
    app.selectbox(key="daily_limit").set_value(50).run()
    app.selectbox(key="daily_source").set_value("Holdings").run()
    capture = app.session_state["daily_live"]
    sectors = sorted(capture["Sector"].dropna().unique())
    selected_sector = capture.loc[ticker, "Sector"]
    assert app.multiselect(key="daily_sectors").options == sectors
    app.multiselect(key="daily_sectors").set_value([selected_sector]).run()
    app.selectbox(key="daily_earnings").set_value(30).run()
    assert app.multiselect(key="daily_sectors").options == sectors
    assert app.multiselect(key="daily_sectors").value == [selected_sector]

    app.text_input(key="daily_search").set_value("no such ticker").run()
    assert not app.exception
    assert not any(selector.key == "daily_focus" for selector in app.selectbox)
    assert app.session_state["eq_daily_focus"] == ticker
    assert app.segmented_control(key="daily_horizon").value == "1W"
    assert app.selectbox(key="daily_limit").value == 50
    assert app.selectbox(key="daily_source").value == "Holdings"
    assert app.selectbox(key="daily_earnings").value == 30
    assert app.multiselect(key="daily_sectors").value == [selected_sector]
    assert app.session_state["eq_dashboard_widgets"]["daily_sectors"] == [selected_sector]
    assert app.session_state["eq_dashboard_widgets"]["daily_search"] == "no such ticker"
    app.button(key="daily_open_rec").click().run()
    assert not app.exception
    assert any(f"Focused review · {ticker}" in subheader.value for subheader in app.subheader)
    result_key = app.session_state["eq_res_key"]
    assert app.selectbox(key=f"eq_focused_payoff_{result_key}").options
    assert [figure.layout.title.text for figure in rendered_figures[-2:]] == [
        "Payoff at expiry", "Greeks across spot (today)"
    ]
    assert all(figure.data for figure in rendered_figures[-2:])
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)

    app.text_input(key="daily_search").set_value("").run()
    assert not app.exception
    assert app.selectbox(key="daily_focus").value == ticker
    assert ticker in app.selectbox(key="daily_focus").options
    assert app.session_state["eq_daily_focus"] == ticker
    assert app.segmented_control(key="daily_horizon").value == "1W"
    assert app.selectbox(key="daily_limit").value == 50
    assert app.selectbox(key="daily_source").value == "Holdings"
    assert app.selectbox(key="daily_earnings").value == 30
    assert app.multiselect(key="daily_sectors").value == [selected_sector]
    assert app.session_state["eq_dashboard_widgets"]["daily_sectors"] == [selected_sector]
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)

    app.text_input(key="daily_search").set_value("no such ticker").run()
    assert not app.exception
    app.toggle(key="daily_full_package").set_value(True).run()
    assert not app.exception
    assert any("Full recommendation package" in header.value for header in app.header)
    assert any("Trade sheet (shares)" in header.value for header in app.subheader)
    assert app.selectbox(key=f"eq_payoff_{result_key}_True").options
    assert [figure.layout.title.text for figure in rendered_figures[-2:]] == [
        "Payoff at expiry", "Greeks across spot (today)"
    ]
    assert all(figure.data for figure in rendered_figures[-2:])
    assert any("Package check" in subheader.value for subheader in app.subheader)
    stress_tables = [
        table.value for table in app.dataframe
        if isinstance(table.value, pd.DataFrame)
        and table.value.shape[0] > 0
        and table.value.shape[1] > 0
        and all(str(column).endswith(" vol") for column in table.value.columns)
    ]
    assert len(stress_tables) == 3
    assert all(table.apply(pd.to_numeric, errors="coerce").notna().any().any() for table in stress_tables)
    assert any("Change vs current" in tab.label for tab in app.tabs)
    assert any(button.label == "Send share trades to Trading" for button in app.button)
    assert any(button.label == "Log decisions" for button in app.button)
    assert any(button.label == "Download Excel" for button in app.get("download_button"))
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)

    app.button(key="daily_open_rec").click().run()
    assert not app.exception
    assert app.toggle(key="daily_full_package").value is False
    assert any(f"Focused review · {ticker}" in subheader.value for subheader in app.subheader)
    assert app.selectbox(key=f"eq_focused_payoff_{result_key}").options
    assert not any("Full recommendation package" in header.value for header in app.header)
    assert (load.call_count, analyse.call_count, recommend.call_count) == (1, 1, 1)


def test_sector_filters_reconcile_with_changing_live_and_saved_captures(app_env, monkeypatch):
    day, _, load, _, _ = app_env
    capture = daily.capture
    live_sectors = [
        ["Tech", "Healthcare", "Healthcare", "Utilities"],
        ["Finance", "Tech", "Finance", "Industrials"],
    ]
    capture_number = 0

    def capture_with_sectors(ctx, names):
        nonlocal capture_number
        frame = capture(ctx, names)
        frame["Sector"] = live_sectors[capture_number]
        capture_number += 1
        return frame

    monkeypatch.setattr(daily, "capture", capture_with_sectors)
    app = start()
    refresh(app)
    app.multiselect(key="daily_sectors").set_value(["Tech", "Healthcare"]).run()
    assert app.multiselect(key="daily_sectors").value == ["Tech", "Healthcare"]

    refresh(app)
    assert not app.exception
    assert app.multiselect(key="daily_sectors").options == ["Finance", "Industrials", "Tech"]
    assert app.multiselect(key="daily_sectors").value == ["Tech"]
    assert app.session_state["eq_dashboard_widgets"]["daily_sectors"] == ["Tech"]

    app.multiselect(key="daily_sectors").set_value(["Tech", "Finance"]).run()
    saved_frame = app.session_state["daily_live"].copy()
    saved_frame["Sector"] = "Research"
    saved_frame.loc[saved_frame.index[0], "Sector"] = "Tech"
    captured_at = app.session_state["eq_md_loaded_at"]
    snapshots = {day[0].normalize(): (captured_at, saved_frame)}
    monkeypatch.setattr(daily, "load_snapshots", lambda *args, **kwargs: snapshots)
    load.side_effect = RuntimeError("synthetic refresh failure")

    refresh(app)
    assert app.multiselect(key="daily_sectors").options == ["Research", "Tech"]
    assert app.multiselect(key="daily_sectors").value == ["Tech"]
    assert app.session_state["eq_dashboard_widgets"]["daily_sectors"] == ["Tech"]


def test_trading_applies_authoritative_rows_and_preserves_them_across_navigation(
    app_env, trading_editor_spy
):
    _, _, _, _, _ = app_env
    editor_spy = trading_editor_spy
    app = start()
    app._page_hash = calc_hash("trading")
    editor_spy.run(app)
    assert not app.exception
    assert any(header.value == "Trading" for header in app.header)
    editor_spy.assert_single_trading_editor()
    assert len([button for button in app.button if button.key == "trade_entry_apply"]) == 1
    assert len([button for button in app.button if button.key == "trade_entry_clear"]) == 1
    assert len([button for button in app.button if button.key == "pre_trade_retrieve_button"]) == 1

    trades = pd.DataFrame([
        {"Action": "BUY", "Ticker": "", "Custom ticker": "NEW1 US Equity",
         "Quantity": 12.5, "Position currency": "USD"},
        {"Action": "SELL", "Ticker": "", "Custom ticker": "NEW2 SW Equity",
         "Quantity": 4.25, "Position currency": "CHF"},
    ])
    editor_spy.edited_rows = trades
    editor_spy.run(app)
    assert not app.exception
    editor_spy.assert_single_trading_editor()
    assert any("unapplied edits" in message.value.lower() for message in app.info)
    assert app.session_state["pre_trade_portfolio_data"] is None
    app.session_state["pre_trade_portfolio_data"] = {"stale": True}
    app.session_state["pre_trade_last_status"] = "success"
    app.session_state["pre_trade_input_signature"] = (
        tuple(app.session_state["eq_selected_portfolios"]),
        str(app.date_input(key="pre_trade_start_date").value),
        str(app.date_input(key="pre_trade_end_date").value),
    )

    editor_spy.run(app.button(key="trade_entry_apply").click())
    assert not app.exception
    editor_spy.assert_single_trading_editor()
    applied = app.session_state["trade_entries"]
    assert len(applied) == 2
    assert applied[["Action", "Custom ticker", "Quantity", "Position currency"]].to_dict("records") == [
        {"Action": "BUY", "Custom ticker": "NEW1 US Equity", "Quantity": 12.5, "Position currency": "USD"},
        {"Action": "SELL", "Custom ticker": "NEW2 SW Equity", "Quantity": 4.25, "Position currency": "CHF"},
    ]
    assert app.session_state["pre_trade_portfolio_data"] is None
    assert app.session_state["pre_trade_last_status"] is None
    assert not any("unapplied edits" in message.value.lower() for message in app.info)

    app._page_hash = calc_hash("analytics")
    editor_spy.run(app)
    assert not app.exception
    app._page_hash = calc_hash("trading")
    editor_spy.run(app)
    assert not app.exception
    editor_spy.assert_single_trading_editor()
    assert len(app.session_state["trade_entries"]) == 2
    assert app.session_state["trade_entries"]["Quantity"].tolist() == [12.5, 4.25]


def test_trading_invalid_rows_and_clear_invalidate_results(app_env, trading_editor_spy):
    _, _, _, _, _ = app_env
    editor_spy = trading_editor_spy
    app = start()
    app._page_hash = calc_hash("trading")
    editor_spy.run(app)
    invalid = pd.DataFrame([
        {"Action": "HOLD", "Ticker": "", "Custom ticker": "", "Quantity": 0,
         "Position currency": "USD"},
    ])
    editor_spy.edited_rows = invalid
    editor_spy.run(app)
    editor_spy.assert_single_trading_editor()
    editor_spy.run(app.button(key="trade_entry_apply").click())
    assert not app.exception
    editor_spy.assert_single_trading_editor()
    assert len(app.session_state["trade_entries"]) == 1
    assert app.session_state["pre_trade_portfolio_data"] is None
    assert any("No valid trades applied" in warning.value for warning in app.warning)

    app.session_state["pre_trade_portfolio_data"] = {"stale": True}
    app.session_state["pre_trade_last_status"] = "success"
    editor_spy.edited_rows = None
    editor_spy.run(app.button(key="trade_entry_clear").click())
    assert not app.exception
    editor_spy.assert_single_trading_editor()
    assert app.session_state["trade_entries"].empty
    assert app.session_state["pre_trade_portfolio_data"] is None
    assert app.session_state["pre_trade_last_status"] is None


def test_trading_date_changes_discard_stale_evaluation(app_env):
    _, _, _, _, _ = app_env
    app = start()
    app._page_hash = calc_hash("trading")
    app.run()
    start_date = app.date_input(key="pre_trade_start_date").value
    end_date = app.date_input(key="pre_trade_end_date").value
    app.session_state["pre_trade_portfolio_data"] = {"synthetic": True}
    app.session_state["pre_trade_last_status"] = "success"
    app.session_state["pre_trade_input_signature"] = (
        tuple(app.session_state["eq_selected_portfolios"]), str(start_date), str(end_date)
    )

    app.date_input(key="pre_trade_start_date").set_value(start_date - timedelta(days=1)).run()
    assert not app.exception
    assert app.session_state["pre_trade_portfolio_data"] is None
    assert app.session_state["pre_trade_last_status"] is None


def test_trading_calculates_only_on_request_and_uses_applied_rows(
    app_env, trading_editor_spy, monkeypatch
):
    calculate = Mock(return_value={"new": {"status": "success"}})
    render = Mock()
    editor = st.data_editor

    def editor_with_calculation_spy(*args, **kwargs):
        if kwargs.get("key") == "trade_entry_editor":
            app_globals = sys._getframe(1).f_globals
            app_globals["get_portfolio_data"] = calculate
            app_globals["render_pre_trade_results"] = render
        return editor(*args, **kwargs)

    monkeypatch.setattr(st, "data_editor", editor_with_calculation_spy)
    app = start()
    app._page_hash = calc_hash("trading")
    trading_editor_spy.run(app)
    applied = pd.DataFrame([
        {"Action": "BUY", "Ticker": "", "Custom ticker": "APPLIED US Equity",
         "Quantity": 7.5, "Position currency": "USD"},
        {"Action": "SELL", "Ticker": "", "Custom ticker": "APPLIED SW Equity",
         "Quantity": 2.0, "Position currency": "CHF"},
    ])
    trading_editor_spy.edited_rows = applied
    trading_editor_spy.run(app)
    trading_editor_spy.run(app.button(key="trade_entry_apply").click())
    assert not app.exception
    calculate.assert_not_called()

    pending = applied.copy()
    pending.loc[0, "Quantity"] = 99.0
    pending.loc[1, "Custom ticker"] = "PENDING SW Equity"
    trading_editor_spy.edited_rows = pending
    trading_editor_spy.run(app)
    assert any("unapplied edits" in message.value.lower() for message in app.info)
    calculate.assert_not_called()

    trading_editor_spy.run(app.button(key="pre_trade_retrieve_button").click())
    assert not app.exception
    calculate.assert_called_once()
    kwargs = calculate.call_args.kwargs
    assert kwargs["has_new_trades"] is True
    proposed = kwargs["df_positions_new"].set_index("Ticker")
    assert proposed.loc["APPLIED US Equity", "Qty"] == 7.5
    assert proposed.loc["APPLIED US Equity", "Position currency"] == "USD"
    assert proposed.loc["APPLIED SW Equity", "Qty"] == -2.0
    assert proposed.loc["APPLIED SW Equity", "Position currency"] == "CHF"
    assert "PENDING SW Equity" not in proposed.index
    assert app.session_state["pre_trade_last_status"] == "success"
    assert app.session_state["pre_trade_portfolio_data"] == {"new": {"status": "success"}}
    render.assert_called_once()

    trading_editor_spy.run(app)
    assert not app.exception
    assert app.session_state["pre_trade_portfolio_data"] is None
    assert app.session_state["pre_trade_last_status"] is None
    calculate.assert_called_once()


def test_recommendation_trades_append_and_request_a_single_trading_handoff(monkeypatch):
    class SessionState(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    state = SessionState(
        trade_entries=pd.DataFrame(columns=["Action", "Ticker", "Custom ticker", "Quantity", "Position currency"]),
        trade_entry_editor=pd.DataFrame([{"old": True}]),
        pre_trade_portfolio_data={"stale": True},
        pre_trade_last_status="success",
        pre_trade_input_signature=("old",),
    )
    monkeypatch.setattr(eqt, "st", SimpleNamespace(session_state=state))
    share_trades = pd.DataFrame([
        {"Ticker": "BUY US Equity", "QtyDelta": 8.5},
        {"Ticker": "SELL SW Equity", "QtyDelta": -3.25},
    ])
    holdings = pd.DataFrame(
        {"Position currency": ["USD", "CHF"]},
        index=["BUY US Equity", "SELL SW Equity"],
    )
    assert eqt.push_to_trade_entry(share_trades, holdings) == 2
    assert state["trade_entries"].to_dict("records") == [
        {"Action": "BUY", "Ticker": "BUY US Equity", "Custom ticker": "", "Quantity": 8.5,
         "Position currency": "USD"},
        {"Action": "SELL", "Ticker": "SELL SW Equity", "Custom ticker": "", "Quantity": 3.25,
         "Position currency": "CHF"},
    ]
    assert "trade_entry_editor" not in state
    assert state["pre_trade_portfolio_data"] is None
    assert state["pre_trade_last_status"] is None
    assert state["pre_trade_input_signature"] is None
    assert state["eq_trading_handoff_requested"] is True

    # A later explicit send is a new order, even when its financial fields match.
    state.pop("eq_trading_handoff_requested")
    assert eqt.push_to_trade_entry(share_trades, holdings) == 2
    assert len(state["trade_entries"]) == 4


def test_recommendation_append_preserves_duplicate_manual_and_package_orders(monkeypatch):
    class SessionState(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    manual = {"Action": "BUY", "Ticker": "BUY US Equity", "Custom ticker": "",
              "Quantity": 8.5, "Position currency": "USD"}
    state = SessionState(trade_entries=pd.DataFrame([manual, manual]))
    monkeypatch.setattr(eqt, "st", SimpleNamespace(session_state=state))
    share_trades = pd.DataFrame([
        {"Ticker": "BUY US Equity", "QtyDelta": 8.5},
        {"Ticker": "BUY US Equity", "QtyDelta": 8.5},
        {"Ticker": "SELL SW Equity", "QtyDelta": -3.25},
    ])
    holdings = pd.DataFrame(
        {"Position currency": ["USD", "CHF"]},
        index=["BUY US Equity", "SELL SW Equity"],
    )
    assert eqt.push_to_trade_entry(share_trades, holdings) == 3
    assert state["trade_entries"].to_dict("records") == [
        manual, manual, manual, manual,
        {"Action": "SELL", "Ticker": "SELL SW Equity", "Custom ticker": "",
         "Quantity": 3.25, "Position currency": "CHF"},
    ]


def test_trading_handoff_is_consumed_once_and_survives_return_navigation(app_env):
    _, _, _, _, _ = app_env
    app = start()
    app.session_state["trade_entries"] = pd.DataFrame([
        {"Action": "BUY", "Ticker": "HANDOFF US Equity", "Custom ticker": "",
         "Quantity": 6.0, "Position currency": "USD"},
        {"Action": "SELL", "Ticker": "RETURN SW Equity", "Custom ticker": "",
         "Quantity": 2.0, "Position currency": "CHF"},
    ])
    app.session_state["eq_trading_handoff_requested"] = True
    app.run()
    assert not app.exception
    assert any(header.value == "Trading" for header in app.header)
    assert "eq_trading_handoff_requested" not in app.session_state
    app.run()
    assert not app.exception
    assert len(app.session_state["trade_entries"]) == 2
    app._page_hash = calc_hash("opportunities")
    app.run()
    app._page_hash = calc_hash("trading")
    app.run()
    assert not app.exception
    assert len(app.session_state["trade_entries"]) == 2
    assert app.session_state["trade_entries"]["Quantity"].tolist() == [6.0, 2.0]
