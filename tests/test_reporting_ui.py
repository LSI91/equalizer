import socket
from copy import deepcopy
from datetime import timedelta
from unittest.mock import Mock

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest
from streamlit.util import calc_hash

from helpers import equalizer_context
from tests.test_navigation_redesign import app_env, start  # noqa: F401
from tests.test_reporting_pdf import _trading_builder, trade_example

pytest_plugins = ("tests.stored_fixtures",)


def test_report_navigation_tracks_portfolio_files_and_allows_no_selection(app_env, monkeypatch):
    _, files, load, _, _ = app_env
    registered = []
    metadata = {}
    original_page = st.Page
    original_navigation = st.navigation

    def record_page(*args, **kwargs):
        page = original_page(*args, **kwargs)
        metadata[id(page)] = kwargs["url_path"]
        return page

    def record_navigation(pages, *args, **kwargs):
        registered[:] = [metadata[id(page)] for page in pages[""]]
        return original_navigation(pages, *args, **kwargs)

    monkeypatch.setattr(st, "Page", record_page)
    monkeypatch.setattr(st, "navigation", record_navigation)
    app = start()
    assert registered == [
        "opportunities", "trading", "analytics", "report", "decisions", "data", "parameters",
    ]

    available = files.copy()
    files.clear()
    app.run()
    assert not app.exception
    assert registered == [
        "opportunities", "trading", "analytics", "decisions", "data", "parameters",
    ]

    files.extend(available)
    app.run()
    assert not app.exception
    assert registered == [
        "opportunities", "trading", "analytics", "report", "decisions", "data", "parameters",
    ]
    app._page_hash = calc_hash("report")
    app.run()
    assert not app.exception
    app.multiselect(key="selected_portfolios").set_value([]).run()
    assert not app.exception
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert app.session_state["report_pdf"].startswith(b"%PDF")
    assert app.session_state["report_snapshot"].positions.empty
    load.assert_not_called()


def test_stored_report_workflow_is_offline_and_invalidates_download(tmp_path, monkeypatch, demo_root):
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", demo_root)
    monkeypatch.setenv("EQUALIZER_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setattr(socket.socket, "connect", Mock(side_effect=AssertionError("network")))
    monkeypatch.setattr(socket, "create_connection", Mock(side_effect=AssertionError("network")))
    load = Mock(wraps=equalizer_context.load_market)
    monkeypatch.setattr(equalizer_context, "load_market", load)
    downloads = []
    original = st.download_button

    def record(*args, **kwargs):
        downloads.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(st, "download_button", record)
    app = AppTest.from_file("streamlit_app.py", default_timeout=180).run()
    app._page_hash = calc_hash("report")
    app.run()
    assert not app.exception
    app.button(key="eq_load_report").click().run()
    assert not app.exception
    assert load.call_count == 1
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert load.call_count == 1
    args, kwargs = downloads[-1]
    assert args[1].startswith(b"%PDF") and kwargs["mime"] == "application/pdf"
    snap = app.session_state["report_snapshot"]
    expected = equalizer_context.analyse(app.session_state["eq_md"], snap.positions, snap.parameters)
    assert snap.sleeve == expected["sleeve"]
    assert snap.holdings["Qty"].equals(expected["holdings"]["Qty"])
    assert snap.holdings["MV CHF"].equals(expected["holdings"]["MV CHF"])
    assert app.metric[0].value == f"{expected['sleeve']:,.0f}"

    values = dict(app.session_state["eq_params"])
    values["portfolio.cash_available_chf"] = values["portfolio.cash_available_chf"] + 100
    app.session_state["eq_params"] = values
    app.run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert load.call_count == 1

    app.session_state["eq_md_sig"] = "incompatible"
    app.run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    assert not app.get("download_button")
    assert any("compatible" in item.value for item in app.info) or app.warning
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert load.call_count == 1
    assert app.session_state["report_snapshot"].valuation_date is None

    app.multiselect(key="selected_portfolios").set_value([]).run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert app.session_state["report_snapshot"].positions.empty
    assert load.call_count == 1


def test_empty_positions_generate_reduced_report(app_env, monkeypatch):
    from tests.test_equalizer import synthetic_positions

    _, _, load, _, _ = app_env
    monkeypatch.setattr("helpers.data_cache.load_positions", lambda *args: synthetic_positions().iloc[:0].copy())
    app = start()
    app._page_hash = calc_hash("report")
    app.run()
    assert not app.exception
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert app.session_state["report_pdf"].startswith(b"%PDF")
    assert "No equity positions" in app.session_state["report_snapshot"].notice
    load.assert_not_called()


def test_report_reuses_only_matching_recommendations_and_invalidates_download(app_env):
    _, _, load, _, recommend = app_env
    app = start()
    app.button(key="daily_refresh").click().run()
    assert not app.exception
    assert recommend.call_count == 1
    original_key = app.session_state["eq_res_key"]
    original_trades = app.session_state["eq_res"]["trades"].copy()
    app._page_hash = calc_hash("report")
    app.run()
    app.button(key="report_generate").click().run()
    assert not app.exception
    pd.testing.assert_frame_equal(app.session_state["report_snapshot"].recommendation["trades"], original_trades)
    assert load.call_count == 1 and recommend.call_count == 1

    app.session_state["eq_md_generation"] += 1
    app.run()
    assert app.session_state["report_pdf"] is None
    app.button(key="report_generate").click().run()
    assert app.session_state["report_snapshot"].recommendation is None
    assert not app.session_state["report_snapshot"].discovery.empty

    app.session_state["eq_md_generation"] -= 1
    app.session_state["eq_res_key"] = original_key
    values = dict(app.session_state["eq_params"])
    values["portfolio.cash_available_chf"] += 100
    app.session_state["eq_params"] = values
    app.run()
    assert app.session_state["report_pdf"] is None
    app.button(key="report_generate").click().run()
    assert app.session_state["report_snapshot"].recommendation is None
    assert load.call_count == 1 and recommend.call_count == 1

    app.multiselect(key="selected_portfolios").set_value(["two.csv"]).run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    app.button(key="report_generate").click().run()
    assert app.session_state["report_snapshot"].recommendation is None


def test_report_local_selection_preview_and_fresh_download(app_env, monkeypatch):
    log = Mock()
    monkeypatch.setattr("helpers.decision_log.log_trades", log)
    app = start()
    app.button(key="daily_refresh").click().run()
    sample, _, _ = trade_example()
    original = deepcopy(sample.recommendation)
    app.session_state["eq_res"] = deepcopy(original)
    trading = pd.DataFrame([{"Ticker": "KEEP", "Quantity": 7}])
    app.session_state["trade_entries"] = trading.copy()
    app._page_hash = calc_hash("report")
    app.run()
    assert not app.exception
    app.multiselect(key="report_ranks").set_value([1, 2]).run()
    assert not app.exception
    assert any("2 idea page(s)" in c.value for c in app.caption)
    app.button(key="report_generate").click().run()
    first = app.session_state["report_pdf"]
    assert first.startswith(b"%PDF")
    app.multiselect(key="report_alternatives").set_value([10, 12, 11]).run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    assert any("3 idea page(s)" in c.value for c in app.caption)
    assert any("Ignored" in w.value for w in app.warning)
    app.button(key="report_generate").click().run()
    assert app.session_state["report_pdf"] != first
    pd.testing.assert_frame_equal(app.session_state["eq_res"]["trades"], original["trades"])
    assert [a["Structure"] for a in app.session_state["eq_res"]["alternatives"]] == [
        a["Structure"] for a in original["alternatives"]]
    pd.testing.assert_frame_equal(app.session_state["trade_entries"], trading)
    log.assert_not_called()
    app.session_state["eq_md_generation"] += 1
    app.run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    assert app.session_state["report_ranks"] == []
    assert app.session_state["report_alternatives"] == []


def test_comparison_inputs_invalidate_download_without_changing_trading(app_env):
    day, _, load, _, _ = app_env
    app = start()
    app.button(key="daily_refresh").click().run()
    sample, _, _ = trade_example()
    app.session_state["eq_res"] = deepcopy(sample.recommendation)
    app._page_hash = calc_hash("report")
    app.run()
    positions = app.session_state["report_snapshot"].positions.copy()
    entries = pd.DataFrame([{"Ticker": "AAA UW Equity", "Action": "SELL", "Quantity": 100,
                             "Custom ticker": "", "Position currency": "USD"}])
    proposed, _, _ = _trading_builder()(positions.copy(), entries)
    stored = {"current": {"positions": positions, "metrics": {"volatility": .2}},
              "new": {"positions": proposed, "metrics": {"volatility": .15}, "status": "success"}}
    today = day[0].date()
    signature = (tuple(app.session_state["eq_selected_portfolios"]),
                 str(today - timedelta(days=365)), str(today))
    app.session_state["pre_trade_input_signature"] = signature
    app.session_state["pre_trade_last_status"] = "success"
    app.session_state["pre_trade_portfolio_data"] = deepcopy(stored)
    app.run()
    app.multiselect(key="report_ranks").set_value([1]).run()
    app.button(key="report_generate").click().run()
    assert not app.exception
    assert app.session_state["report_pdf"].startswith(b"%PDF")
    pd.testing.assert_frame_equal(app.session_state["pre_trade_portfolio_data"]["new"]["positions"], proposed)
    changed = deepcopy(stored)
    changed["new"]["metrics"]["volatility"] = .16
    app.session_state["pre_trade_portfolio_data"] = changed
    app.run()
    assert not app.exception
    assert app.session_state["report_pdf"] is None
    assert load.call_count == 1
