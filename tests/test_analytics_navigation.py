import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from streamlit.util import calc_hash

from helpers import overlays
from tests.test_equalizer import synthetic_positions
from tests.test_navigation_redesign import app_env, refresh, start


SECTIONS = (
    "Risk & signals", "Vol dashboard", "Portfolio analysis", "Attribution",
    "Scenario analysis", "Put spread overlay", "Overlay book",
)


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


@pytest.mark.parametrize("section", SECTIONS)
def test_analytics_dispatches_only_the_selected_renderer(section):
    source = Path("streamlit_app.py").read_text()
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "tab_analytics")
    calls = [Mock() for _ in SECTIONS]
    state = State(eq_params={})
    st = SimpleNamespace(session_state=state, selectbox=Mock(return_value=section), caption=Mock(), info=Mock())
    namespace = {
        "st": st, "_selected_portfolios": lambda: ("portfolio.csv",),
        "eqt": SimpleNamespace(tab_risk=calls[0], tab_vol_dashboard=calls[1], tab_overlays=calls[6]),
        "tab_portfolio_analysis": calls[2], "tab_attribution": calls[3],
        "tab_scenario": calls[4], "tab_put_spread_overlay": calls[5],
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), "streamlit_app.py", "exec"), namespace)
    namespace["tab_analytics"]()
    st.selectbox.assert_called_once_with("Analytics section", SECTIONS, key="analytics_section")
    for name, call in zip(SECTIONS, calls):
        assert call.call_count == (name == section)
    if section in ("Risk & signals", "Vol dashboard", "Overlay book"):
        calls[SECTIONS.index(section)].assert_called_once_with(("portfolio.csv",))

    registrations = [
        node.args[2].value for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_page"
        and len(node.args) >= 3 and isinstance(node.args[2], ast.Constant)
    ]
    assert registrations.count("analytics") == 1
    assert not set(registrations) & {
        "risk", "vol", "overlays", "portfolio-analysis", "attribution", "scenario", "put-spread-overlay"
    }


def test_repeated_dashboard_handoffs_reconcile_regimes_without_reloading(app_env):
    _, _, load, analyse, _ = app_env
    app = start()
    refresh(app)
    names = app.selectbox(key="daily_focus").options
    a, b = names[:2]
    ctx = app.session_state["eq_ctx"]
    ctx["vol"].loc[:, "Vol regime"] = "Other"
    ctx["vol"].loc[a, "Vol regime"] = "Requested"

    for ticker in (a, b):
        app.selectbox(key="daily_focus").set_value(ticker).run()
        app.button(key="daily_open_risk").click().run()
        assert not app.exception
        assert app.selectbox(key="analytics_section").value == "Risk & signals"
        assert app.session_state["daily_focus_risk"] == ticker
        app._page_hash = calc_hash("opportunities")
        app.run()

    app.selectbox(key="daily_focus").set_value(b).run()
    app.button(key="daily_open_vol").click().run()
    assert not app.exception
    app.multiselect(key="eq_vol_regimes").set_value(["Other"]).run()
    app._page_hash = calc_hash("opportunities")
    app.run()
    app.selectbox(key="daily_focus").set_value(a).run()
    app.button(key="daily_open_vol").click().run()
    assert not app.exception
    assert app.selectbox(key="analytics_section").value == "Vol dashboard"
    assert app.selectbox(key="eq_vol_name").value == a
    assert set(app.multiselect(key="eq_vol_regimes").value) == {"Other", "Requested"}
    # AppTest retains the explicitly set source page hash after switch_page;
    # subsequent runs must use the destination, as a browser would.
    app._page_hash = calc_hash("analytics")
    app.run()
    assert app.selectbox(key="eq_vol_name").value == a
    app._page_hash = calc_hash("opportunities")
    app.run()
    app.selectbox(key="daily_focus").set_value(b).run()
    app.button(key="daily_open_vol").click().run()
    assert not app.exception
    assert app.selectbox(key="eq_vol_name").value == b
    assert set(app.multiselect(key="eq_vol_regimes").value) == {"Other", "Requested"}
    app._page_hash = calc_hash("analytics")
    app.run()
    assert app.selectbox(key="eq_vol_name").value == b
    assert load.call_count == 1
    assert analyse.call_count == 1


def test_analytics_eligibility_and_recovery(app_env, monkeypatch):
    _, files, load, _, _ = app_env
    files.clear()
    monkeypatch.setattr("helpers.data_cache.load_positions", lambda *args: synthetic_positions().iloc[0:0].copy())
    put_spread = Mock()
    monkeypatch.setattr("helpers.put_spread_overlay.ui.render_overlay_tab", put_spread)
    app = start()
    app._page_hash = calc_hash("analytics")
    app.run()
    for section in ("Risk & signals", "Vol dashboard", "Portfolio analysis", "Attribution",
                    "Scenario analysis", "Overlay book"):
        app.selectbox(key="analytics_section").set_value(section).run()
        assert not app.exception
        assert any("Select at least one portfolio" in item.value for item in app.info)
    app.selectbox(key="analytics_section").set_value("Put spread overlay").run()
    assert not app.exception
    put_spread.assert_called()
    values = dict(app.session_state["eq_params"])
    values["portfolio.watchlist"] = ["AAA UW Equity"]
    app.session_state["eq_params"] = values
    for section, key in (("Risk & signals", "eq_load_risk"), ("Vol dashboard", "eq_load_vol")):
        app.selectbox(key="analytics_section").set_value(section).run()
        assert not app.exception
        assert app.button(key=key)
    load.assert_not_called()
    app.button(key="eq_load_vol").click().run()
    assert not app.exception
    assert app.selectbox(key="eq_vol_name").value == "AAA UW Equity"
    app.selectbox(key="analytics_section").set_value("Risk & signals").run()
    assert not app.exception
    assert app.session_state["eq_md"] is not None
    load.assert_called_once()
    app.selectbox(key="analytics_section").set_value("Portfolio analysis").run()
    files.append("portfolio.csv")
    app.run()
    app.multiselect(key="selected_portfolios").set_value(["portfolio.csv"]).run()
    assert not app.exception
    assert app.button(key="portfolio_analysis_load_button")


def test_overlay_book_save_discard_contribution_and_context_invalidation(app_env, monkeypatch):
    ticker = "AAA UW Equity"
    persisted = [overlays.clean(pd.DataFrame([{
        "Underlying": ticker, "Instrument": "Call", "Side": "Short", "Quantity": 10,
        "Strike": 110, "Expiry": "2030-12-31", "Entry price": 2,
    }]))]
    save = Mock(side_effect=lambda frame: persisted.__setitem__(0, overlays.clean(frame)))
    monkeypatch.setattr(overlays, "load", lambda: persisted[0].copy())
    monkeypatch.setattr(overlays, "save", save)
    app = start()
    refresh(app)
    app._page_hash = calc_hash("analytics")
    app.run()
    app.selectbox(key="analytics_section").set_value("Overlay book").run()
    assert not app.exception
    assert "Overlay contribution" in [tab.label for tab in app.tabs]
    assert any("Download overlay book" == button.label for button in app.get("download_button"))

    app.session_state["eq_overlay_editor"] = {
        "edited_rows": {0: {"Quantity": 20}}, "added_rows": [], "deleted_rows": []
    }
    next(b for b in app.button if b.label == "Discard edits").click().run()
    assert not app.exception
    save.assert_not_called()
    assert app.session_state["eq_overlays"].iloc[0]["Quantity"] == 10

    app.session_state["eq_overlay_editor"] = {
        "edited_rows": {0: {"Underlying": "NEW US Equity"}}, "added_rows": [], "deleted_rows": []
    }
    next(b for b in app.button if b.label == "Save overlay book").click().run()
    assert not app.exception
    save.assert_called_once()
    assert persisted[0].iloc[0]["Underlying"] == "NEW US Equity"
    assert app.session_state["eq_md"] is None
