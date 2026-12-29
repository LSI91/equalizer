from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from helpers import daily_dashboard as daily
from helpers import daily_dashboard_ui as view
from helpers import equalizer_context as ec
from helpers import params
from helpers import price_store
from tests.test_equalizer import TICKERS, engine_values, synthetic_market, synthetic_positions


@pytest.fixture
def capture():
    md, positions, values = synthetic_market(), synthetic_positions(), engine_values()
    day = pd.Timestamp(md.as_of)
    a, b = list(TICKERS)[:2]
    md.history["BEST_EPS"] = pd.DataFrame({a: 10.0, b: -10.0}, index=md.px().index)
    md.history["BEST_EPS"].loc[day, [a, b]] = [11.0, -9.0]
    md.snapshot.loc[a, "EXPECTED_REPORT_DT"] = (day + pd.Timedelta(days=3)).date().isoformat()
    md.snapshot.loc[a, "VOLATILITY_20D"] = 20.0
    names = daily.universe(positions, values)
    ctx = ec.analyse(md, positions, values)
    return md, positions, values, names, ctx, daily.capture(ctx, names)


def test_pulse_uses_existing_cache_and_native_move_units(tmp_path):
    day = pd.Timestamp("2026-06-17")
    dates = pd.bdate_range(end=day, periods=70)
    source = pd.DataFrame({"SPX Index": np.linspace(80, 120, len(dates)),
                           "VIX Index": [20.0] * 69 + [40.0],
                           "USGG10YR Index": [4.1] * 69 + [4.3],
                           "XLK US Equity": np.linspace(100, 120, len(dates))}, index=dates)
    db = str(tmp_path / "prices.db")
    rows = (source.rename_axis(index="date", columns="identifier").stack().rename("value").reset_index())
    rows["field"] = daily.PULSE_FIELD
    rows["bbg_ticker"] = rows["identifier"]
    price_store.upsert_observations(rows, db)
    with patch.object(daily.market_data, "load_history") as load:
        history = daily.pulse_history(day, db_path=db)
        load.assert_not_called()
    markets, sectors = daily.pulse_tables(history, params.defaults())
    markets, sectors = markets.set_index("Market"), sectors.set_index("US sector")
    assert markets.loc["S&P 500", "1W"] == pytest.approx((120 / source["SPX Index"].iloc[-6] - 1) * 100)
    assert markets.loc["VIX", "1D"] == pytest.approx(20.0)
    assert markets.loc["VIX", "Vol regime"] == "Rich (100th pct)"
    assert markets.loc["US 10Y yield", "1D"] == pytest.approx(20.0)
    assert sectors.loc["Technology", "1D"] == pytest.approx(120 / source["XLK US Equity"].iloc[-2] - 1)
    assert pd.isna(sectors.loc["Utilities", "1W"])


def test_capture_reuses_scores_vol_and_consensus_eps(capture):
    md, _, values, _, ctx, frame = capture
    assert set(frame.index) == set(TICKERS)  # not the structured note
    pd.testing.assert_series_equal(frame["Score"], ctx["signals"]["Score"].reindex(frame.index))
    pd.testing.assert_series_equal(frame["IV pct"], ctx["vol"]["IV pct"].reindex(frame.index))
    pd.testing.assert_series_equal(frame["EPS revision"], ctx["signals"]["EPS revision"].reindex(frame.index))
    a, b = list(TICKERS)[:2]
    assert frame.loc[a, "EPS 1D"] == pytest.approx(0.10)
    assert frame.loc[b, "EPS 1W"] == pytest.approx(0.10)
    assert pd.isna(frame.loc[list(TICKERS)[2], "EPS 1D"])
    frame.loc[a, ["Return 1W", "Prior week", "Fwd P/E z (own hist)"]] = [0.04, -0.035, -2.0]
    with_changes, dates = daily.add_changes(frame, md.as_of, {})
    assert dates == {"1D": None, "1W": None}
    screen = daily.screen(with_changes, "1W", md.as_of, values)
    assert screen.loc[a, "Momentum reversal"] == "Upward"
    assert screen.loc[a, "Valuation dislocation"] == "Discount"
    assert "Positive VRP" in screen.loc[a, "Vol flag"]
    assert screen.loc[a, "Days to earnings"] == 3
    assert screen.loc[a, "EPS mover"]


def test_snapshots_use_distinct_windows_and_comparable_score_inputs(capture, tmp_path):
    _, _, values, names, _, frame = capture
    db = str(tmp_path / "snapshots.db")
    scope = daily.scope_key(names, values)
    a, b = list(TICKERS)[:2]
    frame.loc[[a, b], "Score"] = 2.0
    for when, score in (("2026-06-05 15:00", 0.5), ("2026-06-11 11:00", 0.9),
                        ("2026-06-11 17:00", 1.5), ("2026-06-11 14:00", 1.0), ("2026-06-12 17:00", 8.0)):
        saved = frame.copy()
        saved.loc[[a, b], "Score"] = score
        saved.loc[b, "Score basis"] = "different inputs"
        saved.loc[a, "IV 3M"] = 27.0
        daily.save_snapshot(scope, when, saved, db)
    captures = daily.load_snapshots(scope, "2026-06-11", db)
    assert list(captures) == [pd.Timestamp("2026-06-11"), pd.Timestamp("2026-06-05")]
    assert captures[pd.Timestamp("2026-06-11")][0].hour == 17
    assert daily.load_snapshots(daily.scope_key(names, {**values, "signals.w_momentum": 3.0}), "2026-06-12", db) == {}
    enriched, dates = daily.add_changes(frame, "2026-06-12", captures)
    assert dates == {"1D": pd.Timestamp("2026-06-11"), "1W": pd.Timestamp("2026-06-05")}
    assert enriched.loc[a, "Score 1D"] == pytest.approx(0.5)
    assert enriched.loc[a, "Score 1W"] == pytest.approx(1.5)
    assert pd.isna(enriched.loc[b, "Score 1D"])
    assert enriched.loc[a, "IV 3M 1D"] == pytest.approx(3.0)
    # Missing readings remain usable missing numeric values after a disk round trip.
    daily.screen(daily.add_changes(captures[pd.Timestamp("2026-06-05")][1], "2026-06-05", captures)[0],
                 "1D", "2026-06-12", values)


def test_score_changes_need_the_same_scoring_model_and_parameters(capture, tmp_path):
    _, _, values, names, _, frame = capture
    assert (frame["Score model"] == daily.signals.MODEL_VERSION).all()
    assert frame["Score params"].nunique() == 1
    assert daily.signals.fingerprint({**values, "signals.w_risk": 15.0}) != frame["Score params"].iloc[0]
    assert daily.signals.fingerprint({**values, "signals.stale_days": 30}) == frame["Score params"].iloc[0]
    db = str(tmp_path / "snapshots.db")
    scope = daily.scope_key(names, values)
    a = list(TICKERS)[0]
    frame.loc[a, "Score"] = 20.0
    legacy = frame.drop(columns=["Score model", "Score params"])  # captured before snapshots were stamped
    legacy.loc[a, ["Score", "IV 3M"]] = [frame.at[a, "Score"] - 5.0, frame.at[a, "IV 3M"] - 2.0]
    daily.save_snapshot(scope, "2026-06-11 17:00", legacy, db)
    other = frame.copy()
    other["Score params"] = "0123456789ab"
    daily.save_snapshot(scope, "2026-06-05 17:00", other, db)
    captures = daily.load_snapshots(scope, "2026-06-11", db)
    enriched, dates = daily.add_changes(frame, "2026-06-12", captures)
    assert dates == {"1D": pd.Timestamp("2026-06-11"), "1W": pd.Timestamp("2026-06-05")}
    assert enriched["Score 1D"].isna().all() and enriched["Score 1W"].isna().all()
    assert enriched.loc[a, "IV 3M 1D"] == pytest.approx(2.0)
    assert enriched.attrs["score_incomparable"] == ["1D", "1W"]
    same, _ = daily.add_changes(frame, "2026-06-12", {pd.Timestamp("2026-06-11"): (pd.Timestamp("2026-06-11"), frame)})
    assert same.loc[a, "Score 1D"] == pytest.approx(0.0) and same.attrs["score_incomparable"] == []


def test_top_ideas_keep_engine_rank_and_reject_off_sheet_or_ineligible_structures(capture):
    md, _, values, _, _, frame = capture
    a, b, c = list(TICKERS)[:3]
    frame.loc[[a, b, c], ["IV pct", "Skew pct"]] = [99.0, 99.0]
    frame.loc[b, "Options liquid"] = False
    screened = daily.screen(daily.add_changes(frame, md.as_of, {})[0], "1D", md.as_of, values)
    trades = pd.DataFrame([
        {"Ticker": a, "Rank": 1, "On sheet": True, "Action": "SELL", "Quantity": 10, "Intent": "Trim",
         "Rationale": "Concentration limit"},
        {"Ticker": c, "Rank": 2, "On sheet": False, "Action": "BUY", "Quantity": 1, "Intent": "Add",
         "Rationale": "Not on sheet"},
    ])
    eligible = {"Ticker": a, "Eligible": True, "Linked to": "trade", "Intent": "Trim", "Tenor (d)": 90,
                "Structure": "Covered call", "Warnings": "Earnings inside tenor"}
    result = {"trades": trades, "alternatives": [eligible, {**eligible, "Ticker": c, "Structure": "Off sheet put"},
                                                 {**eligible, "Eligible": False, "Structure": "Ineligible collar"}]}
    enriched = daily.attach_implementations(screened, result)
    assert enriched.loc[a, "Options implementation"] == "Covered call (Trim, 90d)"
    assert enriched.loc[b, "Options implementation"].startswith("Share-only")
    assert "Off sheet put" not in enriched.loc[c, "Options implementation"]
    ideas = daily.top_ideas(enriched, "1D", 14)
    assert ideas.iloc[0]["Ticker"] == a
    assert ideas.iloc[0]["Potential trade"] == "SELL 10 shares (Trim)"
    assert "Earnings inside tenor" in ideas.iloc[0]["Event / option alerts"]
    assert ideas.loc[ideas["Ticker"].eq(c), "Type"].item() == "Research"


def test_landing_refresh_filters_and_drilldown_reuse_live_context(capture, tmp_path):
    md, positions, values, _, _, _ = capture
    b = list(TICKERS)[1]
    day = pd.Timestamp(md.as_of)
    dates = pd.bdate_range(end=day, periods=70)
    history = pd.DataFrame({"SPX Index": np.linspace(80, 120, len(dates))}, index=dates)
    db = str(tmp_path / "app.db")
    with patch.object(params, "load", return_value=values), \
            patch.object(price_store, "DB_PATH", db), \
            patch("helpers.PortfolioHelpers.list_portfolio_files", return_value=["portfolio.csv"]), \
            patch("helpers.ui.bloomberg_reachable", return_value=False), \
            patch("helpers.data_cache.load_positions", return_value=positions), \
            patch("helpers.data_cache.bloomberg_session", return_value=object()), \
            patch.object(ec, "load_market", return_value=md) as load, \
            patch.object(daily, "pulse_history", return_value=history) as pulse:
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        assert not app.exception
        assert app.title[0].value == "Daily Investment Dashboard"
        load.assert_not_called()
        app.button(key="daily_refresh").click().run()
        assert not app.exception
        assert {"Top ideas", "Opportunity radar", "Volatility opportunities", "Catalysts"} <= {t.label for t in app.tabs}
        assert load.call_count == 1
        assert any(call.kwargs.get("refresh") for call in pulse.call_args_list)
        app.text_input(key="daily_search").set_value("unmatched name").run()
        assert not app.exception
        assert not any(w.key == "daily_focus" for w in app.selectbox)
        app.text_input(key="daily_search").set_value(b.split()[0]).run()
        assert app.selectbox(key="daily_focus").options == [b]
        app.segmented_control(key="daily_horizon").set_value("1W").run()
        assert load.call_count == 1
        names = daily.universe(positions, values)
        assert list(daily.load_snapshots(daily.scope_key(names, values), day, db)) == [day]
        app.button(key="daily_open_vol").click().run()
        assert not app.exception
        assert app.selectbox(key="analytics_section").value == "Vol dashboard"
        assert app.selectbox(key="eq_vol_name").value == b
        load.assert_called_once()
        offline = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        assert not offline.exception
        assert any("last saved signal capture" in notice.value for notice in offline.info)
        assert all(not table.value.get("Type", pd.Series(dtype=str)).eq("Engine trade").any()
                   for table in offline.dataframe)
        load.assert_called_once()
        view.cached_pulse.clear()


def test_market_only_landing_does_not_require_portfolio_or_bloomberg(tmp_path):
    with patch.object(params, "load", return_value=params.defaults()), \
            patch.object(price_store, "DB_PATH", str(tmp_path / "empty.db")), \
            patch("helpers.PortfolioHelpers.list_portfolio_files", return_value=[]), \
            patch("helpers.ui.bloomberg_reachable", return_value=False), \
            patch("helpers.data_cache.bloomberg_session", return_value=None):
        view.cached_pulse.clear()
        app = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
        assert not app.exception
        assert app.title[0].value == "Daily Investment Dashboard"
        assert "Market pulse" in [h.value for h in app.subheader]
        app.button(key="daily_refresh").click().run()
        assert not app.exception
        assert any("Bloomberg session unavailable" in w.value for w in app.warning)
        view.cached_pulse.clear()
