import re
from datetime import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from helpers import alternatives, daily_dashboard as daily, equalizer_context, overlays, risk
from helpers.reporting import charts, ideas, layout, opportunities, pdf, snapshot
from tests.test_equalizer import engine_values, synthetic_market, synthetic_positions


def example():
    positions = synthetic_positions()
    values = engine_values()
    md = synthetic_market()
    result = snapshot.capture(("Synthetic portfolio",), positions, values, overlays.empty_frame(),
                              md, 4, datetime(2025, 6, 30, 12))
    return result, positions, values, md


def test_snapshot_reconciles_and_freezes_inputs():
    report, positions, values, md = example()
    ctx = equalizer_context.analyse(md, positions, values, None, overlays.empty_frame())
    assert report.sleeve == ctx["sleeve"]
    pd.testing.assert_frame_equal(report.holdings, ctx["holdings"])
    expected = pdf.held(report).groupby("Sector")["MV CHF"].sum() / ctx["sleeve"]
    pd.testing.assert_series_equal(pdf.allocations(report).sort_index(), expected.sort_index())
    _, summary = risk.decompose(ctx["holdings"]["MV CHF"] / ctx["sleeve"], ctx["cov"], ctx["betas"])
    assert report.risk_summary == pytest.approx(summary, nan_ok=True)
    positions.loc[:, "Qty"] = 0
    values["portfolio.cash_available_chf"] = -1
    md.snapshot.loc[:, "PX_LAST"] = np.nan
    assert report.holdings.loc["AAA UW Equity", "Qty"] == 1000
    assert report.parameters["portfolio.cash_available_chf"] != -1


def test_pdf_normal_and_reduced_cases():
    report, positions, values, _ = example()
    for snap, pages in ((report, 3),
                        (snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame()), 2),
                        (snapshot.capture((), pd.DataFrame(), values, overlays.empty_frame()), 2)):
        data = pdf.render(snap)
        assert data.startswith(b"%PDF")
        assert len(re.findall(rb"/Type\s*/Page\b", data)) == pages
    reduced = snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame())
    assert reduced.sleeve is None and reduced.valuation_date is None
    assert "Market analysis unavailable" in reduced.notice


def test_missing_quotes_use_upstream_fallback():
    positions, values, md = synthetic_positions(), engine_values(), synthetic_market()
    md.snapshot.loc["AAA UW Equity", "PX_LAST"] = np.nan
    report = snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame(), md)
    ctx = equalizer_context.analyse(md, positions, values, None, overlays.empty_frame())
    assert report.holdings.loc["AAA UW Equity", "MV CHF"] == ctx["holdings"].loc["AAA UW Equity", "MV CHF"]


def test_rendered_pdf_layout():
    pdfium = pytest.importorskip("pypdfium2")
    report, _, _, _ = example()
    for snap in (report, snapshot.capture((), pd.DataFrame(), engine_values(), overlays.empty_frame())):
        document = pdfium.PdfDocument(pdf.render(snap))
        headings = ("Current portfolio", "Allocation & risk", "Opportunities & actions") if snap.valuation_date else (
            "Current portfolio", "Allocation & risk")
        assert len(document) == len(headings)
        for index, heading in enumerate(headings):
            page = document[index]
            assert page.get_width() > page.get_height()
            text = page.get_textpage()
            content = text.get_text_range()
            assert heading in content
            assert f"{index + 1} / {len(headings)}" in content
            assert "Captured" in content and "Valuation:" in content
            for char in range(text.count_chars()):
                left, bottom, right, top = text.get_charbox(char)
                assert -1 <= left <= right <= page.get_width() + 1
                assert -1 <= bottom <= top <= page.get_height() + 1
            image = np.asarray(page.render(scale=1).to_pil().convert("RGB"))
            ink = (image < 240).any(axis=2).sum()
            assert ink > 2000
            chart_pixels = 0
            if index == 1 and snap.valuation_date:
                height, width, _ = image.shape
                chart = image[int(height * .27):int(height * .75), int(width * .24):int(width * .61)]
                chart_pixels = ((chart[:, :, 0] < 60) & (chart[:, :, 1] > 80)
                                & (chart[:, :, 1] < 160) & (chart[:, :, 2] > 90)
                                & (chart[:, :, 2] < 160)).sum()
                assert chart_pixels > 50
            print(f"{'full' if snap.valuation_date else 'reduced'} page {index + 1}: "
                  f"{heading}; {text.count_chars()} characters in bounds; {ink} non-white pixels; "
                  f"{chart_pixels} chart pixels")
    check_selected_layout(pdfium)


def test_discovery_and_recommendations_reconcile_with_upstream():
    positions, values, md = synthetic_positions(), engine_values(), synthetic_market()
    ctx = equalizer_context.analyse(md, positions, values, None, overlays.empty_frame())
    tickers = list(ctx["signals"].index[:2])
    trades = pd.DataFrame([
        {"Ticker": tickers[0], "Rank": 1, "On sheet": True, "Action": "SELL", "Quantity": 17,
         "Intent": "Trim", "Rationale": "Concentration limit"},
        {"Ticker": tickers[1], "Rank": 2, "On sheet": False, "Action": "BUY", "Quantity": 3,
         "Intent": "Add", "Rationale": "Target weight"},
    ])
    alt = {"Ticker": tickers[0], "Eligible": True, "Linked to": "trade", "Intent": "Trim",
           "Tenor (d)": 90, "Structure": "Covered call", "Warnings": "Earnings inside tenor"}
    result = {"trades": trades, "alternatives": [alt, {**alt, "Eligible": False, "Structure": "Ineligible"}]}
    report = snapshot.capture(("P",), positions, values, overlays.empty_frame(), md, 1,
                              recommendation=result, recommendation_key="same", context_key="same",
                              horizon="1W", day=md.as_of)
    original = daily.capture(ctx, daily.universe(positions, values))
    original = original.loc[original.index.intersection(md.snapshot["PX_LAST"].dropna().index)]
    expected = daily.attach_implementations(
        daily.screen(daily.add_changes(original, md.as_of, {})[0], "1W", md.as_of, values), result)
    pd.testing.assert_frame_equal(report.discovery, expected)
    pd.testing.assert_frame_equal(report.ideas, daily.top_ideas(expected, "1W", 14))
    pd.testing.assert_frame_equal(report.recommendation["trades"], trades)
    assert report.discovery.loc[tickers[0], "Share trade"] == "SELL 17 shares (Trim)"
    assert report.discovery.loc[tickers[0], "Options implementation"] == "Covered call (Trim, 90d)"
    assert report.discovery.loc[tickers[1], "Share trade"] == ""
    assert report.discovery["Score 1W"].isna().all()
    pages = []
    original_page = layout.page

    def record(*args):
        fig = original_page(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        pdf.render(report)
    text = "\n".join(item.get_text() for item in pages[2].texts)
    assert "Opportunities & actions" in text
    assert f"#1 {tickers[0]} | SELL 17 shares" in text
    assert f"#2 {tickers[1]} | BUY 3 shares" in text
    assert "On sheet" in text and "Off sheet" in text
    assert "Covered call (Trim, 90d)" in text and "Ineligible" not in text
    assert "Concentration limit" in text
    result["trades"].loc[0, "Quantity"] = 999
    result["alternatives"][0]["Structure"] = "Changed"
    assert report.recommendation["trades"].loc[0, "Quantity"] == 17
    assert report.recommendation["alternatives"][0]["Structure"] == "Covered call"


def test_stale_recommendation_is_omitted_and_discovery_failure_is_independent(monkeypatch):
    positions, values, md = synthetic_positions(), engine_values(), synthetic_market()
    stale = {"trades": pd.DataFrame([{"Ticker": "STALE"}])}
    report = snapshot.capture(("P",), positions, values, overlays.empty_frame(), md,
                              recommendation=stale, recommendation_key="old", context_key="new")
    assert report.recommendation is None
    assert not report.discovery.empty
    assert "unavailable" in report.opportunity_notice
    assert len(re.findall(rb"/Type\s*/Page\b", pdf.render(report))) == 3

    def fail(*args, **kwargs):
        raise ValueError("synthetic screen failure")

    monkeypatch.setattr(opportunities, "build", fail)
    report = snapshot.capture(("P",), positions, values, overlays.empty_frame(), md)
    assert not report.holdings.empty and report.discovery.empty
    assert "synthetic screen failure" in report.opportunity_notice
    assert len(re.findall(rb"/Type\s*/Page\b", pdf.render(report))) == 2


def test_portfolio_analysis_requires_current_positions_and_verifiable_values():
    positions, values, md = synthetic_positions(), engine_values(), synthetic_market()
    ticker = positions.iloc[0]["Ticker"]
    md.snapshot.loc[ticker, "PE_RATIO"] = 23.5
    data = {"analysis_scope": "current", "lookthrough_enabled": False, "df_positions": positions.copy(),
            "df_analysis": pd.DataFrame([{"Ticker": ticker, "PE_RATIO": 23.5}])}

    def capture(analysis):
        return snapshot.capture(("P",), positions, values, overlays.empty_frame(), md, analysis_data=analysis)

    report = capture(data)
    assert report.analysis.iloc[0]["PE_RATIO"] == 23.5
    assert not report.holdings.empty
    assert capture({**data, "analysis_scope": "proposed"}).analysis.empty
    assert capture({**data, "lookthrough_enabled": True}).analysis.empty
    changed = positions.copy()
    changed.loc[0, "Qty"] += 1
    assert capture({**data, "df_positions": changed}).analysis.empty
    assert capture({**data, "df_analysis": pd.DataFrame([{"Ticker": ticker, "PE_RATIO": 23.6}])}).analysis.empty
    assert capture({**data, "df_analysis": pd.DataFrame([{"Ticker": ticker, "UNVERIFIED": 23.5}])}).analysis.empty

    pages = []
    original_page = layout.page

    def record(*args):
        fig = original_page(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        pdf.render(report)
    assert any("P/E 23.50" in item.get_text() for item in pages[1].texts)


def trade_example():
    report, positions, values, md = example()
    ticker = "AAA UW Equity"
    trades = pd.DataFrame([
        {"Rank": 1, "Ticker": ticker, "Action": "SELL", "Quantity": 100, "Intent": "Trim",
         "Rationale": "Concentration", "On sheet": True, "Weight now": .2, "Target": .1,
         "Weight after": .15, "Notional CHF": -10000},
        {"Rank": 2, "Ticker": ticker, "Action": "BUY", "Quantity": 20, "Intent": "Add",
         "Rationale": "Target", "On sheet": True},
    ])
    vol = pd.DataFrame({"IV pct": [95.], "Skew pct": [95.], "Options liquid": [True]}, index=[ticker])
    linked, = alternatives.alternatives_for_trade(trades.iloc[0], report.holdings, md, vol, values)
    held = alternatives.replacement_candidates(report.holdings, md, vol, set(), values)
    hold = next(a for a in held if a["Structure"] == "Covered call")
    linked["Id"], hold["Id"] = 10, 11
    duplicate = {**linked, "Id": 12, "Structure": "Duplicate"}
    report.recommendation = {"trades": trades, "alternatives": [linked, duplicate, hold]}
    return report, linked, hold


def test_effective_selection_replacements_and_pagination():
    report, linked, hold = trade_example()
    selected, ignored = ideas.resolve(report, [1, 2], [10, 12, 11])
    assert ignored == [12]
    assert [(kind, item.get("Rank", item.get("Id"))) for kind, item in selected] == [
        ("share", 2), ("alternative", 10), ("alternative", 11)]
    for ranks, ids, count in (([], [], 3), ([1], [], 4), ([1, 2], [], 5),
                              ([1, 2], [10, 12, 11], 6)):
        assert len(re.findall(rb"/Type\s*/Page\b", pdf.render(report, ranks, ids))) == count
    pages = []
    original = layout.page

    def record(*args):
        fig = original(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        pdf.render(report, [1, 2], [10, 12, 11])
    texts = [" ".join(t.get_text() for t in fig.texts) for fig in pages[3:]]
    assert "#2" in texts[0] and "BUY" in texts[0]
    assert "Id 10" in texts[1] and linked["Legs"] in texts[1]
    assert "Id 11" in texts[2] and hold["Legs"] in texts[2]
    assert all("Id 12" not in text and "#1" not in text for text in texts)
    assert linked["Structure"] != "Duplicate"
    assert hold["Linked to"] == "holding"


def test_matching_option_curves_and_fixed_pages():
    report, linked, hold = trade_example()
    for alt in (linked, hold):
        payoff, greeks = charts.option_curves(alt)
        pd.testing.assert_frame_equal(payoff, alternatives.payoff_curve(alt))
        pd.testing.assert_frame_equal(greeks, alternatives.greeks_curve(alt))
        fig = layout.page("Test", report, 1)
        charts.draw(fig, "alternative", alt)
        np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), payoff["Alternative CHF"])
        np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), greeks["Delta (shares)"])
        assert fig.axes[0].get_title() == "Expiry P&L (CHF)"
        import matplotlib.pyplot as plt
        plt.close(fig)
    report.recommendation["alternatives"][0] = {
        "Id": 10, "Ticker": "AAA UW Equity", "Eligible": True, "Intent": "Trim", "Linked to": "trade",
        "Structure": "Long " * 40, "Legs": "Sell 100 call K=123; " + "terms " * 100,
        "Tenor (d)": 90,
    }
    pages = []
    original = layout.page
    def record(*args):
        fig = original(*args)
        pages.append(fig)
        return fig
    with patch.object(layout, "page", record):
        pdf.render(report, [1], [10])
    text = "\n".join(t.get_text() for t in pages[-1].texts)
    assert "Sell 100 call K=123" in text
    assert "Option charts unavailable" in text and "Unavailable" in text
    assert len(pages) == 4


def check_selected_layout(pdfium):
    report, _, _ = trade_example()
    doc = pdfium.PdfDocument(pdf.render(report, [1, 2], [10, 11]))
    assert len(doc) == 6
    for i, page in enumerate(doc):
        text = page.get_textpage()
        content = text.get_text_range()
        if i >= 3:
            assert "Trade idea" in content and "Current position" in content
        for char in range(text.count_chars()):
            left, bottom, right, top = text.get_charbox(char)
            assert -1 <= left <= right <= page.get_width() + 1
            assert -1 <= bottom <= top <= page.get_height() + 1
        image = np.asarray(page.render(scale=1).to_pil().convert("RGB"))
        ink = (image < 240).any(axis=2).sum()
        assert ink > 2000
        print(f"selected page {i + 1}: {text.count_chars()} characters in bounds; {ink} ink pixels")
