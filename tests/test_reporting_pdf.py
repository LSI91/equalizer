import re
import ast
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from helpers import (alternatives, daily_dashboard as daily, equalizer_context, guardrails, options, overlays, risk,
                     stress)
from helpers.reporting import charts, comparison, ideas, layout, opportunities, pdf, snapshot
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
    from equalizer_tabs import _weights

    _, summary = risk.decompose(_weights(ctx), ctx["cov"], ctx["betas"])
    assert report.risk_summary == pytest.approx(summary, nan_ok=True)
    positions.loc[:, "Qty"] = 0
    values["portfolio.cash_available_chf"] = -1
    md.snapshot.loc[:, "PX_LAST"] = np.nan
    assert report.holdings.loc["AAA UW Equity", "Qty"] == 1000
    assert report.parameters["portfolio.cash_available_chf"] != -1


def test_snapshot_beta_uses_only_nonzero_holdings(monkeypatch):
    from equalizer_tabs import _weights

    positions = synthetic_positions()
    values = engine_values()
    md = synthetic_market()
    zero_ticker, short_ticker, held_ticker = positions["Ticker"].iloc[:3]
    positions.loc[positions["Ticker"] == zero_ticker, "Qty"] = 0
    positions.loc[positions["Ticker"] == zero_ticker, ["Market value (local)", "Market value in CHF"]] = 0
    positions.loc[positions["Ticker"] == short_ticker, "Qty"] = -100
    positions.loc[positions["Ticker"] == short_ticker, ["Market value (local)", "Market value in CHF"]] = -10000
    original_analyse = equalizer_context.analyse
    beta_case = {"values": {}}

    def controlled_analyse(*args, **kwargs):
        ctx = original_analyse(*args, **kwargs)
        ctx["betas"] = pd.Series(np.nan, index=ctx["betas"].index, dtype=float)
        ctx["betas"].loc[zero_ticker] = 1.25
        for ticker, beta in beta_case["values"].items():
            ctx["betas"].loc[ticker] = beta
        return ctx

    monkeypatch.setattr(equalizer_context, "analyse", controlled_analyse)

    def capture_case(betas):
        beta_case["values"] = betas
        report = snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame(), md)
        ctx = controlled_analyse(md, positions, values, None, overlays.empty_frame())
        _, expected = risk.decompose(_weights(ctx), ctx["cov"], ctx["betas"])
        assert report.risk_summary == pytest.approx(expected, nan_ok=True)
        assert zero_ticker in report.holdings.index and zero_ticker in report.betas.index
        assert report.betas.loc[zero_ticker] == 1.25
        assert zero_ticker not in _weights(ctx).index
        return report

    report = capture_case({})
    assert np.isnan(report.risk_summary["beta"])
    pages = []
    original_page = layout.page

    def record(*args):
        fig = original_page(*args)
        pages.append(fig)
        return fig

    monkeypatch.setattr(layout, "page", record)
    pdf.render(report)
    risk_text = " ".join(text.get_text() for text in pages[1].texts)
    assert "Unavailable" in risk_text and "0.00" not in risk_text

    partial = capture_case({held_ticker: 1.5})
    assert np.isfinite(partial.risk_summary["beta"])
    assert _weights(controlled_analyse(md, positions, values, None, overlays.empty_frame()))[short_ticker] < 0

    genuine_zero = capture_case({held_ticker: 0.0})
    assert genuine_zero.risk_summary["beta"] == 0.0
    pages.clear()
    pdf.render(genuine_zero)
    risk_text = " ".join(text.get_text() for text in pages[1].texts)
    assert "0.00" in risk_text

    negative_beta = capture_case({short_ticker: 0.5, held_ticker: 1.5})
    assert np.isfinite(negative_beta.risk_summary["beta"])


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


def _option_plot_pixels(image):
    height, width, _ = image.shape

    def blue_pixels(region):
        red, green, blue = np.moveaxis(region, 2, 0)
        return int(((blue > 90) & (blue > red * 1.2) & (green > red * 1.4)
                    & (blue > green * 1.05)).sum())

    payoff = image[int(height * .25):int(height * .53),
                   int(width * .55):int(width * .95)]
    greeks = image[int(height * .56):int(height * .81),
                   int(width * .55):int(width * .95)]
    return blue_pixels(payoff), blue_pixels(greeks)


def _assert_rendered_case(pdfium, name, data, headings, chart_pages=(),
                          option_chart_pages=(), unavailable_option_pages=()):
    document = pdfium.PdfDocument(data)
    assert len(document) == len(headings), name
    for index, (page, heading) in enumerate(zip(document, headings)):
        assert page.get_width() > page.get_height(), name
        text = page.get_textpage()
        content = text.get_text_range()
        assert heading in content, (name, index + 1, heading)
        assert f"{index + 1} / {len(headings)}" in content, (name, index + 1)
        assert "Captured" in content and "Valuation:" in content, (name, index + 1)
        boxes = [text.get_charbox(char) for char in range(text.count_chars())]
        assert boxes, (name, index + 1, "empty page text")
        for left, bottom, right, top in boxes:
            assert -1 <= left <= right <= page.get_width() + 1
            assert -1 <= bottom <= top <= page.get_height() + 1
        image = np.asarray(page.render(scale=1).to_pil().convert("RGB"))
        ink = int((image < 240).any(axis=2).sum())
        assert ink > 2000, (name, index + 1, ink)
        chart_ink = 0
        if index == 1:
            height, width, _ = image.shape
            chart = image[int(height * .27):int(height * .75), int(width * .24):int(width * .61)]
            chart_ink = int(((chart[:, :, 0] < 60) & (chart[:, :, 1] > 80)
                             & (chart[:, :, 1] < 160) & (chart[:, :, 2] > 90)
                             & (chart[:, :, 2] < 160)).sum())
        elif "Trade idea" in heading:
            height, width, _ = image.shape
            chart = image[int(height * .20):int(height * .83), int(width * .55):int(width * .95)]
            chart_ink = int((chart < 240).any(axis=2).sum())
        if index + 1 in chart_pages:
            assert chart_ink > 50, (name, index + 1, "chart region is empty")
        if index + 1 in option_chart_pages:
            payoff_pixels, greeks_pixels = _option_plot_pixels(image)
            assert payoff_pixels > 10, (name, index + 1, "payoff plot has no visible blue series")
            assert greeks_pixels > 10, (name, index + 1, "Greeks plot has no visible blue series")
        if index + 1 in unavailable_option_pages:
            assert _option_plot_pixels(image) == (0, 0), (
                name, index + 1, "unavailable option charts contain plotted series")
        print(f"{name} page {index + 1}: {page.get_width():.0f}x{page.get_height():.0f} pt; "
              f"{heading}; {text.count_chars()} characters in bounds; {ink} non-white pixels; "
              f"{chart_ink} chart-region pixels")


def test_rendered_pdf_layout():
    pdfium = pytest.importorskip("pypdfium2")
    report, positions, values, _ = example()
    core = ("Current portfolio", "Allocation & risk", "Opportunities & actions")
    _assert_rendered_case(pdfium, "standard, no selection", pdf.render(report), core, (2,))

    empty = snapshot.capture((), pd.DataFrame(), engine_values(), overlays.empty_frame())
    _assert_rendered_case(pdfium, "empty", pdf.render(empty),
                          ("Current portfolio", "Allocation & risk"))

    missing = snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame())
    _assert_rendered_case(pdfium, "missing market data", pdf.render(missing),
                          ("Current portfolio", "Allocation & risk"))

    idea_report, _, _ = trade_example()
    idea_report.recommendation["alternatives"][0] = {
        "Id": 10, "Eligible": True, "Ticker": "AAA UW Equity", "Intent": "Trim",
        "Linked to": "trade", "Structure": "Long " * 40, "Legs": "Sell 100 calls",
        "Tenor (d)": 90,
    }
    _assert_rendered_case(pdfium, "unavailable option charts",
                          pdf.render(idea_report, [], [10]),
                          (*core, "Trade idea"), unavailable_option_pages=(4,))
    unavailable = pdfium.PdfDocument(pdf.render(idea_report, [], [10]))
    assert "Option charts unavailable" in unavailable[3].get_textpage().get_text_range()

    selected_report, _, _ = trade_example()
    package = comparison.package(selected_report, [1, 2], [10, 12, 11])
    data = pdf.render(selected_report, [1, 2], [10, 12, 11], package)
    selected_headings = (*core, "Proposal comparison", "Trade idea", "Trade idea", "Trade idea")
    _assert_rendered_case(pdfium, "multiple selected ideas", data, selected_headings, (2, 6, 7),
                          option_chart_pages=(6, 7))
    document = pdfium.PdfDocument(data)
    contents = [page.get_textpage().get_text_range() for page in document]
    assert "#2" in contents[4] and "Id 10" in contents[5] and "Id 11" in contents[6]
    assert "Id 12" not in "".join(contents)
    assert "GUARDRAILS" in contents[3] and "Stress P&L" in contents[3]
    assert all("GUARDRAILS" not in content and "Stress P&L" not in content
               for content in contents[4:])
    assert all("Current position" in content for content in contents[4:])

    check_selected_layout(pdfium)
    check_comparison_layout(pdfium)
    check_share_risk_layout(pdfium)

    checkout = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="equalizer-report-example-", dir="/tmp") as tmp:
        output_dir = Path(tmp)
        command = [sys.executable, "-m", "tools.render_reporting_example",
                   "--output-dir", str(output_dir)]
        print(f"Offline example command: {shlex.join(command)}")
        subprocess.run(command, cwd=checkout, check=True)

        pdf_path = output_dir / "report.pdf"
        measurements_path = output_dir / "measurements.json"
        image_paths = [output_dir / f"page-{page}.png" for page in range(1, 8)]
        document = pdfium.PdfDocument(pdf_path.read_bytes())
        assert len(document) == 7
        for image_path in image_paths:
            with Image.open(image_path) as image:
                image.verify()

        measurements = json.loads(measurements_path.read_text(encoding="utf-8"))
        assert len(measurements) == len(document) == 7
        assert [entry["page"] for entry in measurements] == list(range(1, 8))
        for entry, page in zip(measurements, document):
            assert entry["size_pt"] == pytest.approx([page.get_width(), page.get_height()])
            assert entry["characters"] > 0
            assert entry["text_bounds_pt"] is not None

        artifacts = [pdf_path.name, *(path.name for path in image_paths), measurements_path.name]
        print(f"Offline example artifacts ({output_dir}): {artifacts}")
        for entry in measurements:
            print(f"Offline example page {entry['page']}: {entry['size_pt'][0]:.0f}x"
                  f"{entry['size_pt'][1]:.0f} pt; {entry['characters']} characters; "
                  f"{entry['ink_pixels']} non-white pixels; "
                  f"chart-region ink {entry['chart_region_ink_pixels']}; "
                  f"text bounds {entry['text_bounds_pt']}")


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
         "Rationale": "Target", "On sheet": True, "% ADV": .125, "Days to execute": 3},
    ])
    vol = pd.DataFrame({"IV pct": [95.], "Skew pct": [95.], "Options liquid": [True]}, index=[ticker])
    linked, = alternatives.alternatives_for_trade(trades.iloc[0], report.holdings, md, vol, values)
    held = alternatives.replacement_candidates(report.holdings, md, vol, set(), values)
    hold = next(a for a in held if a["Structure"] == "Covered call")
    linked["Id"], hold["Id"] = 10, 11
    duplicate = {**linked, "Id": 12, "Structure": "Duplicate"}
    report.recommendation = {"trades": trades, "alternatives": [linked, duplicate, hold]}
    return report, linked, hold


def _share_risk_pages(report, ranks):
    pages = []
    original = layout.page

    def record(*args):
        fig = original(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        data = pdf.render(report, ranks)
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == len(pages) == 3 + len(ranks)
    return pages[-len(ranks):]


def _risk_text(page):
    texts = [text.get_text() for text in page.texts]
    return " ".join(texts[texts.index("RISKS / WARNINGS") + 1:
                          texts.index("Model output and hypothetical impact; not an executed trade.")])


def test_share_risk_independent_fields_and_warnings():
    report, _, _ = trade_example()
    trades = report.recommendation["trades"]
    cases = [
        ({"% ADV": .125, "Days to execute": 3}, ("12.5% of average daily volume", "3 execution days")),
        ({"% ADV": .125}, ("12.5% of average daily volume",)),
        ({"Days to execute": 3}, ("3 execution days",)),
        ({"% ADV": np.nan, "Days to execute": 3}, ("3 execution days",)),
        ({"% ADV": .125, "Days to execute": np.nan}, ("12.5% of average daily volume",)),
        ({"% ADV": 0, "Days to execute": 0}, ("0% of average daily volume", "0 execution days")),
        ({"% ADV": 1e-9}, ("1e-07% of average daily volume",)),
        ({}, ("Unavailable",)),
        ({"% ADV": np.nan, "Days to execute": np.nan, "Warnings": "  "}, ("Unavailable",)),
        ({"Warnings": "Limit order recommended"}, ("Warning: Limit order recommended",)),
        ({"% ADV": .125, "Days to execute": 3, "Warnings": "Monitor liquidity"},
         ("12.5% of average daily volume", "3 execution days", "Warning: Monitor liquidity")),
    ]
    for fields, expected in cases:
        report.recommendation["trades"] = trades.drop(
            columns=["% ADV", "Days to execute", "Warnings"], errors="ignore").copy()
        for key, value in fields.items():
            report.recommendation["trades"].loc[0, key] = value
        page, = _share_risk_pages(report, [1])
        text = _risk_text(page)
        assert all(part in text for part in expected), (fields, text)
        assert ("Unavailable" in text) == (expected == ("Unavailable",))
        assert ("average daily volume" in text) == (fields.get("% ADV") is not None
                                                    and pd.notna(fields["% ADV"]))
        assert ("execution days" in text) == (fields.get("Days to execute") is not None
                                              and pd.notna(fields["Days to execute"]))


def test_execution_risk_selected_rows_and_option_warning():
    report, linked, _ = trade_example()
    trades = report.recommendation["trades"]
    trades.loc[1, "Ticker"] = "BBB SE Equity"
    trades["% ADV"] = [.125, .037]
    trades["Days to execute"] = [3, 7]
    trades["Warnings"] = ["First liquidity warning", "Second settlement warning"]
    trades.loc[1, ["Weight now", "Target", "Weight after"]] = [.4, .3, .35]
    first, second = _share_risk_pages(report, [1, 2])
    assert len(first.axes) == len(second.axes) == 1
    for page, ticker, rationale, weights, expected, other in (
        (first, "AAA UW Equity", "Concentration", [20, 10, 15],
         ("12.5%", "3 execution days", "First liquidity warning"),
         ("3.7%", "7 execution days", "Second settlement warning")),
        (second, "BBB SE Equity", "Target", [40, 30, 35],
         ("3.7%", "7 execution days", "Second settlement warning"),
         ("12.5%", "3 execution days", "First liquidity warning")),
    ):
        text = " ".join(t.get_text() for t in page.texts)
        risk = _risk_text(page)
        assert ticker in text and rationale in text and "TRANSACTION" in text and "RATIONALE" in text
        np.testing.assert_allclose([bar.get_height() for bar in page.axes[0].patches], weights)
        assert all(value in risk for value in expected)
        assert all(value not in risk for value in other)
        assert "Unavailable" not in risk
    linked["Warnings"] = "Option-specific warning"
    pages = []
    original = layout.page

    def record(*args):
        fig = original(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        data = pdf.render(report, [], [10])
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == 4
    assert _risk_text(pages[-1]) == "Option-specific warning"


def test_execution_risk_reconciles_with_engine_recommendation():
    positions, values, md = synthetic_positions(), engine_values(), synthetic_market()
    ctx = equalizer_context.analyse(md, positions, values, None, overlays.empty_frame())
    engine = equalizer_context.recommend(ctx, values)
    row = engine["trades"].loc[engine["trades"]["Ticker"] == "AAA UW Equity"].iloc[0]
    report = snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame(), md,
                              recommendation=engine, recommendation_key="same", context_key="same")
    page, = _share_risk_pages(report, [row["Rank"]])
    risk = _risk_text(page)
    assert f"{row['% ADV'] * 100:,.4g}% of average daily volume" in risk
    assert f"{row['Days to execute']:,.4g} execution days" in risk
    assert row["Ticker"] in " ".join(t.get_text() for t in page.texts)
    pd.testing.assert_series_equal(report.recommendation["trades"].loc[row.name], row)


def check_share_risk_layout(pdfium):
    report, _, _ = trade_example()
    trades = report.recommendation["trades"]
    trades["% ADV"] = [.125, np.nan]
    trades["Days to execute"] = [3, np.nan]
    trades["Warnings"] = ["Monitor liquidity and use a limit order", ""]
    doc = pdfium.PdfDocument(pdf.render(report, [1]))
    assert len(doc) == 4
    page = doc[3]
    text = page.get_textpage()
    content = text.get_text_range()
    assert "12.5% of average daily volume" in content
    assert "3 execution days" in content and "Monitor liquidity" in content
    start = content.index("RISKS / WARNINGS")
    end = content.index("Model output and hypothetical impact", start)
    boxes = [text.get_charbox(i) for i in range(start, end)
             if not content[i].isspace()]
    left = min(box[0] for box in boxes)
    bottom = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    top = max(box[3] for box in boxes)
    assert .05 * page.get_width() <= left < right < .55 * page.get_width()
    assert .12 * page.get_height() < bottom < top < .30 * page.get_height()
    print(f"share risk page 4: block bounds {left:.1f}, {bottom:.1f}, {right:.1f}, {top:.1f} pt; "
          "separated from footer and chart")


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


def check_selected_layout(pdfium):
    report, _, _ = trade_example()
    data = pdf.render(report, [1, 2], [10, 12, 11])
    headings = ("Current portfolio", "Allocation & risk", "Opportunities & actions",
                "Trade idea", "Trade idea", "Trade idea")
    _assert_rendered_case(pdfium, "selected ideas without comparison", data, headings,
                          chart_pages=(5, 6), option_chart_pages=(5, 6))
    document = pdfium.PdfDocument(data)
    contents = [page.get_textpage().get_text_range() for page in document]
    assert "#2" in contents[3] and "Id 10" in contents[4] and "Id 11" in contents[5]
    assert all("GUARDRAILS" not in content and "Stress P&L" not in content
               for content in contents[3:])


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


def test_package_comparison_reconciles_with_upstream_and_freezes_inputs():
    report, _, _ = trade_example()
    report.overlays = overlays.from_records([{
        "Underlying": "AAA UW Equity", "Instrument": "Call", "Side": "Short",
        "Quantity": 10, "Strike": 110, "Expiry": "2025-12-31",
    }])
    original = deepcopy(report)
    frozen_inputs = pickle.dumps((report.positions, report.holdings, report.parameters,
                                  report.overlays, report.recommendation, report.betas))
    for ranks, ids, chosen in (([1], [], []), ([1, 2], [10, 12, 11], [10, 11]),
                               ([], [11], [11])):
        actual = comparison.package(report, ranks, ids)
        book = overlays.to_items(deepcopy(report.overlays), deepcopy(report.holdings),
                                 deepcopy(report.market), deepcopy(report.parameters), today=report.comparison_day)
        pkg = equalizer_context.build_package(deepcopy(report.holdings),
                                               deepcopy(report.recommendation["trades"]), ranks,
                                               deepcopy(report.recommendation["alternatives"]), chosen,
                                               deepcopy(book))
        guard = guardrails.evaluate(deepcopy(report.holdings), deepcopy(pkg["share_trades"]),
                                    deepcopy(pkg["items"]), deepcopy(report.parameters),
                                    deepcopy(pkg["intent_tickers"]))
        before = stress.stress_grid(deepcopy(report.holdings), report.holdings["Qty"].astype(float),
                                    deepcopy(book), deepcopy(report.betas), deepcopy(report.parameters))
        after = stress.stress_grid(deepcopy(report.holdings), deepcopy(pkg["qty_after"]),
                                   deepcopy(pkg["items"]), deepcopy(report.betas), deepcopy(report.parameters))
        assert actual["book_count"] == len(book) == 1
        assert [a["Id"] for a in actual["package"]["chosen"]] == chosen
        pd.testing.assert_frame_equal(actual["package"]["share_trades"], pkg["share_trades"])
        pd.testing.assert_series_equal(actual["package"]["qty_after"], pkg["qty_after"])
        pd.testing.assert_frame_equal(actual["guardrails"], guard)
        pd.testing.assert_frame_equal(actual["before"], before)
        pd.testing.assert_frame_equal(actual["after"], after)
        again = comparison.package(report, ranks, ids)
        pd.testing.assert_frame_equal(actual["after"], again["after"])
    pd.testing.assert_frame_equal(report.holdings, original.holdings)
    pd.testing.assert_frame_equal(report.overlays, original.overlays)
    pd.testing.assert_frame_equal(report.recommendation["trades"], original.recommendation["trades"])
    assert all("Source" not in a for a in report.recommendation["alternatives"])
    assert report.parameters == original.parameters
    assert pickle.dumps((report.positions, report.holdings, report.parameters, report.overlays,
                         report.recommendation, report.betas)) == frozen_inputs
    assert comparison.package(report, [], []) is None


def test_replacement_stock_legs_are_separate_from_standalone_quantities():
    report, linked, hold = trade_example()
    linked["_legs"] = [options.Leg("stock", -1, 40, T=.25), *linked["_legs"]]
    linked["Legs"] = "Sell 40 shares; " + linked["Legs"]

    risk_legs = [
        options.Leg("stock", -1, 30, T=.25),
        options.Leg("call", 1, 30, strike=120, T=.25, vol=.3),
        options.Leg("put", -1, 30, strike=90, T=.25, vol=.3),
    ]
    hold.update({"Structure": "Sell shares + risk reversal", "_legs": risk_legs,
                 "Legs": "Sell 30 shares; Buy 30 x call K=120; Sell 30 x put K=90"})
    tickers = [ticker for ticker in report.holdings.index if ticker != hold["Ticker"]]
    replacement_ticker = tickers[0]
    note = deepcopy(hold)
    note.update({
        "Id": 12, "Ticker": replacement_ticker, "Structure": "Reverse convertible note",
        "_legs": [options.Leg("stock", -1, 12, T=.25),
                  options.Leg("dip_put", -1, 12, strike=100, barrier=80, T=.25, vol=.3)],
        "_note": {"coupon_pa": .05, "barrier_type": "continuous"},
        "_starting_shares": 12, "_share_trade_units": 0,
        "Legs": "Sell 12 shares; Reverse convertible on 12 sh., strike 100, barrier 80",
    })
    extra = deepcopy(note)
    extra.update({
        "Id": 13, "Ticker": tickers[1], "Structure": "Another replacement",
        "_legs": [options.Leg("stock", 1, 7, T=.25)],
        "_starting_shares": 0, "_share_trade_units": 0,
        "Legs": "Buy 7 shares",
    })
    report.recommendation["alternatives"] = [linked, hold, note, extra]
    report.overlays = overlays.from_records([{
        "Underlying": hold["Ticker"], "Instrument": "Call", "Side": "Short",
        "Quantity": 10, "Strike": 110, "Expiry": "2025-12-31",
    }])

    result = comparison.package(report, [1, 2], [10, 11, 12, 13])
    assert result is not None
    pkg = result["package"]
    assert [item["Id"] for item in pkg["chosen"]] == [10, 11, 12, 13]
    pd.testing.assert_frame_equal(pkg["share_trades"], pd.DataFrame(
        [{"Ticker": "AAA UW Equity", "QtyDelta": 20}]))
    assert pkg["qty_after"].loc["AAA UW Equity"] == report.holdings.loc["AAA UW Equity", "Qty"] + 20
    assert comparison.stock_legs(pkg["chosen"][0]) == ["Sell AAA UW Equity 40 shares"]
    assert comparison.stock_legs(pkg["chosen"][1]) == ["Sell AAA UW Equity 30 shares"]
    assert comparison.stock_legs(pkg["chosen"][2]) == [f"Sell {replacement_ticker} 12 shares"]
    assert comparison.stock_legs(pkg["chosen"][3]) == [f"Buy {tickers[1]} 7 shares"]
    assert comparison.stock_legs({"Ticker": "AAA UW Equity", "_legs": [options.Leg(
        "call", -1, 10, strike=110, T=.25, vol=.3)]}) == []
    assert comparison.stock_legs({"Ticker": "AAA UW Equity", "Legs": "Sell 1,234 shares"}) == [
        "Sell AAA UW Equity 1,234 shares"]
    assert comparison.stock_legs({"Ticker": "AAA UW Equity", "Legs": "Transaction legs unavailable"}) is None

    # Missing structured evidence remains explicit, while the frozen idea record retains its terms.
    pkg["chosen"][1].pop("_legs")
    pkg["chosen"][1]["Legs"] = "Transaction legs unavailable"
    pages = []
    original_page = layout.page

    def record(*args):
        fig = original_page(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        data = pdf.render(report, [1, 2], [10, 11, 12, 13], result)
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == len(pages) == 9
    comparison_text = " ".join(text.get_text() for text in pages[3].texts)
    assert "Standalone ranked share trades only: current -> after" in comparison_text
    assert "AAA UW Equity: 1,000.00 -> 1,020.00 (+20.00)" in comparison_text
    assert "Sell AAA UW Equity 40 shares" in comparison_text
    assert "Underlying stock legs unavailable; see idea page." in comparison_text
    assert "1 further implementation on idea pages; 1 with identified stock legs." in comparison_text
    assert "Overlay" not in comparison_text
    idea_text = " ".join(text.get_text() for text in pages[-3].texts)
    assert "Sell 30 shares" in idea_text
    assert "Reverse convertible on 12 sh." in " ".join(text.get_text() for text in pages[-2].texts)
    assert "Buy 7 shares" in " ".join(text.get_text() for text in pages[-1].texts)


@pytest.mark.parametrize(
    ("structure", "units", "description"),
    [("Risk reversal", 30, "Sell 30 shares; Buy 30 calls; Sell 30 puts"),
     ("Reverse convertible note", 12, "Sell 12 shares; Reverse convertible on 12 sh.")],
)
def test_replacement_only_stock_sale_is_separate_from_standalone_quantities(
        structure, units, description):
    report, _, hold = trade_example()
    legs = [options.Leg("stock", -1, units, T=.25)]
    if structure == "Risk reversal":
        legs.extend([
            options.Leg("call", 1, units, strike=120, T=.25, vol=.3),
            options.Leg("put", -1, units, strike=90, T=.25, vol=.3),
        ])
    else:
        legs.append(options.Leg("dip_put", -1, units, strike=100, barrier=80, T=.25, vol=.3))
    hold.update({"Structure": structure, "_legs": legs, "_starting_shares": units,
                 "_share_trade_units": 0, "Legs": description})

    result = comparison.package(report, [], [11])
    assert result is not None
    assert result["package"]["share_trades"].empty
    pd.testing.assert_series_equal(result["package"]["qty_after"], report.holdings["Qty"].astype(float))
    chosen, = result["package"]["chosen"]
    expected = f"Sell {hold['Ticker']} {units} shares"
    assert comparison.stock_legs(chosen) == [expected]
    pages = []
    original_page = layout.page

    def record(*args):
        fig = original_page(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        data = pdf.render(report, [], [11], result)
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == len(pages) == 5
    comparison_text = " ".join(text.get_text() for text in pages[3].texts)
    assert "Standalone ranked share trades only: current -> after" in comparison_text
    assert "No standalone ranked share quantity changes selected." in comparison_text
    assert "No selected share quantity changes." not in comparison_text
    assert expected in comparison_text
    idea_text = " ".join(text.get_text() for text in pages[4].texts)
    assert description in idea_text


def test_replacement_only_option_has_no_inferred_stock_trade():
    report, _, hold = trade_example()
    result = comparison.package(report, [], [11])
    assert result is not None
    assert result["package"]["share_trades"].empty
    pd.testing.assert_series_equal(result["package"]["qty_after"], report.holdings["Qty"].astype(float))
    assert comparison.stock_legs(hold) == []
    pages = []
    original_page = layout.page

    def record(*args):
        fig = original_page(*args)
        pages.append(fig)
        return fig

    with patch.object(layout, "page", record):
        pdf.render(report, [], [11], result)
    comparison_text = " ".join(text.get_text() for text in pages[3].texts)
    assert "No standalone ranked share quantity changes selected." in comparison_text
    assert "No underlying stock leg; option delta is not a share trade." in comparison_text


def _trading_builder():
    # Exercise the actual Trading position builder without importing the Streamlit app.
    tree = ast.parse(Path("streamlit_app.py").read_text(encoding="utf-8"))
    names = {"_normalize_trade_entries", "_build_proposed_positions"}
    module = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
                              and node.name in names], type_ignores=[])
    namespace = {"pd": pd, "np": np}
    exec(compile(module, "streamlit_app.py", "exec"), namespace)
    return namespace["_build_proposed_positions"]


def test_pre_trade_comparison_requires_exact_complete_share_positions():
    report, _, _ = trade_example()
    builder = _trading_builder()
    selected, _ = ideas.resolve(report, [1], [])
    entries = pd.DataFrame([{"Ticker": "AAA UW Equity", "Action": "SELL", "Quantity": 100,
                             "Custom ticker": "", "Position currency": "USD"}])
    proposed, _, _ = builder(report.positions.copy(), entries)
    stored = {"current": {"positions": report.positions.copy(), "metrics": {"volatility": .2}},
              "new": {"positions": proposed, "metrics": {"volatility": .15}, "status": "success"}}
    signature = (("Synthetic portfolio",), "2024-01-01", "2025-01-01")
    original = deepcopy(stored)
    def check(data=stored, selection=selected, status="success", old=signature, now=signature):
        return comparison.trading(report, selection, data, status, old, now, builder)
    assert check()["metrics"]["volatility"] == (.2, .15)
    assert check(status="error") is None
    assert check(now=(signature[0], "2023-01-01", signature[2])) is None
    assert check(old=(("Other",), *signature[1:]), now=(("Other",), *signature[1:])) is None
    assert check(selection=ideas.resolve(report, [2], [])[0]) is None
    assert check(selection=ideas.resolve(report, [1], [10])[0]) is None
    for branch in ("current", "new"):
        for modification in ("missing", "extra", "quantity", "currency", "duplicate"):
            bad = deepcopy(stored)
            frame = bad[branch]["positions"].copy()
            if modification == "missing":
                frame = frame.iloc[1:].copy()
            elif modification == "extra":
                extra = frame.iloc[[0]].copy()
                extra["Ticker"] = "EXTRA"
                frame = pd.concat([frame, extra], ignore_index=True)
            elif modification == "duplicate":
                frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
            elif modification == "quantity":
                frame.loc[frame.index[0], "Qty"] += 1
            else:
                frame.loc[frame.index[0], "Position currency"] = "EUR"
            bad[branch]["positions"] = frame
            assert check(data=bad) is None, (branch, modification)
    bad = deepcopy(stored)
    bad["new"]["status"] = "error"
    assert check(data=bad) is None
    pd.testing.assert_frame_equal(stored["current"]["positions"], original["current"]["positions"])
    pd.testing.assert_frame_equal(stored["new"]["positions"], original["new"]["positions"])


def test_pre_trade_comparison_accepts_matching_new_equity():
    report, _, _ = trade_example()
    report.holdings.loc["NEW US Equity"] = report.holdings.loc["AAA UW Equity"]
    report.holdings.loc["NEW US Equity", "Qty"] = 0
    builder = _trading_builder()
    selected = [("share", {"Ticker": "NEW US Equity", "Action": "BUY", "Quantity": 10})]
    entries = pd.DataFrame([{"Ticker": "NEW US Equity", "Action": "BUY", "Quantity": 10,
                             "Custom ticker": "", "Position currency": "USD"}])
    proposed, _, _ = builder(report.positions.copy(), entries)
    stored = {"current": {"positions": report.positions.copy(), "metrics": {"volatility": .2}},
              "new": {"positions": proposed, "metrics": {"volatility": .15}, "status": "success"}}
    signature = (report.portfolios, "2024-01-01", "2025-01-01")
    assert comparison.trading(report, selected, stored, "success", signature, signature, builder)


def test_comparison_pdf_precedes_exactly_one_page_per_effective_selection():
    report, _, _ = trade_example()
    package = comparison.package(report, [1, 2], [10, 12, 11])
    pages = []
    original = layout.page
    def record(*args):
        fig = original(*args)
        pages.append(fig)
        return fig
    with patch.object(layout, "page", record):
        data = pdf.render(report, [1, 2], [10, 12, 11], package)
    assert len(re.findall(rb"/Type\s*/Page\b", data)) == 7
    texts = [" ".join(t.get_text() for t in fig.texts) for fig in pages]
    assert "Proposal comparison" in texts[3]
    assert "GUARDRAILS" in texts[3] and "Stress P&L" in texts[3]
    assert all("Trade idea" in text for text in texts[4:])
    assert all("GUARDRAILS" not in text and "Stress P&L" not in text for text in texts[4:])


def check_comparison_layout(pdfium):
    report, _, _ = trade_example()
    hold = next(item for item in report.recommendation["alternatives"] if item["Id"] == 11)
    hold["_legs"] = [options.Leg("stock", -1, 30, T=.25), *hold["_legs"]]
    hold["Legs"] = "Sell 30 shares; " + hold["Legs"]
    package = comparison.package(report, [1, 2], [10, 11])
    doc = pdfium.PdfDocument(pdf.render(report, [1, 2], [10, 11], package))
    assert len(doc) == 7
    for i, page in enumerate(doc):
        text = page.get_textpage()
        content = text.get_text_range()
        if i == 3:
            assert "Proposal comparison" in content and "GUARDRAILS" in content and "Stress P&L" in content
            assert "Standalone ranked share trades only: current -> after" in content
            assert "Sell AAA UW Equity 30 shares" in content
        if i >= 4:
            assert "Trade idea" in content and "GUARDRAILS" not in content
        assert f"{i + 1} / 7" in content
        for char in range(text.count_chars()):
            left, bottom, right, top = text.get_charbox(char)
            assert -1 <= left <= right <= page.get_width() + 1
            assert -1 <= bottom <= top <= page.get_height() + 1
        image = np.asarray(page.render(scale=1).to_pil().convert("RGB"))
        ink = (image < 240).any(axis=2).sum()
        assert ink > 2000
        print(f"comparison page {i + 1}: {text.count_chars()} characters in bounds; {ink} ink pixels")
