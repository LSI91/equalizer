import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from helpers import equalizer_context, overlays, risk
from helpers.reporting import pdf, snapshot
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
    for snap in (report,
                 snapshot.capture(("Synthetic",), positions, values, overlays.empty_frame()),
                 snapshot.capture((), pd.DataFrame(), values, overlays.empty_frame())):
        data = pdf.render(snap)
        assert data.startswith(b"%PDF")
        assert len(re.findall(rb"/Type\s*/Page\b", data)) == 2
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
        assert len(document) == 2
        for index, heading in enumerate(("Current portfolio", "Allocation & risk")):
            page = document[index]
            assert page.get_width() > page.get_height()
            text = page.get_textpage()
            content = text.get_text_range()
            assert heading in content
            assert f"{index + 1} / 2" in content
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
