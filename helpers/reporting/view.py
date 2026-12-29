"""Report workflow; refresh and generation are deliberately separate."""

import hashlib
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import equalizer_tabs as eqt
from helpers import runtime

from . import pdf, snapshot


def _source_key(portfolios, positions, values, overlays, md):
    state = st.session_state
    parts = (portfolios, positions.to_json(date_format="iso"), values, overlays.to_json(date_format="iso"),
             state.get("eq_md_generation"), state.get("eq_md_sig"), state.get("eq_md_loaded_at"),
             str(getattr(md, "as_of", None)), str(runtime.today()))
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def render_report(portfolios):
    st.header("Portfolio report")
    st.caption("Create a compact review from the selected portfolios and the current compatible market capture.")
    positions = eqt._positions(portfolios) if portfolios else pd.DataFrame()
    md = None
    if portfolios and not positions.empty:
        md = eqt.market_panel(positions, "report", portfolios)
        if md is not None and not eqt.market_compatible(positions, portfolios):
            md = None
    elif not portfolios:
        st.info("Select a portfolio for a full review. You can still generate an empty report.")
    else:
        st.info("No equity positions were found. A reduced report is available.")
    if md is None and not positions.empty:
        st.info("Load compatible market data for current valuations and risk; otherwise the report uses position-file values only.")

    values = eqt._values()
    overlays = eqt._overlay_df()
    key = _source_key(portfolios, positions, values, overlays, md)
    if st.session_state.get("report_source") != key:
        st.session_state.report_source = key
        st.session_state.report_pdf = None
        st.session_state.report_snapshot = None

    if st.button("Generate report", key="report_generate", type="primary"):
        st.session_state.report_pdf = None
        st.session_state.report_snapshot = None
        try:
            frozen = snapshot.capture(portfolios, positions, values, overlays, md,
                                      st.session_state.get("eq_md_generation") if md is not None else None,
                                      datetime.now())
            result = pdf.render(frozen)
        except Exception as exc:  # noqa: BLE001 - report failure is shown and never leaves an old download
            st.error(f"Report generation failed: {exc}")
        else:
            st.session_state.report_snapshot = frozen
            st.session_state.report_pdf = result

    frozen = st.session_state.get("report_snapshot")
    if frozen is not None:
        if frozen.sleeve is not None:
            st.metric("Equity sleeve (CHF)", pdf.number(frozen.sleeve))
            st.dataframe(pdf.held(frozen)[["Qty", "MV CHF", "Sector"]], width="stretch")
        st.caption(frozen.notice)
        st.download_button("Download PDF", st.session_state.report_pdf, file_name="equalizer-portfolio-review.pdf",
                           mime="application/pdf", key="report_download")
