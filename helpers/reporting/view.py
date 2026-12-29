"""Report workflow; refresh and generation are deliberately separate."""

import hashlib
import json
import pickle
from datetime import datetime

import pandas as pd
import streamlit as st

import equalizer_tabs as eqt
from helpers import runtime

from . import comparison, ideas, pdf, snapshot


def _source_key(portfolios, positions, values, overlays, md, signature=None):
    state = st.session_state
    parts = (portfolios, positions.to_json(date_format="iso"), values, overlays.to_json(date_format="iso"),
             state.get("eq_md_generation"), state.get("eq_md_sig"), state.get("eq_md_loaded_at"),
             str(getattr(md, "as_of", None)), str(runtime.today()))
    extra = (state.get("eq_res_key"), state.get("eq_res"), state.get("daily_horizon"),
             state.get("daily_earnings"), state.get("eq_dashboard_widgets"),
             state.get("portfolio_analysis_data"), signature, state.get("pre_trade_input_signature"),
             state.get("pre_trade_last_status"), state.get("pre_trade_portfolio_data"), md)
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode() + pickle.dumps(extra)).hexdigest()


def render_report(portfolios, pre_trade_signature=None, build_proposed_positions=None):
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
    state = st.session_state
    context_key = (eqt._hash(state.get("eq_md_generation"), state.get("eq_md_loaded_at"), portfolios,
                             positions.to_json(), values, overlays.to_json()) if md is not None else None)
    widgets = state.get("eq_dashboard_widgets") or {}
    horizon = state.get("daily_horizon") or widgets.get("daily_horizon") or "1D"
    earnings_days = state.get("daily_earnings") or widgets.get("daily_earnings") or 14
    signature = pre_trade_signature() if pre_trade_signature is not None else None
    key = _source_key(portfolios, positions, values, overlays, md, signature)
    if st.session_state.get("report_source") != key:
        st.session_state.report_source = key
        st.session_state.report_pdf = None
        st.session_state.report_snapshot = None
        st.session_state.report_ranks = []
        st.session_state.report_alternatives = []
        st.session_state.report_selection = None

    if st.session_state.get("report_snapshot") is None:
        try:
            frozen = snapshot.capture(portfolios, positions, values, overlays, md,
                                      st.session_state.get("eq_md_generation") if md is not None else None,
                                      datetime.now(), recommendation=state.get("eq_res"),
                                      recommendation_key=state.get("eq_res_key"), context_key=context_key,
                                      horizon=horizon, day=runtime.today(), earnings_days=earnings_days,
                                      analysis_data=state.get("portfolio_analysis_data"))
        except Exception as exc:  # noqa: BLE001 - capture errors must be visible
            st.error(f"Report capture failed: {exc}")
            return
        else:
            st.session_state.report_snapshot = frozen

    frozen = st.session_state.get("report_snapshot")
    shares, alternatives = ideas.available(frozen)
    share_labels = {row["Rank"]: ideas.label("share", row) for row in shares}
    alt_labels = {row["Id"]: ideas.label("alternative", row) for row in alternatives}
    ranks = st.multiselect("Ranked share trades", list(share_labels), format_func=share_labels.get,
                           key="report_ranks")
    alt_ids = st.multiselect("Eligible implementation alternatives", list(alt_labels), format_func=alt_labels.get,
                             key="report_alternatives")
    selected, ignored = ideas.resolve(frozen, ranks, alt_ids)
    selection = (tuple(ranks), tuple(alt_ids))
    if state.get("report_selection") != selection:
        state.report_selection = selection
        state.report_pdf = None
    package = None
    if selected:
        try:
            package = comparison.package(frozen, ranks, alt_ids)
        except Exception as exc:  # noqa: BLE001 - package errors are visible and never presented as results
            st.warning(f"Package comparison unavailable: {exc}")
    core_pages = (3 if not frozen.discovery.empty or shares else 2) + int(package is not None)
    st.caption(f"Selection preview: {len(selected)} idea page(s); {core_pages + len(selected)} total pages.")
    st.caption("A linked alternative replaces matching selected shares; hold implementations remain independent.")
    if ignored:
        st.warning("Only the first alternative per ticker and intent is included. Ignored Id(s): "
                   + ", ".join(map(str, ignored)))
    if selected:
        for kind, item in selected:
            st.text(ideas.label(kind, item))
    else:
        st.caption("No trade ideas selected.")
    if st.button("Generate report", key="report_generate", type="primary"):
        state.report_pdf = None
        try:
            trading = comparison.trading(frozen, selected, state.get("pre_trade_portfolio_data"),
                                         state.get("pre_trade_last_status"),
                                         state.get("pre_trade_input_signature"), signature,
                                         build_proposed_positions)
            state.report_pdf = pdf.render(frozen, ranks, alt_ids, package, trading)
        except Exception as exc:  # noqa: BLE001 - generation errors must not leave an old download
            st.error(f"Report generation failed: {exc}")

    if frozen is not None:
        if frozen.sleeve is not None:
            st.metric("Equity sleeve (CHF)", pdf.number(frozen.sleeve))
            st.dataframe(pdf.held(frozen)[["Qty", "MV CHF", "Sector"]], width="stretch")
        st.caption(frozen.notice)
        if frozen.opportunity_notice:
            st.caption(frozen.opportunity_notice)
        if st.session_state.get("report_pdf") is not None:
            st.download_button("Download PDF", st.session_state.report_pdf, file_name="equalizer-portfolio-review.pdf",
                               mime="application/pdf", key="report_download")
