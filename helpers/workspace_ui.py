"""'Data & workspace' page: dataset provenance, portfolio uploads, configuration bundles."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from . import PortfolioHelpers as ph
from . import params as P
from . import runtime
from . import user_data

# Session-state keys holding data loaded from the user's files; cleared after an import or reset.
_USER_STATE_PREFIXES = ("eq_", "eqp_", "pso_", "daily_")


def _reload_user_state() -> None:
    for key in list(st.session_state.keys()):
        if str(key).startswith(_USER_STATE_PREFIXES) or key == "selected_portfolios":
            del st.session_state[key]
    st.rerun()


def _dataset_section() -> None:
    st.subheader("Market data")
    if not runtime.is_stored():
        st.markdown(":green-badge[Live mode] Market data comes from the Bloomberg Terminal and is cached in "
                    "`db/portviz.db`.")
        return
    ds = runtime.dataset()
    prov = ds.provenance
    cols = st.columns(4)
    cols[0].metric("Dataset", ds.label, border=True)
    cols[1].metric("As of", ds.as_of, border=True)
    cols[2].metric("Source", str(prov.get("source", "")).capitalize(), border=True)
    cols[3].metric("Redistribution", str(prov.get("redistribution", "")), border=True)
    if prov.get("source") == "synthetic":
        st.warning("Demo data: prices, fundamentals and volatilities are simulated. Results illustrate the "
                   "workflow only and say nothing about real securities.", icon=":material/science:")
    st.caption(f"Licence: {prov.get('license', 'n/a')}. {prov.get('notes', '')}")
    coverage = ds.manifest.get("coverage") or {}
    if coverage:
        with st.expander("Coverage"):
            st.json(coverage, expanded=1)
    st.caption("Read-only and shared by every user. There is no live connection: refresh buttons re-read this "
               "dataset, and analysis dates are pinned to the as-of date.")


def _portfolio_section() -> None:
    st.subheader("Portfolios")
    files = ph.list_portfolio_files()
    if files:
        st.dataframe(pd.DataFrame({"File": files, "Portfolio": [ph.portfolio_label(f) for f in files]}),
                     hide_index=True, width="stretch")
    else:
        st.info("No portfolio files yet. Upload a bank export (.xlsx) or a legacy CSV below.")
    with st.form("ws_upload", clear_on_submit=True):
        uploads = st.file_uploader("Upload portfolio files", type=["xlsx", "csv"], accept_multiple_files=True,
                                   help="Bank export with French headers (ISIN, Nom du titre, Monnaie, Quantité, "
                                        "…). The file name prefix before '_' is the portfolio id.")
        submitted = st.form_submit_button("Add files", type="primary")
    if submitted and uploads:
        added, errors = [], []
        for up in uploads:
            try:
                name, rows = user_data.save_portfolio_upload(up.name, up.getvalue())
                added.append(f"{name} ({rows} equity rows)")
            except ValueError as exc:
                errors.append(str(exc))
        for msg in errors:
            st.error(msg)
        if added:
            st.toast("Added " + ", ".join(added), icon=":material/upload_file:")
            _reload_user_state()
    if files:
        with st.expander("Remove portfolio files"):
            doomed = st.multiselect("Files to remove", files, key="ws_remove_select")
            if st.button("Remove selected", disabled=not doomed):
                for name in doomed:
                    user_data.delete_portfolio(name)
                _reload_user_state()
    if runtime.is_stored():
        st.caption("Uploads stay in your private session workspace: other users never see them, and they are "
                   "deleted after 24 hours of inactivity or when the app restarts.")


def _config_section() -> None:
    st.subheader("Configuration")
    st.caption("Parameters, overlay book and named put-spread overlay configurations in one JSON file.")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Export configuration", width="stretch", mime="application/json", icon=":material/download:",
            file_name=f"equalizer_config_{dt.date.today():%Y%m%d}.json",
            data=user_data.export_bundle(st.session_state.get("eq_params"), st.session_state.get("eq_overlays")),
            help="Includes unsaved parameter and overlay edits from this session.")
    with c2:
        up = st.file_uploader("Import configuration", type=["json"], key="ws_bundle_upload",
                              label_visibility="collapsed")
    if up is not None:
        try:
            parsed = user_data.parse_bundle(up.getvalue())
        except ValueError as exc:
            st.error(str(exc))
            return
        parts = [p for p, v in (("parameters", parsed["params"]), ("overlay book", parsed["overlays"])) if v is not None]
        parts += [f"overlay config '{n}'" for n in parsed["overlay_configs"]]
        st.info("The file contains: " + (", ".join(parts) or "nothing to import") + ". Importing replaces them.")
        if parsed["params_reset"]:
            st.warning(P.reset_notice(parsed["params_reset"], ask_to_save=False))
        if parts and st.button("Import and replace", type="primary"):
            done = user_data.apply_bundle(parsed)
            st.toast("Imported " + ", ".join(done), icon=":material/check:")
            _reload_user_state()


def _workspace_section() -> None:
    if not runtime.is_stored():
        return
    st.subheader("Session workspace")
    st.caption("Discard your uploads, saved parameters, overlay book, decision log and dashboard captures, "
               "and start again from the demo defaults.")
    if st.button("Reset my workspace", icon=":material/restart_alt:"):
        runtime.reset_workspace()
        _reload_user_state()


def render() -> None:
    st.header("Data & workspace")
    _dataset_section()
    st.divider()
    _portfolio_section()
    st.divider()
    _config_section()
    _workspace_section()
