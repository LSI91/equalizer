import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from helpers import PortfolioHelpers as ph
from helpers import data_cache as dc
from helpers import runtime, scenario as sc
from helpers import ui, workspace_ui
import equalizer_tabs as eqt
from datetime import datetime, timedelta
import re
import copy

# Page configuration
st.set_page_config(
    page_title="Equalizer",
    page_icon=":material/equalizer:",
    layout="wide",
    initial_sidebar_state="collapsed"
)
st.logo(str(ui.LOGO_PATH), size="large")

# Initialize session state
# Keep each workflow fully namespaced so one view cannot overwrite the other.
if "pre_trade_portfolio_data" not in st.session_state:
    st.session_state.pre_trade_portfolio_data = None
if "pre_trade_last_status" not in st.session_state:
    st.session_state.pre_trade_last_status = None
if "portfolio_analysis_data" not in st.session_state:
    st.session_state.portfolio_analysis_data = None
if "portfolio_analysis_last_status" not in st.session_state:
    st.session_state.portfolio_analysis_last_status = None
if "attribution_data" not in st.session_state:
    st.session_state.attribution_data = None
if "attribution_last_status" not in st.session_state:
    st.session_state.attribution_last_status = None
if "scenario_data" not in st.session_state:
    st.session_state.scenario_data = None
if "scenario_last_status" not in st.session_state:
    st.session_state.scenario_last_status = None
if "lookthrough_enabled" not in st.session_state:
    st.session_state.lookthrough_enabled = False
if "trade_entries" not in st.session_state:
    st.session_state.trade_entries = pd.DataFrame(
        columns=["Action", "Ticker", "Custom ticker", "Quantity", "Position currency"]
    )

# Cached workflow results that depend on which portfolios are selected.
_SELECTION_DEPENDENT_STATE = (
    "pre_trade_portfolio_data",
    "pre_trade_last_status",
    "pre_trade_input_signature",
    "portfolio_analysis_data",
    "portfolio_analysis_last_status",
    "attribution_data",
    "attribution_last_status",
    "scenario_data",
    "scenario_last_status",
)


if runtime.is_stored():
    try:
        runtime.dataset()
    except Exception as exc:  # noqa: BLE001 - shown to the user instead of a traceback
        st.error("Stored data mode: the market dataset is missing or invalid, so the app cannot start.\n\n"
                 f"```\n{exc}\n```\n\nBuild one with `python tools/build_demo_dataset.py` or point "
                 "`EQUALIZER_DATASET_DIR` / `EQUALIZER_DATASET_URL` at a valid dataset.")
        st.stop()

eqt.init_state()


def _clear_selection_dependent_results():
    for key in _SELECTION_DEPENDENT_STATE:
        st.session_state[key] = None
    eqt.invalidate_market()


def _selected_portfolios() -> tuple:
    """File names of the portfolios currently selected for analysis."""
    return tuple(st.session_state.get("eq_selected_portfolios") or ())


def _portfolio_selection_changed():
    selected = list(st.session_state.get("selected_portfolios") or ())
    if selected != st.session_state.get("eq_selected_portfolios"):
        st.session_state.eq_selected_portfolios = selected
        _clear_selection_dependent_results()


def render_portfolio_selector(allow_empty: bool = False) -> bool:
    """Select one or several uploaded portfolios; returns False when none is selected."""
    available = ph.list_portfolio_files()
    previous = st.session_state.get("eq_selected_portfolios")
    if previous is None:
        previous = list(st.session_state.get("selected_portfolios", available))
    current = [p for p in previous if p in available]
    if current != previous:
        _clear_selection_dependent_results()
    st.session_state.eq_selected_portfolios = current
    st.session_state.selected_portfolios = current
    if not available:
        if not allow_empty:
            st.error("No portfolio files (.xlsx/.csv) found. Add one on the **Data** page"
                     + ("." if runtime.is_stored() else " or copy it to uploads/portfolios."))
        return False

    selected = st.multiselect(
        "Portfolios",
        options=available,
        format_func=ph.portfolio_label,
        key="selected_portfolios",
        on_change=_portfolio_selection_changed,
        placeholder="Select portfolios",
        label_visibility="collapsed",
        help=(
            "Select one portfolio to view it alone, or several to aggregate them. "
            "Only equity positions (Actions, Produit structuré action, Fonds actions) are loaded."
        ),
    )
    return bool(selected)


def render_header(allow_empty: bool = False):
    """Portfolio selector plus a status slot filled after the page runs, so it reflects a load done this run.

    Returns (has_selection, status_slot).
    """
    selector, status = st.columns([3, 2], vertical_alignment="center")
    with selector:
        ok = render_portfolio_selector(allow_empty)
    slot = status.empty()
    if not ok and not allow_empty and ph.list_portfolio_files():
        st.info("Select at least one portfolio to start.")
    return ok, slot


def render_status(slot):
    loaded_at = None
    if st.session_state.get("eq_md") is not None:
        try:
            portfolios = _selected_portfolios()
            positions = eqt._positions(portfolios) if portfolios else pd.DataFrame()
            if eqt.market_compatible(positions, portfolios):
                loaded_at = st.session_state.eq_md_loaded_at
            else:
                eqt.invalidate_market()
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            eqt.invalidate_market()
            st.warning(f"Market data status unavailable: {exc}")
    slot.markdown(
        ui.status_badges(loaded_at, ui.bloomberg_reachable()),
        text_alignment="right",
    )


def _empty_trade_entries_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["Action", "Ticker", "Custom ticker", "Quantity", "Position currency"])


def _existing_ticker_options() -> list:
    """Return sorted existing portfolio tickers for the Trading editor."""
    try:
        df_pos = dc.load_positions(False, _selected_portfolios())
    except Exception:
        return []

    if df_pos is None or df_pos.empty or "Ticker" not in df_pos.columns:
        return []

    df_pos = ph.remove_fixed_advance_rows(df_pos)
    df_pos = ph.remove_equity_put_options(df_pos)

    tickers = (
        df_pos["Ticker"]
        .astype(str)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
        .dropna()
        .unique()
        .tolist()
    )
    return sorted(tickers)


def _normalize_trade_entries(df_trades: pd.DataFrame) -> pd.DataFrame:
    """Normalize trade input rows and return valid signed quantity deltas."""
    if df_trades is None or df_trades.empty:
        return pd.DataFrame(columns=["Ticker", "Position currency", "QtyDelta"])

    work = df_trades.copy()

    for col in ["Action", "Ticker", "Custom ticker", "Quantity", "Position currency"]:
        if col not in work.columns:
            work[col] = np.nan

    work["Action"] = work["Action"].astype(str).str.upper().str.strip()
    work["Ticker"] = work["Ticker"].astype(str).str.strip()
    work["Custom ticker"] = work["Custom ticker"].astype(str).str.strip()
    work["Position currency"] = work["Position currency"].astype(str).str.upper().str.strip()
    work["Quantity"] = pd.to_numeric(work["Quantity"], errors="coerce")

    # Manual value overrides dropdown ticker when provided.
    work["Ticker"] = np.where(
        work["Custom ticker"].str.len() > 0,
        work["Custom ticker"],
        work["Ticker"],
    )

    work = work[work["Ticker"].notna() & (work["Ticker"] != "")].copy()
    work = work[work["Quantity"].notna() & (work["Quantity"] != 0)].copy()
    work = work[work["Action"].isin(["BUY", "SELL"])].copy()

    if work.empty:
        return pd.DataFrame(columns=["Ticker", "Position currency", "QtyDelta"])

    work["QtyDelta"] = np.where(work["Action"] == "SELL", -work["Quantity"], work["Quantity"])
    work = work[["Ticker", "Position currency", "QtyDelta"]]

    return work.reset_index(drop=True)


def _build_proposed_positions(
    df_positions_current: pd.DataFrame,
    df_trades: pd.DataFrame,
):
    """Return (proposed_positions, has_trades, message) from current positions +/- trades."""
    if df_positions_current is None:
        df_positions_current = pd.DataFrame()

    trades_norm = _normalize_trade_entries(df_trades)
    if trades_norm.empty:
        return df_positions_current.copy(), False, "no_trades"

    df_current = df_positions_current.copy()

    if "Ticker" not in df_current.columns:
        df_current["Ticker"] = ""

    if "Position currency" not in df_current.columns:
        df_current["Position currency"] = ""

    qty_col = "Qty" if "Qty" in df_current.columns else ("Quantity" if "Quantity" in df_current.columns else None)
    if qty_col is None:
        df_current["Qty"] = 0.0
        qty_col = "Qty"

    df_current[qty_col] = pd.to_numeric(df_current[qty_col], errors="coerce").fillna(0.0)
    df_current["Ticker"] = df_current["Ticker"].astype(str).str.strip()
    df_current["Position currency"] = df_current["Position currency"].astype(str).str.upper().str.strip()

    grouped = df_current.groupby(["Ticker", "Position currency"], as_index=False)[qty_col].sum()
    grouped.columns = ["Ticker", "Position currency", "QtyCurrent"]

    trades_grouped = (
        trades_norm.groupby(["Ticker", "Position currency"], as_index=False)["QtyDelta"]
        .sum()
    )

    merged = grouped.merge(trades_grouped, on=["Ticker", "Position currency"], how="outer")
    merged["QtyCurrent"] = pd.to_numeric(merged["QtyCurrent"], errors="coerce").fillna(0.0)
    merged["QtyDelta"] = pd.to_numeric(merged["QtyDelta"], errors="coerce").fillna(0.0)
    merged["Qty"] = merged["QtyCurrent"] + merged["QtyDelta"]

    # Fully exited positions are removed from the proposed portfolio.
    merged = merged[merged["Qty"] != 0].copy()

    # Preserve original rows where possible, then append new tickers created by trades.
    df_current_idx = df_current.copy()
    df_current_idx["_key"] = (
        df_current_idx["Ticker"].astype(str).str.strip() + "||" + df_current_idx["Position currency"].astype(str).str.upper().str.strip()
    )
    merged["_key"] = merged["Ticker"].astype(str).str.strip() + "||" + merged["Position currency"].astype(str).str.upper().str.strip()

    keep_keys = set(merged["_key"].tolist())
    df_proposed_existing = df_current_idx[df_current_idx["_key"].isin(keep_keys)].copy()

    qty_map = dict(zip(merged["_key"], merged["Qty"]))
    df_proposed_existing["Qty"] = df_proposed_existing["_key"].map(qty_map)
    if "Quantity" in df_proposed_existing.columns:
        df_proposed_existing["Quantity"] = df_proposed_existing["Qty"]

    existing_keys = set(df_proposed_existing["_key"].tolist())
    new_keys = keep_keys.difference(existing_keys)
    df_new_rows = pd.DataFrame()

    if new_keys:
        new_rows = merged[merged["_key"].isin(new_keys)].copy()
        df_new_rows = pd.DataFrame(columns=df_current.columns)
        df_new_rows = df_new_rows.reindex(range(len(new_rows)))
        df_new_rows["Ticker"] = new_rows["Ticker"].values
        df_new_rows["Position currency"] = new_rows["Position currency"].values
        df_new_rows["Qty"] = new_rows["Qty"].values
        if "Quantity" in df_new_rows.columns:
            df_new_rows["Quantity"] = df_new_rows["Qty"]

    df_proposed = pd.concat(
        [df_proposed_existing.drop(columns=["_key"], errors="ignore"), df_new_rows],
        ignore_index=True,
    )

    return df_proposed, True, "success"


def _load_current_and_proposed_positions(lookthrough_enabled=False):
    """Load current positions and build the proposed portfolio from applied Trading rows."""
    df_current = dc.load_positions(lookthrough_enabled, _selected_portfolios()).copy()
    if df_current is None or df_current.empty:
        return None, None, False, "no_positions", "No equity positions found in the selected portfolios"

    # Loans and listed option overlays are not tradable securities for these
    # workflows.
    df_current = ph.remove_fixed_advance_rows(df_current)
    df_current = ph.remove_equity_put_options(df_current)
    if df_current.empty:
        return None, None, False, "no_positions", "No equity positions found in the selected portfolios"

    trades_df = st.session_state.get("trade_entries", _empty_trade_entries_df())
    df_proposed, has_trades, build_status = _build_proposed_positions(df_current, trades_df)

    if not has_trades:
        return df_current, None, False, "no_trades", "No trades entered"

    if build_status != "success":
        return df_current, None, False, "trade_build_error", "Could not construct proposed portfolio"

    return df_current, df_proposed, True, "success", None


def _trade_frames_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    columns = ["Action", "Ticker", "Custom ticker", "Quantity", "Position currency"]
    left_values = left.reindex(columns=columns).fillna("").astype(str).reset_index(drop=True)
    right_values = right.reindex(columns=columns).fillna("").astype(str).reset_index(drop=True)
    return left_values.equals(right_values)


def _clear_pre_trade_results():
    st.session_state.pre_trade_portfolio_data = None
    st.session_state.pre_trade_last_status = None
    st.session_state.pre_trade_input_signature = None


def _clear_trade_entries():
    st.session_state.trade_entries = _empty_trade_entries_df()
    _clear_pre_trade_results()
    st.session_state.pop("trade_entry_editor", None)


def _pre_trade_signature() -> tuple:
    today = runtime.now().date()
    start_date = st.session_state.get("pre_trade_start_date", today - timedelta(days=365))
    end_date = st.session_state.get("pre_trade_end_date", today)
    return tuple(_selected_portfolios()), str(start_date), str(end_date)


def tab_trading_workflow():
    """Edit proposed trades, apply them, then explicitly evaluate the applied portfolio."""
    st.header("Trading")
    if not _selected_portfolios():
        st.info("Select a portfolio above to evaluate trades. You can prepare trade rows before selecting one.")
    signature = _pre_trade_signature()
    previous_signature = st.session_state.get("pre_trade_input_signature")
    if (previous_signature != signature
            and (previous_signature is not None or st.session_state.get("pre_trade_portfolio_data") is not None
                 or st.session_state.get("pre_trade_last_status") is not None)):
        _clear_pre_trade_results()

    st.subheader("1. Proposed trades")
    st.caption("Edits remain unapplied until you choose Apply. Only applied, valid BUY/SELL rows are evaluated.")
    default_trades = st.session_state.get("trade_entries", _empty_trade_entries_df())
    if "Custom ticker" not in default_trades.columns:
        default_trades = default_trades.copy()
        default_trades["Custom ticker"] = ""

    ticker_options = _existing_ticker_options()

    # Keep any previously entered manual tickers present in options so rows stay editable.
    if "Ticker" in default_trades.columns:
        existing_in_editor = (
            default_trades["Ticker"]
            .astype(str)
            .str.strip()
            .replace({"": np.nan, "nan": np.nan, "None": np.nan})
            .dropna()
            .unique()
            .tolist()
        )
        ticker_options = sorted(set(ticker_options).union(existing_in_editor))

    trade_editor = st.data_editor(
        default_trades,
        use_container_width=True,
        num_rows="dynamic",
        hide_index=True,
        key="trade_entry_editor",
        column_config={
            "Action": st.column_config.SelectboxColumn(
                "Action",
                options=["BUY", "SELL"],
                required=False,
            ),
            "Ticker": st.column_config.SelectboxColumn(
                "Ticker",
                options=ticker_options,
                required=False,
                help="Choose an existing ticker, or fill Custom ticker for a new one.",
            ),
            "Custom ticker": st.column_config.TextColumn(
                "Custom ticker",
                help="Optional manual ticker. If provided, it overrides Ticker.",
            ),
            "Quantity": st.column_config.NumberColumn("Quantity", format="%.6f"),
            "Position currency": st.column_config.TextColumn("Position currency"),
        },
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        apply_trades = st.button("Apply Trades", use_container_width=True, key="trade_entry_apply")
    with col2:
        st.button("Clear Trades", use_container_width=True, key="trade_entry_clear",
                  on_click=_clear_trade_entries)

    if apply_trades:
        normalized = _normalize_trade_entries(trade_editor)
        st.session_state.trade_entries = trade_editor.copy()
        _clear_pre_trade_results()
        if normalized.empty:
            st.warning("No valid trades applied. Required fields: Action (BUY/SELL), Ticker, Quantity (non-zero).")
        else:
            st.success(f"{len(normalized)} valid trade rows applied.")
            invalid_count = len(trade_editor) - len(normalized)
            if invalid_count:
                st.warning(f"{invalid_count} incomplete or invalid row(s) are ignored in the applied trade summary.")

    current_trades = _normalize_trade_entries(st.session_state.get("trade_entries", _empty_trade_entries_df()))
    if current_trades.empty:
        st.info("No valid trades applied.")
    else:
        st.subheader("Applied trade deltas")
        st.dataframe(ui.styled(current_trades, "Action"), use_container_width=True, hide_index=True)

    if not _trade_frames_equal(trade_editor, st.session_state.get("trade_entries", _empty_trade_entries_df())):
        _clear_pre_trade_results()
        st.info("You have unapplied edits. Apply them before evaluating; calculations use the applied trades shown above.")

    st.subheader("2. Evaluate applied portfolio")
    tab_pre_trade_check()
    if st.session_state.get("pre_trade_portfolio_data") is not None:
        st.session_state.pre_trade_input_signature = _pre_trade_signature()


def is_iban(identifier: str) -> bool:
    """Check if identifier is an IBAN (bank account) vs ISIN (security)"""
    if not identifier:
        return False
    s = str(identifier).strip()
    # Handle CSV artifacts like NBSP and mojibake (e.g. "CH14Â 0875...").
    s = s.replace("\u00A0", "").replace("Â", "").replace(" ", "")
    # IBAN format: 2 letters, 2 digits, then alphanumerics (15-34 chars total)
    # Swiss IBAN: CHkk + 5x4 digit groups = CH + 2 digits + 17 digits = 21 chars
    if re.match(r'^[A-Z]{2}\d{2}[A-Z0-9]+$', s) and len(s) >= 15:
        return True
    return False


def map_cash_container_ticker(ticker, position_currency) -> str:
    """Map IBAN cash rows to unique readable labels preserving row cardinality."""
    if pd.isna(ticker):
        return ticker

    ticker_s = str(ticker).strip()

    if is_iban(ticker_s):
        ccy = ""
        if pd.notna(position_currency):
            ccy = str(position_currency).strip().upper()

        # Keep each cash account unique to avoid collapsing multiple IBAN rows
        # into one label (which can distort merges/groupbys in Portfolio Analysis).
        iban_clean = ticker_s.replace("\u00A0", "").replace("Â", "").replace(" ", "")
        iban_suffix = iban_clean[-4:] if len(iban_clean) >= 4 else iban_clean

        if ccy:
            return f"{ccy} cash container ({iban_suffix})"
        return f"Cash container ({iban_suffix})"

    return ticker_s


def is_isin(identifier: str) -> bool:
    """Check if identifier is an ISIN (2 letters + 9 alphanumerics + 1 digit)"""
    if not identifier:
        return False
    s = str(identifier).strip()
    # ISIN format: exactly 12 characters, [A-Z]{2}[A-Z0-9]{9}[0-9]
    return bool(re.fullmatch(r'[A-Z]{2}[A-Z0-9]{9}[0-9]', s))


def filter_valid_securities(identifiers: list) -> list:
    """Filter out IBANs and keep only valid ISINs and ticker symbols"""
    if not identifiers:
        return []
    
    valid = []
    for identifier in identifiers:
        if pd.isna(identifier) or identifier == '':
            continue
        identifier = str(identifier).strip()
        # Skip IBANs
        if is_iban(identifier):
            print(f"Skipping IBAN: {identifier}")
            continue
        # Keep ISINs and ticker symbols
        valid.append(identifier)
    
    return valid


def get_portfolio_data(start_date, end_date, df_positions_current=None, df_positions_new=None, has_new_trades=False):
    """Fetch and compute portfolio metrics"""
    print(f"Fetching data from {start_date} to {end_date}")
    print("=" * 60)
    
    # Build positions from concatenated portfolio CSVs (cached, Bloomberg-backed)
    if df_positions_current is None:
        df_all = dc.load_positions(False, _selected_portfolios()).copy()
    else:
        df_all = df_positions_current.copy()

    if df_all is None or df_all.empty:
        df_positions_current = pd.DataFrame(columns=['Ticker', 'Qty', 'Position currency'])
        if has_new_trades and df_positions_new is not None:
            df_positions_new = df_positions_new.copy()
        else:
            df_positions_new = pd.DataFrame(columns=['Ticker', 'Qty', 'Position currency'])
    else:
        df_all = ph.assign_ticker_for_short_term_investments(df_all)

        if 'Ticker' in df_all.columns and df_all['Ticker'].notna().any():
            base_ids = df_all['Ticker'].astype(str).str.strip().tolist()
        else:
            isin_col = 'ISIN / IBAN'
            base_ids = df_all[isin_col].astype(str).str.strip().tolist() if isin_col in df_all.columns else []

        resolved = ph.get_full_bbg_tickers_from_isins(base_ids) if base_ids else []
        if resolved:
            df_all['Ticker'] = resolved
        else:
            df_all['Ticker'] = base_ids

        if 'Qty' not in df_all.columns and 'Quantity' in df_all.columns:
            df_all['Qty'] = pd.to_numeric(df_all['Quantity'], errors='coerce')

        df_positions_current = df_all.copy()

        if has_new_trades and df_positions_new is not None and not df_positions_new.empty:
            df_new = df_positions_new.copy()
            df_new = ph.assign_ticker_for_short_term_investments(df_new)
            if 'Ticker' in df_new.columns and df_new['Ticker'].notna().any():
                base_ids_new = df_new['Ticker'].astype(str).str.strip().tolist()
            else:
                isin_col = 'ISIN / IBAN'
                base_ids_new = df_new[isin_col].astype(str).str.strip().tolist() if isin_col in df_new.columns else []

            resolved_new = ph.get_full_bbg_tickers_from_isins(base_ids_new) if base_ids_new else []
            if resolved_new:
                df_new['Ticker'] = resolved_new
            else:
                df_new['Ticker'] = base_ids_new

            if 'Qty' not in df_new.columns and 'Quantity' in df_new.columns:
                df_new['Qty'] = pd.to_numeric(df_new['Quantity'], errors='coerce')

            df_positions_new = df_new.copy()
        else:
            df_positions_new = pd.DataFrame(columns=df_positions_current.columns)

    print(f"✓ Loaded {len(df_positions_current)} current positions from CSV")

    # Define benchmark and FX tickers
    bench = ['IWDC SW Equity']
    fx = ['USDCHF Curncy', 'EURCHF Curncy']

    # Fetch historical price data with error handling
    print("\n[1/5] Fetching benchmark data...")
    try:
        df_bench_hist = dc.load_price_panel(tuple(bench), str(start_date), str(end_date)).copy()
        if df_bench_hist is not None:
            df_bench_hist = df_bench_hist.dropna()
            print(f"✓ Benchmark: {len(df_bench_hist)} rows")
        else:
            print("⚠ No benchmark data returned")
            df_bench_hist = pd.DataFrame()
    except Exception as e:
        print(f"✗ Error fetching benchmark: {e}")
        df_bench_hist = pd.DataFrame()
    
    print("\n[2/5] Fetching FX historical data...")
    try:
        df_fx_hist = dc.load_price_panel(tuple(fx), str(start_date), str(end_date)).copy()
        if df_fx_hist is not None:
            df_fx_hist = df_fx_hist.dropna()
            print(f"✓ FX history: {len(df_fx_hist)} rows")
        else:
            print("⚠ No FX history returned")
            df_fx_hist = pd.DataFrame()
    except Exception as e:
        print(f"✗ Error fetching FX history: {e}")
        df_fx_hist = pd.DataFrame()

    df_fx_hist['CHF'] = 1.0
    fx_ticker = {'USDCHF Curncy': 'USD', 'EURCHF Curncy': 'EUR'}
    df_fx_hist.rename(columns=fx_ticker, inplace=True)

    print("\n[3/5] Fetching current FX rates...")
    try:
        df_fx = pd.DataFrame(dc.load_px_last(tuple(fx)).iloc[0].transpose()).reset_index()
        df_fx.rename(columns={'index': 'Ticker', df_fx.columns[1]: 'Previous Close'}, inplace=True)
        print(f"✓ FX rates: {len(df_fx)} currencies")
    except Exception as e:
        print(f"✗ Error fetching FX rates: {e}")
        # Fallback: use 1.0 for all FX rates
        df_fx = pd.DataFrame({
            'Ticker': ['USDCHF Curncy', 'EURCHF Curncy'],
            'Previous Close': [1.0, 1.0]
        })

    print("\n[4/5] Computing portfolio metrics (current)...")

    def compute_portfolio_metrics(df_positions):
        print(f"\nProcessing {len(df_positions)} positions...")
        df_positions['BBG_ID'] = df_positions['Ticker'].astype(str).map(ph._normalize_bbg_identifier)
        
        # Filter out IBANs - only keep valid securities
        all_ids = list(df_positions['BBG_ID'].unique())
        print(f"  Total unique IDs: {len(all_ids)}")
        
        valid_ids = filter_valid_securities(all_ids)
        skipped = len(all_ids) - len(valid_ids)
        print(f"  Valid securities: {len(valid_ids)}, Skipped (IBANs/cash): {skipped}")
        
        if not valid_ids:
            st.warning("No valid securities found (all positions are cash/IBAN accounts)")
            return df_positions, pd.DataFrame(), {
                "volatility": np.nan,
                "sharpe_ratio": np.nan,
                "drawdown": np.nan,
                "cumulative_returns": pd.Series(dtype=float),
                "bench_cumulative_returns": pd.Series(dtype=float),
                "var": np.nan,
                "cvar": np.nan,
                "correlation_matrix": pd.DataFrame()
            }
        
        # Fetch historical price data for securities
        try:
            print(f"  Fetching historical prices for {len(valid_ids)} securities...")
            df_prices_hist = dc.load_price_panel(tuple(valid_ids), str(start_date), str(end_date)).copy()
            if df_prices_hist is not None:
                df_prices_hist = df_prices_hist.dropna()
                print(f"    ✓ Got price history with {len(df_prices_hist)} dates")
            else:
                print("    ⚠ No price history returned")
                df_prices_hist = pd.DataFrame()
        except Exception as e:
            print(f"    ✗ Error fetching price history: {e}")
            df_prices_hist = pd.DataFrame()
        
        # Fetch last prices
        try:
            print(f"  Fetching last prices for {len(valid_ids)} securities...")
            df_px = dc.load_px_last(tuple(valid_ids))
            if df_px is not None and not df_px.empty:
                df_px = df_px.transpose().reset_index()
                df_px.rename(columns={'index': 'BBG_ID', df_px.columns[1]: 'Previous Close'}, inplace=True)
                print(f"    ✓ Got {len(df_px)} security prices")
            else:
                print("    ⚠ No last prices returned")
                df_px = pd.DataFrame(columns=['BBG_ID', 'Previous Close'])
        except Exception as e:
            print(f"    ✗ Error fetching last prices: {e}")
            df_px = pd.DataFrame(columns=['BBG_ID', 'Previous Close'])
        
        if not df_px.empty:
            df_positions = pd.merge(df_positions, df_px, on='BBG_ID', how='left')
        df_positions.drop(columns='Price', inplace=True, errors='ignore')

        df_fx['Ticker'] = df_fx['Ticker'].astype(str).str.strip()

        def _safe_fx_rate(ticker_label, default=1.0):
            vals = df_fx.loc[df_fx['Ticker'] == ticker_label, 'Previous Close']
            if vals.empty:
                return float(default)
            try:
                return float(vals.iloc[0])
            except Exception:
                return float(default)

        fx_rates = {
            'USD': _safe_fx_rate('USDCHF Curncy', 1.0),
            'EUR': _safe_fx_rate('EURCHF Curncy', 1.0)
        }

        if 'Position currency' in df_positions.columns:
            df_positions["Currency"] = df_positions['Position currency'].astype(str).str.upper().str.strip()
        else:
            # Try to infer from ticker, default to CHF if not possible
            try:
                df_positions["Currency"] = df_positions["Ticker"].apply(lambda x: ph.get_currency(x) if pd.notna(x) else 'CHF')
            except Exception:
                df_positions["Currency"] = 'CHF'
        
        df_positions['FX_Rate'] = df_positions['Currency'].map(lambda x: fx_rates.get(x, 1))
        df_positions.rename(columns={'Previous Close': 'px_last'}, inplace=True)
        
        for col in ['FX_Rate', 'Qty', 'px_last']:
            if col in df_positions.columns:
                df_positions[col] = pd.to_numeric(df_positions[col], errors='coerce')

        # Structured products hold a nominal in Qty and are quoted in % of nominal.
        if 'Price factor' in df_positions.columns:
            price_factor = pd.to_numeric(df_positions['Price factor'], errors='coerce').fillna(1.0)
        else:
            price_factor = 1.0

        # Only calculate exposure for positions with valid prices
        df_positions['ExpoCHF'] = df_positions['FX_Rate'] * df_positions['Qty'] * df_positions['px_last'] * price_factor
        
        # Filter out rows with NaN ExpoCHF (invalid prices or IBANs)
        df_valid = df_positions[df_positions['ExpoCHF'].notna() & (df_positions['ExpoCHF'] != 0)].copy()
        
        if df_valid.empty:
            print("Warning: No valid positions with prices found")
            return df_positions, pd.DataFrame(), {
                "volatility": np.nan,
                "sharpe_ratio": np.nan,
                "drawdown": np.nan,
                "cumulative_returns": pd.Series(dtype=float),
                "bench_cumulative_returns": pd.Series(dtype=float),
                "var": np.nan,
                "cvar": np.nan,
                "correlation_matrix": pd.DataFrame()
            }
        
        df_valid['weights'] = df_valid['ExpoCHF'] / df_valid['ExpoCHF'].sum()
        df_weights = df_valid['weights'].values.reshape(-1, 1)
        print(f"  ✓ Calculated weights for {len(df_valid)} positions")
        print(f"    Weight shape: {df_weights.shape}")

        print(f"  Calculating returns for {len(df_prices_hist.columns) if not df_prices_hist.empty else 0} securities...")
        if 'Ticker' not in df_positions or df_prices_hist is None or df_prices_hist.empty:
            df_returns = pd.DataFrame()
            print("    ⚠ No price history for returns calculation")
        else:
            try:
                print(f"    Input price data: {df_prices_hist.shape}, cols={list(df_prices_hist.columns)[:3]}...")
                df_returns = ph.calculate_returns(df_prices_hist)
                print(f"    ✓ Returns calculated: {df_returns.shape}")
                if not df_returns.empty:
                    print(f"      Return ranges: cols={list(df_returns.columns)[:3]}...")
            except Exception as e:
                print(f"    ✗ Error calculating returns: {e}")
                import traceback
                traceback.print_exc()
                df_returns = pd.DataFrame()

        print(f"  Building FX adjustment...")
        fx_dic = {df_valid.iloc[i]['Ticker']: df_valid.iloc[i]['Currency'] for i in range(len(df_valid))}
        print(f"    FX dict has {len(fx_dic)} entries")
        print(f"    Sample: {list(fx_dic.items())[:3]}")
        
        df_fx_hist_final = pd.DataFrame()
        for ticker, currency in fx_dic.items():
            if currency in df_fx_hist.columns:
                df_fx_hist_final[ticker] = df_fx_hist[currency]
                print(f"    Added FX for {ticker}: {currency}")
            else:
                df_fx_hist_final[ticker] = 1.0
                print(f"    No FX data for {currency}, using 1.0")

        try:
            df_fx_returns = ph.calculate_returns(df_fx_hist_final) + 1 if not df_fx_hist_final.empty else pd.DataFrame()
            print(f"    ✓ FX returns: {df_fx_returns.shape if hasattr(df_fx_returns, 'shape') else 'empty'}")
        except Exception as e:
            print(f"    ✗ Error calculating FX returns: {e}")
            import traceback
            traceback.print_exc()
            df_fx_returns = pd.DataFrame()
        
        print(f"  Calculating portfolio returns...")
        print(f"    df_returns shape: {df_returns.shape if not df_returns.empty else 'empty'}")
        print(f"    df_fx_returns shape: {df_fx_returns.shape if hasattr(df_fx_returns, 'shape') else 'empty'}")
        print(f"    df_weights shape: {df_weights.shape}")
        
        if df_returns.empty or df_fx_returns.empty:
            df_adjusted_returns = pd.DataFrame()
            print("    ⚠ Missing data for adjusted returns")
        else:
            try:
                print(f"    Attempting to align shapes...")
                # Ensure column alignment
                common_cols = df_returns.columns.intersection(df_fx_returns.columns)
                print(f"    Common columns: {len(common_cols)}")
                
                if len(common_cols) > 0:
                    df_adjusted_returns = (df_returns[common_cols] * df_fx_returns[common_cols]).dropna()
                else:
                    # If no common columns, try element-wise multiplication
                    df_adjusted_returns = (df_returns.iloc[:, :len(df_fx_returns.columns)] * df_fx_returns.values).dropna()
                
                print(f"    ✓ Adjusted returns: {df_adjusted_returns.shape}")
            except Exception as e:
                print(f"    ✗ Error adjusting returns: {e}")
                import traceback
                traceback.print_exc()
                df_adjusted_returns = pd.DataFrame()

        print(f"  Computing portfolio returns...")
        print(f"    df_adjusted_returns shape: {df_adjusted_returns.shape if not df_adjusted_returns.empty else 'empty'}")
        print(f"    df_weights shape: {df_weights.shape}")
        
        if df_adjusted_returns.empty:
            df_port_returns = np.array([])
            print("    ⚠ No adjusted returns")
        else:
            try:
                # Ensure alignment
                if df_adjusted_returns.shape[1] != df_weights.shape[0]:
                    print(f"    Shapes don't match: {df_adjusted_returns.shape[1]} cols vs {df_weights.shape[0]} weights")
                    # Try to align
                    n_securities = min(df_adjusted_returns.shape[1], df_weights.shape[0])
                    df_port_returns = df_adjusted_returns.iloc[:, :n_securities].dot(df_weights[:n_securities]).squeeze()
                else:
                    df_port_returns = df_adjusted_returns.dot(df_weights).squeeze()
                
                print(f"    ✓ Portfolio returns: {len(df_port_returns)} periods")
            except Exception as e:
                print(f"    ✗ Error computing portfolio returns: {e}")
                import traceback
                traceback.print_exc()
                df_port_returns = np.array([])

        if np.size(df_port_returns) == 0:
            cumulative_returns = pd.Series(dtype=float)
            volatility = sharpe_ratio = drawdown = var = cvar = float('nan')
            print("    ⚠ No portfolio returns, skipping metrics")
        else:
            try:
                port_ret_series = pd.Series(df_port_returns)
                print(f"    Port returns series: min={port_ret_series.min():.4f}, max={port_ret_series.max():.4f}, mean={port_ret_series.mean():.4f}")
                
                cumulative_returns = pd.Series((1 + port_ret_series).cumprod() - 1)
                volatility = port_ret_series.std() * np.sqrt(252)
                annual_return = port_ret_series.mean() * 252
                sharpe_ratio = annual_return / volatility if volatility and not np.isnan(volatility) and volatility != 0 else float('nan')
                drawdown = (port_ret_series.cumsum() - port_ret_series.cumsum().cummax()).min()
                
                print(f"    ✓ Volatility: {volatility:.2%}")
                print(f"    ✓ Annual Return: {annual_return:.2%}")
                print(f"    ✓ Sharpe Ratio: {sharpe_ratio:.2f}")
                print(f"    ✓ Max Drawdown: {drawdown:.2%}")
                
                try:
                    var, cvar = ph.var_cvar_from_port_returns(port_ret_series)
                    print(f"    ✓ VaR: {var:.2%}, CVaR: {cvar:.2%}")
                except Exception as e:
                    print(f"    ⚠ Could not calculate VaR/CVaR: {e}")
                    var, cvar = float('nan'), float('nan')
            except Exception as e:
                print(f"    ✗ Error computing metrics: {e}")
                import traceback
                traceback.print_exc()
                cumulative_returns = pd.Series(dtype=float)
                volatility = sharpe_ratio = drawdown = var = cvar = float('nan')

        print(f"  Calculating benchmark metrics...")
        if df_bench_hist is None or df_bench_hist.empty:
            df_bench_returns = pd.Series(dtype=float)
            bench_cumulative_returns = pd.Series(dtype=float)
            print("    ⚠ No benchmark data")
        else:
            try:
                bench_returns_df = ph.calculate_returns(df_bench_hist)
                if bench_returns_df is None or bench_returns_df.empty:
                    df_bench_returns = pd.Series(dtype=float)
                    bench_cumulative_returns = pd.Series(dtype=float)
                    print("    ⚠ No benchmark returns")
                else:
                    df_bench_returns = bench_returns_df.squeeze()
                    bench_cumulative_returns = pd.Series((1 + df_bench_returns).cumprod() - 1)
                    print(f"    ✓ Benchmark metrics computed")
            except Exception as e:
                print(f"    ✗ Error computing benchmark: {e}")
                df_bench_returns = pd.Series(dtype=float)
                bench_cumulative_returns = pd.Series(dtype=float)

        print(f"  Calculating correlation matrix...")
        if df_returns is None or df_returns.empty:
            corr = pd.DataFrame()
            print("    ⚠ No returns for correlation matrix")
        else:
            try:
                corr = ph.correlation_matrix(df_returns)
                print(f"    ✓ Correlation matrix: {corr.shape if hasattr(corr, 'shape') else 'computed'}")
            except Exception as e:
                print(f"    ✗ Error computing correlation: {e}")
                corr = pd.DataFrame()

        portfolio_metrics = {
            "volatility": volatility,
            "sharpe_ratio": sharpe_ratio,
            "drawdown": drawdown,
            "cumulative_returns": cumulative_returns,
            "bench_cumulative_returns": bench_cumulative_returns,
            "var": var,
            "cvar": cvar,
            "correlation_matrix": corr
        }

        return df_positions, df_returns, portfolio_metrics

    try:
        print("\nComputing CURRENT portfolio metrics...")
        df_positions_current, df_returns_current, current_metrics = compute_portfolio_metrics(df_positions_current)
        print("✓ Current portfolio metrics computed")
    except Exception as e:
        print(f"✗ Error computing current metrics: {e}")
        import traceback
        traceback.print_exc()
        current_metrics = {
            "volatility": np.nan,
            "sharpe_ratio": np.nan,
            "drawdown": np.nan,
            "cumulative_returns": pd.Series(dtype=float),
            "bench_cumulative_returns": pd.Series(dtype=float),
            "var": np.nan,
            "cvar": np.nan,
            "correlation_matrix": pd.DataFrame()
        }
        df_returns_current = pd.DataFrame()
    
    new_status = "success"
    if has_new_trades and df_positions_new is not None and not df_positions_new.empty:
        try:
            print("\nComputing NEW portfolio metrics...")
            df_positions_new, df_returns_new, new_metrics = compute_portfolio_metrics(df_positions_new)
            print("✓ New portfolio metrics computed")
        except Exception as e:
            print(f"✗ Error computing new metrics: {e}")
            import traceback
            traceback.print_exc()
            new_metrics = {
                "volatility": np.nan,
                "sharpe_ratio": np.nan,
                "drawdown": np.nan,
                "cumulative_returns": pd.Series(dtype=float),
                "bench_cumulative_returns": pd.Series(dtype=float),
                "var": np.nan,
                "cvar": np.nan,
                "correlation_matrix": pd.DataFrame()
            }
            df_returns_new = pd.DataFrame()
            new_status = "error"
    else:
        print("\nSkipping NEW portfolio metrics: no trades entered")
        new_metrics = {
            "volatility": np.nan,
            "sharpe_ratio": np.nan,
            "drawdown": np.nan,
            "cumulative_returns": pd.Series(dtype=float),
            "bench_cumulative_returns": pd.Series(dtype=float),
            "var": np.nan,
            "cvar": np.nan,
            "correlation_matrix": pd.DataFrame()
        }
        df_returns_new = pd.DataFrame()
        new_status = "no_trades"
    
    print("\n✓ All data fetched successfully!")
    print("=" * 60)

    return {
        "current": {
            "positions": df_positions_current,
            "returns": df_returns_current,
            "metrics": current_metrics
        },
        "new": {
            "positions": df_positions_new,
            "returns": df_returns_new,
            "metrics": new_metrics,
            "status": new_status,
        }
    }


def make_correlation_figure(corr_matrix, title, annotation_max_size=25):
    """Create a correlation matrix heatmap.

    Important performance note:
    Adding one Plotly annotation per matrix cell becomes very expensive for large
    portfolios. For example, a 100 x 100 matrix creates 10,000 layout annotations,
    which can make the browser look frozen after Streamlit's Python-side spinner
    has already finished. Therefore annotations are only added for small matrices.
    """
    if corr_matrix is None or corr_matrix.empty:
        return go.Figure().update_layout(title=f"{title} (no data)")

    corr_matrix = corr_matrix.copy()
    n_rows, n_cols = corr_matrix.shape
    show_annotations = max(n_rows, n_cols) <= annotation_max_size

    # Use a plain go.Heatmap rather than px.imshow + thousands of layout
    # annotations. This keeps the JSON payload much smaller and renders faster
    # in the browser.
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.astype(str),
            y=corr_matrix.index.astype(str),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            colorbar=dict(title="Corr"),
        )
    )

    if show_annotations:
        # Only annotate small matrices. Large matrices should rely on hover text.
        for i in range(n_rows):
            for j in range(n_cols):
                fig.add_annotation(
                    x=str(corr_matrix.columns[j]),
                    y=str(corr_matrix.index[i]),
                    text=f"{corr_matrix.iloc[i, j]:.2f}",
                    showarrow=False,
                    font=dict(color="black", size=10),
                    xanchor="center",
                    yanchor="middle",
                )
    else:
        fig.update_traces(
            hovertemplate="%{y} vs %{x}<br>Correlation=%{z:.2f}<extra></extra>"
        )

    suffix = "" if show_annotations else " — annotations disabled for faster rendering"
    fig.update_layout(
        title=f"{title}{suffix}",
        width=1000,
        height=900,
        margin=dict(l=80, r=30, t=80, b=100),
    )
    return fig


def make_weight_by_metric_bucket_bar(df_analysis, df_positions, weights, metric_col, title, bins, labels):
    """Create a bar chart of portfolio weight by metric bucket"""
    df_pos_w = df_positions[['Ticker']].copy()
    df_pos_w['Ticker'] = df_pos_w['Ticker'].astype(str).str.strip()
    df_pos_w['weight'] = weights.fillna(0.0)

    if 'Ticker' not in df_analysis.columns or metric_col not in df_analysis.columns:
        return go.Figure().update_layout(title=f"{title} (missing columns)")

    df_m = df_analysis[['Ticker', metric_col]].copy()
    df_m['Ticker'] = df_m['Ticker'].astype(str).str.strip()
    df_m[metric_col] = pd.to_numeric(df_m[metric_col], errors='coerce')

    df_merge = pd.merge(df_pos_w, df_m, on='Ticker', how='left')
    df_merge = df_merge.dropna(subset=[metric_col])

    if df_merge.empty:
        return go.Figure().update_layout(title=f"{title} (no valid data)")

    df_merge['bucket'] = pd.cut(
        df_merge[metric_col],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True
    )

    df_group = df_merge.groupby('bucket', as_index=False)['weight'].sum()
    df_group['bucket'] = df_group['bucket'].astype(str)
    df_group = df_group.set_index('bucket').reindex([str(l) for l in labels], fill_value=0.0).reset_index()

    fig = go.Figure(data=[go.Bar(x=df_group['bucket'], y=df_group['weight'], marker_color='#F54927')])
    fig.update_layout(
        title=title,
        xaxis_title=f"{metric_col} bucket",
        yaxis_title="Portfolio weight",
        yaxis_tickformat=".0%",
        margin=dict(l=40, r=20, t=60, b=120),
    )
    return fig



def render_pre_trade_results(portfolio_data):
    """Render the Pre-Trade Check results."""
    # Defensive structure checks
    required_top_keys = {"current", "new"}
    if not isinstance(portfolio_data, dict) or not required_top_keys.issubset(portfolio_data.keys()):
        st.error("Portfolio data has an unexpected structure.")
        st.write(portfolio_data)
        return

    new_status = portfolio_data.get("new", {}).get("status", "success")

    try:
        current_metrics = portfolio_data["current"]["metrics"]
        new_metrics = portfolio_data["new"]["metrics"]
    except Exception as e:
        st.error("Portfolio metrics are missing or malformed.")
        st.exception(e)
        st.write(portfolio_data)
        return

    def safe_format(value, fmt=".2%"):
        try:
            if value is None or pd.isna(value):
                return "N/A"
            if fmt == ".2%":
                return f"{float(value):.2%}"
            elif fmt == ".2f":
                return f"{float(value):.2f}"
            else:
                return str(value)
        except Exception:
            return "Error"

    st.subheader("Current portfolio metrics")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Volatility", safe_format(current_metrics.get("volatility"), ".2%"), border=True)
    with col2:
        st.metric("Sharpe Ratio", safe_format(current_metrics.get("sharpe_ratio"), ".2f"), border=True)
    with col3:
        st.metric("Max Drawdown", safe_format(current_metrics.get("drawdown"), ".2%"), border=True)

    if new_status == "no_trades":
        st.caption("No trades entered. Showing current portfolio analysis only.")
    else:
        st.subheader("New portfolio metrics")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Volatility", safe_format(new_metrics.get("volatility"), ".2%"), border=True)
        with col2:
            st.metric("Sharpe Ratio", safe_format(new_metrics.get("sharpe_ratio"), ".2f"), border=True)
        with col3:
            st.metric("Max Drawdown", safe_format(new_metrics.get("drawdown"), ".2%"), border=True)

    st.subheader("Correlation analysis")
    col1, col2 = st.columns(2) if new_status != "no_trades" else (st.container(), None)

    with col1:
        try:
            corr_current = current_metrics.get("correlation_matrix")
            if corr_current is not None and not corr_current.empty:
                corr_fig = make_correlation_figure(
                    corr_current,
                    "Current Portfolio Asset Correlation Matrix",
                )
                st.plotly_chart(corr_fig, use_container_width=True, key="pre_trade_corr_current", config={"displayModeBar": False, "responsive": True})
            else:
                st.warning("Current portfolio correlation matrix is empty.")
        except Exception as e:
            st.error("Failed to render current portfolio correlation matrix.")
            st.exception(e)

    if col2 is not None:
        with col2:
            try:
                corr_new = new_metrics.get("correlation_matrix")
                if corr_new is not None and not corr_new.empty:
                    corr_fig_new = make_correlation_figure(
                        corr_new,
                        "New Portfolio Asset Correlation Matrix",
                    )
                    st.plotly_chart(corr_fig_new, use_container_width=True, key="pre_trade_corr_new", config={"displayModeBar": False, "responsive": True})
                else:
                    st.warning("New portfolio correlation matrix is empty.")
            except Exception as e:
                st.error("Failed to render new portfolio correlation matrix.")
                st.exception(e)

    st.subheader("Portfolio performance")

    cum_ret_current = current_metrics.get("cumulative_returns", pd.Series(dtype=float))
    cum_ret_new = new_metrics.get("cumulative_returns", pd.Series(dtype=float))
    bench_ret = current_metrics.get("bench_cumulative_returns", pd.Series(dtype=float))

    traces = []

    if cum_ret_current is not None and not cum_ret_current.empty:
        traces.append(
            go.Scatter(
                x=cum_ret_current.index,
                y=cum_ret_current.values,
                mode="lines",
                name="Current Portfolio",
            )
        )

    if new_status != "no_trades" and cum_ret_new is not None and not cum_ret_new.empty:
        traces.append(
            go.Scatter(
                x=cum_ret_new.index,
                y=cum_ret_new.values,
                mode="lines",
                name="New Portfolio",
            )
        )

    if bench_ret is not None and not bench_ret.empty:
        traces.append(
            go.Scatter(
                x=bench_ret.index,
                y=bench_ret.values,
                mode="lines",
                name="Benchmark",
            )
        )

    if traces:
        cumulative_returns_fig = go.Figure(traces)
        cumulative_returns_fig.update_layout(
            title=(
                "Portfolio vs New Portfolio vs Benchmark Cumulative Return"
                if new_status != "no_trades"
                else "Portfolio vs Benchmark Cumulative Return"
            ),
            xaxis_title="Date",
            yaxis_title="Cumulative Return",
            xaxis=dict(type="date"),
            height=600,
        )
        st.plotly_chart(cumulative_returns_fig, use_container_width=True, key="pre_trade_cum_returns", config={"displayModeBar": False, "responsive": True})
    else:
        st.warning("No cumulative return series available to plot.")


def tab_pre_trade_check():
    """Pre-Trade Check Tab"""
    st.header("Pre-trade check")

    data_key = "pre_trade_portfolio_data"
    status_key = "pre_trade_last_status"

    if data_key not in st.session_state:
        st.session_state[data_key] = None
    if status_key not in st.session_state:
        st.session_state[status_key] = None

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        start_date = st.date_input(
            "Start Date",
            value=runtime.now() - timedelta(days=365),
            key="pre_trade_start_date",
        )

    with col2:
        end_date = st.date_input(
            "End Date",
            value=runtime.now(),
            key="pre_trade_end_date",
        )

    with col3:
        st.markdown("<div style='height: 45px'></div>", unsafe_allow_html=True)
        run_pre_trade = st.button(
            "Retrieve Data and Calculate Metrics",
            use_container_width=True,
            key="pre_trade_retrieve_button",
        )

    if run_pre_trade:
        try:
            with st.spinner("⏳ Fetching data and building chart objects..."):
                df_current, df_new, has_new_trades, _, _ = _load_current_and_proposed_positions(False)
                if df_current is None or df_current.empty:
                    st.error("No portfolio positions found")
                    return

                fresh_data = get_portfolio_data(
                    start_date,
                    end_date,
                    df_positions_current=df_current,
                    df_positions_new=df_new,
                    has_new_trades=has_new_trades,
                )

                # Store a deep copy in this tab's own namespace.
                st.session_state[data_key] = copy.deepcopy(fresh_data)
                st.session_state[status_key] = "success"

                # Keep the spinner alive until the expensive figures are also built/rendered.
                render_pre_trade_results(fresh_data)

            if fresh_data.get("new", {}).get("status") == "no_trades":
                st.success("✅ Current portfolio loaded. No trades entered, so new portfolio metrics were skipped.")
            else:
                st.success("✅ Data loaded. Large correlation charts may still take a moment to paint in the browser.")
            return

        except Exception as e:
            st.session_state[data_key] = None
            st.session_state[status_key] = "error"
            st.error(f"❌ Error while loading portfolio data: {str(e)}")
            st.exception(e)
            return

    portfolio_data = st.session_state.get(data_key)

    if portfolio_data is None:
        st.info("Click the button above to retrieve portfolio data.")
        return

    render_pre_trade_results(portfolio_data)


def load_portfolio_analysis_data():
    """Load Portfolio Analysis data without rendering it."""
    lookthrough_enabled = st.session_state.get("lookthrough_enabled", False)

    df_current, df_positions, has_new_trades, status, message = _load_current_and_proposed_positions(lookthrough_enabled)
    if status == "no_positions":
        return None, status, message

    analysis_scope = "proposed" if has_new_trades else "current"
    if not has_new_trades:
        df_positions = df_current

    if df_positions is None or df_positions.empty:
        return None, "no_positions", "No portfolio positions found"

    tickers = (
        df_positions.get("Ticker", pd.Series(dtype=object))
        .astype(str)
        .str.strip()
        .replace({"": np.nan, "nan": np.nan, "None": np.nan})
        .dropna()
        .unique()
        .tolist()
    )

    if not tickers:
        return None, "no_tickers", "No portfolio tickers could be determined from the selected portfolio"

    df_analysis = dc.load_portfolio_analysis(tuple(tickers)).copy()

    df_positions = df_positions.copy()
    df_analysis = df_analysis.copy()

    df_positions["Ticker"] = df_positions["Ticker"].astype(str).str.strip()

    weights = _derive_position_weights(df_positions)
    if weights is None or weights.empty:
        return None, "no_weights", "Could not derive position weights from the selected portfolio"

    data = {
        "df_analysis": df_analysis,
        "df_positions": df_positions,
        "weights": weights,
        "lookthrough_enabled": lookthrough_enabled,
        "analysis_scope": analysis_scope,
    }

    return data, "success", None


def render_portfolio_analysis_results(data):
    """Render Portfolio Analysis results."""
    df_analysis = data["df_analysis"].copy()
    df_positions = data["df_positions"].copy()
    weights = data["weights"].copy()
    analysis_scope = data.get("analysis_scope", "proposed")

    if analysis_scope == "current":
        st.caption("No trades entered. Showing current portfolio analysis only.")

    # Show readable names for cash containers (IBAN rows).
    if "Ticker" in df_positions.columns:
        pos_ccy = (
            df_positions["Position currency"]
            if "Position currency" in df_positions.columns
            else pd.Series(index=df_positions.index, dtype=object)
        )
        raw_tickers = df_positions["Ticker"].astype(str).str.strip()
        mapped_tickers = [
            map_cash_container_ticker(t, c)
            for t, c in zip(raw_tickers, pos_ccy)
        ]
        cash_label_map = dict(zip(raw_tickers, mapped_tickers))
        df_positions["Ticker"] = mapped_tickers

        if "Ticker" in df_analysis.columns:
            df_analysis["Ticker"] = (
                df_analysis["Ticker"]
                .astype(str)
                .str.strip()
                .map(lambda t: cash_label_map.get(t, t))
            )

    # Portfolio Analysis Table
    st.subheader("Full portfolio analysis")
    df_pos_w = df_positions[['Ticker']].copy()
    df_pos_w['weight'] = weights.fillna(0.0)

    df_analysis['Ticker'] = df_analysis['Ticker'].astype(str).str.strip()
    df_merged = pd.merge(df_analysis, df_pos_w, on="Ticker", how="left")
    df_merged['weight'] = df_merged['weight'].fillna(0.0)

    # Guard against stale cached analysis data that predates newly added fields
    # (e.g. GICS_INDUSTRY_GROUP_NAME) so the tab doesn't crash until the cache expires.
    for _col in ("GICS_SECTOR_NAME", "GICS_INDUSTRY_GROUP_NAME"):
        if _col not in df_merged.columns:
            df_merged[_col] = np.nan

    ordered_cols = (
        ["Ticker", "weight", "GICS_SECTOR_NAME", "GICS_INDUSTRY_GROUP_NAME"] +
        [c for c in df_merged.columns if c not in ("Ticker", "weight", "GICS_SECTOR_NAME", "GICS_INDUSTRY_GROUP_NAME")]
    )
    df_merged = df_merged[ordered_cols]

    # Build a fully formatted string frame so display is reliable in Streamlit:
    #   - None/NaN (and literal "None") render as "-"
    #   - Weight is shown as a percentage (value * 100) with 2 decimals
    #   - all other numeric columns show 2 decimals
    text_cols = {"Ticker", "GICS_SECTOR_NAME", "GICS_INDUSTRY_GROUP_NAME"}

    def _fmt_cell(col, val):
        if pd.isna(val):
            return "-"
        if col == "weight":
            try:
                return f"{float(val) * 100:.2f}%"
            except (TypeError, ValueError):
                return "-"
        if col in text_cols:
            s = str(val).strip()
            return s if s and s.lower() != "none" else "-"
        num = pd.to_numeric(val, errors="coerce")
        if pd.notna(num):
            return f"{float(num):.2f}"
        s = str(val).strip()
        return s if s and s.lower() != "none" else "-"

    df_display = pd.DataFrame(
        {col: [_fmt_cell(col, v) for v in df_merged[col]] for col in df_merged.columns}
    )

    st.dataframe(df_display, use_container_width=True, hide_index=True)

    # Top 10 Holdings
    st.subheader("Top 10 holdings")
    df_top_10 = (
        df_pos_w.groupby("Ticker", as_index=False)["weight"]
        .sum()
        .sort_values("weight", ascending=False)
        .head(10)
    )
    df_top_10_display = pd.DataFrame(
        {col: [_fmt_cell(col, v) for v in df_top_10[col]] for col in df_top_10.columns}
    )
    st.dataframe(df_top_10_display, use_container_width=True, hide_index=True)

    # PE Buckets
    st.subheader("Portfolio weight by P/E bucket")
    pe_bins = [-np.inf, 10, 15, 25, 35, 50, np.inf]
    pe_labels = ["<10", "10-15", "15-25", "25-35", "35-50", ">50"]

    try:
        pe_fig = make_weight_by_metric_bucket_bar(
            df_analysis=df_merged,
            df_positions=df_positions,
            weights=weights,
            metric_col="PE_RATIO",
            title="Portfolio Weight by PE Bucket",
            bins=pe_bins,
            labels=pe_labels
        )
        st.plotly_chart(pe_fig, use_container_width=True, key="analysis_pe_bucket")
    except Exception as e:
        st.warning(f"Could not display PE chart: {str(e)}")

    # IVOL Buckets
    st.subheader("Portfolio weight by 3M implied vol bucket")
    iv_bins = [-np.inf, 10, 20, 30, 40, 60, np.inf]
    iv_labels = ["<10", "10-20", "20-30", "30-40", "40-60", ">60"]

    try:
        iv_fig = make_weight_by_metric_bucket_bar(
            df_analysis=df_merged,
            df_positions=df_positions,
            weights=weights,
            metric_col="3MTH_IMPVOL_100.0%MNY_DF",
            title="Portfolio Weight by 3M Implied Vol Bucket (100% Mny)",
            bins=iv_bins,
            labels=iv_labels
        )
        st.plotly_chart(iv_fig, use_container_width=True, key="analysis_iv_bucket")
    except Exception as e:
        st.warning(f"Could not display IVOL chart: {str(e)}")

    # GICS Sector Weights
    st.subheader("Portfolio weights by GICS sub-industry")
    try:
        df_merge = pd.merge(df_pos_w, df_merged[['Ticker', 'GICS_SECTOR_NAME']], on='Ticker', how='left')
        df_merge['GICS_SECTOR_NAME'] = df_merge['GICS_SECTOR_NAME'].fillna('Unknown')
        df_group = (
            df_merge.groupby('GICS_SECTOR_NAME', as_index=False)['weight']
            .sum()
            .sort_values('weight', ascending=False)
        )

        sector_fig = go.Figure(
            data=[go.Bar(x=df_group['GICS_SECTOR_NAME'], y=df_group['weight'], marker_color='#F54927')]
        )
        sector_fig.update_layout(
            title='Total Weight by GICS Sub-Industry',
            xaxis_title='GICS Sub-Industry',
            yaxis_title='Portfolio Weight',
            yaxis_tickformat='.0%',
            margin=dict(l=40, r=20, t=60, b=120),
            height=500
        )
        st.plotly_chart(sector_fig, use_container_width=True, key="analysis_sector")
    except Exception as e:
        st.warning(f"Could not display sector chart: {str(e)}")

    # Industry Group Weights
    st.subheader("Portfolio weights by industry group")
    try:
        df_merge_ig = pd.merge(df_pos_w, df_merged[['Ticker', 'GICS_INDUSTRY_GROUP_NAME']], on='Ticker', how='left')
        df_merge_ig['GICS_INDUSTRY_GROUP_NAME'] = df_merge_ig['GICS_INDUSTRY_GROUP_NAME'].fillna('Unknown')
        df_group_ig = (
            df_merge_ig.groupby('GICS_INDUSTRY_GROUP_NAME', as_index=False)['weight']
            .sum()
            .sort_values('weight', ascending=False)
        )

        GICS_INDUSTRY_GROUP_NAME_fig = go.Figure(
            data=[go.Bar(x=df_group_ig['GICS_INDUSTRY_GROUP_NAME'], y=df_group_ig['weight'], marker_color='#F54927')]
        )
        GICS_INDUSTRY_GROUP_NAME_fig.update_layout(
            title='Total Weight by Industry Group',
            xaxis_title='Industry Group',
            yaxis_title='Portfolio Weight',
            yaxis_tickformat='.0%',
            margin=dict(l=40, r=20, t=60, b=120),
            height=500
        )
        st.plotly_chart(GICS_INDUSTRY_GROUP_NAME_fig, use_container_width=True, key="analysis_GICS_INDUSTRY_GROUP_NAME")
    except Exception as e:
        st.warning(f"Could not display industry group chart: {str(e)}")


def tab_portfolio_analysis():
    """Portfolio Analysis Tab"""
    st.header("Portfolio analysis")

    data_key = "portfolio_analysis_data"
    status_key = "portfolio_analysis_last_status"

    if data_key not in st.session_state:
        st.session_state[data_key] = None
    if status_key not in st.session_state:
        st.session_state[status_key] = None
    if "lookthrough_enabled" not in st.session_state:
        st.session_state.lookthrough_enabled = False

    col1, col2 = st.columns([1, 2])

    with col1:
        run_analysis = st.button(
            "Load portfolio analysis",
            use_container_width=True,
            key="portfolio_analysis_load_button",
        )

    with col2:
        st.checkbox(
            "Enable look-through",
            value=st.session_state.get("lookthrough_enabled", False),
            key="lookthrough_enabled",
        )

    if run_analysis:
        try:
            with st.spinner("Loading portfolio analysis and rendering charts..."):
                fresh_data, status, message = load_portfolio_analysis_data()

                if status != "success":
                    st.session_state[data_key] = None
                    st.session_state[status_key] = status
                    if status in {"no_tickers", "no_trades"}:
                        st.warning(message)
                    else:
                        st.error(message)
                    return

                # Store a deep copy in this tab's own namespace.
                st.session_state[data_key] = copy.deepcopy(fresh_data)
                st.session_state[status_key] = "success"

                # Keep the spinner alive until all tables and figures have been built/rendered.
                render_portfolio_analysis_results(fresh_data)

            st.success("Portfolio analysis and charts loaded successfully!")
            return

        except Exception as e:
            st.session_state[data_key] = None
            st.session_state[status_key] = "error"
            st.error(f"Error loading analysis: {str(e)}")
            import traceback
            with st.expander("Show details"):
                st.text(traceback.format_exc())
            return

    data = st.session_state.get(data_key)

    if data is None:
        st.info("Click the button above to load portfolio analysis.")
        return

    render_portfolio_analysis_results(data)



def _derive_position_weights(df_positions: pd.DataFrame) -> pd.Series:
    """
    Derive position weights from the same fields used elsewhere in the app.

    Preference:
    1) Market value in CHF
    2) % of net assets
    3) Equal weight fallback
    """
    df_positions = df_positions.copy()

    if "Market value in CHF" in df_positions.columns:
        mv = pd.to_numeric(df_positions["Market value in CHF"], errors="coerce")
        total_mv = mv.sum()

        if pd.notna(total_mv) and total_mv != 0:
            return mv / total_mv

    if "% of net assets" in df_positions.columns:
        pct = (
            df_positions["% of net assets"]
            .astype(str)
            .str.replace("%", "", regex=False)
        )
        pct = pd.to_numeric(pct, errors="coerce") / 100.0
        total_pct = pct.sum()

        if pd.notna(total_pct) and total_pct != 0:
            return pct / total_pct

    if len(df_positions) == 0:
        return pd.Series(dtype=float)

    return pd.Series(
        np.repeat(1.0 / len(df_positions), len(df_positions)),
        index=df_positions.index,
    )


def load_attribution_data(lookthrough_enabled=False):
    """
    Load portfolio positions from the same CSV source as the rest of the app,
    retrieve 1D / 2D / 5D performance directly from Bloomberg reference fields,
    and calculate simple weighted contribution.
    """
    df_current, df_positions, has_new_trades, status, message = _load_current_and_proposed_positions(lookthrough_enabled)
    if status == "no_positions":
        return None, status, message

    analysis_scope = "proposed" if has_new_trades else "current"
    if not has_new_trades:
        df_positions = df_current

    if df_positions is None or df_positions.empty:
        return None, "no_positions", "No portfolio positions found"

    df_positions = df_positions.copy()

    if "Ticker" not in df_positions.columns:
        return None, "no_ticker", "No Ticker column found in portfolio positions."

    df_positions["Ticker"] = (
        df_positions["Ticker"]
        .astype(str)
        .str.strip()
        .replace({"": np.nan, "?": np.nan, "nan": np.nan, "None": np.nan})
    )

    df_positions = df_positions.dropna(subset=["Ticker"]).copy()

    if df_positions.empty:
        return None, "no_tickers", "No valid tickers found in portfolio positions."

    unique_ids = (
        df_positions["Ticker"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )

    valid_tickers = filter_valid_securities(unique_ids)

    if not valid_tickers:
        return None, "no_valid_tickers", "No valid securities found after filtering."

    # Lightweight Bloomberg ReferenceDataRequest fields.
    # Bloomberg percentage fields usually come back in percent points, e.g. 1.23 = 1.23%.
    bbg_fields = [
        "PX_LAST",
        "CHG_PCT_1D",
        "CHG_PCT_2D",
        "CHG_PCT_5D",
    ]

    try:
        df_bbg = dc.load_reference_fields(tuple(valid_tickers), tuple(bbg_fields)).copy()
    except Exception as e:
        return None, "bbg_error", f"Failed to retrieve Bloomberg attribution fields: {e}"

    if df_bbg is None or df_bbg.empty:
        return None, "no_bbg_data", "No Bloomberg attribution data returned."

    df_bbg = df_bbg.copy()
    df_bbg["Ticker"] = df_bbg["Ticker"].astype(str).str.strip()

    rename_map = {
        "PX_LAST": "Last Price",
        "CHG_PCT_1D": "Perf_1D",
        "CHG_PCT_2D": "Perf_2D",
        "CHG_PCT_5D": "Perf_5D",
    }

    df_bbg.rename(columns=rename_map, inplace=True)

    for col in ["Perf_1D", "Perf_2D", "Perf_5D"]:
        if col in df_bbg.columns:
            df_bbg[col] = pd.to_numeric(df_bbg[col], errors="coerce") / 100.0

    if "Last Price" in df_bbg.columns:
        df_bbg["Last Price"] = pd.to_numeric(df_bbg["Last Price"], errors="coerce")

    df_attr = df_positions.merge(df_bbg, on="Ticker", how="left")

    weights = _derive_position_weights(df_attr)
    df_attr["Weight"] = weights.values

    for h in [1, 2, 5]:
        perf_col = f"Perf_{h}D"
        contrib_col = f"Contribution_{h}D"

        if perf_col in df_attr.columns:
            df_attr[contrib_col] = df_attr["Weight"] * df_attr[perf_col]
        else:
            df_attr[contrib_col] = np.nan

    portfolio_summary = {
        "Portfolio Perf 1D": df_attr["Contribution_1D"].sum(skipna=True),
        "Portfolio Perf 2D": df_attr["Contribution_2D"].sum(skipna=True),
        "Portfolio Perf 5D": df_attr["Contribution_5D"].sum(skipna=True),
    }

    data = {
        "df_attribution": df_attr,
        "portfolio_summary": portfolio_summary,
        "lookthrough_enabled": lookthrough_enabled,
        "bbg_fields": bbg_fields,
        "analysis_scope": analysis_scope,
    }

    return data, "success", None


def render_attribution_results(data):
    """Render Attribution tab results."""
    df_attr = data["df_attribution"].copy()
    summary = data["portfolio_summary"]

    if data.get("analysis_scope") == "current":
        st.caption("No trades entered. Showing current portfolio attribution only.")

    # Show readable names for cash containers (IBAN rows).
    if "Ticker" in df_attr.columns:
        pos_ccy = (
            df_attr["Position currency"]
            if "Position currency" in df_attr.columns
            else pd.Series(index=df_attr.index, dtype=object)
        )
        df_attr["Ticker"] = [
            map_cash_container_ticker(t, c)
            for t, c in zip(df_attr["Ticker"], pos_ccy)
        ]

    st.subheader("Portfolio performance summary")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("1D Portfolio Perf", f"{summary.get('Portfolio Perf 1D', np.nan):.2%}", border=True)
    with col2:
        st.metric("2D Portfolio Perf", f"{summary.get('Portfolio Perf 2D', np.nan):.2%}", border=True)
    with col3:
        st.metric("5D Portfolio Perf", f"{summary.get('Portfolio Perf 5D', np.nan):.2%}", border=True)

    st.caption(
        "Performance is retrieved directly from Bloomberg reference fields: "
        f"{', '.join(data.get('bbg_fields', []))}."
    )

    st.subheader("Position attribution")

    # Curated display columns only. All raw CSV fields (e.g. "Asset class",
    # "Description", "Position currency", exchange rates, "Total change", ...)
    # are dropped; only the columns below are shown.
    display_cols = [
        "Ticker",
        "Quantity",
        "Market value in CHF",
        "% of net assets",
        "Weight",
        "Last Price",
        "Perf_1D",
        "Perf_2D",
        "Perf_5D",
        "Contribution_1D",
        "Contribution_2D",
        "Contribution_5D",
    ]

    df_display = df_attr[[c for c in display_cols if c in df_attr.columns]].copy()

    # Coerce numeric-like columns so they format cleanly.
    for c in ["Quantity", "Market value in CHF", "Last Price"]:
        if c in df_display.columns:
            df_display[c] = pd.to_numeric(df_display[c], errors="coerce")

    # "% of net assets" comes from the CSV as a string like "0.96%".
    if "% of net assets" in df_display.columns:
        df_display["% of net assets"] = pd.to_numeric(
            df_display["% of net assets"].astype(str).str.replace("%", "", regex=False).str.strip(),
            errors="coerce",
        )

    # Quantity: 3 decimals when look-through is enabled (fractional
    # constituents), integer otherwise.
    lookthrough_enabled = bool(data.get("lookthrough_enabled", False))
    quantity_fmt = "{:.3f}" if lookthrough_enabled else "{:.0f}"

    format_dict = {
        "Quantity": quantity_fmt,
        "Market value in CHF": "{:.1f}",
        "% of net assets": "{:.1f}%",
        "Weight": "{:.2%}",
        "Last Price": "{:.3f}",
        "Perf_1D": "{:.2%}",
        "Perf_2D": "{:.2%}",
        "Perf_5D": "{:.2%}",
        "Contribution_1D": "{:.2%}",
        "Contribution_2D": "{:.2%}",
        "Contribution_5D": "{:.2%}",
    }
    format_dict = {k: v for k, v in format_dict.items() if k in df_display.columns}

    st.dataframe(
        df_display.style.format(format_dict, na_rep=""),
        use_container_width=True,
        hide_index=True,
    )

    for h in [1, 2, 5]:
        contrib_col = f"Contribution_{h}D"

        if contrib_col not in df_attr.columns:
            continue

        df_chart = df_attr[["Ticker", contrib_col]].copy()
        df_chart[contrib_col] = pd.to_numeric(df_chart[contrib_col], errors="coerce")
        df_chart = df_chart.dropna(subset=[contrib_col])
        df_chart = df_chart.sort_values(contrib_col, ascending=True)

        if df_chart.empty:
            continue

        fig = go.Figure(
            data=[
                go.Bar(
                    x=df_chart[contrib_col],
                    y=df_chart["Ticker"],
                    orientation="h",
                    marker_color=np.where(
                        df_chart[contrib_col] < 0,
                        "red",
                        "green",
                    ),
                )
            ]
        )

        fig.update_layout(
            title=f"{h}D Performance Contribution by Position",
            xaxis_title="Contribution",
            yaxis_title="Ticker",
            xaxis_tickformat=".2%",
            height=max(500, min(1200, 25 * len(df_chart))),
            margin=dict(l=140, r=40, t=70, b=50),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"attribution_contribution_{h}d",
            config={"displayModeBar": False, "responsive": True},
        )


def tab_attribution():
    """Attribution Tab"""
    st.header("Attribution")

    data_key = "attribution_data"
    status_key = "attribution_last_status"

    if data_key not in st.session_state:
        st.session_state[data_key] = None
    if status_key not in st.session_state:
        st.session_state[status_key] = None

    col1, col2 = st.columns([1, 2])

    with col1:
        run_attribution = st.button(
            "Load Attribution",
            use_container_width=True,
            key="attribution_load_button",
        )

    with col2:
        attribution_lookthrough = st.checkbox(
            "Enable look-through",
            value=st.session_state.get("lookthrough_enabled", False),
            key="attribution_lookthrough_enabled",
        )

    if run_attribution:
        try:
            with st.spinner("Loading portfolio positions and retrieving Bloomberg attribution fields..."):
                fresh_data, status, message = load_attribution_data(
                    lookthrough_enabled=attribution_lookthrough
                )

                if status != "success":
                    st.session_state[data_key] = None
                    st.session_state[status_key] = status
                    st.error(message)
                    return

                st.session_state[data_key] = copy.deepcopy(fresh_data)
                st.session_state[status_key] = "success"
                render_attribution_results(fresh_data)

            st.success("Attribution loaded successfully.")
            return

        except Exception as e:
            st.session_state[data_key] = None
            st.session_state[status_key] = "error"
            st.error(f"Error loading attribution: {str(e)}")

            import traceback
            with st.expander("Show details"):
                st.text(traceback.format_exc())

            return

    data = st.session_state.get(data_key)

    if data is None:
        st.info("Click the button above to load attribution.")
        return

    render_attribution_results(data)


def _format_scenario_table(df_result: pd.DataFrame, factor_cols: list):
    """Return a display-ready styled copy of a scenario result frame."""
    if df_result is None or df_result.empty:
        return pd.DataFrame()

    df = df_result.copy()

    rename = {sc.BETA_PREFIX + f: f"β {f}" for f in factor_cols}
    df = df.rename(columns=rename)

    fmt = {
        "position_value": "{:,.0f}",
        "scenario_value": "{:,.0f}",
        "pnl": "{:,.0f}",
        "scenario_return": "{:.2%}",
        "pnl_contribution": "{:.2%}",
        "r2": "{:.2f}",
        "n_obs": "{:.0f}",
    }
    for f in factor_cols:
        fmt[f"β {f}"] = "{:.2f}"
    fmt = {k: v for k, v in fmt.items() if k in df.columns}

    return df.style.format(fmt, na_rep="-")


def render_scenario_results(data):
    """Render scenario analysis results for existing vs proposed portfolios."""
    existing = data["existing"]
    proposed = data.get("proposed")
    factors = data["factors"]
    shocks = data["shocks"]
    beta_frame = data["beta_frame"]
    has_new_trades = bool(data.get("has_new_trades", True))

    exist_sum = existing["summary"]
    prop_sum = proposed["summary"] if proposed is not None else None

    st.subheader("Scenario summary")
    st.caption(
        "Applied shocks — "
        + ", ".join(f"{f}: {s:+.1%}" for f, s in shocks.items())
    )

    if has_new_trades and prop_sum is not None:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Existing P&L", f"{exist_sum['total_pnl']:,.0f}", border=True)
        with col2:
            st.metric(
                "Existing Return",
                f"{exist_sum['scenario_return']:.2%}"
                if pd.notna(exist_sum["scenario_return"]) else "N/A", border=True
            )
        with col3:
            st.metric(
                "Proposed P&L",
                f"{prop_sum['total_pnl']:,.0f}",
                delta=f"{prop_sum['total_pnl'] - exist_sum['total_pnl']:,.0f}", border=True
            )
        with col4:
            st.metric(
                "Proposed Return",
                f"{prop_sum['scenario_return']:.2%}"
                if pd.notna(prop_sum["scenario_return"]) else "N/A", border=True
            )

        st.subheader("Existing vs proposed")
        comparison = pd.DataFrame(
            {
                "Metric": ["Portfolio value", "Scenario value", "Scenario P&L", "Scenario return"],
                "Existing": [
                    f"{exist_sum['total_value']:,.0f}",
                    f"{exist_sum['total_value'] + exist_sum['total_pnl']:,.0f}",
                    f"{exist_sum['total_pnl']:,.0f}",
                    f"{exist_sum['scenario_return']:.2%}" if pd.notna(exist_sum["scenario_return"]) else "N/A",
                ],
                "Proposed": [
                    f"{prop_sum['total_value']:,.0f}",
                    f"{prop_sum['total_value'] + prop_sum['total_pnl']:,.0f}",
                    f"{prop_sum['total_pnl']:,.0f}",
                    f"{prop_sum['scenario_return']:.2%}" if pd.notna(prop_sum["scenario_return"]) else "N/A",
                ],
            }
        )
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    else:
        st.caption("No trades entered. Showing current portfolio scenario analysis only.")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Current P&L", f"{exist_sum['total_pnl']:,.0f}", border=True)
        with col2:
            st.metric(
                "Current Return",
                f"{exist_sum['scenario_return']:.2%}"
                if pd.notna(exist_sum["scenario_return"]) else "N/A", border=True
            )

    # Position-level P&L tables.
    st.subheader("Position-level scenario P&L")
    if has_new_trades and proposed is not None:
        view = st.segmented_control(
            "Portfolio",
            ["Existing", "Proposed"],
            default="Existing",
            required=True,
            key="scenario_position_view",
        )
        result_df = existing["result"] if view == "Existing" else proposed["result"]
    else:
        view = "Current"
        result_df = existing["result"]

    if result_df is None or result_df.empty:
        st.info("No positions to display for this portfolio.")
    else:
        st.dataframe(
            _format_scenario_table(result_df, factors),
            use_container_width=True,
            hide_index=True,
        )

        # Largest positive / negative contributors.
        st.subheader("Largest contributors")
        contrib = result_df[["security", "pnl", "pnl_contribution"]].copy()
        contrib = contrib.dropna(subset=["pnl"])

        col_pos, col_neg = st.columns(2)
        with col_pos:
            st.markdown("**Top positive**")
            top_pos = contrib.sort_values("pnl", ascending=False).head(5)
            st.dataframe(
                top_pos.style.format({"pnl": "{:,.0f}", "pnl_contribution": "{:.2%}"}, na_rep="-"),
                use_container_width=True,
                hide_index=True,
            )
        with col_neg:
            st.markdown("**Top negative**")
            top_neg = contrib.sort_values("pnl", ascending=True).head(5)
            st.dataframe(
                top_neg.style.format({"pnl": "{:,.0f}", "pnl_contribution": "{:.2%}"}, na_rep="-"),
                use_container_width=True,
                hide_index=True,
            )

        # Contribution bar chart.
        df_chart = contrib.sort_values("pnl", ascending=True)
        fig = go.Figure(
            data=[
                go.Bar(
                    x=df_chart["pnl"],
                    y=df_chart["security"],
                    orientation="h",
                    marker_color=np.where(df_chart["pnl"] < 0, "red", "green"),
                )
            ]
        )
        fig.update_layout(
            title=f"{view} — Scenario P&L by Position",
            xaxis_title="P&L",
            yaxis_title="Security",
            height=max(400, min(1200, 25 * len(df_chart))),
            margin=dict(l=140, r=40, t=70, b=50),
        )
        st.plotly_chart(
            fig,
            use_container_width=True,
            key="scenario_pnl_chart",
            config={"displayModeBar": False, "responsive": True},
        )

    # Optional beta / exposure table.
    with st.expander("Factor betas / exposures"):
        if beta_frame is None or beta_frame.empty:
            st.info("No beta estimates available.")
        else:
            rename = {sc.BETA_PREFIX + f: f"β {f}" for f in factors}
            beta_display = beta_frame.rename(columns=rename)
            fmt = {"r2": "{:.2f}", "intercept": "{:.4f}", "n_obs": "{:.0f}"}
            for f in factors:
                fmt[f"β {f}"] = "{:.2f}"
            fmt = {k: v for k, v in fmt.items() if k in beta_display.columns}
            st.dataframe(
                beta_display.style.format(fmt, na_rep="-"),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Method legend — direct: security is itself a factor; "
                "multivariate: full OLS on all factors; single_factor: univariate "
                "beta on the most correlated factor; no_data: insufficient history "
                "(zero scenario impact)."
            )


def tab_scenario():
    """Scenario Analysis Tab (SQLite factor-shock stress test)."""
    st.header("Scenario analysis")

    data_key = "scenario_data"
    status_key = "scenario_last_status"

    if data_key not in st.session_state:
        st.session_state[data_key] = None
    if status_key not in st.session_state:
        st.session_state[status_key] = None

    available = dc.scenario_securities()
    if not available:
        st.warning("No historical price series are stored in the database yet.")
        return

    # Load current and trade-adjusted (proposed) positions from shared source.
    lookthrough_enabled = st.checkbox(
        "Enable look-through",
        value=st.session_state.get("lookthrough_enabled", False),
        key="scenario_lookthrough_enabled",
    )

    try:
        df_positions_current, df_positions_proposed, has_new_trades, status, message = _load_current_and_proposed_positions(lookthrough_enabled)
    except Exception as e:
        st.error(f"Could not load portfolio positions: {e}")
        return

    if status == "no_positions":
        st.error(message)
        return

    if df_positions_current is None:
        st.error("No portfolio positions found")
        return

    existing_positions = sc.positions_from_dataframe(df_positions_current)
    proposed_positions_seed = sc.positions_from_dataframe(df_positions_proposed) if has_new_trades and df_positions_proposed is not None else pd.DataFrame()

    if existing_positions.empty:
        st.warning("No positions with usable market values were found.")
        return

    st.subheader("Risk factors")
    factors = st.multiselect(
        "Select one or more securities from the database as risk factors",
        options=available,
        key="scenario_factor_select",
    )

    shocks = {}
    if factors:
        st.markdown("**Factor shocks (%)**")
        shock_cols = st.columns(min(len(factors), 4))
        for i, factor in enumerate(factors):
            with shock_cols[i % len(shock_cols)]:
                shocks[factor] = st.number_input(
                    factor,
                    value=0.0,
                    step=1.0,
                    format="%.2f",
                    key=f"scenario_shock_{factor}",
                ) / 100.0

    st.subheader("Calibration window")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input(
            "Start Date",
            value=runtime.now() - timedelta(days=365),
            key="scenario_start_date",
        )
    with col2:
        end_date = st.date_input(
            "End Date",
            value=runtime.now(),
            key="scenario_end_date",
        )

    proposed_input = None
    if has_new_trades:
        st.subheader("Proposed portfolio")
        st.caption(
            "Defaults to the Trading-adjusted proposed portfolio. Edit position values (or "
            "add/remove rows) to define the proposed portfolio."
        )
        proposed_input = st.data_editor(
            proposed_positions_seed,
            use_container_width=True,
            num_rows="dynamic",
            hide_index=True,
            key="scenario_proposed_editor",
        )
    else:
        st.caption("No trades entered. Running scenario on the current portfolio only.")

    run = st.button(
        "Run Scenario",
        use_container_width=True,
        key="scenario_run_button",
    )

    if run:
        if not factors:
            st.warning("Select at least one risk factor.")
            return

        try:
            with st.spinner("Fitting factor betas and applying shocks..."):
                proposed_positions = sc.positions_from_dataframe(
                    proposed_input if proposed_input is not None else existing_positions,
                    security_col="security",
                    value_col="position_value",
                )

                universe = sorted(
                    set(existing_positions["security"]).union(
                        proposed_positions["security"]
                    )
                )

                latest_obs = dc.scenario_latest_observation()
                beta_frame = dc.load_scenario_betas(
                    tuple(universe),
                    tuple(factors),
                    str(start_date),
                    str(end_date),
                    latest_obs,
                )

                existing_res = sc.apply_shocks(beta_frame, existing_positions, shocks)
                proposed_res = sc.apply_shocks(beta_frame, proposed_positions, shocks) if has_new_trades else None

                fresh = {
                    "existing": existing_res,
                    "proposed": proposed_res,
                    "beta_frame": beta_frame,
                    "factors": list(factors),
                    "shocks": dict(shocks),
                    "has_new_trades": has_new_trades,
                }

                st.session_state[data_key] = copy.deepcopy(fresh)
                st.session_state[status_key] = "success"
                render_scenario_results(fresh)

            st.success("Scenario computed.")
            return

        except Exception as e:
            st.session_state[data_key] = None
            st.session_state[status_key] = "error"
            st.error(f"Error running scenario: {e}")
            import traceback
            with st.expander("Show details"):
                st.text(traceback.format_exc())
            return

    data = st.session_state.get(data_key)
    if data is None:
        st.info("Configure factors and shocks, then click Run Scenario.")
        return

    render_scenario_results(data)


def tab_put_spread_overlay():
    from helpers.put_spread_overlay.ui import render_overlay_tab

    render_overlay_tab()


# Main app layout
def _page(func, title: str, url_path: str, default: bool = False, needs_portfolios: bool = True):
    def run():
        if needs_portfolios:
            func(_selected_portfolios())
        else:
            func()
    run.__name__ = f"page_{url_path.replace('-', '_')}"
    return st.Page(run, title=title, url_path=url_path, default=default)


def tab_analytics():
    st.caption("Choose the evidence to investigate; market data is loaded only on request.")
    sections = (
        "Risk & signals", "Vol dashboard", "Portfolio analysis", "Attribution",
        "Scenario analysis", "Put spread overlay", "Overlay book",
    )
    request = st.session_state.pop("analytics_section_request", None)
    if request in sections:
        st.session_state.analytics_section = request
    section = st.selectbox("Analytics section", sections, key="analytics_section")
    portfolios = _selected_portfolios()
    if not portfolios and section != "Put spread overlay":
        watchlist_access = section in ("Risk & signals", "Vol dashboard") and bool(
            st.session_state.eq_params.get("portfolio.watchlist")
        )
        if not watchlist_access:
            st.info("Select at least one portfolio to use this section."
                    + (" Alternatively, add a watchlist in Parameters." if section in
                       ("Risk & signals", "Vol dashboard") else ""))
            return
    if section == "Risk & signals":
        eqt.tab_risk(portfolios)
    elif section == "Vol dashboard":
        eqt.tab_vol_dashboard(portfolios)
    elif section == "Portfolio analysis":
        tab_portfolio_analysis()
    elif section == "Attribution":
        tab_attribution()
    elif section == "Scenario analysis":
        tab_scenario()
    elif section == "Put spread overlay":
        tab_put_spread_overlay()
    else:
        st.caption("Inspect held derivatives and their incremental exposure; use Put spread overlay for prospective analysis.")
        eqt.tab_overlays(portfolios)


def tab_report(portfolios):
    from helpers.reporting.view import render_report

    render_report(portfolios, _pre_trade_signature, _build_proposed_positions)


analytics_page = _page(tab_analytics, "Analytics", "analytics", needs_portfolios=False)
trading_page = _page(tab_trading_workflow, "Trading", "trading", needs_portfolios=False)
pages = {
    "": [
        _page(lambda p: eqt.tab_daily_dashboard(p, analytics_page),
              "Opportunities", "opportunities", default=True),
        trading_page,
        analytics_page,
        *([_page(tab_report, "Report", "report")] if ph.list_portfolio_files() else []),
        _page(eqt.tab_decision_log, "Decision log", "decisions", needs_portfolios=False),
        _page(workspace_ui.render, "Data", "data", needs_portfolios=False),
        _page(eqt.tab_parameters, "Parameters", "parameters", needs_portfolios=False),
    ],
}
page = st.navigation(pages, position="top")

allow_empty = page.url_path in (
    "", "opportunities", "trading", "analytics", "report", "decisions", "data", "parameters",
)
has_selection, status_slot = render_header(allow_empty)
if not has_selection and not allow_empty:
    render_status(status_slot)
    st.stop()

try:
    page.run()
    if st.session_state.pop("eq_trading_handoff_requested", False):
        st.switch_page(trading_page)
finally:
    render_status(status_slot)
