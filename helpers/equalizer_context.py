"""Glue between data, analytics, the share engine and the implementation layer.

* ``load_market`` - the only Bloomberg step (snapshot + stored histories).
* ``analyse``     - pure: holdings, CHF returns, covariance, betas, clusters,
                    signals and the vol table for the current parameters.
* ``recommend``   - pure: targets/trades from the share engine + alternatives.
* ``build_package`` - selected share trades and alternatives combined into the
                    inputs for guardrails and stress.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import alternatives as alt_mod
from . import market_data as md_mod
from . import overlays as ov
from . import params as P
from . import recommendations as rec
from . import risk as rk, runtime
from . import signals as sig
from . import vol as vol_mod

# Parameters that change *which* data must be loaded from Bloomberg.
DATA_PARAM_KEYS = ("portfolio.watchlist", "risk.benchmark", "risk.factors", "risk.lookback_weeks",
                   "vol.history_years", "signals.valuation_years")


def _is_structured(category) -> bool:
    return rec._cat_kind(category) == "Structured"


def market_universe(positions: pd.DataFrame, values: dict, overlay_df: pd.DataFrame | None = None):
    """(tickers, extra price-only tickers, snapshot-only tickers)."""
    held = [str(t).strip() for t in positions.get("Ticker", pd.Series(dtype=object)).dropna() if str(t).strip()]
    notes = [str(r["Ticker"]).strip() for _, r in positions.iterrows() if _is_structured(r.get("Category"))]
    watch = [str(t).strip() for t in P.get(values, "portfolio.watchlist")]
    under = []
    if overlay_df is not None and not overlay_df.empty:
        under = [str(t).strip() for t in ov.clean(overlay_df)["Underlying"]]
    tickers = list(dict.fromkeys(t for t in held + watch + under if t))
    extra = [str(P.get(values, "risk.benchmark")).strip()] + P.parse_text_list(P.get(values, "risk.factors"))
    extra = [t for t in dict.fromkeys(extra) if t and t not in tickers]
    return tickers, extra, notes


def history_start(values: dict, today=None) -> pd.Timestamp:
    today = pd.Timestamp(today or runtime.today(normalize=False)).normalize()
    years = max(3.0, float(P.get(values, "vol.history_years")), float(P.get(values, "signals.valuation_years")),
                float(P.get(values, "risk.lookback_weeks")) / 52.0)
    return today - pd.DateOffset(days=int(years * 365.25) + 31)


def data_signature(positions: pd.DataFrame, values: dict, overlay_df: pd.DataFrame | None = None) -> str:
    tickers, extra, _ = market_universe(positions, values, overlay_df)
    return json.dumps({"tickers": sorted(tickers), "extra": sorted(extra),
                       "start": history_start(values).strftime("%Y-%m-%d")})


def load_market(positions: pd.DataFrame, values: dict, overlay_df=None, session=None, today=None,
                db_path=None, *, refresh_peers=False) -> md_mod.MarketData:
    today = pd.Timestamp(today or runtime.today(normalize=False)).normalize()
    tickers, extra, notes = market_universe(positions, values, overlay_df)
    stocks = list(dict.fromkeys(str(r["Ticker"]).strip() for _, r in positions.iterrows()
                                if rec._cat_kind(r.get("Category")) == "Equity" and pd.notna(r["Ticker"])
                                and str(r["Ticker"]).strip()))
    return md_mod.load_market_data(tickers, extra, history_start(values, today), today, session=session,
                                   db_path=db_path, snapshot_only=notes, peer_tickers=stocks,
                                   refresh_peers=refresh_peers)


def _currency_maps(h: pd.DataFrame, md: md_mod.MarketData):
    ccy = h["Currency"].to_dict()
    mult = h["Px multiplier"].to_dict()
    for t in md.snapshot.index:
        if t not in ccy:
            c, m = md_mod.currency_info(md.snapshot.at[t, "CRNCY"]) if "CRNCY" in md.snapshot.columns else ("", 1.0)
            ccy[t], mult[t] = (c or "CHF"), m
    return ccy, mult


def analyse(md: md_mod.MarketData, positions: pd.DataFrame, values: dict, positions_lt: pd.DataFrame | None = None,
            overlay_df: pd.DataFrame | None = None, today=None) -> dict:
    values = P.normalize(values)
    under = []
    if overlay_df is not None and not overlay_df.empty:
        under = list(ov.clean(overlay_df)["Underlying"])
    h = rec.build_holdings(positions, md, values, extra_tickers=under)
    ccy, mult = _currency_maps(h, md)
    chf = md_mod.chf_price_panel(md, ccy, mult)
    rets = rk.weekly_returns(chf, int(P.get(values, "risk.lookback_weeks")))
    universe = [t for t in h.index if h.at[t, "Kind"] != "Structured"]
    cov = rk.covariance(rets, universe)
    bench = str(P.get(values, "risk.benchmark")).strip()
    betas = rk.beta_to(rets, bench).reindex(h.index) if not rets.empty else pd.Series(np.nan, index=h.index)
    factors = P.parse_text_list(P.get(values, "risk.factors"))
    fbetas = rk.factor_betas(rets, universe, [bench] + [f for f in factors if f != bench]) if not rets.empty else pd.DataFrame()
    clusters = rk.correlation_clusters(rets, universe, float(P.get(values, "risk.cluster_corr"))) if not rets.empty \
        else pd.Series(dtype=int)
    signals = sig.signal_table(md, universe, values, today)
    vt = vol_mod.vol_table(md, universe, values, today)
    sleeve = rec.sleeve_value(h, values)
    overlap = rk.etf_overlap(positions, positions_lt, sleeve) if positions_lt is not None else pd.DataFrame()
    return {"md": md, "holdings": h, "chf_prices": chf, "returns": rets, "cov": cov, "betas": betas,
            "factor_betas": fbetas, "clusters": clusters, "signals": signals, "vol": vt, "overlap": overlap,
            "sleeve": sleeve, "values": values}


def recommend(ctx: dict, values: dict | None = None) -> dict:
    values = P.normalize(values if values is not None else ctx["values"])
    h = ctx["holdings"]
    scores = ctx["signals"]["Score"] if "Score" in ctx["signals"] else pd.Series(dtype=float)
    eng = rec.run_engine(h, scores, ctx["cov"], ctx["betas"], ctx["clusters"], values)
    eng["alternatives"] = alt_mod.build_alternatives(eng["trades"], h, ctx["md"], ctx["vol"], values)
    return eng


def build_package(h: pd.DataFrame, trades: pd.DataFrame, selected_ranks, alternatives: list, selected_alt_ids,
                  overlay_items: list | None = None) -> dict:
    """Combine selected share trades and alternatives.

    An alternative attached to a share trade (``Linked to == 'trade'``) replaces
    that share trade; hold replacements/overwrites come on top of it.
    """
    selected_ranks = {int(r) for r in (list(selected_ranks) if selected_ranks is not None else [])}
    ids = set(list(selected_alt_ids) if selected_alt_ids is not None else [])
    chosen = [a for a in alternatives if a.get("Id") in ids]
    replaced = {(a["Ticker"], a["Intent"]) for a in chosen if a.get("Linked to") == "trade"}
    rows = []
    intents = set()
    if trades is not None and not trades.empty:
        for _, tr in trades.iterrows():
            if int(tr["Rank"]) not in selected_ranks:
                continue
            intents.add(tr["Ticker"])
            if (tr["Ticker"], tr["Intent"]) in replaced:
                continue
            sign = 1 if tr["Action"] == "BUY" else -1
            rows.append({"Ticker": tr["Ticker"], "QtyDelta": sign * int(tr["Quantity"])})
    share_trades = pd.DataFrame(rows, columns=["Ticker", "QtyDelta"])
    qty_after = h["Qty"].astype(float).copy()
    for _, r in share_trades.iterrows():
        qty_after[r["Ticker"]] = qty_after.get(r["Ticker"], 0.0) + r["QtyDelta"]
    for a in chosen:
        a.setdefault("Source", "Alternative")
    items = list(chosen) + list(overlay_items or [])
    return {"share_trades": share_trades, "items": items, "intent_tickers": intents, "qty_after": qty_after,
            "chosen": chosen}
