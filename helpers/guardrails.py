"""Guardrails evaluated on a package: share trades + selected alternatives + overlay book.

Keeps the overlay an implementation tool, not an option book: total equity
delta inside a band, bounded option notional and vega, notes and issuer limits,
per-name overlay share, tenors, cash-secured puts, covered calls, and every
option/note linked to a holding or a recommended share trade.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import options as opt
from . import params as P

OK, WARN, BREACH = "OK", "WARN", "BREACH"


def _row(check, scope, value, limit, status, unit="%"):
    return {"Check": check, "Scope": scope, "Value": value, "Limit": limit, "Unit": unit, "Status": status}


def evaluate(h: pd.DataFrame, share_trades: pd.DataFrame | None, items: list, values: dict,
             intent_tickers: set | None = None) -> pd.DataFrame:
    """``share_trades``: columns Ticker, QtyDelta (signed shares). ``items``: alternatives/overlay dicts."""
    sleeve = float(h["MV CHF"].sum()) + float(P.get(values, "portfolio.cash_available_chf"))
    rows = []
    intent_tickers = set(intent_tickers or ())

    qty_after = h["Qty"].astype(float).copy()
    cash = float(P.get(values, "portfolio.cash_available_chf"))
    cost_bps = float(P.get(values, "exec.commission_bps")) + float(P.get(values, "exec.spread_bps"))
    if share_trades is not None and not share_trades.empty:
        for _, tr in share_trades.iterrows():
            t = tr["Ticker"]
            if t not in h.index or not np.isfinite(h.at[t, "Unit CHF"]):
                rows.append(_row("Price available", t, np.nan, np.nan, WARN, ""))
                continue
            qty_after[t] = qty_after.get(t, 0.0) + float(tr["QtyDelta"])
            notional = float(tr["QtyDelta"]) * float(h.at[t, "Unit CHF"])
            cash -= notional + abs(notional) * cost_bps / 1e4
            intent_tickers.add(t)

    # Options / notes legs.
    overlay_isins = set()
    opt_delta = {}
    gross_opt = 0.0
    vega = 0.0
    short_put_cash = 0.0
    short_calls = {}
    long_calls = {}
    new_notes = 0.0
    issuers = {}
    dte_issues = []
    unlinked = []
    min_dte, max_dte = int(P.get(values, "guard.min_dte")), int(P.get(values, "guard.max_dte"))
    for it in items:
        t = it["Ticker"]
        mkt = it["_mkt"]
        fx = mkt.fx_to_chf
        note = it.get("_note")
        if note and note.get("isin"):
            overlay_isins.add(str(note["isin"]).strip())
        for leg in it["_legs"]:
            if leg.kind == "stock":
                qty_after[t] = qty_after.get(t, 0.0) + leg.side * leg.units
                cash -= leg.side * leg.units * mkt.spot * fx
                continue
            r = opt.leg_risk(leg, mkt)
            opt_delta[t] = opt_delta.get(t, 0.0) + r["delta_units"] * mkt.spot * fx
            vega += r["vega"] * fx
            dte = int(round(leg.T * 365))
            if leg.kind in ("call", "put"):
                gross_opt += abs(leg.units) * mkt.spot * fx
                if it.get("Source") != "Overlay book":
                    cash -= r["value"] * fx  # buying costs cash, selling (negative value) adds
                if leg.side < 0 and leg.kind == "put":
                    short_put_cash += leg.units * leg.strike * fx
                if leg.kind == "call":
                    bucket = short_calls if leg.side < 0 else long_calls
                    bucket[t] = bucket.get(t, 0.0) + leg.units
                if it.get("Source") != "Overlay book" and not (min_dte <= dte <= max_dte):
                    dte_issues.append(f"{t} {dte}d")
            elif leg.kind == "dip_put" and it.get("Source") != "Overlay book":
                new_notes += (note or {}).get("nominal_chf", 0.0)
                cash -= (note or {}).get("nominal_chf", 0.0)
        if note:
            key = str(note.get("issuer") or "Unknown")
            if it.get("Source") != "Overlay book":
                key = "New note (issuer TBD)"
            issuers[key] = issuers.get(key, 0.0) + note.get("nominal_chf", 0.0)
        linked_ok = qty_after.get(t, 0.0) > 0 or t in intent_tickers
        if not linked_ok:
            unlinked.append(t)

    unit = h["Unit CHF"].fillna(0.0)
    structured = h["Kind"] == "Structured"
    # Bank notes whose terms are in the overlay book are measured by their model delta instead.
    modelled = h.index.isin(list(overlay_isins)) | h.get("ISIN", pd.Series(index=h.index, dtype=object)).isin(overlay_isins)
    share_mv = (qty_after.reindex(h.index).fillna(0.0) * unit).where(~structured, h["MV CHF"])
    share_mv = share_mv.where(~(structured & modelled), 0.0)
    for t, v in qty_after.items():
        if t not in share_mv.index:
            share_mv[t] = 0.0
    opt_delta_s = pd.Series(opt_delta, dtype=float).reindex(share_mv.index).fillna(0.0)
    total_delta = float(share_mv.sum() + opt_delta_s.sum())

    dmin, dmax = float(P.get(values, "guard.delta_min_pct")), float(P.get(values, "guard.delta_max_pct"))
    dpct = total_delta / sleeve * 100 if sleeve else np.nan
    rows.append(_row("Equity delta / sleeve", "Portfolio", dpct, f"{dmin:.0f}-{dmax:.0f}",
                     OK if dmin <= dpct <= dmax else BREACH))

    lim = float(P.get(values, "guard.max_option_notional_pct"))
    v = gross_opt / sleeve * 100 if sleeve else np.nan
    rows.append(_row("Gross option notional", "Portfolio", v, lim, OK if v <= lim else BREACH))

    lim = float(P.get(values, "guard.max_vega_pct"))
    v = abs(vega) / sleeve * 100 if sleeve else np.nan
    rows.append(_row("|Vega| per vol pt", "Portfolio", v, lim, OK if v <= lim else BREACH))

    lim = float(P.get(values, "guard.max_notes_pct"))
    existing_notes = float(h.loc[structured, "MV CHF"].sum())
    v = (existing_notes + new_notes) / sleeve * 100 if sleeve else np.nan
    rows.append(_row("Structured notes", "Portfolio", v, lim, OK if v <= lim else BREACH))

    lim = float(P.get(values, "guard.max_issuer_pct"))
    for issuer, mv in h.loc[structured & ~modelled].groupby("Issuer")["MV CHF"].sum().items():
        issuers[str(issuer)] = issuers.get(str(issuer), 0.0) + float(mv)
    for issuer, mv in sorted(issuers.items(), key=lambda kv: -kv[1]):
        v = mv / sleeve * 100 if sleeve else np.nan
        rows.append(_row("Note issuer", issuer, v, lim, OK if v <= lim else BREACH))

    lim = float(P.get(values, "guard.max_name_overlay_pct"))
    for t, od in opt_delta.items():
        sh = float(share_mv.get(t, 0.0))
        denom = abs(sh) + abs(od)
        v = abs(od) / denom * 100 if denom else np.nan
        rows.append(_row("Exposure via options/notes", t, v, lim, OK if v <= lim else BREACH))

    if dte_issues:
        rows.append(_row("Tenor within DTE limits", ", ".join(dte_issues), np.nan, f"{min_dte}-{max_dte}", BREACH, "days"))

    if P.get(values, "guard.short_puts_cash_secured") and short_put_cash > 0:
        rows.append(_row("Short puts cash-secured", "Portfolio", short_put_cash, max(cash, 0.0),
                         OK if short_put_cash <= cash else BREACH, "CHF"))

    if P.get(values, "guard.no_naked_calls"):
        for t, u in short_calls.items():
            cover = max(qty_after.get(t, 0.0), 0.0) + long_calls.get(t, 0.0)
            rows.append(_row("Short calls covered", t, u, cover, OK if u <= cover + 1e-9 else BREACH, "units"))

    if P.get(values, "guard.require_linked_holding") and unlinked:
        rows.append(_row("Linked to holding / trade", ", ".join(sorted(set(unlinked))), np.nan, np.nan, BREACH, ""))

    lim = float(P.get(values, "risk.max_single_name_pct"))
    exposure = share_mv + opt_delta_s
    for t, e in exposure.items():
        if t in h.index and h.at[t, "Kind"] == "Structured":
            continue
        v = e / sleeve * 100 if sleeve else np.nan
        if v > lim:
            rows.append(_row("Single-name weight (delta-adj.)", t, v, lim, BREACH))

    lim = float(P.get(values, "risk.max_sector_pct"))
    sector = h["Sector"].reindex(exposure.index).fillna("Other")
    for s, e in exposure.groupby(sector).sum().items():
        if s in ("Funds / ETFs", "Structured products"):
            continue
        v = e / sleeve * 100 if sleeve else np.nan
        rows.append(_row("Sector weight", s, v, lim, OK if v <= lim else BREACH))

    buffer = float(P.get(values, "portfolio.cash_buffer_pct")) / 100.0 * sleeve
    start_cash = float(P.get(values, "portfolio.cash_available_chf"))
    status = OK if (cash >= buffer or cash >= start_cash - 1.0) else WARN
    rows.append(_row("Cash after package", "Portfolio", cash, buffer, status, "CHF"))

    out = pd.DataFrame(rows)
    order = {BREACH: 0, WARN: 1, OK: 2}
    return out.sort_values("Status", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
