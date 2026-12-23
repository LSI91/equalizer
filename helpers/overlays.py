"""Overlay book: listed options and structured notes linked to equity holdings.

Terms are entered by the user (the bank export only reports note market
values) and persisted to ``config/overlays.json``. Each row is repriced with
the same surface as the alternatives and checked against the roll rules.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import alternatives as alt_mod
from . import market_data as md_mod
from . import options as opt
from . import params as P
from . import runtime

_BASE_DIR = os.path.dirname(os.path.dirname(__file__))
OVERLAYS_PATH = os.path.join(_BASE_DIR, "config", "overlays.json")

INSTRUMENTS = ("Call", "Put", "Reverse convertible")
SIDES = ("Long", "Short")
COLUMNS = ["Underlying", "Instrument", "Side", "Quantity", "Strike", "Barrier", "Expiry", "Entry price", "Issuer", "ISIN",
           "Comment"]


def empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def load(path: str | None = None) -> pd.DataFrame:
    path = path or runtime.user_path("overlays", OVERLAYS_PATH)
    if not os.path.exists(path):
        return empty_frame()
    try:
        with open(path, "r", encoding="utf-8") as fh:
            rows = json.load(fh)
    except (OSError, ValueError):
        return empty_frame()
    return clean(pd.DataFrame(rows))


def to_records(df: pd.DataFrame) -> list[dict]:
    """JSON-ready rows (the overlays.json format)."""
    return clean(df).astype(object).where(lambda x: x.notna(), None).to_dict(orient="records")


def from_records(rows) -> pd.DataFrame:
    """Parse rows in the overlays.json format; raises ValueError when the payload is not a list of objects."""
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("An overlay book is a JSON list of row objects.")
    unknown = sorted({k for r in rows for k in r} - set(COLUMNS))
    if unknown:
        raise ValueError(f"Unknown overlay columns: {', '.join(unknown)}")
    return clean(pd.DataFrame(rows))


def save(df: pd.DataFrame, path: str | None = None) -> str:
    path = path or runtime.user_path("overlays", OVERLAYS_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = to_records(df)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False, default=str)
    return path


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = (df if df is not None else empty_frame()).copy()
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = None
    df = df[COLUMNS]
    df["Underlying"] = df["Underlying"].astype(str).str.strip().replace({"None": "", "nan": ""})
    df = df[df["Underlying"] != ""]
    for c in ("Quantity", "Strike", "Barrier", "Entry price"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Expiry"] = pd.to_datetime(df["Expiry"], errors="coerce").dt.strftime("%Y-%m-%d")
    return df.reset_index(drop=True)


def _row_legs(r: pd.Series, mkt: opt.MarketInputs, today: pd.Timestamp):
    expiry = pd.to_datetime(r["Expiry"], errors="coerce")
    if pd.isna(expiry) or not np.isfinite(r["Quantity"]) or not np.isfinite(r["Strike"]):
        return None, None
    T = max((expiry - today.normalize()).days, 0) / 365.0
    side = 1 if r["Side"] == "Long" else -1
    if r["Instrument"] == "Reverse convertible":
        barrier = r["Barrier"] if np.isfinite(r["Barrier"]) else r["Strike"]
        # Holder of a note with nominal N struck at K is short N/K down-and-in puts.
        units = r["Quantity"] / r["Strike"]
        return [opt.Leg("dip_put", -1, units, strike=r["Strike"], barrier=barrier, T=T)], T
    kind = "call" if r["Instrument"] == "Call" else "put"
    return [opt.Leg(kind, side, r["Quantity"], strike=r["Strike"], T=T)], T


def to_items(df: pd.DataFrame, h: pd.DataFrame, md: md_mod.MarketData, values: dict, today=None) -> list:
    """Overlay rows as items (legs + market inputs) for guardrails and stress."""
    today = pd.Timestamp(today or runtime.today(normalize=False))
    items = []
    for _, r in clean(df).iterrows():
        mkt = alt_mod.market_inputs(h, md, r["Underlying"], values)
        if mkt is None:
            continue
        legs, _ = _row_legs(r, mkt, today)
        if not legs:
            continue
        note = None
        if r["Instrument"] == "Reverse convertible":
            note = {"nominal_chf": r["Quantity"] * mkt.fx_to_chf, "issuer": r["Issuer"] or "Unknown", "isin": r["ISIN"]}
        items.append({"Ticker": r["Underlying"], "Structure": f"Overlay {r['Instrument']}", "Linked to": "holding",
                      "_legs": legs, "_mkt": mkt, "_note": note, "Source": "Overlay book"})
    return items


def monitor(df: pd.DataFrame, h: pd.DataFrame, md: md_mod.MarketData, values: dict, today=None) -> pd.DataFrame:
    today = pd.Timestamp(today or runtime.today(normalize=False))
    roll_dte = int(P.get(values, "roll.dte"))
    d_hi = float(P.get(values, "roll.delta_high"))
    d_lo = float(P.get(values, "roll.delta_low"))
    tp = float(P.get(values, "roll.take_profit_pct")) / 100.0
    b_alert = float(P.get(values, "roll.barrier_alert_pct")) / 100.0
    rows = []
    for _, r in clean(df).iterrows():
        t = r["Underlying"]
        held = t in h.index and h.at[t, "Qty"] > 0
        mkt = alt_mod.market_inputs(h, md, t, values)
        out = {"Underlying": t, "Instrument": r["Instrument"], "Side": r["Side"], "Quantity": r["Quantity"],
               "Strike": r["Strike"], "Expiry": r["Expiry"]}
        alerts = []
        if not held:
            alerts.append("Not linked to a holding")
        if mkt is None:
            out["Alerts"] = "; ".join(alerts + ["No market data"])
            rows.append(out)
            continue
        legs, T = _row_legs(r, mkt, today)
        if not legs:
            out["Alerts"] = "; ".join(alerts + ["Incomplete terms"])
            rows.append(out)
            continue
        leg = legs[0]
        risk = opt.leg_risk(leg, mkt)
        dte = int(round(T * 365))
        out.update({"Spot": mkt.spot, "Spot / strike": mkt.spot / r["Strike"], "DTE": dte,
                    "Delta CHF": risk["delta_units"] * mkt.spot * mkt.fx_to_chf, "Vega CHF/pt": risk["vega"] * mkt.fx_to_chf})
        if dte <= roll_dte:
            alerts.append(f"DTE {dte} <= {roll_dte}: roll or close")
        if leg.kind == "dip_put":
            dist = mkt.spot / leg.barrier - 1.0
            out["Distance to barrier"] = dist
            if dist <= b_alert:
                alerts.append(f"Within {dist:.1%} of barrier")
        else:
            unit_delta = abs(risk["delta_units"] / leg.units) if leg.units else 0.0
            unit_value = abs(risk["value"] / leg.units) if leg.units else 0.0
            out["|Delta|"] = unit_delta
            out["Value / unit"] = unit_value
            out["MTM CHF"] = risk["value"] * mkt.fx_to_chf
            if np.isfinite(r["Entry price"]) and r["Entry price"] > 0:
                pnl_unit = (unit_value - r["Entry price"]) * (1 if r["Side"] == "Long" else -1)
                out["P&L CHF"] = pnl_unit * leg.units * mkt.fx_to_chf
                if r["Side"] == "Short":
                    captured = 1.0 - unit_value / r["Entry price"]
                    out["% max profit"] = captured
                    if captured >= tp:
                        alerts.append(f"{captured:.0%} of max profit: take profit / roll")
            if unit_delta >= d_hi:
                alerts.append(f"|delta| {unit_delta:.2f} >= {d_hi:.2f}: deep ITM, review assignment/roll")
            elif unit_delta <= d_lo and dte > roll_dte:
                alerts.append(f"|delta| {unit_delta:.2f} <= {d_lo:.2f}: little left, close or re-strike")
        out["Alerts"] = "; ".join(alerts)
        rows.append(out)
    return pd.DataFrame(rows)
