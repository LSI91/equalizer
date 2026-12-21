"""Option / structured-note alternatives to the share trades.

Every alternative implements a decision the share engine already made (or a
partial replacement of an existing holding). It is only marked eligible when
the vol regime justifies it and the name has a liquid listed option market:

* Add / Enter  -> cash-secured put, risk reversal (long call financed by short
                  put), long call (when vol is cheap), reverse convertible note.
* Trim / Exit  -> covered call (sell upside when vol is rich).
* Reduce risk  -> collar, put spread, covered call.
* Hold         -> partial replacement with a risk reversal or note, overwrite.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import market_data as md_mod
from . import options as opt
from . import params as P

SPOT_GRID = np.linspace(0.4, 1.6, 241)


def market_inputs(h: pd.DataFrame, md: md_mod.MarketData, ticker: str, values: dict) -> opt.MarketInputs | None:
    if ticker not in h.index:
        return None
    spot = md_mod.as_float(h.at[ticker, "Spot"])
    if not np.isfinite(spot) or spot <= 0:
        return None
    row = md.snapshot.loc[ticker].to_dict() if ticker in md.snapshot.index else {}
    surface = opt.surface_from_fields(row)
    q = md_mod.as_float(row.get("BDVD_PROJ_12M_YLD"))
    if not np.isfinite(q):
        q = md_mod.as_float(row.get("EQY_DVD_YLD_IND"))
    q = q / 100.0 if np.isfinite(q) else 0.0
    flat = md_mod.as_float(row.get("VOLATILITY_60D"))
    fx = md_mod.as_float(h.at[ticker, "FX"]) * md_mod.as_float(h.at[ticker, "Px multiplier"])
    return opt.MarketInputs(
        spot=spot,
        r=P.rate_for_currency(values, h.at[ticker, "Currency"]),
        q=q,
        surface=surface,
        fx_to_chf=fx if np.isfinite(fx) else 1.0,
        flat_vol=flat / 100.0 if np.isfinite(flat) else 0.3,
    )


def _vol_fn(mkt: opt.MarketInputs, T: float):
    return lambda K: mkt.vol(K, T)


def _strike(kind, delta, mkt, T):
    return opt.strike_from_delta(kind, delta, mkt.spot, T, mkt.r, mkt.q, _vol_fn(mkt, T))


def _legs_text(legs) -> str:
    parts = []
    for leg in legs:
        side = "Buy" if leg.side > 0 else "Sell"
        if leg.kind == "stock":
            parts.append(f"{side} {leg.units:,.0f} shares")
        elif leg.kind == "dip_put":
            parts.append(f"Reverse convertible on {leg.units:,.0f} sh., strike {leg.strike:.2f}, barrier {leg.barrier:.2f}")
        else:
            parts.append(f"{side} {leg.units:,.0f} x {leg.kind} K={leg.strike:.2f}")
    return "; ".join(parts)


def _evaluate(legs, mkt: opt.MarketInputs, T: float) -> dict:
    m = opt.structure_metrics(legs, mkt)
    pnl = opt.payoff_at_expiry(legs, SPOT_GRID * mkt.spot)
    m["breakevens"] = opt.breakevens(SPOT_GRID * mkt.spot, pnl)
    m["min_pnl_chf"] = float(pnl.min()) * mkt.fx_to_chf
    return m


def _record(ticker, intent, structure, legs, mkt, T, metrics, share_units, eligible, why, warnings,
            cash_reserved_chf=0.0, extra_cash_chf=0.0, linked="trade", note=None, payoff_units=None) -> dict:
    notional_chf = sum(abs(l.units) * mkt.spot for l in legs if l.kind != "stock") * mkt.fx_to_chf
    prem = metrics.get("premium_chf", 0.0)
    ann = prem / notional_chf / T if notional_chf and T > 0 else np.nan
    delta_ratio = metrics["delta_units"] / share_units if share_units else np.nan
    return {
        "Ticker": ticker,
        "Intent": intent,
        "Structure": structure,
        "Legs": _legs_text(legs),
        "Tenor (d)": int(round(T * 365)),
        "Option notional CHF": notional_chf,
        "Premium CHF": prem,
        "Premium % p.a.": ann,
        "Delta-eq CHF": metrics["delta_chf"],
        "Delta vs share trade": delta_ratio,
        "Vega CHF/pt": metrics.get("vega_chf", 0.0),
        "Theta CHF/day": metrics.get("theta_chf_day", 0.0),
        "Breakevens": ", ".join(f"{b:,.2f}" for b in metrics.get("breakevens", [])[:3]),
        "Cash now CHF": prem + extra_cash_chf,
        "Cash reserved CHF": cash_reserved_chf,
        "Eligible": bool(eligible),
        "Why": why,
        "Warnings": "; ".join(warnings),
        "Linked to": linked,
        "_legs": legs,
        "_mkt": mkt,
        "_note": note,
        "_share_units": share_units if payoff_units is None else payoff_units,
    }


def _warnings(vrow: pd.Series, T: float, values: dict) -> list:
    out = []
    dte = int(round(T * 365))
    if dte < int(P.get(values, "guard.min_dte")) or dte > int(P.get(values, "guard.max_dte")):
        out.append(f"Tenor {dte}d outside DTE limits")
    d_earn = vrow.get("Days to earnings", np.nan) if vrow is not None else np.nan
    if pd.notna(d_earn) and 0 <= d_earn <= dte:
        out.append(f"Earnings {vrow.get('Next earnings')} inside tenor")
    if pd.notna(d_earn) and 0 <= d_earn <= int(P.get(values, "vol.earnings_buffer_days")):
        out.append(f"Earnings in {int(d_earn)}d")
    return out


def _regime(vrow: pd.Series, values: dict) -> dict:
    iv_pct = vrow.get("IV pct", np.nan) if vrow is not None else np.nan
    skew_pct = vrow.get("Skew pct", np.nan) if vrow is not None else np.nan
    liquid = bool(vrow.get("Options liquid", False)) if vrow is not None else False
    return {
        "iv_pct": iv_pct,
        "skew_pct": skew_pct,
        "liquid": liquid,
        "rich": pd.notna(iv_pct) and iv_pct >= P.get(values, "vol.iv_rich_pct"),
        "cheap": pd.notna(iv_pct) and iv_pct <= P.get(values, "vol.iv_cheap_pct"),
        "steep": pd.notna(skew_pct) and skew_pct >= P.get(values, "vol.skew_steep_pct"),
        "txt": f"IV {iv_pct:.0f}th pct, put skew {skew_pct:.0f}th pct" if pd.notna(iv_pct) and pd.notna(skew_pct)
        else "no vol history",
    }


def _note_record(ticker, intent, mkt, units, values, rg, warnings, extra_cash_chf=0.0, linked="trade", share_units=None,
                 payoff_units=None):
    T = int(P.get(values, "vol.note_tenor_days")) / 365.0
    terms = opt.reverse_convertible_terms(
        mkt, T, float(P.get(values, "vol.note_barrier_pct")), P.get(values, "vol.note_barrier_type"),
        float(P.get(values, "vol.note_funding_spread_bps")) / 1e4, float(P.get(values, "vol.note_fee_pct")) / 100.0,
    )
    leg = opt.Leg("dip_put", -1, units, strike=terms["strike"], barrier=terms["barrier"], T=T, vol=terms["vol_used"])
    nominal_chf = units * mkt.spot * mkt.fx_to_chf
    metrics = {
        "premium_chf": 0.0,
        "delta_units": terms["delta_per_unit"] * units,
        "delta_chf": terms["delta_per_unit"] * units * mkt.spot * mkt.fx_to_chf,
        "vega_chf": 0.0,
        "theta_chf_day": terms["coupon_pa"] * nominal_chf / 365.0,
        "breakevens": [terms["strike"] * (1 - terms["coupon_pa"] * T)],
    }
    eligible = P.get(values, "vol.allow_notes") and rg["rich"] and not mkt.surface.is_empty()
    why = (f"{rg['txt']}: indicative coupon {terms['coupon_pa']:.1%} p.a., barrier "
           f"{P.get(values, 'vol.note_barrier_pct'):.0f}% ({P.get(values, 'vol.note_barrier_type')})")
    legs = [leg]
    if intent.startswith("Replace"):
        legs = [opt.Leg("stock", -1, units, T=T, price=mkt.spot), leg]
    rec = _record(ticker, intent, "Reverse convertible note", legs, mkt, T, metrics, share_units or units, eligible, why,
                  warnings, extra_cash_chf=extra_cash_chf - nominal_chf if intent.startswith("Replace") else -nominal_chf,
                  linked=linked, note={"nominal_chf": nominal_chf, "coupon_pa": terms["coupon_pa"], "issuer": "TBD"},
                  payoff_units=payoff_units)
    rec["Option notional CHF"] = 0.0
    rec["Premium % p.a."] = terms["coupon_pa"]
    rec["Note nominal CHF"] = nominal_chf
    return rec


def alternatives_for_trade(trade: pd.Series, h: pd.DataFrame, md: md_mod.MarketData, vt: pd.DataFrame, values: dict) -> list:
    t = trade["Ticker"]
    mkt = market_inputs(h, md, t, values)
    if mkt is None:
        return []
    vrow = vt.loc[t] if t in vt.index else None
    rg = _regime(vrow, values)
    T = int(P.get(values, "vol.tenor_days")) / 365.0
    X = float(trade["Quantity"])
    intent = trade["Intent"]
    warn = _warnings(vrow, T, values)
    secured = P.get(values, "guard.short_puts_cash_secured")
    out = []
    held = float(h.at[t, "Qty"]) if t in h.index else 0.0

    if intent in ("Add", "Enter"):
        if P.get(values, "vol.allow_cash_secured_put"):
            K = _strike("put", P.get(values, "vol.put_delta"), mkt, T)
            legs = [opt.Leg("put", -1, X, strike=K, T=T)]
            m = _evaluate(legs, mkt, T)
            eff = K - legs[0].price
            why = (f"{rg['txt']}: paid to wait; assignment buys at {eff:,.2f} "
                   f"({eff / mkt.spot - 1:+.1%} vs spot)")
            out.append(_record(t, intent, "Cash-secured put", legs, mkt, T, m, X,
                               rg["liquid"] and (rg["rich"] or rg["steep"]), why, warn,
                               cash_reserved_chf=K * X * mkt.fx_to_chf if secured else 0.0))
        if P.get(values, "vol.allow_risk_reversal"):
            Kc = _strike("call", P.get(values, "vol.rr_call_delta"), mkt, T)
            Kp = _strike("put", P.get(values, "vol.rr_put_delta"), mkt, T)
            legs = [opt.Leg("call", 1, X, strike=Kc, T=T), opt.Leg("put", -1, X, strike=Kp, T=T)]
            m = _evaluate(legs, mkt, T)
            why = f"{rg['txt']}: rich puts finance the call; upside from {Kc:,.2f}, long below {Kp:,.2f}"
            out.append(_record(t, intent, "Risk reversal (long call / short put)", legs, mkt, T, m, X,
                               rg["liquid"] and rg["steep"], why, warn,
                               cash_reserved_chf=Kp * X * mkt.fx_to_chf if secured else 0.0))
        if P.get(values, "vol.allow_long_call"):
            Kc = _strike("call", P.get(values, "vol.replacement_call_delta"), mkt, T)
            legs = [opt.Leg("call", 1, X, strike=Kc, T=T)]
            m = _evaluate(legs, mkt, T)
            why = f"{rg['txt']}: optionality is cheap; max loss = premium, frees cash vs shares"
            out.append(_record(t, intent, "Long call (stock replacement)", legs, mkt, T, m, X,
                               rg["liquid"] and rg["cheap"], why, warn))
        out.append(_note_record(t, intent, mkt, X, values, rg, warn))

    if intent in ("Trim", "Exit", "Reduce risk") and P.get(values, "vol.allow_covered_call"):
        units = min(X, held)
        K = _strike("call", P.get(values, "vol.call_delta"), mkt, T)
        legs = [opt.Leg("call", -1, units, strike=K, T=T)]
        m = _evaluate(legs, mkt, T)
        why = (f"{rg['txt']}: sell upside instead of shares; called away at {K:,.2f} "
               f"({K / mkt.spot - 1:+.1%}) plus premium")
        out.append(_record(t, intent, "Covered call (sell at higher level)", legs, mkt, T, m, -X,
                           rg["liquid"] and rg["rich"], why, warn))

    if intent == "Reduce risk":
        if P.get(values, "vol.allow_collar"):
            Kp = _strike("put", P.get(values, "vol.collar_put_delta"), mkt, T)
            Kc = _strike("call", P.get(values, "vol.collar_call_delta"), mkt, T)
            unit_legs = [opt.Leg("put", 1, 1.0, strike=Kp, T=T), opt.Leg("call", -1, 1.0, strike=Kc, T=T)]
            d1 = abs(opt.structure_metrics(unit_legs, mkt)["delta_units"])
            units = min(held, math.floor(X / d1)) if d1 > 0 else 0
            if units > 0:
                legs = [opt.Leg("put", 1, units, strike=Kp, T=T), opt.Leg("call", -1, units, strike=Kc, T=T)]
                m = _evaluate(legs, mkt, T)
                why = f"{rg['txt']}: delta-matched hedge, floor {Kp:,.2f}, cap {Kc:,.2f}; keeps the shares"
                out.append(_record(t, intent, "Collar (long put / short call)", legs, mkt, T, m, -X,
                                   rg["liquid"] and not rg["steep"], why, warn))
        if P.get(values, "vol.allow_put_spread"):
            K1 = _strike("put", P.get(values, "vol.collar_put_delta"), mkt, T)
            K2 = K1 - mkt.spot * float(P.get(values, "vol.put_spread_width_pct")) / 100.0
            unit_legs = [opt.Leg("put", 1, 1.0, strike=K1, T=T), opt.Leg("put", -1, 1.0, strike=max(K2, 0.01), T=T)]
            d1 = abs(opt.structure_metrics(unit_legs, mkt)["delta_units"])
            units = min(held, math.floor(X / d1)) if d1 > 0 else 0
            if units > 0:
                legs = [opt.Leg("put", 1, units, strike=K1, T=T), opt.Leg("put", -1, units, strike=max(K2, 0.01), T=T)]
                m = _evaluate(legs, mkt, T)
                why = f"{rg['txt']}: protection {K1:,.2f} -> {K2:,.2f} while vol is not rich"
                out.append(_record(t, intent, "Put spread", legs, mkt, T, m, -X,
                                   rg["liquid"] and not rg["rich"], why, warn))
    return out


def replacement_candidates(h: pd.DataFrame, md: md_mod.MarketData, vt: pd.DataFrame, traded: set, values: dict) -> list:
    """Partial replacement / overwrite ideas for held names without a share trade."""
    out = []
    T = int(P.get(values, "vol.tenor_days")) / 365.0
    pct = float(P.get(values, "vol.max_replace_pct")) / 100.0
    secured = P.get(values, "guard.short_puts_cash_secured")
    dnt = {str(t).strip() for t in P.get(values, "portfolio.do_not_trade")}
    max_names = int(P.get(values, "vol.max_hold_ideas"))
    ranked = []
    for t, r in h.iterrows():
        if t in traded or t in dnt or r["Kind"] == "Structured" or r["Qty"] <= 0:
            continue
        vrow = vt.loc[t] if t in vt.index else None
        rg = _regime(vrow, values)
        if not rg["liquid"] or not (rg["rich"] or rg["steep"]):
            continue
        rank = np.nan_to_num(rg["iv_pct"]) + np.nan_to_num(rg["skew_pct"])
        ranked.append((rank, t, r, vrow, rg))
    ranked.sort(key=lambda x: -x[0])
    for _, t, r, vrow, rg in ranked[:max_names]:
        mkt = market_inputs(h, md, t, values)
        if mkt is None:
            continue
        R = math.floor(r["Qty"] * pct)
        if R <= 0:
            continue
        warn = _warnings(vrow, T, values)
        proceeds = R * mkt.spot * mkt.fx_to_chf
        if rg["steep"] and P.get(values, "vol.allow_risk_reversal"):
            Kc = _strike("call", P.get(values, "vol.rr_call_delta"), mkt, T)
            Kp = _strike("put", P.get(values, "vol.rr_put_delta"), mkt, T)
            legs = [opt.Leg("stock", -1, R, T=T, price=mkt.spot), opt.Leg("call", 1, R, strike=Kc, T=T),
                    opt.Leg("put", -1, R, strike=Kp, T=T)]
            m = _evaluate(legs, mkt, T)
            why = (f"{rg['txt']}: swap {R:,} shares for a risk reversal; keeps upside above {Kc:,.2f}, "
                   f"re-buys at {Kp:,.2f} if assigned")
            rec = _record(t, "Replace (hold)", "Sell shares + risk reversal", legs, mkt, T, m, R, True, why, warn,
                          cash_reserved_chf=Kp * R * mkt.fx_to_chf if secured else 0.0,
                          extra_cash_chf=proceeds, linked="holding", payoff_units=0.0)
            # Share of the replaced shares' delta that the options retain.
            rec["Delta vs share trade"] = (m["delta_units"] + R) / R
            out.append(rec)
        if rg["rich"]:
            out.append(_note_record(t, "Replace (hold)", mkt, R, values, rg, warn, extra_cash_chf=proceeds,
                                    linked="holding", share_units=R, payoff_units=0.0))
            if P.get(values, "vol.allow_covered_call"):
                K = _strike("call", P.get(values, "vol.call_delta"), mkt, T)
                legs = [opt.Leg("call", -1, R, strike=K, T=T)]
                m = _evaluate(legs, mkt, T)
                why = f"{rg['txt']}: overwrite {R:,} shares at {K:,.2f} ({K / mkt.spot - 1:+.1%})"
                out.append(_record(t, "Overwrite (hold)", "Covered call", legs, mkt, T, m, R, True, why, warn,
                                   linked="holding", payoff_units=0.0))
    return out


def build_alternatives(trades: pd.DataFrame, h: pd.DataFrame, md: md_mod.MarketData, vt: pd.DataFrame, values: dict) -> list:
    out = []
    traded = set()
    if trades is not None and not trades.empty:
        for _, tr in trades[trades["On sheet"]].iterrows():
            traded.add(tr["Ticker"])
            out.extend(alternatives_for_trade(tr, h, md, vt, values))
    out.extend(replacement_candidates(h, md, vt, traded, values))
    for i, rec in enumerate(out):
        rec["Id"] = i
    return out


def to_frame(alts: list, eligible_only: bool = True) -> pd.DataFrame:
    rows = [{k: v for k, v in a.items() if not k.startswith("_")} for a in alts if a["Eligible"] or not eligible_only]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    first = ["Id", "Ticker", "Intent", "Structure", "Legs", "Eligible", "Why", "Warnings"]
    return df[first + [c for c in df.columns if c not in first]]


def payoff_curve(alt: dict) -> pd.DataFrame:
    """Expiry P&L (CHF) vs. the status quo: the alternative and the share trade it replaces."""
    mkt = alt["_mkt"]
    share_units = alt["_share_units"]
    spots = SPOT_GRID * mkt.spot
    legs = alt["_legs"]
    if any(l.kind == "dip_put" for l in legs):
        leg = next(l for l in legs if l.kind == "dip_put")
        H, K = leg.barrier, leg.strike
        coupon = alt["_note"]["coupon_pa"] * leg.T
        # Worst case: barrier touched and spot ends below strike (European/at-expiry view).
        alt_pnl = np.where(spots < H, leg.units * (spots - K), 0.0) + leg.units * K * coupon
        alt_pnl = alt_pnl + opt.payoff_at_expiry([l for l in legs if l.kind == "stock"], spots)
    else:
        alt_pnl = opt.payoff_at_expiry(legs, spots)
    share_pnl = share_units * (spots - mkt.spot)
    return pd.DataFrame({
        "Spot": spots,
        "Spot %": SPOT_GRID - 1.0,
        "Alternative CHF": alt_pnl * mkt.fx_to_chf,
        "Shares CHF": share_pnl * mkt.fx_to_chf,
    })
