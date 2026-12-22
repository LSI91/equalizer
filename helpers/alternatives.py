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
            cash_reserved_chf=0.0, extra_cash_chf=0.0, linked="trade", note=None, starting_shares=0.0,
            share_trade_units=None) -> dict:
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
        "_starting_shares": starting_shares,
        "_share_trade_units": share_units if share_trade_units is None else share_trade_units,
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


def _note_record(ticker, intent, mkt, units, values, rg, warnings, extra_cash_chf=0.0, linked="trade"):
    T = int(P.get(values, "vol.note_tenor_days")) / 365.0
    barrier_type = P.get(values, "vol.note_barrier_type")
    terms = opt.reverse_convertible_terms(
        mkt, T, float(P.get(values, "vol.note_barrier_pct")), barrier_type,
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
           f"{P.get(values, 'vol.note_barrier_pct'):.0f}% ({barrier_type})")
    legs = [leg]
    replacing = intent.startswith("Replace")
    if replacing:
        legs = [opt.Leg("stock", -1, units, T=T, price=mkt.spot), leg]
    rec = _record(ticker, intent, "Reverse convertible note", legs, mkt, T, metrics, units, eligible, why,
                  warnings, extra_cash_chf=extra_cash_chf - nominal_chf, linked=linked,
                  note={"nominal_chf": nominal_chf, "coupon_pa": terms["coupon_pa"], "issuer": "TBD",
                        "barrier_type": barrier_type}, starting_shares=units if replacing else 0.0,
                  share_trade_units=0.0 if replacing else units)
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
                           rg["liquid"] and rg["rich"], why, warn, starting_shares=X))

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
                                   rg["liquid"] and not rg["steep"], why, warn, starting_shares=max(X, units)))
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
                                   rg["liquid"] and not rg["rich"], why, warn, starting_shares=max(X, units)))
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
                          extra_cash_chf=proceeds, linked="holding", starting_shares=R, share_trade_units=0.0)
            # Share of the replaced shares' delta that the options retain.
            rec["Delta vs share trade"] = (m["delta_units"] + R) / R
            out.append(rec)
        if rg["rich"]:
            out.append(_note_record(t, "Replace (hold)", mkt, R, values, rg, warn, extra_cash_chf=proceeds,
                                    linked="holding"))
            if P.get(values, "vol.allow_covered_call"):
                K = _strike("call", P.get(values, "vol.call_delta"), mkt, T)
                legs = [opt.Leg("call", -1, R, strike=K, T=T)]
                m = _evaluate(legs, mkt, T)
                why = f"{rg['txt']}: overwrite {R:,} shares at {K:,.2f} ({K / mkt.spot - 1:+.1%})"
                out.append(_record(t, "Overwrite (hold)", "Covered call", legs, mkt, T, m, R, True, why, warn,
                                   linked="holding", starting_shares=R, share_trade_units=0.0))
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


def _position_shares(alt: dict) -> tuple[float, float]:
    starting = alt["_starting_shares"]
    stock_trades = sum(leg.side * leg.units for leg in alt["_legs"] if leg.kind == "stock")
    return starting + stock_trades, starting + alt["_share_trade_units"]


def _scenario_spots(alt: dict) -> np.ndarray:
    spots = SPOT_GRID * alt["_mkt"].spot
    levels = [leg.strike for leg in alt["_legs"]]
    for leg in alt["_legs"]:
        if leg.kind == "dip_put":
            levels.extend((np.nextafter(leg.barrier, 0.0), leg.barrier))
    return np.unique(np.r_[spots, [level for level in levels if spots[0] <= level <= spots[-1]]])


def payoff_curve(alt: dict) -> pd.DataFrame:
    """Compare expiry P&L of the affected slice after implementing each choice."""
    mkt = alt["_mkt"]
    spots = _scenario_spots(alt)
    move = spots - mkt.spot
    alt_shares, shares_only = _position_shares(alt)
    legs = [leg for leg in alt["_legs"] if leg.kind != "stock"]
    alt_pnl = alt_shares * move + opt.payoff_at_expiry(legs, spots)
    df = pd.DataFrame({"Spot": spots, "Spot %": move / mkt.spot, "Shares CHF": shares_only * move * mkt.fx_to_chf})
    for leg in legs:
        if leg.kind != "dip_put":
            continue
        note = alt["_note"]
        alt_pnl += leg.units * leg.strike * note["coupon_pa"] * leg.T
        put_pnl = leg.side * leg.units * np.maximum(leg.strike - spots, 0.0)
        if note["barrier_type"] == "at_expiry":
            alt_pnl += np.where(spots < leg.barrier, put_pnl, 0.0)
        else:
            df["Barrier not hit CHF"] = np.where(spots > leg.barrier, alt_pnl * mkt.fx_to_chf, np.nan)
            alt_pnl += put_pnl
    df["Alternative CHF"] = alt_pnl * mkt.fx_to_chf
    return df


def _scenario_greeks(leg: opt.Leg, mkt: opt.MarketInputs, spot: float, barrier_type: str) -> dict:
    vol = leg.vol
    if leg.kind != "dip_put":
        return opt.bs_greeks(leg.kind, spot, leg.strike, leg.T, mkt.r, mkt.q, vol)
    if barrier_type != "at_expiry" and spot <= leg.barrier:
        return opt.bs_greeks("put", spot, leg.strike, leg.T, mkt.r, mkt.q, vol)

    price = opt.european_barrier_put if barrier_type == "at_expiry" else opt.down_and_in_put

    def value(s, tenor, iv):
        return price(s, leg.strike, leg.barrier, tenor, mkt.r, mkt.q, iv)

    bump = spot * 0.001
    base = value(spot, leg.T, vol)
    # Keep spot bumps in the same barrier state for a continuously monitored note.
    if barrier_type != "at_expiry" and spot - bump <= leg.barrier:
        up, up2, up3 = (value(spot + n * bump, leg.T, vol) for n in (1, 2, 3))
        delta = (-3 * base + 4 * up - up2) / (2 * bump)
        gamma = (2 * base - 5 * up + 4 * up2 - up3) / bump**2
    else:
        up, down = value(spot + bump, leg.T, vol), value(spot - bump, leg.T, vol)
        delta = (up - down) / (2 * bump)
        gamma = (up - 2 * base + down) / bump**2
    return {"delta": delta, "gamma": gamma,
            "vega": value(spot, leg.T, vol + 0.01) - base,
            "theta": value(spot, leg.T - 1 / 365, vol) - base}


def greeks_curve(alt: dict) -> pd.DataFrame:
    """Pre-expiry position Greeks across spot, holding strike IV, tenor and FX fixed."""
    mkt = alt["_mkt"]
    alt_shares, shares_only = _position_shares(alt)
    legs = [leg for leg in alt["_legs"] if leg.kind != "stock"]
    barrier_type = (alt["_note"] or {}).get("barrier_type", "")
    rows = []
    for spot in _scenario_spots(alt):
        total = {"delta": alt_shares, "gamma": 0.0, "vega": 0.0, "theta": 0.0}
        for leg in legs:
            for name, value in _scenario_greeks(leg, mkt, spot, barrier_type).items():
                total[name] += leg.side * leg.units * value
        rows.append({"Spot %": spot / mkt.spot - 1.0, "Delta (shares)": total["delta"],
                     "Gamma (shares per 1% move)": total["gamma"] * spot * 0.01,
                     "Vega (CHF/vol pt)": total["vega"] * mkt.fx_to_chf,
                     "Theta (CHF/day)": total["theta"] * mkt.fx_to_chf, "Shares only delta": shares_only})
    return pd.DataFrame(rows)
