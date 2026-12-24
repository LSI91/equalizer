"""Share-first recommendation engine.

Decides *what* to do (add / trim / exit / enter / reduce risk / rotate) from
signals, risk and constraints, and sizes it in shares. Options and notes are
evaluated separately (``alternatives``) as other ways to implement the same
decision; they never create exposure the share engine did not ask for.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import market_data as md_mod
from . import params as P
from . import risk as rk

STRUCTURED_CATEGORY_KEY = "structur"  # "structuré" / "structured"
FUND_CATEGORY_KEY = "fonds"
RISK_REASONS = ("Risk contribution", "Beta cap", "Portfolio vol")


def _cat_kind(category: str) -> str:
    c = str(category or "").lower()
    if STRUCTURED_CATEGORY_KEY in c:
        return "Structured"
    if FUND_CATEGORY_KEY in c:
        return "Fund"
    return "Equity"


def build_holdings(positions: pd.DataFrame, md: md_mod.MarketData, values: dict, extra_tickers=()) -> pd.DataFrame:
    """One row per ticker (holdings + watchlist + extra, e.g. overlay underlyings) with unit values in CHF."""
    pos = positions.copy() if positions is not None else pd.DataFrame()
    fx_now = md_mod.latest_fx(md)
    snap = md.snapshot
    rows = {}

    for _, r in pos.iterrows():
        t = str(r.get("Ticker", "")).strip()
        if not t:
            continue
        rows[t] = {
            "Description": r.get("Description"),
            "ISIN": r.get("ISIN / IBAN"),
            "Category": r.get("Category"),
            "Kind": _cat_kind(r.get("Category")),
            "Bank sector": r.get("Sector"),
            "Issuer": r.get("Issuer"),
            "Portfolio": r.get("Portfolio"),
            "Qty": float(pd.to_numeric(r.get("Qty"), errors="coerce") or 0.0),
            "Price factor": float(pd.to_numeric(r.get("Price factor"), errors="coerce") or 1.0),
            "Bank price": pd.to_numeric(r.get("Market price"), errors="coerce"),
            "Position currency": str(r.get("Position currency") or "").upper(),
            "MV CHF": float(pd.to_numeric(r.get("Market value in CHF"), errors="coerce") or 0.0),
            "MV local": float(pd.to_numeric(r.get("Market value (local)"), errors="coerce") or 0.0),
            "Watchlist": False,
        }

    extras = [(t, True) for t in P.get(values, "portfolio.watchlist")] + [(t, False) for t in extra_tickers]
    for t, is_watch in extras:
        t = str(t).strip()
        if t and t not in rows:
            rows[t] = {"Description": None, "ISIN": None, "Category": "Watchlist" if is_watch else "Not held",
                       "Kind": "Equity", "Bank sector": None, "Issuer": None, "Portfolio": "", "Qty": 0.0,
                       "Price factor": 1.0, "Bank price": np.nan, "Position currency": "", "MV CHF": 0.0,
                       "MV local": 0.0, "Watchlist": is_watch}

    df = pd.DataFrame.from_dict(rows, orient="index")
    if df.empty:
        return df

    def _snap(t, f):
        return snap.at[t, f] if (t in snap.index and f in snap.columns) else np.nan

    spot, ccy, mult, fx, sector, name, adv = [], [], [], [], [], [], []
    for t, r in df.iterrows():
        c, m = md_mod.currency_info(_snap(t, "CRNCY")) if isinstance(_snap(t, "CRNCY"), str) else (r["Position currency"], 1.0)
        c = c or r["Position currency"] or "CHF"
        s = md_mod.as_float(_snap(t, "PX_LAST"))
        if not np.isfinite(s):
            s = md_mod.as_float(r["Bank price"])
        f = fx_now.get(c)
        if f is None and r["MV local"]:
            f = r["MV CHF"] / r["MV local"]
        spot.append(s)
        ccy.append(c)
        mult.append(m)
        fx.append(float(f) if f is not None else np.nan)
        gics = _snap(t, "GICS_SECTOR_NAME")
        if r["Kind"] == "Structured":
            sector.append("Structured products")
        elif isinstance(gics, str) and gics:
            sector.append(gics)
        elif r["Kind"] == "Fund" or isinstance(_snap(t, "FUND_TYP"), str):
            sector.append("Funds / ETFs")
        else:
            sector.append(r["Bank sector"] or "Other")
        name.append(r["Description"] if isinstance(r["Description"], str) else _snap(t, "SECURITY_NAME"))
        adv.append(md_mod.as_float(_snap(t, "VOLUME_AVG_30D")))
    df["Description"] = name
    df["Currency"] = ccy
    df["Px multiplier"] = mult
    df["Spot"] = spot
    df["FX"] = fx
    df["Sector"] = sector
    df["ADV 30D"] = adv
    df["Unit CHF"] = df["Spot"] * df["Px multiplier"] * df["FX"] * df["Price factor"]

    # Mark shares/funds to the live price so weights and trade sizes agree; keep
    # the bank value when the two disagree by more than 2x (ticker/unit issue).
    df["MV CHF (bank)"] = df["MV CHF"]
    live = df["Qty"] * df["Unit CHF"]
    ratio = live / df["MV CHF"].where(df["MV CHF"] > 0)
    candidate = (df["Kind"] != "Structured") & (df["Qty"] > 0) & live.notna()
    use = candidate & ratio.between(0.5, 2.0)
    df.loc[use, "MV CHF"] = live[use]
    df["Price check"] = np.where(candidate & ~ratio.between(0.5, 2.0), "Live vs bank value mismatch: bank MV kept", "")
    return df


def sleeve_value(holdings: pd.DataFrame, values: dict) -> float:
    return float(holdings["MV CHF"].sum()) + float(P.get(values, "portfolio.cash_available_chf"))


def _tradable_mask(h: pd.DataFrame, values: dict) -> pd.Series:
    dnt = {str(t).strip() for t in P.get(values, "portfolio.do_not_trade")}
    mask = h["Unit CHF"].notna() & (h["Unit CHF"] > 0) & ~h.index.isin(dnt)
    if P.get(values, "portfolio.lock_structured_products"):
        mask &= h["Kind"] != "Structured"
    return mask


def _overrides(values: dict) -> dict:
    out = {}
    for row in P.get(values, "portfolio.target_overrides") or []:
        if not isinstance(row, dict):
            continue
        t = str(row.get("Ticker") or "").strip()
        v = pd.to_numeric(row.get("Target %"), errors="coerce")
        if t and pd.notna(v):
            out[t] = max(0.0, float(v)) / 100.0
    return out


def _add_reason(reasons: dict, t: str, text: str):
    lst = reasons.setdefault(t, [])
    if text not in lst:
        lst.append(text)


def compute_targets(h: pd.DataFrame, scores: pd.Series, cov: pd.DataFrame, betas: pd.Series,
                    clusters: pd.Series, values: dict) -> tuple[pd.Series, dict, dict]:
    """Return (target weights, reasons per ticker, diagnostics)."""
    sleeve = sleeve_value(h, values)
    w = h["MV CHF"] / sleeve if sleeve else h["MV CHF"] * 0
    tradable = _tradable_mask(h, values)
    scores = scores.reindex(h.index)
    reasons: dict[str, list] = {}

    locked = ~tradable
    locked_w = float(w[locked].sum())
    total = max(0.0, 1.0 - float(P.get(values, "portfolio.cash_buffer_pct")) / 100.0 - locked_w)

    held = tradable & (h["Qty"] > 0)
    mode = P.get(values, "portfolio.target_mode")
    if mode == "equal":
        anchor = pd.Series(1.0, index=h.index)[held]
    elif mode == "inverse_vol" and not cov.empty:
        vols = pd.Series(np.sqrt(np.diag(cov.values)), index=cov.index).reindex(h.index[held])
        vols = vols.fillna(vols.median() if vols.notna().any() else 0.3)
        anchor = 1.0 / vols.clip(lower=0.05)
    else:
        anchor = w[held]
    anchor = anchor / anchor.sum() if anchor.sum() else anchor

    # Scores are points (-100..+100); unrated stocks (no score) are treated as neutral.
    k = float(P.get(values, "portfolio.tilt_at_full_score"))
    m = float(P.get(values, "portfolio.max_tilt_pct")) / 100.0
    s = scores.reindex(anchor.index).fillna(0.0)
    raw = anchor * (1.0 + k * s / 100.0).clip(1.0 - m, 1.0 + m)
    for t in raw.index:
        if abs(s[t]) >= 10 and k > 0:
            _add_reason(reasons, t, f"Score {s[t]:+.0f}")

    exit_score = float(P.get(values, "portfolio.exit_score_pts"))
    for t in raw.index:
        if s[t] < exit_score:
            raw[t] = 0.0
            _add_reason(reasons, t, f"Exit: score {s[t]:+.0f} < {exit_score:+.0f}")

    fixed = {}
    entry_score = float(P.get(values, "portfolio.entry_score_pts"))
    new_w = float(P.get(values, "portfolio.new_position_pct")) / 100.0
    for t in h.index[tradable & h["Watchlist"]]:
        sc = scores.get(t)
        if pd.notna(sc) and sc >= entry_score:
            fixed[t] = new_w
            _add_reason(reasons, t, f"Entry: score {sc:+.0f} >= {entry_score:+.0f}")
    for t, v in _overrides(values).items():
        if t in h.index and tradable.get(t, False):
            fixed[t] = v
            _add_reason(reasons, t, f"Manual target {v * 100:.2f}%")

    floating = raw.drop(index=[t for t in fixed if t in raw.index])
    remaining = max(0.0, total - sum(fixed.values()))
    target = pd.Series(0.0, index=h.index)
    if floating.sum() > 0:
        target[floating.index] = floating / floating.sum() * remaining
    for t, v in fixed.items():
        target[t] = v
    target[locked] = w[locked]

    capped: set = set(fixed)
    cash_release = 0.0
    max_name = float(P.get(values, "risk.max_single_name_pct")) / 100.0
    max_sector = float(P.get(values, "risk.max_sector_pct")) / 100.0
    max_cluster = float(P.get(values, "risk.max_cluster_pct")) / 100.0
    max_ratio = float(P.get(values, "risk.max_risk_ratio"))
    max_beta = float(P.get(values, "risk.max_beta"))
    max_vol = float(P.get(values, "risk.max_portfolio_vol_pct")) / 100.0
    tradable_idx = h.index[tradable]

    def _redistribute(freed: float):
        receivers = [t for t in tradable_idx if t not in capped and target[t] > 0]
        base = target[receivers].sum()
        if freed <= 0 or not receivers or base <= 0:
            return freed
        target[receivers] += target[receivers] / base * freed
        return 0.0

    def _scale_group(members, cap, label):
        nonlocal cash_release
        members = [t for t in members if t in target.index]
        tot = float(target[members].sum())
        if tot <= cap + 1e-9:
            return False
        movable = [t for t in members if t in tradable_idx and target[t] > 0]
        fixed_part = tot - float(target[movable].sum())
        if not movable:
            return False
        factor = max(0.0, (cap - fixed_part) / float(target[movable].sum()))
        freed = float(target[movable].sum()) * (1 - factor)
        target[movable] *= factor
        for t in movable:
            capped.add(t)
            _add_reason(reasons, t, label)
        cash_release += _redistribute(freed)
        return True

    for _ in range(25):
        changed = False
        for t in tradable_idx:
            if target[t] > max_name + 1e-9:
                freed = target[t] - max_name
                target[t] = max_name
                capped.add(t)
                _add_reason(reasons, t, f"Single-name cap {max_name * 100:.1f}%")
                cash_release += _redistribute(freed)
                changed = True
        for sector, members in h.groupby("Sector").groups.items():
            if sector in ("Funds / ETFs", "Structured products"):
                continue
            changed |= _scale_group(list(members), max_sector, f"Sector cap {sector} {max_sector * 100:.0f}%")
        if clusters is not None and not clusters.empty:
            for cid, members in clusters.groupby(clusters).groups.items():
                if len(members) > 1:
                    changed |= _scale_group(list(members), max_cluster, f"Cluster cap {max_cluster * 100:.0f}%")
        if not changed:
            break

    # Risk-based cuts go to cash (risk reduction is not re-levered elsewhere).
    if not cov.empty:
        for _ in range(15):
            table, summ = rk.decompose(target, cov, betas)
            changed = False
            ratio = table["Risk / weight"]
            for t in tradable_idx:
                rt = ratio.get(t)
                if pd.notna(rt) and rt > max_ratio and target[t] > 0:
                    new = target[t] * math.sqrt(max_ratio / rt)
                    cash_release += target[t] - new
                    target[t] = new
                    _add_reason(reasons, t, "Risk contribution")
                    changed = True
            if betas is not None and np.isfinite(summ["beta"]) and summ["beta"] > max_beta:
                hi = [t for t in tradable_idx if pd.notna(betas.get(t)) and betas.get(t) > summ["beta"] and target[t] > 0]
                for t in hi:
                    cash_release += target[t] * 0.05
                    target[t] *= 0.95
                    _add_reason(reasons, t, "Beta cap")
                changed |= bool(hi)
            if summ["vol"] > max_vol:
                top = table.loc[table.index.isin(tradable_idx) & (target > 0), "Risk contrib"].nlargest(3).index
                for t in top:
                    cash_release += target[t] * 0.05
                    target[t] *= 0.95
                    _add_reason(reasons, t, "Portfolio vol")
                changed |= len(top) > 0
            if not changed:
                break

    diag = {"sleeve": sleeve, "locked_weight": locked_w, "target_invested": float(target.sum()),
            "cash_release_from_risk": cash_release}
    return target, reasons, diag


def build_trades(h: pd.DataFrame, target: pd.Series, reasons: dict, scores: pd.Series, values: dict) -> pd.DataFrame:
    sleeve = sleeve_value(h, values)
    w = h["MV CHF"] / sleeve
    band = float(P.get(values, "portfolio.rebalance_band_pct")) / 100.0
    band_rel = float(P.get(values, "portfolio.rebalance_band_rel_pct")) / 100.0
    to_edge = P.get(values, "portfolio.rebalance_to") == "band_edge"
    min_ticket = float(P.get(values, "exec.min_ticket_chf"))
    max_adv = float(P.get(values, "exec.max_adv_pct")) / 100.0
    tradable = _tradable_mask(h, values)
    cost_bps_base = float(P.get(values, "exec.commission_bps")) + float(P.get(values, "exec.spread_bps"))
    fx_bps = float(P.get(values, "exec.fx_bps"))

    rows = []
    for t in h.index[tradable]:
        cur, tgt = float(w[t]), float(target.get(t, 0.0))
        drift = cur - tgt
        is_exit = tgt <= 0 and cur > 0
        is_entry = cur <= 0 and tgt > 0
        # Effective band: the tighter of the absolute and the relative band.
        eff_band = min(band, band_rel * tgt) if band_rel > 0 and tgt > 0 else band
        if not (is_exit or is_entry or abs(drift) > eff_band + 1e-12):
            continue
        dest = tgt
        if to_edge and not (is_exit or is_entry):
            dest = tgt + eff_band if drift > 0 else tgt - eff_band
        notional = (dest - cur) * sleeve
        unit = float(h.at[t, "Unit CHF"])
        qty = 0
        if unit > 0:
            # Buys round down (cash), sells round up (limits), never beyond the holding.
            raw = abs(notional) / unit
            if notional > 0:
                qty = math.floor(raw + 1e-9)
            else:
                qty = -min(math.ceil(raw - 1e-9), int(h.at[t, "Qty"]))
        if is_exit:
            qty = -int(h.at[t, "Qty"])
        notional = qty * unit
        if qty == 0 or (abs(notional) < min_ticket and not is_exit):
            continue
        rs = reasons.get(t, [])
        if qty > 0:
            intent = "Enter" if cur <= 0 else "Add"
        elif is_exit:
            intent = "Exit"
        elif any(r.startswith(RISK_REASONS) for r in rs):
            intent = "Reduce risk"
        else:
            intent = "Trim"
        if not rs:
            rs = ["Band rebalance"]
        adv = h.at[t, "ADV 30D"]
        adv_pct = abs(qty) / adv if pd.notna(adv) and adv > 0 else np.nan
        days = math.ceil(adv_pct / max_adv) if pd.notna(adv_pct) and max_adv > 0 else np.nan
        cost_bps = cost_bps_base + (fx_bps if h.at[t, "Currency"] != "CHF" else 0.0)
        rows.append({
            "Ticker": t,
            "Description": h.at[t, "Description"],
            "Sector": h.at[t, "Sector"],
            "Intent": intent,
            "Action": "BUY" if qty > 0 else "SELL",
            "Quantity": abs(int(qty)),
            "Currency": h.at[t, "Currency"],
            "Spot": h.at[t, "Spot"],
            "Notional CHF": notional,
            "Weight now": cur,
            "Target": tgt,
            "Weight after": cur + notional / sleeve,
            "Score": scores.get(t, np.nan),
            "Cost CHF": abs(notional) * cost_bps / 1e4,
            "% ADV": adv_pct,
            "Days to execute": days,
            "Rationale": "; ".join(rs),
        })
    trades = pd.DataFrame(rows)
    if trades.empty:
        return trades

    # Buys may not exceed sells + available cash.
    cash = float(P.get(values, "portfolio.cash_available_chf"))
    sells = -trades.loc[trades["Notional CHF"] < 0, "Notional CHF"].sum()
    buys = trades.loc[trades["Notional CHF"] > 0, "Notional CHF"].sum()
    costs = trades["Cost CHF"].sum()
    budget = sells + cash - costs
    if buys > budget > 0:
        scale = budget / buys
        idx = trades["Notional CHF"] > 0
        units = trades.loc[idx, "Notional CHF"] / trades.loc[idx, "Quantity"]
        trades.loc[idx, "Quantity"] = np.floor(trades.loc[idx, "Quantity"] * scale).astype(int)
        trades.loc[idx, "Notional CHF"] = trades.loc[idx, "Quantity"] * units
        trades.loc[idx, "Weight after"] = trades.loc[idx, "Weight now"] + trades.loc[idx, "Notional CHF"] / sleeve
        trades.loc[idx, "Rationale"] += f"; scaled x{scale:.2f} to cash"
        trades = trades[trades["Quantity"] > 0]
    elif buys > 0 and budget <= 0:
        trades = trades[trades["Notional CHF"] < 0]

    # Pair sells with the best buy in the same sector.
    trades["Rotation"] = ""
    buys_df = trades[trades["Action"] == "BUY"].sort_values("Score", ascending=False)
    used = set()
    for i, r in trades[trades["Action"] == "SELL"].iterrows():
        cands = buys_df[(buys_df["Sector"] == r["Sector"]) & ~buys_df["Ticker"].isin(used)]
        if not cands.empty:
            b = cands.iloc[0]
            used.add(b["Ticker"])
            trades.at[i, "Rotation"] = f"-> {b['Ticker']}"
            trades.loc[trades["Ticker"] == b["Ticker"], "Rotation"] = f"<- {r['Ticker']}"

    band_pts = max(band, 1e-4)
    prio = (trades["Weight now"] - trades["Target"]).abs() / band_pts + trades["Score"].abs().fillna(0)
    prio += trades["Intent"].isin(["Exit", "Reduce risk"]).astype(float)
    trades["Priority"] = prio
    trades = trades.sort_values("Priority", ascending=False).reset_index(drop=True)
    trades.insert(0, "Rank", np.arange(1, len(trades) + 1))
    max_trades = int(P.get(values, "exec.max_trades"))
    trades["On sheet"] = trades["Rank"] <= max_trades
    return trades


def run_engine(h: pd.DataFrame, scores: pd.Series, cov: pd.DataFrame, betas: pd.Series,
               clusters: pd.Series, values: dict) -> dict:
    target, reasons, diag = compute_targets(h, scores, cov, betas, clusters, values)
    trades = build_trades(h, target, reasons, scores, values)
    sleeve = diag["sleeve"]
    w_now = h["MV CHF"] / sleeve
    w_after = w_now.copy()
    if not trades.empty:
        on = trades[trades["On sheet"]]
        for _, r in on.iterrows():
            w_after[r["Ticker"]] = w_after.get(r["Ticker"], 0.0) + r["Notional CHF"] / sleeve
    table = pd.DataFrame({
        "Description": h["Description"],
        "Sector": h["Sector"],
        "Kind": h["Kind"],
        "Weight": w_now,
        "Target": target.reindex(h.index).fillna(0.0),
        "Score": scores.reindex(h.index),
    })
    table["Drift"] = table["Weight"] - table["Target"]
    table["Reasons"] = [", ".join(reasons.get(t, [])) for t in table.index]
    _, before = rk.decompose(w_now, cov, betas) if not cov.empty else (None, {})
    _, after = rk.decompose(w_after, cov, betas) if not cov.empty else (None, {})
    cash_after = float(P.get(values, "portfolio.cash_available_chf"))
    if not trades.empty:
        on = trades[trades["On sheet"]]
        cash_after -= float(on["Notional CHF"].sum()) + float(on["Cost CHF"].sum())
    return {"targets": table, "trades": trades, "diag": diag, "risk_before": before, "risk_after": after,
            "weights_after": w_after, "cash_after": cash_after}
