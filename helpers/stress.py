"""Spot x vol stress grid with full repricing of options and notes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import options as opt
from . import params as P


def stress_grid(h: pd.DataFrame, qty_after: pd.Series, items: list, betas: pd.Series, values: dict) -> pd.DataFrame:
    """P&L (CHF) of shares + option/note items for each (spot shock, vol shift).

    Shares move by ``beta x shock`` when beta scaling is on. Existing structured
    products without modelled terms are treated as delta-one on their market value.
    """
    spots = [s / 100.0 for s in P.parse_number_list(P.get(values, "stress.spot_shocks"))] or [0.0]
    vols = [v / 100.0 for v in P.parse_number_list(P.get(values, "stress.vol_shocks"))] or [0.0]
    use_beta = bool(P.get(values, "stress.beta_scaled"))

    def _shock(t, s):
        return max(_beta(t) * s, -0.95)

    def _beta(t):
        if not use_beta or betas is None:
            return 1.0
        b = betas.get(t, np.nan)
        return float(b) if pd.notna(b) else 1.0

    modelled = {str((it.get("_note") or {}).get("isin") or "").strip() for it in items} - {""}
    isin = h.get("ISIN", pd.Series(index=h.index, dtype=object))
    share_exposure = {}
    for t in h.index:
        if h.at[t, "Kind"] == "Structured":
            if t in modelled or str(isin.get(t) or "") in modelled:
                continue
            share_exposure[t] = float(h.at[t, "MV CHF"])
        else:
            unit = h.at[t, "Unit CHF"]
            if pd.notna(unit):
                share_exposure[t] = float(qty_after.get(t, 0.0)) * float(unit)

    base_values = [opt.reprice_legs(it["_legs"], it["_mkt"], 0.0, 0.0) * it["_mkt"].fx_to_chf for it in items]

    grid = pd.DataFrame(index=[f"{s:+.0%}" for s in spots], columns=[f"{v * 100:+.0f} vol" for v in vols], dtype=float)
    for s in spots:
        share_pnl = sum(mv * _shock(t, s) for t, mv in share_exposure.items())
        for v in vols:
            opt_pnl = 0.0
            for it, base in zip(items, base_values):
                shock = _shock(it["Ticker"], s)
                opt_pnl += opt.reprice_legs(it["_legs"], it["_mkt"], shock, v) * it["_mkt"].fx_to_chf - base
            grid.loc[f"{s:+.0%}", f"{v * 100:+.0f} vol"] = share_pnl + opt_pnl
    grid.index.name = "Spot shock"
    return grid
