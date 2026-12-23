"""Batch execution: parameter grids, Pareto frontier and walk-forward readiness.

All runs share one ``MarketData`` instance and one surface-caching pricer, so
no Bloomberg requests are triggered and surfaces are built once per date.
"""

from __future__ import annotations

import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import analytics as an
from .config import ConfigValidationError, StrategyConfig
from .engine import run_backtest
from .pricing import SurfacePricingEngine


def shared_pricer(cfg: StrategyConfig, md) -> SurfacePricingEngine:
    return SurfacePricingEngine.from_config(cfg.pricing, md, cache_size=len(md.calendar) + 1)


def expand_grid(base: StrategyConfig, grid: dict[str, list]) -> list[tuple[dict, StrategyConfig | None, str]]:
    """Cartesian product of dotted-path parameter values. Invalid combinations are reported, not run."""
    keys = list(grid)
    out = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        try:
            cfg = base.with_updates(params).validated()
            out.append((params, cfg, ""))
        except ConfigValidationError as e:
            out.append((params, None, "; ".join(e.errors)))
    return out


def run_grid(base: StrategyConfig, grid: dict[str, list], md, portfolio, pricer=None, max_workers: int = 1,
             progress=None) -> pd.DataFrame:
    pricer = pricer or shared_pricer(base, md)
    combos = expand_grid(base, grid)

    def one(item):
        params, cfg, err = item
        if cfg is None:
            return {**params, "status": "INVALID_CONFIG", "error": err}
        try:
            res = run_backtest(cfg, md, portfolio, pricer)
            return {**params, "status": "OK", **an.headline_row("grid", res), "runtime_s": res.timings.get("total")}
        except Exception as exc:  # keep the batch running, report the failure
            return {**params, "status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}

    rows = []
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for i, r in enumerate(pool.map(one, combos)):
                rows.append(r)
                if progress:
                    progress(i + 1, len(combos))
    else:
        for i, item in enumerate(combos):
            rows.append(one(item))
            if progress:
                progress(i + 1, len(combos))
    return pd.DataFrame(rows)


def pareto_front(df: pd.DataFrame, maximize: list[str], minimize: list[str]) -> pd.DataFrame:
    """Non-dominated rows (e.g. maximize cagr, minimize |max_drawdown| via maximize max_drawdown)."""
    d = df.dropna(subset=maximize + minimize).copy()
    if d.empty:
        return d
    vals = np.column_stack([d[c].to_numpy(float) for c in maximize] + [-d[c].to_numpy(float) for c in minimize])
    keep = np.ones(len(d), dtype=bool)
    for i in range(len(d)):
        dominated = np.all(vals >= vals[i], axis=1) & np.any(vals > vals[i], axis=1)
        keep[i] = not dominated.any()
    return d[keep]


def walk_forward(base: StrategyConfig, grid: dict[str, list], md, portfolio, train_years: int = 5,
                 test_years: int = 1, objective: str = "calmar", pricer=None) -> pd.DataFrame:
    """Rolling in-sample selection by ``objective`` and out-of-sample evaluation.

    Each window is run independently from flat inventory (no positions carried
    across windows), which is a simplification documented in the user guide.
    """
    pricer = pricer or shared_pricer(base, md)
    cal = md.calendar
    start = cal[0]
    rows = []
    while True:
        tr_end = start + pd.DateOffset(years=train_years)
        te_end = tr_end + pd.DateOffset(years=test_years)
        if te_end > cal[-1] + pd.Timedelta(days=1):
            break
        md_tr, md_te = md.slice(start, tr_end - pd.Timedelta(days=1)), md.slice(tr_end, te_end - pd.Timedelta(days=1))
        g = run_grid(base, grid, md_tr, portfolio, pricer=None)
        g = g[g["status"] == "OK"]
        if g.empty:
            break
        best = g.sort_values(objective, ascending=False).iloc[0]
        params = {k: best[k] for k in grid}
        cfg = base.with_updates(params).validated()
        res = run_backtest(cfg, md_te, portfolio, shared_pricer(cfg, md_te))
        rows.append({"train_start": start.date(), "train_end": (tr_end - pd.Timedelta(days=1)).date(),
                     "test_start": tr_end.date(), "test_end": (te_end - pd.Timedelta(days=1)).date(),
                     **{f"param:{k}": v for k, v in params.items()}, f"in_sample_{objective}": best[objective],
                     **{f"oos_{k}": v for k, v in an.headline_row("oos", res).items() if k != "strategy"}})
        start = start + pd.DateOffset(years=test_years)
    return pd.DataFrame(rows)
