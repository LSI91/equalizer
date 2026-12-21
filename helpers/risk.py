"""Risk decomposition for the equity sleeve.

Weekly CHF returns (avoids asynchronous-close bias between Europe and the US),
annualised covariance, marginal and percentage risk contributions, betas to the
benchmark and factor proxies, correlation clusters and ETF look-through overlap.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

MIN_WEEKS = 26
US_EXCHANGES = {"UW", "UN", "UQ", "UP", "UF", "UV", "UA", "UR", "US", "UD", "UT", "PQ"}


def weekly_returns(chf_prices: pd.DataFrame, lookback_weeks: int) -> pd.DataFrame:
    if chf_prices is None or chf_prices.empty:
        return pd.DataFrame()
    weekly = chf_prices.sort_index().resample("W-FRI").last()
    rets = weekly.pct_change(fill_method=None).iloc[1:]
    return rets.iloc[-int(lookback_weeks):]


def _nearest_psd(cov: pd.DataFrame) -> pd.DataFrame:
    vals, vecs = np.linalg.eigh(cov.values)
    vals = np.clip(vals, 1e-10, None)
    fixed = vecs @ np.diag(vals) @ vecs.T
    return pd.DataFrame(fixed, index=cov.index, columns=cov.columns)


def covariance(returns: pd.DataFrame, tickers) -> pd.DataFrame:
    cols = [t for t in tickers if t in returns.columns and returns[t].count() >= MIN_WEEKS]
    if not cols:
        return pd.DataFrame()
    cov = returns[cols].cov(min_periods=MIN_WEEKS) * 52.0
    cov = cov.fillna(0.0)
    return _nearest_psd(cov)


def beta_to(returns: pd.DataFrame, series_name: str) -> pd.Series:
    if series_name not in returns.columns:
        return pd.Series(dtype=float)
    f = returns[series_name]
    out = {}
    for col in returns.columns:
        pair = pd.concat([returns[col], f], axis=1).dropna()
        if len(pair) < MIN_WEEKS or pair.iloc[:, 1].var() == 0:
            out[col] = np.nan
            continue
        out[col] = pair.iloc[:, 0].cov(pair.iloc[:, 1]) / pair.iloc[:, 1].var()
    return pd.Series(out)


def factor_betas(returns: pd.DataFrame, tickers, factors) -> pd.DataFrame:
    cols = {}
    for f in factors:
        b = beta_to(returns, f)
        if not b.empty:
            cols[f] = b.reindex(list(tickers))
    return pd.DataFrame(cols, index=list(tickers))


def decompose(weights: pd.Series, cov: pd.DataFrame, betas: pd.Series | None = None) -> tuple[pd.DataFrame, dict]:
    """Risk contributions for ``weights`` (fractions of the sleeve).

    Names without a covariance row (e.g. structured notes without prices) are
    reported as uncovered and excluded from the vol calculation.
    """
    weights = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    covered = [t for t in weights.index if t in cov.index]
    w = weights.reindex(covered).values
    sigma = cov.loc[covered, covered].values if covered else np.zeros((0, 0))
    port_var = float(w @ sigma @ w) if covered else 0.0
    port_vol = float(np.sqrt(port_var)) if port_var > 0 else 0.0

    table = pd.DataFrame(index=weights.index)
    table["Weight"] = weights
    table["Vol"] = np.nan
    table["MCR"] = np.nan
    table["Risk contrib"] = np.nan
    table["% of risk"] = np.nan
    if covered and port_vol > 0:
        marginal = sigma @ w / port_vol
        contrib = w * marginal
        table.loc[covered, "Vol"] = np.sqrt(np.diag(sigma))
        table.loc[covered, "MCR"] = marginal
        table.loc[covered, "Risk contrib"] = contrib
        table.loc[covered, "% of risk"] = contrib / port_vol
    covered_weight = float(weights.reindex(covered).sum()) if covered else 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        norm_w = table["Weight"] / covered_weight if covered_weight else np.nan
        table["Risk / weight"] = table["% of risk"] / norm_w
    if betas is not None:
        table["Beta"] = betas.reindex(table.index)
    summary = {
        "vol": port_vol,
        "covered_weight": covered_weight,
        "uncovered_weight": float(weights.sum()) - covered_weight,
        "beta": float((table["Weight"] * table.get("Beta", pd.Series(dtype=float))).sum(min_count=1))
        if betas is not None else float("nan"),
        "effective_n": float(1.0 / (weights[weights > 0] / weights[weights > 0].sum()).pow(2).sum())
        if (weights > 0).any() else 0.0,
    }
    return table, summary


def correlation_clusters(returns: pd.DataFrame, tickers, threshold: float) -> pd.Series:
    """Average-linkage clusters on 1 - correlation, cut at ``1 - threshold``."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    cols = [t for t in tickers if t in returns.columns and returns[t].count() >= MIN_WEEKS]
    if len(cols) < 2:
        return pd.Series({c: 1 for c in cols}, dtype=int)
    corr = returns[cols].corr(min_periods=MIN_WEEKS).fillna(0.0).clip(-1, 1)
    dist = (1.0 - corr).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(dist, 0.0)
    dist = (dist + dist.T) / 2.0
    z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(z, t=1.0 - threshold, criterion="distance")
    return pd.Series(labels, index=cols)


def cluster_summary(clusters: pd.Series, weights: pd.Series, returns: pd.DataFrame, names: dict | None = None) -> pd.DataFrame:
    rows = []
    for cid, members in clusters.groupby(clusters).groups.items():
        members = list(members)
        if len(members) < 2:
            continue
        corr = returns[members].corr()
        avg = (corr.values.sum() - len(members)) / (len(members) ** 2 - len(members))
        rows.append({
            "Cluster": int(cid),
            "Members": ", ".join(sorted(m.split(" ")[0] for m in members)),
            "N": len(members),
            "Weight": float(weights.reindex(members).fillna(0).sum()),
            "Avg corr": float(avg),
        })
    if not rows:
        return pd.DataFrame(columns=["Cluster", "Members", "N", "Weight", "Avg corr"])
    return pd.DataFrame(rows).sort_values("Weight", ascending=False).reset_index(drop=True)


def root_key(ticker: str) -> str:
    """'NVDA UW Equity' and 'NVDA US Equity' -> 'NVDA US' (US composite)."""
    parts = re.split(r"\s+", str(ticker).strip())
    if len(parts) < 2:
        return str(ticker).strip().upper()
    code = parts[1].upper()
    if code in US_EXCHANGES:
        code = "US"
    return f"{parts[0].upper()} {code}"


def etf_overlap(direct: pd.DataFrame, lookthrough: pd.DataFrame, sleeve_value: float) -> pd.DataFrame:
    """Direct vs. ETF look-through exposure per underlying name."""
    if lookthrough is None or lookthrough.empty or "Lookthrough_ETF" not in lookthrough.columns:
        return pd.DataFrame()
    lt = lookthrough[lookthrough["Lookthrough_ETF"].notna()].copy()
    lt["Key"] = lt["Ticker"].map(root_key)
    lt["MV"] = pd.to_numeric(lt["Market value in CHF"], errors="coerce").fillna(0.0)
    via = lt.groupby("Key").agg(
        **{"Via ETFs (CHF)": ("MV", "sum"),
           "ETFs": ("Lookthrough_ETF", lambda s: ", ".join(sorted({str(x).split(" ")[0] for x in s})))}
    )
    d = direct.copy()
    d["Key"] = d["Ticker"].map(root_key)
    d["MV"] = pd.to_numeric(d["Market value in CHF"], errors="coerce").fillna(0.0)
    dir_mv = d.groupby("Key").agg(**{"Direct (CHF)": ("MV", "sum"), "Ticker": ("Ticker", "first")})
    out = dir_mv.join(via, how="outer")
    out["Direct (CHF)"] = out["Direct (CHF)"].fillna(0.0)
    out["Via ETFs (CHF)"] = out["Via ETFs (CHF)"].fillna(0.0)
    out["Total (CHF)"] = out["Direct (CHF)"] + out["Via ETFs (CHF)"]
    out["Total weight"] = out["Total (CHF)"] / sleeve_value if sleeve_value else np.nan
    out["Ticker"] = out["Ticker"].fillna(pd.Series(out.index, index=out.index))
    out = out[out["Via ETFs (CHF)"] > 0]
    return out.sort_values("Total (CHF)", ascending=False)
