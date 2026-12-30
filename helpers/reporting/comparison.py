"""Reconcile a report selection with the existing package and Trading outputs."""

from copy import deepcopy
import math
import re

import pandas as pd

from helpers import equalizer_context, guardrails, overlays, stress
from . import ideas


_STOCK_DESCRIPTION = re.compile(
    r"\b(Buy|Sell)\s+(\d+(?:,\d{3})*(?:\.\d+)?)\s+shares?\b", re.IGNORECASE)


def _units_text(units):
    return f"{units:,.4f}".rstrip("0").rstrip(".")


def stock_legs(item):
    """Return explicit stock transactions, or None when the transaction is unavailable."""
    ticker = item.get("Ticker")
    legs = item.get("_legs")
    if isinstance(ticker, str) and ticker.strip() and isinstance(legs, (list, tuple)):
        transactions = []
        for leg in legs:
            kind = leg.get("kind") if isinstance(leg, dict) else getattr(leg, "kind", None)
            if not isinstance(kind, str):
                break
            if kind.lower() != "stock":
                continue
            side = leg.get("side") if isinstance(leg, dict) else getattr(leg, "side", None)
            units = leg.get("units") if isinstance(leg, dict) else getattr(leg, "units", None)
            try:
                side, units = float(side), float(units)
            except (TypeError, ValueError):
                break
            if not math.isfinite(side) or not math.isfinite(units) or units < 0:
                break
            if side == 0 or units == 0:
                continue
            transactions.append(
                f"{'Buy' if side > 0 else 'Sell'} {ticker.strip()} {_units_text(units)} shares")
        else:
            return transactions

    description = item.get("Legs")
    if not isinstance(description, str) or not description.strip() or "unavailable" in description.lower():
        return None
    if not isinstance(ticker, str) or not ticker.strip():
        return None
    return [
        f"{match.group(1).title()} {ticker.strip()} "
        f"{_units_text(float(match.group(2).replace(',', '')))} shares"
        for match in _STOCK_DESCRIPTION.finditer(description)
    ]


def package(snapshot, ranks=(), alt_ids=()):
    """Run the package check on independent copies of the captured inputs."""
    selected, _ = ideas.resolve(snapshot, ranks, alt_ids)
    if not selected or snapshot.market is None or snapshot.holdings.empty:
        return None
    h = deepcopy(snapshot.holdings)
    values = deepcopy(snapshot.parameters)
    result = deepcopy(snapshot.recommendation)
    trades = result.get("trades", pd.DataFrame())
    alternatives = result.get("alternatives", [])
    chosen_ids = [item["Id"] for kind, item in selected if kind == "alternative"]
    if (not trades.empty and trades["Rank"].duplicated().any()
            or len({a.get("Id") for a in alternatives if a.get("Id") in chosen_ids}) !=
            sum(a.get("Id") in chosen_ids for a in alternatives)):
        raise ValueError("Ambiguous recommendation ranks or alternative IDs.")
    # Include selected replaced ranks so the upstream intent checks remain identical.
    book = overlays.to_items(deepcopy(snapshot.overlays), deepcopy(h), deepcopy(snapshot.market),
                             deepcopy(values), today=snapshot.comparison_day)
    pkg = equalizer_context.build_package(deepcopy(h), deepcopy(trades), list(ranks),
                                          deepcopy(alternatives), chosen_ids, deepcopy(book))
    guard = guardrails.evaluate(deepcopy(h), deepcopy(pkg["share_trades"]), deepcopy(pkg["items"]),
                                deepcopy(values), deepcopy(pkg["intent_tickers"]))
    before = stress.stress_grid(deepcopy(h), h["Qty"].astype(float).copy(), deepcopy(book),
                                deepcopy(snapshot.betas), deepcopy(values))
    after = stress.stress_grid(deepcopy(h), deepcopy(pkg["qty_after"]), deepcopy(pkg["items"]),
                               deepcopy(snapshot.betas), deepcopy(values))
    return {"package": pkg, "guardrails": guard, "before": before, "after": after,
            "book_count": len(book)}


def _positions(frame):
    """Return unique, complete position keys; ambiguity is not safe to reconcile."""
    if not isinstance(frame, pd.DataFrame) or not {"Ticker", "Position currency", "Qty"} <= set(frame):
        return None
    rows = frame[["Ticker", "Position currency", "Qty"]].copy()
    if rows.isna().any().any():
        return None
    rows["Ticker"] = rows["Ticker"].astype(str).str.strip()
    rows["Position currency"] = rows["Position currency"].astype(str).str.strip().str.upper()
    rows["Qty"] = pd.to_numeric(rows["Qty"], errors="coerce").astype(float)
    if (rows["Ticker"].eq("").any() or rows["Position currency"].eq("").any()
            or rows["Qty"].isna().any() or not rows["Qty"].map(math.isfinite).all()
            or rows.duplicated(["Ticker", "Position currency"]).any()):
        return None
    return rows.sort_values(["Ticker", "Position currency"]).reset_index(drop=True)


def trading(snapshot, selected, stored, status, stored_signature, signature, build_proposed):
    """Accept Trading metrics only for a complete, identical share-only proposal."""
    if (not selected or any(kind != "share" for kind, _ in selected)
            or status != "success" or not isinstance(signature, tuple) or len(signature) != 3
            or signature[0] != snapshot.portfolios or stored_signature != signature
            or not isinstance(stored, dict) or not callable(build_proposed)):
        return None
    current = _positions(snapshot.positions)
    current_result = stored.get("current")
    new_result = stored.get("new")
    if (current is None or not isinstance(current_result, dict) or not isinstance(new_result, dict)
            or new_result.get("status") != "success"):
        return None
    actual_current = _positions(current_result.get("positions"))
    actual_new = _positions(new_result.get("positions"))
    if actual_current is None or actual_new is None or not current.equals(actual_current):
        return None
    currencies = current.groupby("Ticker")["Position currency"].agg(list)
    entries = []
    for _, item in selected:
        ticker, action, quantity = item.get("Ticker"), item.get("Action"), item.get("Quantity")
        if (ticker not in snapshot.holdings.index or not snapshot.holdings.index.is_unique
                or snapshot.holdings.at[ticker, "Kind"] == "Structured"
                or action not in ("BUY", "SELL")):
            return None
        if ticker in currencies:
            if len(currencies[ticker]) != 1:
                return None
            currency = currencies[ticker][0]
        else:
            currency = snapshot.holdings.at[ticker, "Currency"]
            if not isinstance(currency, str) or not currency.strip():
                return None
            currency = currency.strip().upper()
        try:
            quantity = float(quantity)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(quantity) or quantity <= 0 or not quantity.is_integer():
            return None
        entries.append({"Ticker": ticker, "Action": action, "Quantity": quantity,
                        "Custom ticker": "", "Position currency": currency})
    proposed, has_trades, build_status = build_proposed(deepcopy(snapshot.positions), pd.DataFrame(entries))
    expected = _positions(proposed)
    if not has_trades or build_status != "success" or expected is None or not expected.equals(actual_new):
        return None
    before, after = current_result.get("metrics"), new_result.get("metrics")
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    metrics = {}
    for key in ("volatility", "sharpe_ratio", "drawdown", "var", "cvar"):
        try:
            a, b = float(before[key]), float(after[key])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(a) and math.isfinite(b):
            metrics[key] = (a, b)
    return {"metrics": metrics, "period": (signature[1], signature[2])} if metrics else None
