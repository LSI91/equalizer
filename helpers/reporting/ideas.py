"""Capture-scoped selection of existing engine outputs."""

import pandas as pd


def available(snapshot):
    result = snapshot.recommendation or {}
    trades = result.get("trades")
    shares = []
    if isinstance(trades, pd.DataFrame) and not trades.empty:
        for _, row in trades.iterrows():
            if pd.notna(row.get("Rank")):
                shares.append(row.to_dict())
    alternatives = [a for a in result.get("alternatives", [])
                    if a.get("Eligible") == True and a.get("Id") is not None]  # noqa: E712
    return shares, alternatives


def label(kind, item):
    if kind == "share":
        return (f"#{item['Rank']} {item.get('Ticker', '')} | {item.get('Action', '')} "
                f"{item.get('Quantity', '')} shares | {item.get('Intent', '')}")
    return (f"Id {item['Id']} {item.get('Ticker', '')} | {item.get('Structure', '')} | "
            f"{item.get('Intent', '')} | {item.get('Tenor (d)', '?')}d")


def resolve(snapshot, ranks=(), alt_ids=()):
    """Apply the same first-per-ticker/intent and replacement rules as the package UI."""
    shares, alternatives = available(snapshot)
    chosen, ignored, seen = [], [], set()
    for alt in alternatives:
        if alt["Id"] not in alt_ids:
            continue
        key = (alt.get("Ticker"), alt.get("Intent"))
        if key in seen:
            ignored.append(alt["Id"])
        else:
            seen.add(key)
            chosen.append(alt)
    replaced = {(a.get("Ticker"), a.get("Intent")) for a in chosen if a.get("Linked to") == "trade"}
    effective = [("share", row) for row in shares if row["Rank"] in ranks
                 and (row.get("Ticker"), row.get("Intent")) not in replaced]
    effective.extend(("alternative", alt) for alt in chosen)
    return effective, ignored
