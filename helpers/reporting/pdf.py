"""Two-page portfolio review rendered from a frozen report snapshot."""

from io import BytesIO
import math

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from . import layout


def number(value, fmt=",.0f"):
    try:
        value = float(value)
        return format(value, fmt) if math.isfinite(value) else "Unavailable"
    except (ValueError, TypeError):
        return "Unavailable"


def held(snapshot):
    h = snapshot.holdings
    if h.empty:
        return h
    mask = (pd.to_numeric(h["Qty"], errors="coerce").fillna(0).ne(0)
            | pd.to_numeric(h["MV CHF"], errors="coerce").fillna(0).ne(0))
    return h.loc[mask].sort_values(
        "MV CHF", ascending=False)


def allocations(snapshot):
    h = held(snapshot)
    if h.empty or not snapshot.sleeve:
        return pd.Series(dtype=float)
    return h.assign(Sector=h["Sector"].fillna("Other")).groupby("Sector")["MV CHF"].sum().sort_values(
        ascending=False) / snapshot.sleeve


def render(snapshot):
    out = BytesIO()
    with PdfPages(out) as pdf:
        fig = layout.page("Current portfolio", snapshot, 1)
        h = held(snapshot)
        fig.text(.055, .795, "EQUITY SLEEVE  /  CHF", fontsize=9, weight="bold", color=layout.GREY)
        fig.text(.055, .747, number(snapshot.sleeve), fontsize=25, color=layout.NAVY, weight="bold")
        fig.text(.38, .795, "HELD LINES", fontsize=9, weight="bold", color=layout.GREY)
        fig.text(.38, .747, str(len(h)) if not h.empty else "Unavailable", fontsize=25, color=layout.NAVY)
        fig.text(.055, .685, "Leading positions (up to 10)", fontsize=13, color=layout.NAVY, weight="bold")
        ax = fig.add_axes([.055, .18, .89, .47])
        rows = []
        if not h.empty:
            for ticker, row in h.head(10).iterrows():
                weight = row["MV CHF"] / snapshot.sleeve if snapshot.sleeve else None
                rows.append([layout.short(ticker, 24), layout.short(row.get("Description") or "", 27),
                             number(row["Qty"], ",.2f"), number(row["MV CHF"]),
                             number(weight, ".1%")])
        elif not snapshot.positions.empty:
            for _, row in snapshot.positions.head(10).iterrows():
                rows.append([layout.short(row.get("Ticker", ""), 24), layout.short(row.get("Description", ""), 27),
                             number(row.get("Qty"), ",.2f"), number(row.get("Market value in CHF")), "Unavailable"])
        layout.table(ax, ["Ticker", "Description", "Quantity", "Value CHF", "Sleeve weight"], rows,
                     [.24, .28, .15, .16, .17])
        if h.empty and not snapshot.positions.empty:
            fig.text(.055, .135, "Values above are position-file values, not current market valuations.",
                     fontsize=9, color=layout.GREY)
        fig.text(.055, .105, layout.short(snapshot.notice, 140), fontsize=8.5, color=layout.GREY)
        pdf.savefig(fig)
        plt.close(fig)

        fig = layout.page("Allocation & risk", snapshot, 2)
        fig.text(.055, .80, "Sector allocation (up to 8)", fontsize=13, color=layout.NAVY, weight="bold")
        alloc = allocations(snapshot)
        ax = fig.add_axes([.24, .25, .37, .48])
        if alloc.empty:
            ax.axis("off")
            ax.text(0, .8, "Allocation unavailable.", fontsize=10, color=layout.GREY, transform=ax.transAxes)
        else:
            top = alloc.head(8).iloc[::-1]
            ax.barh([layout.short(v, 21) for v in top.index], top.values * 100, color=layout.TEAL)
            ax.tick_params(axis="both", labelsize=8, length=0)
            ax.set_xlabel("% of sleeve", fontsize=8)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.text(.67, .80, "Risk indicators", fontsize=13, color=layout.NAVY, weight="bold")
        summary = snapshot.risk_summary
        lines = [("Realized volatility", number(summary.get("vol"), ".1%")),
                 ("Beta", number(summary.get("beta"), ".2f")),
                 ("Effective holdings", number(summary.get("effective_n"), ".1f")),
                 ("History coverage", number(summary.get("covered_weight"), ".1%"))]
        for i, (label, value) in enumerate(lines):
            fig.text(.67, .72 - i * .095, label, fontsize=9, color=layout.GREY)
            fig.text(.94, .72 - i * .095, value, fontsize=11, color=layout.NAVY, ha="right", weight="bold")
        fig.text(.055, .13, "Allocation excludes cash; risk uses available historical CHF returns and existing analytics.",
                 fontsize=9, color=layout.GREY)
        fig.text(.055, .105, "Data gaps and uncovered holdings may limit risk estimates. Figures are not investment advice.",
                 fontsize=9, color=layout.GREY)
        pdf.savefig(fig)
        plt.close(fig)
    return out.getvalue()
