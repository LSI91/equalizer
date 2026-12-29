"""Compact portfolio review rendered from a frozen report snapshot."""

from io import BytesIO
import math
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from . import charts, ideas, layout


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


def render(snapshot, selected_ranks=(), selected_alt_ids=()):
    out = BytesIO()
    trades = snapshot.recommendation.get("trades", pd.DataFrame()) if snapshot.recommendation else pd.DataFrame()
    has_opportunities = not snapshot.discovery.empty or not trades.empty
    selected, _ = ideas.resolve(snapshot, selected_ranks, selected_alt_ids)
    core_pages = 3 if has_opportunities else 2
    total = core_pages + len(selected)
    with PdfPages(out) as pdf:
        fig = layout.page("Current portfolio", snapshot, 1, total)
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
        if core_pages == 2 and snapshot.opportunity_notice:
            fig.text(.055, .077, layout.short(snapshot.opportunity_notice, 140), fontsize=8, color=layout.GREY)
        pdf.savefig(fig)
        plt.close(fig)

        fig = layout.page("Allocation & risk", snapshot, 2, total)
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
        if not alloc.empty:
            fig.text(.055, .18, layout.short(
                f"Largest sector exposure: {alloc.index[0]} ({number(alloc.iloc[0], '.1%')} of sleeve).", 110),
                fontsize=9, color=layout.NAVY)
        if not snapshot.analysis.empty and "PE_RATIO" in snapshot.analysis:
            verified = snapshot.analysis.set_index("Ticker")["PE_RATIO"].dropna()
            for ticker in h.index:
                if ticker in verified.index:
                    value = verified.loc[ticker]
                    if not isinstance(value, pd.Series) and number(value, ".2f") != "Unavailable":
                        fig.text(.055, .155, layout.short(
                            f"Portfolio analysis, verified against market snapshot: {ticker} P/E {number(value, '.2f')}.",
                            110), fontsize=8, color=layout.GREY)
                        break
        fig.text(.055, .13, "Allocation excludes cash; risk uses available historical CHF returns and existing analytics.",
                 fontsize=9, color=layout.GREY)
        coverage = number(summary.get("covered_weight"), ".1%")
        risk_note = (f"History covers {coverage} of sleeve weight; uncovered holdings may limit risk estimates."
                     if coverage != "Unavailable" else "Data gaps may limit risk estimates. Figures are not investment advice.")
        fig.text(.055, .105, risk_note,
                 fontsize=9, color=layout.GREY)
        pdf.savefig(fig)
        plt.close(fig)
        if has_opportunities:
            fig = layout.page("Opportunities & actions", snapshot, 3, total)
            fig.text(.055, .817, "DISCOVERY  /  OBSERVATIONS & MODEL SIGNALS", fontsize=9,
                     color=layout.TEAL, weight="bold")
            fig.text(.055, .787, f"{snapshot.horizon} horizon; prior capture changes unavailable in this report.",
                     fontsize=8, color=layout.GREY)
            if not snapshot.ideas.empty:
                for i, (_, idea) in enumerate(snapshot.ideas.head(4).iterrows()):
                    y = .735 - i * .145
                    fig.text(.055, y, layout.short(
                        f"{idea['Ticker']}  |  {idea['Type']}  |  Score {number(idea['Score'], '+.0f')} pts", 66),
                        fontsize=9, color=layout.NAVY, weight="bold")
                    fig.text(.055, y - .033, layout.short(idea["Rationale"] or "No flagged rationale.", 76),
                             fontsize=8, color=layout.GREY)
                    ticker = idea["Ticker"]
                    implementation = snapshot.discovery.at[ticker, "Options implementation"]
                    fig.text(.055, y - .063, layout.short(
                        f"Implementation: {implementation or idea['Potential trade']}", 76),
                        fontsize=8, color=layout.NAVY)
                    if idea["Event / option alerts"]:
                        fig.text(.055, y - .092, layout.short(f"Alert: {idea['Event / option alerts']}", 76),
                                 fontsize=8, color=layout.GREY)
            elif not snapshot.discovery.empty:
                fig.text(.055, .755, "No engine trades or research flags; available scores:", fontsize=8,
                         color=layout.GREY)
                scores = snapshot.discovery.sort_values("Score", ascending=False, kind="stable", na_position="last")
                for i, (ticker, row) in enumerate(scores.head(4).iterrows()):
                    fig.text(.055, .71 - i * .07, layout.short(
                        f"{ticker}  |  {row['Universe']}  |  Score {number(row['Score'], '+.0f')} pts", 66),
                        fontsize=9, color=layout.NAVY)
            fig.text(.53, .817, "SHARE ENGINE  /  PROPOSED ACTIONS", fontsize=9,
                     color=layout.TEAL, weight="bold")
            if trades.empty:
                fig.text(.53, .75, "No compatible ranked share actions available.", fontsize=9, color=layout.GREY)
            else:
                for i, (_, trade) in enumerate(trades.sort_values("Rank", kind="stable").head(4).iterrows()):
                    y = .755 - i * .135
                    fig.text(.53, y, layout.short(
                        f"#{trade['Rank']}  {trade['Ticker']}  |  {trade['Action']} "
                        f"{number(trade['Quantity'], ',.0f')} shares", 60),
                        fontsize=9, color=layout.NAVY, weight="bold")
                    status = "On sheet" if trade["On sheet"] else "Off sheet"
                    fig.text(.53, y - .033, layout.short(f"{status}  |  {trade['Intent']}", 67),
                             fontsize=8, color=layout.NAVY)
                    fig.text(.53, y - .065, layout.short(trade["Rationale"] or "No rationale provided.", 67),
                             fontsize=8, color=layout.GREY)
            if snapshot.opportunity_notice:
                fig.text(.055, .105, layout.short(snapshot.opportunity_notice, 140), fontsize=8, color=layout.GREY)
            else:
                fig.text(.055, .105, "Engine actions are proposals, not executed trades; research is not an approved trade.",
                         fontsize=8, color=layout.GREY)
            pdf.savefig(fig)
            plt.close(fig)
        for index, (kind, item) in enumerate(selected, start=core_pages + 1):
            fig = layout.page("Trade idea", snapshot, index, total)
            fig.text(.055, .813, layout.short(ideas.label(kind, item), 72),
                     fontsize=11, color=layout.NAVY, weight="bold")
            ticker = item.get("Ticker")
            holding = snapshot.holdings.loc[ticker] if ticker in snapshot.holdings.index else None
            qty = holding.get("Qty") if isinstance(holding, pd.Series) else None
            fig.text(.055, .765, f"Current position: {number(qty, ',.2f')} shares",
                     fontsize=9, color=layout.GREY)
            if kind == "share":
                terms = (f"{item.get('Action', 'Unavailable')} {number(item.get('Quantity'), ',.0f')} shares"
                         f" | Intent: {item.get('Intent', 'Unavailable')}"
                         f" | Notional CHF: {number(item.get('Notional CHF'))}")
                metrics = (f"Current / target / after: {number(item.get('Weight now'), '.1%')} / "
                           f"{number(item.get('Target'), '.1%')} / {number(item.get('Weight after'), '.1%')}"
                           f" | Score: {number(item.get('Score'), '.1f')}")
                rationale = item.get("Rationale")
                risks = item.get("Warnings")
            else:
                terms = item.get("Legs") or "Transaction legs unavailable"
                fig.text(.055, .735, layout.short(
                    f"{item.get('Structure', 'Unavailable')} | Tenor: {item.get('Tenor (d)', 'Unavailable')} days",
                    60), fontsize=8, color=layout.GREY)
                metrics = (f"Premium CHF: {number(item.get('Premium CHF'))} | "
                           f"Delta-eq CHF: {number(item.get('Delta-eq CHF'))} | "
                           f"Cash reserved CHF: {number(item.get('Cash reserved CHF'))} | "
                           f"Vega CHF/pt: {number(item.get('Vega CHF/pt'))} | "
                           f"Theta CHF/day: {number(item.get('Theta CHF/day'))}")
                rationale = item.get("Why")
                risks = item.get("Warnings")
            def block(title, value, y, max_lines=3):
                fig.text(.055, y, title, fontsize=9, color=layout.TEAL, weight="bold")
                text = str(value) if value is not None and pd.notna(value) and str(value).strip() else "Unavailable"
                lines = textwrap.wrap(" ".join(text.split()), width=57, break_long_words=True)
                if len(lines) > max_lines:
                    lines = lines[:max_lines]
                    lines[-1] = layout.short(lines[-1], 54) + "..."
                for n, line in enumerate(lines):
                    fig.text(.055, y - .032 * (n + 1), line, fontsize=8.5, color=layout.NAVY)
            block("TRANSACTION  /  ENGINE PROPOSAL", terms, .71)
            block("METRICS  /  HYPOTHETICAL", metrics, .565, 2)
            block("RATIONALE", rationale, .445, 3)
            block("RISKS / WARNINGS", risks, .28, 3)
            fig.text(.055, .105, "Model output and hypothetical impact; not an executed trade.",
                     fontsize=8, color=layout.GREY)
            charts.draw(fig, kind, item)
            pdf.savefig(fig)
            plt.close(fig)
    return out.getvalue()
