"""Compact portfolio review rendered from a frozen report snapshot."""

from io import BytesIO
import math
import textwrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from . import charts, comparison as comparison_module, ideas, layout


def number(value, fmt=",.0f"):
    try:
        value = float(value)
        return format(value, fmt) if math.isfinite(value) else "Unavailable"
    except (ValueError, TypeError):
        return "Unavailable"


def share_risks(item):
    evidence = []
    adv = number(item.get("% ADV"), ".17g")
    if adv != "Unavailable":
        adv = number(float(adv) * 100, ",.4g")
        if adv != "Unavailable":
            evidence.append(f"ADV: {adv}% of average daily volume")
    days = number(item.get("Days to execute"), ",.4g")
    if days != "Unavailable":
        evidence.append(f"{days} execution days")
    warning = item.get("Warnings")
    if warning is not None and pd.notna(warning) and str(warning).strip():
        evidence.append(f"Warning: {warning}")
    return " | ".join(evidence) if evidence else None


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


def render(snapshot, selected_ranks=(), selected_alt_ids=(), comparison=None, trading=None):
    out = BytesIO()
    trades = snapshot.recommendation.get("trades", pd.DataFrame()) if snapshot.recommendation else pd.DataFrame()
    has_opportunities = not snapshot.discovery.empty or not trades.empty
    selected, _ = ideas.resolve(snapshot, selected_ranks, selected_alt_ids)
    core_pages = (3 if has_opportunities else 2) + int(comparison is not None)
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
        if not has_opportunities and snapshot.opportunity_notice:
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
        if comparison is not None:
            fig = layout.page("Proposal comparison", snapshot, core_pages, total)
            pkg = comparison["package"]
            fig.text(.055, .812, "PACKAGE  /  HYPOTHETICAL", fontsize=9, color=layout.TEAL, weight="bold")
            fig.text(.055, .78, "Standalone ranked share trades only: current -> after", fontsize=10,
                     color=layout.NAVY, weight="bold")
            changes = pkg["share_trades"].groupby("Ticker", sort=False)["QtyDelta"].sum()
            for i, (ticker, delta) in enumerate(changes.head(5).items()):
                current = snapshot.holdings["Qty"].get(ticker, 0)
                fig.text(.055, .744 - i * .039, layout.short(
                    f"{ticker}: {number(current, ',.2f')} -> {number(pkg['qty_after'].get(ticker), ',.2f')}"
                    f" ({number(delta, '+,.2f')})", 60), fontsize=8, color=layout.NAVY)
            if changes.empty:
                fig.text(.055, .744, "No standalone ranked share quantity changes selected.",
                         fontsize=8, color=layout.GREY)
            if len(changes) > 5:
                fig.text(.055, .54, f"{len(changes) - 5} additional share changes omitted.", fontsize=8, color=layout.GREY)
            fig.text(.055, .505, "Selected implementations  /  engine exposures", fontsize=10,
                     color=layout.NAVY, weight="bold")
            for i, item in enumerate(pkg["chosen"][:3]):
                fig.text(.055, .47 - i * .045, layout.short(
                    f"{item.get('Ticker', '')} {item.get('Structure', '')}: "
                    f"delta CHF {number(item.get('Delta-eq CHF'))}, "
                    f"vega CHF/pt {number(item.get('Vega CHF/pt'))}", 72),
                    fontsize=8, color=layout.NAVY)
                stock_legs = comparison_module.stock_legs(item)
                if stock_legs is None:
                    stock_text = "Underlying stock legs unavailable; see idea page."
                elif stock_legs:
                    stock_text = "Underlying stock legs (separate from delta): " + "; ".join(stock_legs)
                else:
                    stock_text = "No underlying stock leg; option delta is not a share trade."
                fig.text(.055, .445 - i * .045, layout.short(stock_text, 83),
                         fontsize=7.5, color=layout.GREY)
            if not pkg["chosen"]:
                fig.text(.055, .47, "No selected alternative implementations.", fontsize=8, color=layout.GREY)
            if len(pkg["chosen"]) > 3:
                remaining = pkg["chosen"][3:]
                stock_count = sum(bool(comparison_module.stock_legs(item)) for item in remaining)
                fig.text(.055, .32,
                         f"{len(remaining)} further implementation"
                         f"{'s' if len(remaining) != 1 else ''} on idea pages; "
                         f"{stock_count} with identified stock legs.",
                         fontsize=8, color=layout.GREY)
            guard = comparison["guardrails"]
            issues = guard[guard["Status"] != "OK"]
            fig.text(.53, .812, f"GUARDRAILS  /  {len(issues)} FINDING(S)", fontsize=9,
                     color=layout.TEAL, weight="bold")
            if issues.empty:
                fig.text(.53, .78, "All evaluated guardrails OK.", fontsize=8, color=layout.NAVY)
            for i, (_, row) in enumerate(issues.head(4).iterrows()):
                fig.text(.53, .78 - i * .037, layout.short(
                    f"{row.get('Status')}: {row.get('Check')} | {row.get('Scope')} "
                    f"| {number(row.get('Value'), ',.2f')} {row.get('Unit', '')} "
                    f"(limit {row.get('Limit', '')})", 72), fontsize=8, color=layout.NAVY)
            if len(issues) > 4:
                fig.text(.53, .625, f"{len(issues) - 4} additional findings omitted.", fontsize=8, color=layout.GREY)
            fig.text(.53, .585, "Stress P&L CHF  /  spot shock x vol shift", fontsize=10,
                     color=layout.NAVY, weight="bold")
            before, after = comparison["before"], comparison["after"]
            vol = "+0 vol" if "+0 vol" in before.columns else before.columns[0]
            indices = sorted({round(i * (len(before.index) - 1) / 3)
                              for i in range(min(4, len(before.index)))})
            scenarios = [(before.index[i], vol) for i in indices]
            for i, (spot, vol) in enumerate(scenarios[:4]):
                fig.text(.53, .55 - i * .037, layout.short(
                    f"{spot} / {vol}: {number(before.loc[spot, vol])} -> "
                    f"{number(after.loc[spot, vol])} CHF", 65), fontsize=8, color=layout.NAVY)
            omitted = before.size - len(scenarios)
            if omitted:
                fig.text(.53, .397, f"{omitted} further scenarios omitted.", fontsize=8, color=layout.GREY)
            if trading:
                fig.text(.53, .355, "TRADING  /  MATCHED POSITIONS, EXCLUDES OPTIONS", fontsize=9,
                         color=layout.TEAL, weight="bold")
                fig.text(.53, .325, f"Period: {trading['period'][0]} to {trading['period'][1]}",
                         fontsize=8, color=layout.GREY)
                for i, (key, (before_value, after_value)) in enumerate(list(trading["metrics"].items())[:4]):
                    fmt = ".2f" if key == "sharpe_ratio" else ".2%"
                    fig.text(.53, .295 - i * .035,
                             f"{key.replace('_', ' ').title()}: {number(before_value, fmt)} -> "
                             f"{number(after_value, fmt)}", fontsize=8, color=layout.NAVY)
            fig.text(.055, .16, layout.short(
                f"Stress: shares and modelled options/notes; same captured book ({comparison['book_count']} "
                "modelled items) in both cases; unmodelled book items excluded.", 145),
                fontsize=8, color=layout.GREY)
            fig.text(.055, .125, "Unmodelled structured holdings use delta-one stress. Package results are hypothetical.",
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
                risks = share_risks(item)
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
            if comparison is None:
                fig.text(.055, .077, "Package comparison unavailable.", fontsize=8, color=layout.GREY)
            charts.draw(fig, kind, item)
            pdf.savefig(fig)
            plt.close(fig)
    return out.getvalue()
