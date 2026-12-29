"""Small, fixed landscape page primitives for the review."""

import matplotlib.pyplot as plt

NAVY = "#18324c"
TEAL = "#167d80"
GREY = "#536477"


def page(title, snapshot, number, total=2):
    fig = plt.figure(figsize=(11.69, 8.27), facecolor="white")
    fig.text(.055, .947, "EQUALIZER  /  PORTFOLIO REVIEW", color=TEAL, fontsize=9, weight="bold")
    fig.text(.055, .895, title, color=NAVY, fontsize=21, weight="bold")
    fig.add_artist(plt.Line2D([.055, .945], [.86, .86], transform=fig.transFigure, color="#dce4e9"))
    identity = ", ".join(str(p) for p in snapshot.portfolios) or "No portfolio selected"
    fig.text(.055, .037, f"{short(identity, 65)}  |  Valuation: {snapshot.valuation_date or 'unavailable'}",
             fontsize=8, color=GREY)
    fig.text(.945, .037, f"Captured {snapshot.captured_at:%Y-%m-%d %H:%M} local  |  {number} / {total}",
             ha="right", fontsize=8, color=GREY)
    return fig


def short(value, length):
    text = " ".join(str(value).split())
    return text if len(text) <= length else text[:length - 3] + "..."


def table(ax, columns, rows, widths):
    ax.axis("off")
    if not rows:
        ax.text(0, .9, "No positions available.", color=GREY, fontsize=10, transform=ax.transAxes)
        return
    tbl = ax.table(cellText=rows, colLabels=columns, colWidths=widths, loc="upper left",
                   cellLoc="left", bbox=[0, 1 - .073 * (len(rows) + 1), 1, .073 * (len(rows) + 1)])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    for (row, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(NAVY if row == 0 else ("#f1f5f7" if row % 2 else "white"))
        cell.get_text().set_color("white" if row == 0 else NAVY)
        if row == 0:
            cell.get_text().set_weight("bold")
