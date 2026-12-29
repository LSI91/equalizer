"""Charts drawn from the selected implementation's existing analytical outputs."""

from copy import deepcopy

import pandas as pd

from helpers import alternatives
from . import layout


def option_curves(idea):
    # Existing helpers expect private pricing inputs and may modify their arguments.
    return alternatives.payoff_curve(deepcopy(idea)), alternatives.greeks_curve(deepcopy(idea))


def draw(fig, kind, item):
    if kind == "share":
        ax = fig.add_axes([.57, .31, .36, .34])
        values = pd.to_numeric(pd.Series([item.get("Weight now"), item.get("Target"),
                                          item.get("Weight after")]), errors="coerce")
        if values.notna().any():
            ax.bar(["Current", "Target", "After"], values * 100, color=layout.TEAL)
            ax.set_ylabel("% of sleeve", fontsize=8)
            ax.set_title("Engine weights (after: hypothetical)", fontsize=9)
            ax.tick_params(labelsize=8)
        else:
            ax.axis("off")
            ax.text(0, .6, "Weight chart unavailable.", fontsize=9, color=layout.GREY)
        return
    try:
        payoff, greeks = option_curves(item)
        ax = fig.add_axes([.58, .50, .35, .22])
        for col in ("Alternative CHF", "Shares CHF", "Barrier not hit CHF"):
            if col in payoff:
                ax.plot(payoff["Spot %"] * 100, payoff[col], label=col)
        ax.set_title("Expiry P&L (CHF)", fontsize=9)
        ax.legend(fontsize=6, loc="best")
        ax.tick_params(labelsize=7)
        ax = fig.add_axes([.58, .22, .35, .19])
        for col in ("Delta (shares)", "Shares only delta"):
            if col in greeks:
                ax.plot(greeks["Spot %"] * 100, greeks[col], label=col)
        ax.set_title("Pre-expiry delta (shares)", fontsize=9)
        ax.set_xlabel("Spot move %", fontsize=8)
        ax.legend(fontsize=6, loc="best")
        ax.tick_params(labelsize=7)
    except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError) as exc:
        fig.text(.58, .53, layout.short(f"Option charts unavailable: {exc}", 55),
                 fontsize=8, color=layout.GREY)
