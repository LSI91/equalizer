# Put Spread Overlay — User Guide

## What it does

Adds an optional SPX put / put-spread hedge to a portfolio or an SPX or NDX index NAV and shows how it
would have changed NAV, drawdowns, costs and financing. The original analysis is never changed.
Results are **synthetic** (Black-76 on historical Bloomberg implied-volatility surfaces), not listed-option fills.

## Steps

1. **Overlay target.** Open **Analytics → Put spread overlay** (not the Equalizer *Overlay book* page).
   For **Portfolio**, use the current or post-trade portfolio from *Analytics → Pre-trade check*, or upload
   a CSV with `date,nav[,external_flow]`. For **SPX** or **NDX**, enter a starting NAV; no portfolio analysis
   or upload is needed. The index NAV tracks price returns (excluding dividends), converted from USD to the
   selected base currency. Gross equity exposure is 100% of index NAV. The hedge still uses SPX options
   and VIX, including when NDX is selected.
2. **Configuration.** Edit the parameters in the form and press **Apply configuration**. Invalid settings are
   listed and are never adjusted automatically; the backtest stays disabled until they are fixed. Turn on
   *Enable put spread overlay*. Save configurations by name to reuse them.
3. **Market data.** Choose the period (SPX surface history starts in 2005) and base currency.
   *Cache completeness* shows what is already stored, including the additional NDX closes when NDX is selected.
   Press **Download / update from Bloomberg** (Terminal must be logged in) to fill missing ranges; tick
   *Force refresh* to re-download. This is the only step that contacts Bloomberg.
4. **Run.** Choose benchmarks and press **Run backtest**. Changing parameters and re-running uses the local cache.
5. **Results.**
   * A — NAV, drawdown, performance, stress windows and the benchmark table.
   * B — effective/gross coverage, below-minimum and unhedged episodes.
   * C — monetisation statistics by VIX regime.
   * D — exits and settlements.
   * E — cash, premiums, costs, financing, plus an optional Lombard view.
   * F — Greeks and shock scenarios.
   * G — trade ledger, tranches, events, quality flags and downloads (CSV, Excel, JSON).
   * H — V1.1 diagnostics: coverage against the mandatory minimum, purchases by category
     (structural / opportunistic / combined) and replenishment trigger, undercoverage days by cause, executed
     premium recovery against the fixed and dynamic targets, maximum spread utilisation per spread, and a
     hold-to-maturity counterfactual for early-closed spreads. **Compute opportunity set** reprices every long
     put daily until its original expiry (also after it was monetised). The calculation is post-hoc and never
     changes the strategy. It shows recovery scatters, regime × hedge-age heatmaps, bucket statistics
     (observation- or tranche-weighted, small samples flagged) and counterfactual trajectories. It takes a few
     minutes for a 20-year run.
6. **Research (optional).** Use *Parameter sweep, Pareto front and walk-forward* with lines such as
   `accumulation.max_entry_vix: 14, 16, 18`.

## Reading the results

* **Effective coverage** is an inventory allocation measure (long strike notional less premium-funded short
  notional). It is not the amount of downside protection; use the scenario and Greek views for that.
* **Quality status** `VALID` means every open position was reliably priced. `DEGRADED` means some days used
  stale or invalid marks; tab G lists them.
* The cost mode (`conservative` or `research`) is shown in the header of every result.
* The VIX entry limit applies only to *opportunistic* monthly purchases. With **Mandatory minimum coverage**
  on (V1.1 default) the minimum effective coverage is restored daily at any VIX level. With it off (V1), the
  overlay can drop below its minimum, or be completely unhedged, after long volatile periods. Tab B reports
  these periods and tab H classifies them by cause (pending execution, missing data, risk limits,
  rounding, legacy VIX restriction).
* **Premium recovery** = net short premium / original all-in long premium. The *dynamic target* is used only
  to choose and gate the short strike. Effective notional always uses the *actual* recovery, capped at 100%.

## V1.1 parameters (form tabs *Accumulation* and *Monetisation*)

| Parameter | Default | Meaning |
|---|---|---|
| Mandatory minimum coverage | on | Daily structural replenishment up to the minimum, regardless of VIX/month |
| Structural minimum trade size | 0.5% of basis | Smaller deficits are not traded (classified ROUNDING) |
| Recovery target mode | time_decay | `fixed` = constant initial target |
| Initial / minimum recovery | 100% / 20% | Target at entry / at expiry |
| Decay exponent | 1 (linear) | 0 = fixed; > 1 faster early decay; < 1 slower |
| Recovery execution policy | optimization_only | `minimum_recovery_hurdle` keeps the outright long if the target is unattainable |
| Minimum long holding period | 20 trading days | No short sale against a long younger than this |
| Require new VIX regime crossing | off | Only monetise after an upward crossing into a regime after entry |

**Reset to legacy V1 rules** reproduces V1 exactly. It turns mandatory coverage off and sets the holding
period to 0, the regime-event rule off, a fixed 100% target and the optimisation-only policy.

## Defaults

Monthly 90%-moneyness 6-month puts when VIX ≤ 16, effective coverage 15–50% of NAV, with the 15% minimum
restored daily at any VIX (V1.1). Short puts are sold at discounts of 15%, 17.5% and 20% when VIX is ≥ 25,
≥ 30 and ≥ 35, but only against longs held for at least 20 trading days. The short strike is optimised for a
recovery target that decays linearly from 100% at entry to 20% at expiry. Spreads exit early at 90% of maximum payoff. Gross long coverage is capped at 150%. Costs
are conservative, with an execution lag of one session.

See `TECHNICAL.md` for methodology, conventions and limitations.
