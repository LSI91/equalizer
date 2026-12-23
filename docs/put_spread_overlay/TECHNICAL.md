# Dynamic Put Spread Overlay V1 / V1.1 — Technical Reference

Package: `helpers/put_spread_overlay/`. GUI: navigation view **Put Spread Overlay** in `streamlit_app.py`
(`ui.render_overlay_tab`). Tests: `tests/test_put_spread_overlay_{core,engine,ui}.py`.

## 1. Data flow

```
Bloomberg BLPAPI ──(explicit button / discovery CLI)──► SQLite cache db/overlay_market_data.db
                                                             │  (offline from here on)
app historical analysis (cumulative returns) ─► portfolio_integration ─► PortfolioInputs
                                                             │
                     load_market_data ─► MarketData (as-of aligned on SPX calendar)
                                                             │
           SurfacePricingEngine (per-date VolSurface, Black-76) ◄── engine.OverlayBacktest
                                                             │
                                  BacktestResult(daily, ledger, tranches, events, scenarios, quality)
                                                             │
                                     analytics / benchmarks / batch ─► ui dashboard A–G, exports
```

Bloomberg is never called by a backtest. A parameter change only re-runs the engine against the cache.

## 2. Market data

| Input | Bloomberg source | Convention |
|---|---|---|
| SPX spot | `SPX Index PX_LAST` | defines the trading calendar |
| VIX | `VIX Index PX_LAST` | **signal only**, same-day, never used as an option vol |
| IV surface | `SPX Index IVOL_MONEYNESS`, overrides `IVOL_MATURITY=MATURITY_{30,60,90,180,360,540,720}D`, `IVOL_MONEYNESS_LEVEL=MONEY_LVL_{50..150}_x` | percent vol; moneyness = strike/spot |
| Forwards | `SPX Index IVOL_IMPLIED_FORWARD` per maturity | index points |
| USD discounting | `USGG3M/6M/12M/2YR Index` | % bond-equivalent → continuous, linear in tenor, flat outside |
| FX | `USD{BASE} Curncy PX_LAST` | base units per USD |
| Cash rate | `SSARON` (CHF), `FDTR` (USD), `ESTRON` (EUR), `SONIO/N` (GBP) | % p.a.; or a fixed configured rate |

Cache (`market_data.MarketDataCache`): tables `series_meta` (security, field, overrides, units, role, source,
conventions, last fetch), `obs`, `coverage` (requested ranges, merged) and `fetch_log`. Properties:

* incremental — only `missing_ranges` are requested; `refresh=True` re-requests a range;
* error responses are logged and **never** stored; an empty refresh keeps existing observations;
* `invalidate(keys)` drops data explicitly;
* the alignment (`load_market_data`) is as-of: last observation ≤ t with a bounded age
  (`pricing.max_stale_trading_days`); VIX must be same-day. No backward filling from future data.
* **Forward plausibility filter**: a day's whole implied-forward curve is rejected when any tenor ≥ 180D implies
  |ln(F/S)|/T > `max_abs_forward_carry` (default 12% p.a.; clean 2005–2026 data peaks at 8.1%). Rejected days
  fall back as-of to the previous valid day; forwards are as-of filled as the **ratio F/S** times today's spot,
  so a stale forward keeps the last valid carry. Rejected dates are listed in
  `MarketData.diagnostics["rejected_forward_dates"]`. Live data: 2022-05-11 (+64% p.a. on every tenor) and
  2023-05-23 (+16% p.a.) are corrupt Bloomberg prints and are rejected.
* USD rates missing for a tenor on a date (e.g. `USGG12M` before 2008-06-04) are dropped from that day's
  discount curve; interpolation uses the remaining tenors.

Discovery: `python -m helpers.put_spread_overlay.discovery --start 2004-01-01` downloads the catalogue, runs
field search / field info, measures depth and completeness per series, compares synthetic prices with listed
SPX puts (e.g. `SPX US 12/20/24 P5000 Index`) and writes `MARKET_DATA_DISCOVERY_REPORT.md` and
`discovery_results.json` in this folder.

## 3. Volatility surface and pricing

* Internal coordinate: forward log-moneyness `k = ln(K/F(T))`.
* Per tenor: monotone PCHIP in total variance `w = σ²T` across `k`, built from the available Bloomberg levels.
* Across tenors: linear interpolation of `w` at fixed `k` (total-variance time interpolation); below 30D,
  constant implied vol at the same `k` from the first tenor (status `CONTROLLED_EXTRAPOLATION`, usable for
  marking). Because tranches overlap, most position-days contain one leg inside 30D, so the daily status is
  often `CONTROLLED_EXTRAPOLATION` even though every leg with more than ~30D to expiry is `INTERPOLATED`.
* Forward for arbitrary T: implied carry `c(T) = ln(F_T/S)/T`, linear in T.
* Black-76: `P = DF·[K·N(−d2) − F·N(−d1)]`. Strikes are absolute and fixed for each tranche's lifecycle.

Statuses (`vol_surface`): `OBSERVED` (on a grid node), `INTERPOLATED`, `CONTROLLED_EXTRAPOLATION`,
`STALE_MARK`, `INVALID`, `MISSING_DATA`. Rules:

* Low (OTM) wing: flat-vol extrapolation only within `controlled_extrapolation_moneyness_band` of the lowest
  available node; beyond → `INVALID`. Uncontrolled extrapolation is rejected by config validation.
* **Deep-ITM rule**: puts above the top node + band get the top-node vol, and are accepted as
  `CONTROLLED_EXTRAPOLATION` only when the price is insensitive to vol: `P(1.5σ) − P(0.5σ) ≤ tol·P`
  (`itm_vol_sensitivity_tolerance`, default 2%). Otherwise `INVALID`. Rationale: after crashes, hedges become
  deep ITM and are priced near intrinsic.
* Checks: vol within `[min_vol, max_vol]`, positive forward and DF, price within European bounds
  `[DF·max(K−F,0), DF·K]`, monotone in K, strike convexity and calendar total-variance monotonicity
  (warnings in `surface_warnings`).
* Trading requires `OBSERVED`/`INTERPOLATED` (plus `CONTROLLED_EXTRAPOLATION` if
  `allow_controlled_extrapolation_for_trading`). Short-strike optimisation only searches the reliable domain.
* **Stale-mark policy**: if an open leg cannot be priced, its last valid mark is carried for up to
  `max_stale_mark_trading_days` (status `STALE_MARK`), then `INVALID`. A value is never replaced by zero.
  Any `INVALID`/`STALE_MARK`/`MISSING_DATA` day makes the run `DEGRADED`; reconciliation breaks make it
  `RECONCILIATION_FAILED`.

`SurfacePricingEngine.quote_puts(date, strikes, expiry)` is the pricing interface; a listed-option engine
can implement the same method without strategy changes. `from_config` is the single constructor.

## 4. Strategy mechanics

* **Timing**: signal at close t; execution at close t + `execution_lag_trading_days` (≥ 1) using that day's
  surface. All conditions (VIX, coverage, limits, regime, pricing) are re-validated at execution.
* **Accumulation**: at most one executed purchase per calendar month; first eligible session; a cancelled
  order allows a later signal that month; missed months are not accumulated. VIX ≤ `max_entry_vix` is a hard
  condition. Target per §9.3 of the mandate (`notional.accumulation_target`), then gross-coverage and rolling
  12-month long-premium limits. `K = S × moneyness`; expiry = execution + N months, rolled back to a weekday.
  Quantity = notional / (K × multiplier × FX); integer mode rounds down.
* **Effective notional** (`notional.effective_notional`): `Long − Short × min(recovery, cap)`; recovery fixed at
  short execution: `(short bid − commission pts) / (long ask + commission pts)`. Base-currency recovery is
  tracked separately.
* **Monetisation**: highest applicable regime at signal, re-checked at execution; maximum short strike
  `K_long × (1 − discount)`; optimiser (`notional.optimize_short_strike`) scans a deterministic grid
  (`strike_grid_step_points`) downward and picks the lowest reliable strike meeting the recovery target net of
  costs; otherwise sells at the regime strike. Invalid pricing at the regime strike → skip, logged.
  Existing spreads are never modified.
* **Exits**: outright longs held to maturity. Spreads closed when
  `(long bid − short ask − costs) / max payoff ≥ early_exit_spread_value_ratio`, re-validated at execution.
  No automatic re-hedging.
* **Settlement**: synthetic cash settlement on the SPX close of the expiry date (last close ≤ expiry),
  exactly once per tranche. This approximates — and is not — listed SPX AM (SET) / PM settlement.
* **Costs**: `conservative` — buy at ask, sell at bid, `half_spread = max(pct × mid, min points)`, plus
  commission per contract and FX conversion bps; `research` — mid, zero costs. The mode is recorded in
  every result.

## 5. Accounting

* Separate base-currency cash account starting at 0. USD flows converted at the execution/settlement FX.
* `OverlayContribution = Cash + LongMV − ShortLiabilityMV` (liabilities positive, subtracted).
  `HedgedNAV = OriginalNAV + OverlayContribution`. Buying/selling only creates P&L equal to costs and
  mid-vs-execution differences.
* Interest: previous balance × (rate known at t−1 + deposit/funding spread) × days / basis.
* Daily reconciliation: contribution = cumulative cash flows + interest + option MV; breaks flagged.
* Sizing basis = original NAV (or exposure) **excluding** the overlay, avoiding recursive sizing.
  Gross equity exposure uses the static equity share of exposure, as the historical analysis does.
  Beta-adjusted sizing uses a rolling Dimson beta estimated only with data before t; if unavailable the run
  is refused (no substitution).
* Returns: time-weighted (`analytics.twr_returns`), external flows excluded.

## 6. Daily lifecycle (engine.run)

1 load point-in-time data → 2 accrue interest → 3 expiries → 4 reprice → 5 pending exits → 6 pending shorts →
7 coverage → 8 pending long purchase → 9 revalue → 10 exit signals → 11 short signals → 12 accumulation
signal → 13 queue orders → 14 metrics/Greeks → 15 reconcile → 16 record ledger/events/state.

## 7. Analytics and research tools

`analytics.summary` (performance incl. VaR/ES, drawdowns, stress windows, inventory/below-minimum episodes,
passive vs purchase-caused max-coverage breaches, monetisation by regime incl. first-regime concentration,
exits, costs/financing, Greeks), `scenario_summary` (instantaneous SPX shocks; portfolio loss labelled beta 1),
`lombard_impact` (user-parametrised). `benchmarks.BENCHMARKS` (8 configuration transforms of the same engine),
`batch.run_grid / pareto_front / walk_forward` (invalid combinations reported, never corrected).

## 8. Known limitations and outstanding issues

1. **Synthetic vs listed prices** (live discovery, 8 expired listed SPX puts): median mean-absolute relative
   error 6.7%; the synthetic surface is slightly cheap (−0.5 to −1.1 vol pts). Only 8–65% of days fall inside
   the listed bid/ask, while the listed half-spread (1.5–2.8% of mid) is consistent with the 2% default.
   Treat results as an approximation of listed execution. See `MARKET_DATA_DISCOVERY_REPORT.md`.
2. Synthetic options: theoretical strikes, fractional contracts by default, close-based settlement, cost model
   based on mid ± configured spread (no historical bid/ask surface).
3. Surface depth: wings 50–75% (and 85%) only from 2010-10-19; 80–120% from 2005. Before 2010-10 the reliable
   domain stops at 75% (80% node − 5% band): shorts struck at a ≥ 15% discount below a 90% long are near that
   edge, and when spot rallies after monetisation the short leg drifts below 75% and is marked `STALE_MARK`
   then `INVALID` (live: 20 days in Sep–Oct 2007, run status `DEGRADED`). Post-2010 runs are `VALID`.
   No surface before 2005. `USGG12M` starts 2008-06-04 (curve uses the other tenors before that).
4. Treasury CMT yields used as the USD discount proxy; Bloomberg forwards embed carry so DF only scales
   premiums.
5. Portfolio NAV is rebuilt from the static-weight historical analysis; there is no historical NAV, leverage
   or Lombard series in the app. External flows are supported only via the CSV upload.
6. Scenarios are instantaneous, at constant (or shifted) vol, and assume portfolio beta 1 for the loss
   comparison.
7. Walk-forward windows start from flat inventory.

## 9. Live validation results (cached Bloomberg data, default configuration)

Portfolio: SPX price index converted to CHF, initial NAV 100m CHF, sizing basis = NAV, conservative costs.
Runtimes: 2005–2026 (5,526 days) 61 s per run, all benchmarks 152 s; 2010-10–2026 32 s / 104 s.

| Metric | 2005-01 → 2026-12 | 2010-10 → 2026-12 |
|---|---|---|
| Quality | DEGRADED (20 INVALID, 18 STALE_MARK days, 2007) | VALID |
| CAGR original → hedged | 7.20% → 6.83% | 11.25% → 10.78% |
| Max drawdown original → hedged | −58.8% → −60.0% | −37.0% → −36.2% |
| Average effective coverage / % days unhedged | 25.5% / 21% | 27.3% / 15% |
| Tranches / % monetised / avg premium recovery | 156 / 35% / 50% | 124 / 41% / 48% |
| Monetisations in first VIX regime | 74% | 76% |
| Early exits | 0 | 0 |
| Overlay P&L p.a. (% NAV) / max financing (% NAV) | −0.82% / 12.2% | −0.87% / 10.6% |

Observations (economic, not defects):

* **GFC**: VIX stayed above 16 from mid-2007, so no tranches were bought; inventory expired before the
  Sep 2008 – Mar 2009 drawdown (overlay slightly negative in that window). The same entry gate limits the
  protection in Feb–Apr 2020 and 2022.
* **Short-strike optimiser is inactive at defaults**: the regime-maximum strike (15% below the long) recovers
  ~50% of the long premium on average, so the 100% target is never met and the maximum strike is sold;
  benchmarks 4 (fixed strike) and 5 (optimised) are identical. Lower targets or deeper long strikes change this.
* **Early exit never triggers** at 90% of maximum spread value; benchmark 6 equals the configured strategy.
* Cash is negative on every day (premium spent always exceeds premium received); funding cost ≈ 2.7–2.8m CHF.
* Benchmarks: VIX-timed long puts (3) and the dynamic strategy have similar cost; static monthly puts (2) and
  static spreads (8) give the best drawdown reduction (+1.9pp / +1.6pp, 2005 start) at higher cost.

## 10. V1.1 — structural minimum coverage and time-dependent premium recovery

V1.1 is a targeted extension of the V1 engine. Cache, surface, pricing, portfolio integration, cash/financing
accounting and the effective-notional formula are unchanged. `StrategyConfig.legacy_v1()` (GUI button
"Reset to legacy V1") reproduces V1 bit-for-bit; V1 configuration dictionaries without the new keys are
migrated to legacy values on load (`config.from_dict`), so stored V1 runs keep their meaning.

### 10.1 Structural vs opportunistic accumulation (`notional.structural_opportunistic_target`, `engine._plan_long_v11`)

```
min_target = min_cov × B ;  max_target = max_cov × B ;  monthly = max_target / maturity_months
structural    = max(0, min_target − eff)
opportunistic = max(0, min(max_target − eff − structural, monthly − structural))  if month free and VIX ≤ max_entry_vix else 0
total         = structural + opportunistic
```

* With `minimum_coverage_override = true` the structural leg is evaluated **every trading day, at any VIX**
  and does not consume the month's discretionary purchase (the month is marked used only when the purchase
  was monthly-eligible: month free and VIX ≤ `max_entry_vix`). With `false` (legacy) the structural leg exists
  only inside the monthly, VIX-gated purchase.
* `structural_minimum_trade_coverage` (default 0.5 % of basis) is a no-trade band: a deficit smaller than this
  is not traded on its own (avoids daily micro-purchases from NAV/FX drift). Days below the minimum by less
  than the band are classified `ROUNDING`.
* **Signal (t)**: coverage is computed *as if* tranches expiring on or before the execution date and spreads
  pending exit were already gone (known expiries anticipated). **Execution (t + lag)**: the deficit, VIX,
  month usage, gross-coverage limit, premium budget and pricing are recomputed from that day's state;
  at most one pending long order exists at any time (deduplication).
* Gross-coverage and rolling premium limits cut the opportunistic component first; contract rounding is
  applied last. Each purchase records `purchase_category`
  (`STRUCTURAL_REPLENISHMENT` / `OPPORTUNISTIC_MONTHLY_ACCUMULATION` / `COMBINED_ACCUMULATION`),
  `deficit_trigger` (`initial`, `expiry`, `short_monetization`, `early_exit`, `nav_fx_drift`),
  `coverage_before/after`, `vix_above_entry_threshold` and `limited_by`.
* Daily `undercoverage_cause` when effective coverage < minimum: `PENDING_EXECUTION`, `ROUNDING`,
  `MISSING_DATA`, risk-limit / pricing codes, `LEGACY_VIX_RESTRICTION`, `LEGACY_MONTHLY_RESTRICTION`,
  `END_OF_BACKTEST`.

### 10.2 Monetisation eligibility controls

* `minimum_long_holding_period_trading_days` (default 20): a long put cannot be monetised until this many
  trading sessions after its execution (checked at signal and at execution; applies to every new long).
* `require_new_vix_regime_event_after_entry` (default false): monetisation additionally requires an upward
  crossing of the regime index (below-first-regime → regime 0, 0 → 1, …) observed at a close strictly after
  the entry date. Continuous eligibility from an already-elevated VIX is not sufficient.
* `0` and `false` reproduce V1. Blocked days are counted per tranche (`holding_blocked_days`,
  `regime_event_blocked_days`, `hurdle_blocked_days`) and one `SHORT_SIGNAL_BLOCKED` event per tranche/reason
  is logged.

### 10.3 Recovery target (`notional.recovery_target`)

```
remaining_fraction = clip((expiry − valuation) / (expiry − entry), 0, 1)        # calendar days, actual contract life
target = min_rec + (init_rec − min_rec) × remaining_fraction ** exponent        # mode = time_decay
target = init_rec                                                                # mode = fixed, or exponent = 0
```

Endpoints are explicit: exponent 0 returns `init_rec` even at expiry (0⁰ treated as 1); valuation ≥ expiry
returns `min_rec`; a zero-length contract returns `min_rec`. Validation (errors, never silently corrected):
mode ∈ {fixed, time_decay}, `init_rec > 0`, `0 ≤ min_rec ≤ init_rec`, finite `exponent ≥ 0`.

### 10.4 Execution policies (`recovery_execution_policy`)

Both policies solve: minimise `K_short` s.t. `K_short ≤ K_long(1 − regime discount)`,
`net short premium ≥ target × all-in long premium`, strike inside the reliable pricing domain
(`INTERPOLATED` / controlled extrapolation, same rules as V1), matched quantity, identical expiry.

* `optimization_only`: target achievable → lowest qualifying strike; otherwise sell at the regime strike (V1).
* `minimum_recovery_hurdle`: target achievable → lowest qualifying strike; otherwise keep the outright long and
  re-assess the next day.

Target, regime and strike are recomputed at execution.

### 10.5 Inventory accounting (unchanged)

`effective = long_notional − short_notional × min(actual_recovery, offset_cap)`, where actual recovery is
fixed at the short execution. The dynamic target never enters this formula. The ledger records actual
recovery, target, actual/target, capped recovery, `full_original_premium_recovered` and
`dynamic_target_achieved` separately.

### 10.6 Diagnostics (`diagnostics.py`, dashboard tab "H · V1.1 diagnostics")

* `executed_shorts` — executed monetisations with age, life fraction, recovery vs target, regimes, moneyness.
* `recovery_opportunities` — read-only daily re-pricing of every tranche from entry to original expiry
  (including after actual monetisation): available recovery at the 15 / 17.5 / 20 % regime strikes, at the
  applicable regime strike and the optimised strike, flagged `unmatched_active` and `actual_eligible`
  (VIX in a regime, holding period met, unmatched). Uses copies of the result; strategy state is never mutated
  (tested).
* `bucket_stats` — calendar-day and normalised-age buckets, observation- and tranche-weighted (each tranche
  first averaged within the bucket), mean/median/P10–P90/max, premium-weighted recovery,
  full-recovery and target-achievement rates, small-sample flag (< 10 tranches).
* `utilization_table/diagnostics`, `verify_utilization` (independent re-pricing of the executable spread
  liquidation value), `hold_to_maturity_counterfactual` for early-closed spreads.
* `replenishment_diagnostics` — purchases by category/trigger, VIX-bypass purchases, undercoverage days by
  cause, material breaches after the initial ramp (excluding `ROUNDING`), monetisation→replenishment cycles,
  blocked days.
* `research.py` / `research_report.py` — staged research runner (Stages A/B/C, both periods, stress windows)
  and report generator (`research_v11/`).

## 11. V1.1 historical results (summary)

Full tables, charts and interpretation: `research_v11/RESULTS.md` and `research_v11/TABLES.md`. In-sample only;
no configuration is recommended from them.

| Start 2005 (DEGRADED pre-2010) | CAGR | Max DD | Econ. cost | Longest material breach | Shorts | Avg recovery | GFC window max DD | COVID window max DD |
|---|---|---|---|---|---|---|---|---|
| Unhedged | 7.20 % | −58.8 % | — | — | — | — | −58.1 % | −33.9 % |
| A0 legacy V1 | 6.83 % | −60.0 % | 33.3m | 638 d | 54 | 50 % | −59.3 % | −31.8 % |
| A4 mandatory, H=20, fixed 100 %, opt-only | 6.76 % | −57.5 % | 39.7m | 1 d | 137 | 42 % | −56.3 % | −31.5 % |
| B2 linear 100→20 %, opt-only (V1.1 default) | 6.76 % | −57.5 % | 39.9m | 1 d | 138 | 41 % | −56.3 % | −31.5 % |
| B3 linear 100→20 %, hurdle | 6.71 % | −57.9 % | 43.8m | 2 d | 30 | 66 % | −56.3 % | −30.4 % |
| B4 fixed 100 %, hurdle | 6.70 % | −57.7 % | 44.8m | 1 d | 14 | 102 % | −55.5 % | −29.9 % |

* Mandatory coverage removes the 2008 gap (overlay +2 % of NAV in the GFC window instead of −0.2 %) at a cost
  of ~0.07–0.12 pp CAGR, mostly structural purchases at VIX ~26.
* The holding period reduces monetisation→replenishment cycles (27 → 16 → 10 for H = 0/20/40); the
  regime-event rule rarely binds.
* With `optimization_only` the time-decaying target changes almost nothing (the regime strike is still sold in
  ~92 % of cases). The hurdle policy is the economically distinct choice: far fewer VIX 25–30 sales, better
  COVID protection and ES, ~0.05–0.08 pp more CAGR drag.
* 100 % recovery is rare for economic reasons (post-2010: available on ≤ 1.4 % of eligible days, ≤ 8.5 % of
  tranches ever reach it); pre-2010 the regime strike is often outside the reliable surface (data limitation).
* Early exits now occur (7–9 executed; max utilisation 93 %); V1 spreads never exceeded 83 %.

Additional V1.1 limitations: in-sample single path; pre-2010 monetisation statistics are data-constrained;
hindsight "best later recovery" overstates the value of waiting; the 0.5 % structural band and fractional
contracts are operational assumptions.
