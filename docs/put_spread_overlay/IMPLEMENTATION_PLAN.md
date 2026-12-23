# Dynamic Put Spread Portfolio Overlay V1 / V1.1 — Implementation Plan

Status: living document. Updated as phases complete (see "Outstanding issues" at the end).

> Developed in the portviz checkout and ported unchanged to equalizer (same analytics pages, session state and
> Python environment). The only equalizer-specific integration is the navigation page described below.

## 1. Repository architecture assessment

| Area | Finding | Consequence for the overlay |
|---|---|---|
| Entry point | `streamlit_app.py` (`st.navigation` with an "Analytics" page group; Equalizer workflow pages in `equalizer_tabs.py`) | Overlay UI lives in `helpers/put_spread_overlay/ui.py`; the app only gets a new **Analytics → Put spread overlay** page (lazy import) that reuses the Pre-trade check analysis held in session state. Unrelated to the Equalizer **Overlay book** page (`helpers/overlays.py`, live overlay positions). |
| Historical analysis engine | `get_portfolio_data()` in `streamlit_app.py`: current position weights (CHF exposure) applied to daily Bloomberg close returns, FX-adjusted to CHF, start/end date chosen by the user. Output: `cumulative_returns` series with a `DatetimeIndex`. | The overlay consumes this series (no change to it). The original NAV series is rebuilt forward from an explicit initial NAV, so the sizing basis is always point-in-time. |
| NAV / exposure / leverage | Exposure per position (`ExpoCHF`), no historical NAV, leverage or financing series in the historical analysis. Lombard metrics exist only as a *current* snapshot (`helpers/financing.py`, `property_capacity*.py`). | Historical Lombard coverage impact is offered only with explicit user inputs (loan, lending rate) and options at zero lending value by default. |
| Bloomberg | Direct `blpapi` usage in `PortfolioHelpers`; shared session in `data_cache.bloomberg_session()`. Historical helper silently falls back to Yahoo. | The overlay has its own explicit-error BLPAPI historical fetcher (overrides, field exceptions, entitlement errors) that reuses the shared session when it is available. No silent fallback. |
| Caching | `st.cache_data` + SQLite `db/portviz.db` (`price_store`, one row per identifier/field/date). | Same technology (SQLite) in a separate file `db/overlay_market_data.db`, with series metadata and requested-range coverage tables (needed for overrides, incremental updates, missing-range detection, refresh). |
| Option pricing | None (only IV fields read for display). | New Black-76 engine and volatility surface. |
| FX | `USDCHF Curncy`, `EURCHF Curncy` PX_LAST histories. | Overlay uses `USD{BASE} Curncy` history from its own cache (base = CHF in the app). |
| GUI | Streamlit 1.58, Plotly charts, `st.session_state` namespaced per workflow. | Overlay section uses the same stack; results are stored in its own session-state namespace. |
| Configuration persistence | Equalizer parameters and overlay book use JSON under `config/`. | Named overlay configurations persisted as JSON under `db/put_spread_overlay_configs/` (git-ignored, like other local state). |
| Tests | `unittest` modules in `tests/`, no Bloomberg needed, run per module. | New `tests/test_put_spread_overlay_*.py` modules, synthetic fixtures only. |

## 2. Module layout (`helpers/put_spread_overlay/`)

| # | Responsibility | Module |
|---|---|---|
| 1 | Strategy configuration, validation, JSON persistence | `config.py` |
| 2 | Bloomberg retrieval (explicit errors, overrides) | `bloomberg.py` |
| 2b | Bloomberg discovery & diagnostics utility + report | `discovery.py` |
| 3 | Historical cache (SQLite) + offline loader | `market_data.py` |
| 4 | Volatility surface construction & quality controls | `vol_surface.py` |
| 5 | Black-76 pricing, Greeks, pricing-engine interface | `pricing.py` |
| 6 | Tranche state & inventory model | `positions.py` |
| 6b | Effective notional, sizing, strike optimisation (pure functions) | `notional.py` |
| 7–9 | Trade execution simulation, cash & financing accounting, orchestration | `engine.py` |
| 10 | Portfolio integration (NAV / sizing basis series) | `portfolio_integration.py` |
| 11 | Performance, inventory, monetisation, exit, cash, Greeks analytics | `analytics.py` |
| 11b | Benchmarks, batch runs, grids, walk-forward, Pareto | `benchmarks.py`, `batch.py` |
| 12 | Streamlit configuration panel and results dashboard | `ui.py` |

## 3. Phases

1. **Discovery** — Bloomberg field search, historical probes, discovery report (`discovery.py`, `MARKET_DATA_DISCOVERY_REPORT.md`).
2. **Foundations** — config, cache, surface, Black-76, tranche model, accounting.
3. **Strategy engine** — accumulation, effective inventory, monetisation with optimisation, exits, settlement, risk limits.
4. **Integration & analytics** — NAV integration, reconciled analytics, benchmarks, batch.
5. **GUI** — configuration panel, cache status, dashboard sections A–G, ledger export.
6. **Validation** — unit/integration/look-ahead tests, live Bloomberg download, listed-option comparison, profiling, representative backtests.

## 4. Key architectural decisions

* **Surface source.** Bloomberg LIVE `IVOL_MONEYNESS` with history overrides `IVOL_MATURITY` ∈ {30D, 60D, 90D, 180D, 360D, 540D, 720D} and `IVOL_MONEYNESS_LEVEL` ∈ {50 … 150}% (strike / spot). Constant-maturity tenors are preferred over the `nTH_MTH_IMPVOL_x%MNY_DF` fields, which are *listed-expiry* (rolling) tenors.
* **Forward.** `IVOL_IMPLIED_FORWARD` per constant maturity (same LIVE engine) → implied carry `c(T) = ln(F/S)/T`, linearly interpolated in T.
* **Discounting.** US Treasury constant-maturity yields (`USGG3M`, `USGG6M`, `USGG12M`, `USGG2YR`) converted to continuous compounding, linear in tenor, flat outside. Bloomberg's implied forward already embeds carry, so the DF only scales premiums.
* **Internal coordinate.** Forward log-moneyness `k = ln(K/F(T))`; smile interpolation with monotone PCHIP in total variance per tenor; linear interpolation in total variance across tenors at fixed `k`; flat-vol extrapolation only inside a configured controlled band; otherwise `INVALID`.
* **Calendar / timestamps.** All inputs are end-of-day closes. Signals use day-t close; orders execute at the close of day t + lag (lag ≥ 1 trading session) on that day's surface. Trading calendar = days with a valid SPX close. Other series are aligned "as-of" (last observation ≤ t, bounded staleness) — never forward-filled from future data.
* **Sizing reference.** Original portfolio NAV (or exposure), excluding the overlay, rebuilt forward from an explicit initial NAV and the existing analysis' daily returns.
* **One sign convention.** Option liabilities are stored as positive amounts and subtracted (`OverlayContribution = Cash + LongMV − ShortLiabilityMV`).
* **Benchmarks** are configuration transforms of the same engine (no duplicated engine).
* **Storage.** Separate SQLite file to avoid coupling with `price_history` (which feeds the Scenario factor universe).

## 5. Assumptions

* Synthetic European SPX puts, cash-settled on the SPX **close** of the expiry date (approximation of listed AM/PM settlement).
* Synthetic expiry = execution date + N calendar months, rolled back to the preceding weekday; settlement uses the last SPX close on or before expiry.
* Contract multiplier 100 (validated via `OPT_CONT_SIZE`), configurable.
* Transaction costs: configurable half-spread (% of mid with a points floor), per-contract commission, FX conversion bps; `research` mode forces zero costs.
* Cash interest: CHF SARON (`SSARON Index`) by default, ACT/360, rate known at t−1, configurable deposit/funding spreads.

## 6. Data limitations (from live discovery, 2026-12-22)

* Deep wing moneyness levels (50–75%, 85%) exist only from 2010-10-19; 80–120% from 2005-01-03. Pre-2010-10 backtests therefore have a narrower reliable strike domain (short-strike optimisation is bounded accordingly; deep OTM marks may be `INVALID`).
* No IV surface before 2005 → no backtest before 2005.
* Listed SPX option bid/ask history is available for expired contracts (used for validation, not trading).
* `USGG12M` only from 2008-06-04; SSARON ~98% complete (gaps ≤ 4 days, covered by as-of staleness).
* Bloomberg `IVOL_IMPLIED_FORWARD` has corrupt prints on 2022-05-11 and 2023-05-23 (rejected by the forward plausibility filter).

## 7. Status and outstanding issues

| Phase | Status |
|---|---|
| 1 Discovery | Done live (2026-12-22): 148 series cached in `db/overlay_market_data.db`; report and JSON in this folder. Corrupt implied forwards (2022-05-11, 2023-05-23) found and filtered (`TECHNICAL.md` §2). |
| 2–4 Engine, accounting, analytics, benchmarks, batch | Implemented; covered by `tests/test_put_spread_overlay_core.py` and `tests/test_put_spread_overlay_engine.py` (synthetic fixtures). |
| 5 GUI | Implemented (`ui.py`); validated headlessly with `streamlit.testing` in `tests/test_put_spread_overlay_ui.py`, including an offline cache → run → dashboard path. |
| 6 Validation on live data | Done: listed-option comparison (median error 6.7%, synthetic slightly cheap) and representative 2005/2010 backtests plus benchmarks; results in `TECHNICAL.md` §9. Open: pre-2010 low-wing marks (`DEGRADED` 2007 days), no historical bid/ask surface. |

Detailed limitations: `TECHNICAL.md` §8. User instructions: `USER_GUIDE.md`.

## 8. V1.1 — structural minimum coverage and time-dependent premium recovery

Scope: three findings from the V1 live results (unhedged through 2008 because the minimum was VIX-gated;
~50 % average recovery irrespective of hedge age; no early exits). Targeted changes only; the cache, surface,
pricing, portfolio integration and accounting are untouched. Design details: `TECHNICAL.md` §10.

| Change | Module(s) |
|---|---|
| New config keys (`minimum_coverage_override`, `structural_replenishment_frequency`, `structural_minimum_trade_coverage`, holding period, regime-event rule, `recovery_execution_policy`, `premium_recovery_target`), validation, V1 dictionary migration, `StrategyConfig.legacy_v1()` | `config.py` |
| Structural/opportunistic sizing, recovery-target curve, policy-aware strike optimiser, purchase categories | `notional.py` |
| Tranche fields: origin, deficit trigger, recovery target/achievement, blocked-day counters, max utilisation | `positions.py` |
| Daily structural evaluation with anticipation of known expiries/exits, execution-date re-sizing, order deduplication, undercoverage causes, eligibility controls, policies, utilisation tracking | `engine.py` |
| Executed shorts, opportunity set and counterfactual trajectories (read-only), bucket statistics, heatmaps, utilisation verification, hold-to-maturity counterfactual, replenishment diagnostics | `diagnostics.py` (new) |
| V1.1 KPIs | `analytics.py` |
| Benchmark `9_legacy_v1` | `benchmarks.py` |
| GUI widgets, "Reset to legacy V1", dashboard tab H | `ui.py` |
| Staged research runner and report | `research.py`, `research_report.py` (new) |
| Tests | `tests/test_put_spread_overlay_v11.py` (new), `..._engine.py`, `..._ui.py` |

V1.1 defaults: override on, daily structural evaluation, 0.5 % no-trade band, holding period 20 sessions,
regime-event rule off, `optimization_only`, linear time decay 100 % → 20 %. Long moneyness, maturity, VIX
thresholds, regime discounts and the 90 % exit threshold are unchanged.

### 8.1 Assumptions

* The structural no-trade band (0.5 % of basis) is an operational assumption; days inside the band are
  classified `ROUNDING`, not as material breaches.
* Holding period counted in trading sessions from the long execution date; regime crossings are observed on
  closes strictly after the entry date.
* Recovery-target age uses calendar days and the tranche's actual contract life.
* Under the hurdle policy an unexecuted signal is simply re-assessed the next day (no queue).
* The floor (20 %) and exponent (1) are research parameters, not calibrated values.

### 8.2 Status

| Item | Status |
|---|---|
| Engine, config, diagnostics, GUI | Done. Legacy V1 reproduction verified bit-identical against commit `7204300` (ledger, daily series, KPIs). |
| Tests | 33 new V1.1 tests (including all numerical cases of the mandate), UI tests extended; all modules pass. |
| Historical research | Done on the cached Bloomberg data, 26 unique configurations × 2 periods: `research_v11/RESULTS.md` (interpretation) and `research_v11/TABLES.md` (generated tables, charts). |

### 8.3 Outstanding issues

* No configuration is recommended: all comparisons are in-sample (2005–2026, one path, a 100 % SPX proxy).
  Walk-forward / block-bootstrap validation is still required.
* The regime strike is outside the reliable pricing domain on 26–50 % of eligible days (see
  `RESULTS.md` §6 for the period split); those opportunities are skipped, not priced.
* The 0.5 % structural band dominates the raw "days below minimum" count; it should be studied together with
  integer-contract execution.
* Listed-option validation covers 8 contracts; the recovery distributions inherit the synthetic surface's
  ~0.5–1 vol-point cheapness.
