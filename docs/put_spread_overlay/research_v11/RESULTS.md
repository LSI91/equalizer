# V1.1 historical research — results and interpretation

Generated tables and charts: [`TABLES.md`](TABLES.md), `kpis_all_variants.csv`, `stress_all_variants.csv`,
`*_diagnostics.json`, `recovery_investigation.json`, PNG charts. Reproduce with
`python -m helpers.put_spread_overlay.research --out docs/put_spread_overlay/research_v11 --workers 6`
(~25 min, 52 runs; identical configurations are de-duplicated by `config_hash`: B1 = A4, C_f20_e1_opt = B2,
C_f20_e1_hurdle = B3).

> **No configuration is recommended from these results.** Every figure below is in-sample on a single
> historical path (2005–2026) with a 100 % SPX proxy portfolio; differences between most V1.1 variants are
> a few basis points of CAGR and are within the noise of one path. Treat them as hypotheses for
> out-of-sample testing, not as a calibration.

## 1. Set-up

* Portfolio: 100m CHF, SPX price index converted to CHF, sizing basis = NAV, conservative costs (2 % half-spread,
  commission, FX bps), SARON cash interest/funding, 1-day execution lag — identical to the V1 live results.
* Unhedged reference: 2005 start CAGR 7.20 %, max DD −58.8 %; 2010-10 start CAGR 11.25 %, max DD −37.0 %.
* Periods: **2005-01-03 →** (pre-2010-10-19 surface is `DEGRADED`: no wings below 80 % moneyness) and
  **2010-10-19 →** (`VALID`). Both end 2026-12-18 (latest cached date).
* Unchanged across all variants: 90 % long moneyness, 6-month maturity, entry VIX 16, regimes 25/30/35 with
  15/17.5/20 % discounts, 15 %/50 % coverage band, 90 % early-exit threshold.
* Stage B/C common setting: mandatory minimum on, holding period 20 sessions, regime-event rule off
  (the specification's defaults, fixed *before* looking at Stage A).

## 2. Stage A — structural coverage (fixed 100 % target, optimisation-only)

Material breach = below minimum after the initial ramp, excluding `ROUNDING` (deficit < 0.5 % of basis).

| Start 2005 | CAGR | Drag | Max DD | ES99 impr. | Econ. cost (m) | Min cov. after ramp | Days mat. below min | Longest mat. breach | Longs / shorts | Avg recovery | Avg mon. age (d) | Cycles | Early exits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 V1 legacy | 6.83 % | −0.37 pp | −60.0 % | −0.03 pp | 33.3 | **0.0 %** | **1,841** | **638** | 156 / 54 | 50.1 % | 76 | 0 | 0 |
| A1 H=0 | 6.76 % | −0.44 pp | −57.6 % | +0.09 pp | 39.7 | 10.4 % | 175 | 2 | 328 / 155 | 44.7 % | 49 | 27 | 6 |
| A2 H=5 | 6.76 % | −0.44 pp | −57.6 % | +0.09 pp | 39.6 | 10.4 % | 189 | 2 | 328 / 151 | 45.0 % | 52 | 23 | 6 |
| A3 H=10 | 6.76 % | −0.44 pp | −57.6 % | +0.08 pp | 39.9 | 10.4 % | 170 | 1 | 321 / 139 | 43.8 % | 57 | 17 | 6 |
| A4 H=20 | 6.76 % | −0.44 pp | −57.5 % | +0.09 pp | 39.7 | 11.3 % | 173 | 1 | 329 / 137 | 41.7 % | 67 | 16 | 7 |
| A5 H=40 | 6.75 % | −0.45 pp | −57.7 % | +0.14 pp | 40.8 | 11.7 % | 153 | 2 | 310 / 108 | 40.9 % | 84 | 10 | 8 |
| A6 H=20 + regime event | 6.75 % | −0.45 pp | −57.8 % | +0.08 pp | 40.2 | 11.3 % | 145 | 1 | 309 / 123 | 41.7 % | 67 | 13 | 6 |

| Start 2010-10 | CAGR | Drag | Max DD | ES99 impr. | Econ. cost (m) | Min cov. after ramp | Days mat. below min | Longest mat. breach | Longs / shorts | Avg recovery | Cycles |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 V1 legacy | 10.78 % | −0.47 pp | −36.2 % | +0.16 pp | 37.1 | 0.0 % | 1,033 | 327 | 124 / 51 | 47.7 % | 0 |
| A1 H=0 | 10.67 % | −0.59 pp | −36.3 % | +0.14 pp | 45.8 | 12.3 % | 97 | 2 | 215 / 110 | 42.0 % | 23 |
| A4 H=20 | 10.66 % | −0.59 pp | −36.3 % | +0.16 pp | 46.2 | 12.6 % | 93 | 1 | 208 / 91 | 39.6 % | 12 |
| A5 H=40 | 10.65 % | −0.60 pp | −36.4 % | +0.22 pp | 47.0 | 12.5 % | 82 | 1 | 199 / 73 | 37.1 % | 4 |
| A6 = A4 (rule never bound) | 10.66 % | −0.59 pp | −36.3 % | +0.16 pp | 46.2 | 12.6 % | 93 | 1 | 208 / 91 | 39.6 % | 12 |

Findings:

1. **The 2008 gap is closed.** Legacy V1 had 0 % effective coverage for 638 consecutive sessions
   (Jan 2008 → mid-2009, `LEGACY_VIX_RESTRICTION`). With mandatory coverage the longest material breach is
   1–2 sessions (execution lag); the remaining "days below minimum" are pending executions (1-day lag) and
   sub-0.5 % `ROUNDING` drift. Minimum coverage after the ramp is 10–13 % (one-day dips after expiries and
   monetisations, before the replenishment executes).
2. **Cost**: mandatory coverage costs ~0.07 pp CAGR (2005) / ~0.12 pp (2010) more than legacy and ~6–9m more
   economic hedge cost, because 170+ structural purchases happen at an average VIX of ~26 (expensive vol).
3. **Drawdown**: full-period max DD improves 2.3–2.6 pp in the 2005 sample (the GFC) but is ~0.1 pp *worse* in the
   2010 sample, where the binding drawdown (COVID) was already covered by low-VIX inventory.
4. **Holding period**: it does what it is meant to — monetisation→replenishment cycles fall from 27 (H=0) to
   16 (H=20) to 10 (H=40), monetisation age rises from 49 to 84 days, max cycle chain from 4 to 2. The
   performance effect is negligible (≤ 1 bp CAGR); H=40 shows the largest ES improvement but also the highest cost.
5. **Regime-event rule**: binds on 521 tranche-days in the 2005-start run (mostly entries made while VIX was
   already elevated) and never in the 2010-start run — every post-2010 elevated-VIX episode outlasting the
   holding period contained a new upward regime crossing. Effect on outcomes is marginal.

## 3. Stage B — recovery methodology (H=20, mandatory minimum)

| Start 2005 | Target / policy | CAGR | Max DD | ES99 impr. | Cost (m) | Shorts | Avg / prem-wtd recovery | Target achieved | Full recovery | Avg strike discount | Mon. 25–30 / 30–35 / 35+ | Hurdle-blocked days |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 (=A4) | fixed 100 % / opt-only | 6.76 % | −57.5 % | +0.09 pp | 39.7 | 137 | 41.7 / 43.1 % | 2.2 % | 2.2 % | 16.3 % | 90 / 24 / 23 | 0 |
| B2 | linear 20 % / opt-only | 6.76 % | −57.5 % | +0.09 pp | 39.9 | 138 | 41.1 / 42.6 % | 11.6 % | 0.7 % | 16.5 % | 90 / 24 / 24 | 0 |
| B3 | linear 20 % / hurdle | 6.71 % | −57.9 % | +0.19 pp | 43.8 | 30 | 66.4 / 63.3 % | 100 % | 3.3 % | 22.0 % | 7 / 4 / 19 | 1,730 |
| B4 | fixed 100 % / hurdle | 6.70 % | −57.7 % | +0.25 pp | 44.8 | 14 | 102.4 / 100.9 % | 100 % | 100 % | 25.9 % | 0 / 1 / 13 | 1,682 |

| Start 2010-10 | CAGR | Max DD | ES99 impr. | Cost (m) | Shorts | Avg recovery | Target achieved |
|---|---|---|---|---|---|---|---|
| B1 (=A4) | 10.66 % | −36.3 % | +0.16 pp | 46.2 | 91 | 39.6 % | 1.1 % |
| B2 | 10.66 % | −36.3 % | +0.16 pp | 46.2 | 92 | 38.8 % | 9.8 % |
| B3 | 10.61 % | −36.3 % | +0.25 pp | 50.3 | 20 | 63.3 % | 100 % |
| B4 | 10.58 % | −36.3 % | +0.27 pp | 52.0 | 9 | 100.6 % | 100 % |

Findings:

* **Under `optimization_only` the time-decaying target barely changes behaviour** (B1 vs B2): the regime strike
  is still sold in ~92 % of cases; only the optimiser activates more often (8 % vs 1.5 % of shorts) and the
  "target achieved" statistic rises mechanically. Economic results are identical within 1 bp.
* **The hurdle policy is the economically different choice.** It suppresses most VIX 25–30 monetisations
  (90 → 7 → 0), keeps outright convexity, and achieves its target on 100 % of executed shorts by construction.
  It improves tail metrics (ES99 +0.10–0.16 pp vs B2; COVID hedged max DD −30.4 % / −29.9 % vs −31.5 %) but
  costs 0.05–0.06 pp CAGR (2005) / 0.05–0.08 pp (2010) more, because unmonetised longs decay to zero more often.
* B4 (fixed 100 % hurdle) is the purest "only sell when fully funded" policy: 14 shorts in 22 years.

## 4. Stage C — recovery sensitivity (initial target 100 %)

* `optimization_only`: CAGR 6.74–6.76 % (2005) / 10.64–10.66 % (2010), ~134–138 shorts in all nine
  floor×exponent combinations. Only the optimiser activity and the target-achievement statistic move
  (e.g. floor 0 %, exponent 2: 46 % achievement, average discount 18.7 %, average recovery 35.5 %). This is
  the expected consequence of policy A: the target selects the strike only when it is achievable.
* `minimum_recovery_hurdle`: the curve becomes the trading rule. Short count ranges from 19 (exponent 0.5)
  to 97 (floor 0 %, exponent 2). Lower/faster-decaying targets → more, cheaper monetisations, lower recovery
  (38 % at f0/e2 vs 74–87 % at e0.5), lower cost and lower ES improvement. The relationship is monotone and
  smooth; no combination dominates on both cost and tail protection.

| Hurdle, start 2005 | e = 0.5 | e = 1 | e = 2 |
|---|---|---|---|
| floor 0 % — shorts / CAGR / ES impr. | 22 / 6.70 % / +0.21 pp | 43 / 6.73 % / +0.19 pp | 97 / 6.74 % / +0.17 pp |
| floor 20 % | 19 / 6.70 % / +0.19 pp | 30 / 6.71 % / +0.19 pp | 67 / 6.75 % / +0.19 pp |
| floor 40 % | 19 / 6.70 % / +0.20 pp | 23 / 6.70 % / +0.21 pp | 42 / 6.73 % / +0.18 pp |

## 5. Stress windows

Hedged max drawdown within the window (unhedged in the header). Start 2005; the 2010-start results for the
post-2010 windows are within ~1 pp and rank the variants the same way (`stress_all_variants.csv`).

| Window | Unhedged | A0 legacy | A1 H0 | A4 H20 | A5 H40 | A6 | B2 | B3 | B4 |
|---|---|---|---|---|---|---|---|---|---|
| 2007-07 → 2009-03 (GFC, DEGRADED) | −58.1 % | −59.3 % | −56.2 % | −56.3 % | −56.5 % | −56.3 % | −56.3 % | −56.3 % | **−55.5 %** |
| 2011-07 → 2011-10 | −26.1 % | −25.5 % | −25.4 % | −25.4 % | −25.4 % | −25.5 % | −25.4 % | −25.4 % | −25.3 % |
| Q4 2018 | −20.1 % | −19.8 % | −19.8 % | −19.8 % | −19.9 % | −19.9 % | −19.8 % | −19.9 % | −19.8 % |
| COVID-19 | −33.9 % | −31.8 % | −31.9 % | −31.5 % | −30.9 % | −31.6 % | −31.5 % | −30.4 % | **−29.9 %** |
| 2022 | −19.7 % | −21.4 % | −20.6 % | −20.8 % | −20.6 % | −20.8 % | −20.8 % | −20.9 % | −21.1 % |

Overlay P&L in the window (% of NAV): GFC A0 −0.24 % vs +1.8–2.2 % for all mandatory variants; COVID
A0 +4.7 %, B2 +5.3 %, B3 +6.7 %, B4 +7.3 %; 2022 A0 −0.19 % (coverage fell to 0 %), mandatory +0.6–0.9 %.

* The **2022** bear market is a slow grind with VIX peaking at 36: every hedged variant does worse than unhedged
  on window max DD; mandatory coverage reduces but does not remove that cost. A 10 %-OTM 6-month put is
  structurally weak against slow drawdowns.
* **2011 / Q4 2018**: inventory was already above the minimum; V1.1 changes nothing material.

### 2007–2009 demonstration (`gfc_2007_2009.png`, `gfc_transactions_*.csv`)

Legacy V1 executed 22 transactions in 2007–2009 (7 purchases); effective coverage reached 0 % at the start of
2008 and stayed there through the Lehman crash and the March 2009 low. B2 executed 149 (66 purchases, many of them
structural replenishments at VIX 20–80, 29 short sales, 8 early spread closes, 46 expiries) and held ~15 % effective
coverage throughout; gross long coverage oscillated between 15 % and 29 % as shorts released effective capacity.
Cumulative overlay P&L rose ~+3.5 pp of NAV from Sep 2008 to Mar 2009; overlay cash bottomed at about −4.5 % of NAV
in Oct–Nov 2008 (structural purchases at very high implied vol) before monetisations and settlements refilled it.

## 6. Premium recovery — why 100 % is rare

Checks (`recovery_investigation.json`, all three detailed variants):

| Check | Result |
|---|---|
| Premium units (recomputed recovery vs ledger) | max abs diff 2e-16 |
| FX effect (base-ccy minus USD-points recovery) | −0.6 to +0.4 pp |
| Matched quantities / identical expiries | always true |
| Cost drag on short premium | 0.8–1.4 pp of recovery |
| Long entry spread | 2.0 % of mid (as configured) |
| Mid vs executable recovery gap | 0.6–0.9 pp |
| Tranches whose long put ever traded above its entry premium | 81–84 % |

**Economic limitation (post-2010, reliable surface).** Among eligible days with a priceable regime strike, the
full original premium was available on 0.3–1.4 % of days; only 2.7–8.5 % of tranches *ever* reached 100 %
at the 15 % strike while unmatched (1.3–5 % at 17.5 %/20 %); the median available recovery at the 15 % strike
across all unmatched days is ~11 %. A put struck 15 % below a 10 %-OTM long is ~23.5 % OTM at entry; it only
becomes worth the long's entry premium after a large, fast fall *early* in the tranche's life — the long itself is
then deep in the money, and the time value at the lower strike decays quickly. This is a property of the
structure, not a pricing artefact.

**Pricing/data limitation (pre-2010-10).** The share of in-regime observations where the regime strike is
outside the reliable surface domain is **49–75 % before 2010-10-19 vs 12–23 % after** (eligible days:
80–96 % vs 13–39 %). Before 2010 the surface stops at 80 % moneyness (75 % with the controlled band), so
regime strikes for tranches bought before a sell-off frequently cannot be priced and are skipped. Pre-2010
monetisation statistics are therefore driven by data availability; prefer the 2010-start results for
recovery conclusions.

**Recovery vs hedge age (B2, regime strike, VIX in a regime, tranche-weighted).** Median available recovery is
~39–47 % in the first 40 days, then falls steadily: 40 % (41–60 d), 34 % (61–90 d), 19 % (91–120 d), 9 %
(121–150 d). By normalised age (tranche-weighted): 44–46 % up to 30 % of life, 39 % at 30–40 %, 34 % at
40–50 %; observation-weighted 12 % at 60–70 % and 2–5 % beyond 70 %. P90 exceeds 70 % only in the first ~40 %
of life. Observation- and tranche-weighted statistics agree within a few points; buckets beyond 80 % of life are
small samples. The linear 100 %→20 % curve is
therefore *above* the median opportunity at every age — consistent with its 11.6 % achievement rate.

**Executed shorts (B2)** follow the same age profile: average recovery 50–54 % when sold within 60 days,
29 % at 91–120 days, 14 % at 121–150 days.

### Does monetising at VIX 25 sacrifice later opportunities?

Hindsight upper bound — best recovery that would have been available at a later higher regime had the long
been kept (not achievable ex ante):

| Variant | First-regime monetisations | Avg actual recovery | Later reached VIX ≥ 30 | Better later at ≥ 30 | Median best later (≥ 30) | Later reached VIX ≥ 35 | Better later at ≥ 35 | Median best later (≥ 35) |
|---|---|---|---|---|---|---|---|---|
| A0 legacy | 40 | 47.3 % | 62.5 % | 57.5 % | 103.6 % | 42.5 % | 40.0 % | 141.6 % |
| B2 | 90 | 35.8 % | 64.4 % | 46.7 % | 46.7 % | 35.6 % | 23.3 % | 47.7 % |
| B3 | 7 | 68.6 % | 42.9 % | 42.9 % | 123.7 % | 28.6 % | 28.6 % | 114.4 % |

In roughly half of the VIX 25–30 monetisations a better recovery appeared later — sometimes far better
(legacy median 104–142 %), but in the other half VIX never rose further and the early sale was the best
exit. This is the trade-off the hurdle policy makes explicit; the stress results (COVID) show its benefit,
the CAGR results show its cost. The comparison is hindsight-biased in favour of waiting.

## 7. Early exit / spread utilisation (start 2005)

| Variant | Spreads | ≥ 50 % | ≥ 70 % | ≥ 80 % | ≥ 90 % | ≥ 95 % | Exit signals | Failed revalidation | Executed exits | Median max util. | Max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 legacy | 54 | 8 | 5 | 2 | 0 | 0 | 0 | 0 | 0 | 21.1 % | 83.1 % |
| A1 H0 | 155 | 28 | 13 | 10 | 7 | 0 | 12 | 6 | 6 | 22.8 % | 92.6 % |
| A4 H20 | 137 | 28 | 14 | 10 | 8 | 0 | 12 | 5 | 7 | 22.4 % | 93.5 % |
| B2 | 138 | 27 | 15 | 11 | 9 | 0 | 13 | 5 | 8 | 22.4 % | 93.5 % |
| B3 | 30 | 11 | 6 | 3 | 1 | 0 | 2 | 1 | 1 | 42.6 % | 92.1 % |

* Utilisation = executable liquidation value (long bid − short ask − 2 commissions) / (K_long − K_short).
  An independent re-pricing of 300 sampled spread-days reproduces it exactly (max abs diff 0.00).
* **Why V1 never exited**: its 54 spreads never exceeded 83 % utilisation; only 2 passed 80 %. With bid/ask
  costs on two legs and remaining time value on the short, the executable ratio stays well below the intrinsic
  ratio unless the spread is deep in the money close to expiry. V1.1 produces more spreads (and more of them
  during the 2008 and 2020 crashes) so 7–9 exits occur; ~40 % of signals fail re-validation the next day.
* Maximum utilisation is reached on average with ~88 days remaining, at VIX ~36 and SPX −11 % since entry
  (B3: VIX 44, SPX −20 %, because it only sells in deep stress).
* Utilisation (spread value) differs from trade P&L: average trade P&L at maximum utilisation is −1.5 % to
  −2 % of maximum payoff for opt-only variants (the long premium was only ~40 % recovered) and +13.6 % for B3.
* No exit occurs at ≥ 95 %; nothing suggests recalibrating the 90 % threshold yet (it was not changed).
  Hold-to-maturity counterfactuals for early-closed spreads are in the dashboard (tab H) and `diagnostics.hold_to_maturity_counterfactual`.

## 8. Structural replenishment economics (start 2005)

| Variant | Structural buys (premium, avg VIX) | Opportunistic | Combined | Triggers: expiry / NAV-FX drift / short monetisation / early exit | Holding-blocked days | Cycles (max chain) |
|---|---|---|---|---|---|---|
| A1 H0 | 172 (18.5m, 26.4) | 144 | 12 | 100 / 40 / 38 / 5 | 0 | 27 (4) |
| A4 H20 | 173 (16.7m, 26.0) | 144 | 12 | 104 / 46 / 30 / 4 | 1,345 | 16 (2) |
| B2 | 173 (16.4m, 26.1) | 144 | 12 | 102 / 48 / 30 / 4 | 1,365 | 16 (2) |
| B3 | 120 (14.0m, 25.3) | 144 | 12 | 86 / 38 / 6 / 1 | 844 (+1,730 hurdle) | 1 (1) |

* Structural purchases bypass the VIX gate by design (their average entry VIX is ~26 vs ~13.7 for
  opportunistic buys); they are ~30 % of long premium. Opportunistic monthly buys are unchanged vs V1
  (144 + 12 combined vs 156), confirming that structural buys do not consume the monthly allocation.
* Expiries are the dominant trigger (~55 %), not monetisation; the feedback loop the holding period targets
  exists (27 cycles at H=0, chains of up to 4) and is reduced to 16 cycles / chains of 2 at H=20.
* Undercoverage days by cause (A4): `ROUNDING` 691, `PENDING_EXECUTION` 174, nothing else.
  No risk limit was ever binding; maximum gross long coverage 58.7 % (all variants, < 150 % limit);
  maximum interim funding deficit 12.6–13.9 % of NAV (legacy 12.2 %).

## 9. Limitations specific to this research

1. In-sample, single path, one proxy portfolio (100 % SPX in CHF); FX exposure of the overlay is included
   but the portfolio has no diversification or leverage.
2. Pre-2010-10 surface lacks deep wings: many pre-2010 regime strikes are unpriceable (section 6); GFC numbers
   are `DEGRADED` and monetisation-light for data reasons.
3. Synthetic surface options; listed-option validation (8 contracts) shows the surface ~0.5–1 vol point cheap,
   which slightly understates both long costs and short recoveries.
4. The hindsight "best later recovery" overstates the value of waiting.
5. The 0.5 % structural band and fractional contracts are operational assumptions; integer contracts would
   change small-trade behaviour.

## 10. Recommended next research steps

1. **Out-of-sample validation** of the hurdle vs optimisation-only trade-off: walk-forward
   (`batch.walk_forward`) and block-bootstrap of VIX/SPX paths; decide on a policy only on out-of-sample
   evidence and with an explicit cost budget.
2. **Hedge efficiency against slow bear markets** (2022): test longer maturities, laddered expiries or
   closer-to-the-money structural replenishment (these are spec-level changes, not tuned here).
3. **Cheaper structural replenishment**: structural buys at VIX ~26 are the main cost increase; evaluate
   buying structural deficits as put spreads or with a shorter maturity while VIX is elevated.
4. **Recovery curve vs opportunity set**: the empirical median recovery is ~45 % early and decays roughly
   linearly to ~0 at 80 % of life; a hurdle curve anchored on the empirical opportunity distribution (rather than
   100 % → 20 %) should be tested out-of-sample.
5. **Data**: source listed SPX option history or a vendor surface with deep wings for 2005–2010 to remove the
   pre-2010 monetisation blind spot; extend listed-option validation beyond 8 contracts.
6. **Early exit**: keep 90 %; collect more post-2010 evidence on utilisation paths before any recalibration;
   evaluate whether re-validation failures (~40 %) argue for a same-day execution assumption sensitivity.
7. **Integer contracts and portfolio realism**: rerun with integer contracts, a diversified multi-asset portfolio
   and beta-adjusted sizing.
