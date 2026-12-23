# Market Data Discovery Report — Dynamic Put Spread Overlay

Generated 2026-12-22T18:10:17 · window 2004-01-01 → 2026-12-21 · base currency CHF · Bloomberg available: **True**

## Recommended pricing methodology

- Use Bloomberg IVOL_MONEYNESS constant-maturity smiles (30D-720D, spot moneyness grid) with IVOL_IMPLIED_FORWARD forwards as the historical surface (Black-76 on the forward).
- Deep OTM wing (50-75% moneyness) history starts 2010-10-19; before that the reliable strike domain is narrower and short-strike optimisation is bounded by the grid floor.
- Synthetic vs listed SPX put mids: median mean-absolute relative error 6.7% across 8 expired contracts — use conservative transaction costs and treat results as synthetic.
- Listed-option history (PX_BID/PX_ASK of expired contracts) is available and suitable for a future listed-option pricing engine and validation; the V1 strategy remains a synthetic backtest.

## Field discovery (//blp/apiflds)

| Field | Description | Type |
|---|---|---|
| `IVOL_MID` | Implied Volatility Mid | Double |
| `BEST_DIV_YLD` | BEst Div Yld | Double |
| `EQY_DVD_YLD_12M` | Dividend 12 Month Yld - Gross | Double |
| `PX_BID` | Bid Price | Double |
| `OPT_CONT_SIZE` | Contract Size | Double |
| `PX_ASK` | Ask Price | Double |
| `IVOL_DELTA` | Implied Volatility By Delta | Double |
| `IVOL_MATURITY` | Implied Volatility Maturity | String |
| `IVOL_MONEYNESS_LEVEL` | Implied Volatility Moneyness Level | Double |
| `IVOL_MONEYNESS` | Implied Volatility by Moneyness | Double |
| `IVOL_IMPLIED_FORWARD` | Implied Volatility Implied Forward | Double |
| `6MTH_IMPVOL_90.0%MNY_DF` | 6 Month IVOL at 90.0% Moneyness LIVE | Double |
| `12MTH_IMPVOL_90.0%MNY_DF` | 12 Month IVOL at 90.0% Moneyness LIVE | Double |

Field search hits (first 8 per term):

- *implied volatility moneyness*: `IVOL_MONEYNESS`, `HIST_CALL_IMP_VOL`, `VOL_MEAN`, `HIST_PUT_IMP_VOL`, `IVOL_SURFACE_DELTA`, `3MO_CALL_IMP_VOL`, `IMPLIED_VOLATILITY_SURFACE`, `VOL_STDDEV`
- *IVOL moneyness*: `IVOL_MONEYNESS`, `IVOL_SURFACE_MONEYNESS`, `IVOL_SURFACE_DELTA`, `30DAY_IMPVOL_100.0%MNY_DF`, `6MTH_IMPVOL_80%MNY_DF`, `6MTH_IMPVOL_100.0%MNY_DF`, `3MTH_IMPVOL_100.0%MNY_DF`, `6MTH_IMPVOL_105.0%MNY_DF`
- *implied forward*: `IMPLIED_FORWARD_PRICE`, `IMPLIED_FORWARD_PRICE_RT`, `IVOL_IMPLIED_FORWARD`, `IMPLIED_FWD_PX_ON_LISTED_EXP_DT`, `END_OF_DAY_IMPLIED_FORWARD_PRICE`, `IMP_FORWARD_PRICE`, `IMPLIED_FORWARD`, `SWAP_IMPLIED_FORWARD_RATE`
- *IVOL delta*: `IVOL_DELTA`, `IVOL_SURFACE_DELTA`, `SKEW_DELTA_SPREAD`, `2M_CALL_IMP_VOL_50DELTA_DFLT`, `1M_PUT_IMP_VOL_25DELTA_DFLT`, `2M_PUT_IMP_VOL_50DELTA_DFLT`, `IVOL_DELTA_LEVEL`, `1M_CALL_IMP_VOL_25DELTA_DFLT`
- *implied dividend*: `IMPLIED_DIVIDEND`, `IVOL_MID`, `IMPLIED_FORWARD_PRICE`, `IMPLIED_FWD_PX_ON_LISTED_EXP_DT`, `IMPLIED_FORWARD_PRICE_RT`, `IMPLIED_BORROW`, `DDM_IMPLIED_GROWTH_RATE`, `IVOL_ASK`
- *dividend yield index*: `OPT_DIV_YIELD`, `IDX_EST_DVD_YLD`, `MSCI_DVD_YLD`, `COUNTRY_RISK_DIVIDEND_YIELD`, `EST_DVD_YLD_NEXT_YR_AGGTE`, `MSCI_DIVIDEND_YIELD`, `INDEX_WEIGHTING_METHODOLOGY`, `EQY_DVD_YLD_12M`

## Requested series

| Key | Security | Field | Overrides | First | Last | Obs | % valid in range | Longest gap | Errors |
|---|---|---|---|---|---|---:|---:|---:|---|
| SPX_SPOT | SPX Index | PX_LAST |  | 2004-01-02 | 2026-12-21 | 5779 | 100.0 | 0 |  |
| VIX | VIX Index | PX_LAST |  | 2004-01-02 | 2026-12-21 | 5813 | 100.0 | 0 |  |
| FX_USDCHF | USDCHF Curncy | PX_LAST |  | 2004-01-01 | 2026-12-21 | 5993 | 100.0 | 0 |  |
| USD_RATE_0.25Y | USGG3M Index | PX_LAST |  | 2004-01-01 | 2026-12-21 | 5992 | 100.0 | 0 |  |
| USD_RATE_0.5Y | USGG6M Index | PX_LAST |  | 2004-01-01 | 2026-12-21 | 5992 | 100.0 | 0 |  |
| USD_RATE_1Y | USGG12M Index | PX_LAST |  | 2008-06-04 | 2026-12-21 | 4839 | 100.0 | 0 |  |
| USD_RATE_2Y | USGG2YR Index | PX_LAST |  | 2004-01-01 | 2026-12-21 | 5989 | 100.0 | 0 |  |
| CASH_RATE_CHF | SSARON Index | PX_LAST |  | 2004-01-05 | 2026-12-18 | 5811 | 98.08 | 4 |  |
| SPX_FWD_30D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_30D"} | 2005-01-03 | 2026-12-21 | 5527 | 100.0 | 0 |  |
| SPX_FWD_60D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_60D"} | 2005-01-03 | 2026-12-21 | 5527 | 100.0 | 0 |  |
| SPX_FWD_90D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_90D"} | 2005-01-03 | 2026-12-21 | 5527 | 100.0 | 0 |  |
| SPX_FWD_180D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_180D"} | 2005-01-03 | 2026-12-21 | 5527 | 100.0 | 0 |  |
| SPX_FWD_360D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_360D"} | 2005-01-03 | 2026-12-21 | 5527 | 100.0 | 0 |  |
| SPX_FWD_540D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_540D"} | 2005-01-03 | 2026-12-21 | 5527 | 100.0 | 0 |  |
| SPX_FWD_720D | SPX Index | IVOL_IMPLIED_FORWARD | {"IVOL_MATURITY": "MATURITY_720D"} | 2005-06-23 | 2026-12-21 | 5408 | 100.0 | 0 |  |

## IV surface (`SPX Index` `IVOL_MONEYNESS`): first available date

| Tenor | 50 | 60 | 70 | 75 | 80 | 85 | 90 | 95 | 97.5 | 100 | 102.5 | 105 | 110 | 115 | 120 | 125 | 130 | 140 | 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |
| 60D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |
| 90D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |
| 180D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |
| 360D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |
| 540D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2005-01-03 | 2010-10-19 | 2005-01-03 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |
| 720D | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2005-06-23 | 2010-10-19 | 2005-05-18 | 2005-05-18 | 2005-05-18 | 2005-05-18 | 2005-05-18 | 2005-05-18 | 2005-05-18 | 2010-10-19 | 2005-06-23 | 2010-10-19 | 2010-10-19 | 2010-10-19 | 2010-10-19 |

## IV surface: % of SPX trading days with a valid value (whole window)

| Tenor | 50 | 60 | 70 | 75 | 80 | 85 | 90 | 95 | 97.5 | 100 | 102.5 | 105 | 110 | 115 | 120 | 125 | 130 | 140 | 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 30D | 70 | 70 | 70 | 70 | 96 | 70 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 70 | 96 | 70 | 70 | 70 | 70 |
| 60D | 70 | 70 | 70 | 70 | 96 | 70 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 70 | 96 | 70 | 70 | 70 | 70 |
| 90D | 70 | 70 | 70 | 70 | 96 | 70 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 70 | 96 | 70 | 70 | 70 | 70 |
| 180D | 70 | 70 | 70 | 70 | 96 | 70 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 70 | 96 | 70 | 70 | 70 | 70 |
| 360D | 70 | 70 | 70 | 70 | 96 | 70 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 70 | 96 | 70 | 70 | 70 | 70 |
| 540D | 70 | 70 | 70 | 70 | 96 | 70 | 96 | 96 | 96 | 96 | 96 | 96 | 96 | 70 | 96 | 70 | 70 | 70 | 70 |
| 720D | 70 | 70 | 70 | 70 | 94 | 70 | 94 | 94 | 94 | 94 | 94 | 94 | 94 | 70 | 94 | 70 | 70 | 70 | 70 |

## Plausibility checks

- SPX_FWD_180D: 1 forwards deviating > 20% from spot
- SPX_FWD_360D: 1 forwards deviating > 20% from spot
- SPX_FWD_540D: 2 forwards deviating > 20% from spot
- SPX_FWD_720D: 2 forwards deviating > 20% from spot

## Alternative fields probed

| Request | First | Last | Obs | Errors |
|---|---|---|---:|---|
| `SPX Index|6MTH_IMPVOL_90.0%MNY_DF|{}` | 2005-01-03 | 2026-12-21 | 5527 |  |
| `SPX Index|12MTH_IMPVOL_90.0%MNY_DF|{}` | 2005-01-03 | 2026-12-21 | 5527 |  |
| `SPX Index|3MTH_IMPVOL_80%MNY_DF|{}` | 2005-01-03 | 2026-12-21 | 5527 |  |
| `SPX Index|IVOL_DELTA|{"IVOL_MATURITY": "MATURITY_180D", "IVOL_DELTA_LEVEL": "DELTA_LVL_25", "IVOL_DELTA_PUT_OR_CALL": "IVOL_PUT"}` | 2005-01-03 | 2026-12-21 | 5527 |  |
| `SPX Index|EQY_DVD_YLD_12M|{}` | 2004-01-01 | 2026-12-21 | 5993 |  |
| `SPX Index|BEST_DIV_YLD|{}` | 2006-01-25 | 2026-12-21 | 5454 |  |

Note: `nMTH_IMPVOL_x%MNY_DF` fields refer to listed expiry months (rolling), not constant maturities, so the constant-maturity `IVOL_MONEYNESS` grid is preferred.

## Listed SPX options: synthetic vs Bloomberg history

| Contract | Days priced | Moneyness range | Mean listed mid | Mean err (pts) | Mean abs rel err | IV diff (vol pts) | % in bid/ask | Listed half-spread % mid |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| SPX US 12/20/24 P5000 Index | 248/248 | [0.821, 1.066] | 108.08 | -3.58 | 7.8% | -0.57 | 10% | 1.7% |
| SPX US 12/15/23 P3800 Index | 247/247 | [0.825, 1.004] | 89.21 | -0.46 | 7.5% | -0.52 | 32% | 2.4% |
| SPX US 06/21/24 P4700 Index | 248/248 | [0.865, 1.142] | 164.89 | -3.01 | 6.5% | -0.60 | 23% | 1.9% |
| SPX US 12/16/22 P3500 Index | 247/248 | [0.73, 0.978] | 94.40 | -1.26 | 5.6% | -0.61 | 27% | 1.5% |
| SPX US 06/18/21 P3400 Index | 247/247 | [0.8, 1.13] | 175.59 | -0.20 | 5.0% | -0.53 | 65% | 1.9% |
| SPX US 12/18/20 P2800 Index | 249/249 | [0.756, 1.251] | 126.58 | -2.00 | 6.9% | -1.11 | 22% | 1.8% |
| SPX US 12/19/25 P5400 Index | 245/245 | [0.784, 1.084] | 112.97 | -3.35 | 7.8% | -0.47 | 8% | 2.4% |
| SPX US 06/20/25 P4800 Index | 247/247 | [0.781, 0.963] | 57.27 | -1.00 | 6.6% | -0.46 | 34% | 2.8% |

Reference data example: `{"OPT_STRIKE_PX": "5000.000000", "OPT_EXPIRE_DT": "2024-12-20", "OPT_CONT_SIZE": "100.000000", "OPT_EXER_TYP": "European", "OPT_PUT_CALL": "Put", "CRNCY": "USD", "OPT_UNDL_TICKER": "SPX"}`

## Known data limitations

- Bloomberg surface values are end-of-day; intraday execution cannot be simulated.
- Treasury constant-maturity yields are used as the USD discount proxy (no historical OIS curve before 2018 via SOFR).
- Settlement uses the SPX close of the expiry date (synthetic approximation of AM/PM settlement).
- `OPT_UNDL_PX` has no history; listed comparisons use the cached SPX close.
