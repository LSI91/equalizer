equalizer
Equity analysis tool built on streamlit (based on portviz).

Portfolios: drop bank portfolio exports (`<account>_<dd.mm.yyyy>.xlsx`) in `uploads/portfolios`.
Only equity positions are loaded: categories `Actions`, `Produit structuré action` and `Fonds actions`.
Select one portfolio, or several to aggregate them, with the portfolio selector at the top of the app.
For ETF look-through, place the holdings workbook at `uploads/etf/etf_full_holdings.xlsm`.
Portfolio data, local databases, and the overlay book are not versioned.

Run: `launcher.bat` (uses the `equalizerenv` virtualenv; Bloomberg terminal must be logged on).

## Workflows

Pages are in the top navigation bar; Trade entry, Pre-trade check, Portfolio analysis, Attribution and
Scenario analysis are grouped under **Analytics**. The **Daily Investment Dashboard** is the home page.
The header shows whether Bloomberg is reachable and when market data was last loaded.
Theme, fonts and logo live in `.streamlit/config.toml` and `static/` (Inter font, SIL Open Font License).

Click **Load market data** once per session (Bloomberg snapshot plus the price / IV histories kept in `db/`).
Analysis is then recomputed whenever the selection, the parameters or the overlay book change.
Historical analytics prices are split/capital-action adjusted, excluding cash-dividend adjustments.
This is set per Bloomberg history request; Terminal preferences, live spot and FX requests are unchanged.
Adjusted history has separate cache entries. The first load backfills them; subsequent refreshes normally
update the last five business days. A change to overlapping historical closes triggers a rebuild for that ticker.

- **Daily Dashboard**: click **Refresh dashboard** for a Bloomberg capture of major markets, US sector
  ETFs, selected holdings and the configured watchlist. The market pulse works without a portfolio. Filter
  stocks by source, sector or ticker and switch between daily and weekly changes. Opportunity radar, options
  and catalysts reuse the existing scores, vol regimes and earnings data; EPS changes use cached consensus
  history. Top ideas distinguish the engine's on-sheet trades from research flags, with ticker drill-downs to
  Risk & signals, Vol dashboard and Recommendations. The local price database keeps one signal capture per
  day and comparable universe/settings. Missing captures remain blank; older captures are labeled and do not
  show current trade instructions. A refresh is on demand, not scheduled.
- **Recommendations**: share-first trade sheet from caps, risk limits, signals and bands.
  - Before/after vol, beta and effective N.
  - Implementation alternatives (covered calls, collars, put spreads, cash-secured puts, risk reversals, long-call
    stock replacement, reverse convertibles) are proposed only where the vol regime justifies them; a selected
    alternative replaces its share trade.
  - Package guardrails and the spot x vol stress grid.
  - Send the share trades to Trade entry, log decisions, or export everything to Excel.
- **Risk & signals**: risk decomposition, sectors, correlation clusters, factor betas, signal scores and the
  ETF look-through overlap.
  - The recommendation score averages the stock's standalone and same-sector scores 50/50 when both are
    available. Standalone valuation compares forward P/E to the stock's own history. Zero is neutral for the
    other inputs (except drawdown, where -15% is neutral). Moves of 20 percentage points for 12-1 month
    momentum, 10 points for EPS revisions, recent return and trend, and 15 points for drawdown equal one
    standalone score point.
  - The peer score uses Bloomberg's `BLOOMBERG_PEERS` list for each portfolio stock, regardless of holdings.
    Lists are cached locally for 30 days; **Refresh peer lists** reloads them on demand. A failed refresh
    preserves the last successful list. Risk & signals shows the list, timestamp and deduplicated group.
    Peer-only names aren't trade candidates. Each input requires at least three usable peers; lower positive
    forward P/E scores higher, on a log scale. Each side is weighted over available inputs only; if one side
    is missing, the other is used.
- **Vol dashboard**: IV level, skew, term structure, VRP, events and liquidity, the IV / skew percentile map,
  and the IV history per name.
- **Overlay book**: listed options and reverse convertibles held against the sleeve (`config/overlays.json`).
  Roll, take-profit and barrier alerts, guardrails and stress for the current book.
- **Decision log**: logged recommendations and their P&L vs doing nothing (`db/equalizer.db`).
- **Parameters**: every engine setting, grouped by section. Changes apply to the session immediately; **Save**
  persists them to `config/equalizer_params.json`. Reset, download and upload JSON are also available.
  Parameters marked as needing a market-data refresh change the Bloomberg universe or history window.

Tests: `equalizerenv\Scripts\python.exe -m pytest -q tests` (Bloomberg is not needed).

## Stored-data mode (offline review / Streamlit Community Cloud)

Set `EQUALIZER_DATA_MODE=stored` to run without Bloomberg, Yahoo or any other network source. The app reads a
**dataset** folder read-only, pins "today" to the dataset's as-of date, and labels refresh buttons accordingly
(header badge: *Stored data as of …*). Data the dataset lacks is reported as missing; nothing is fetched.
Stored mode is the default on Community Cloud (detected from `/mount/src`). Live mode is unchanged.

**Dataset** = `manifest.json` + `market.db` (same schema as `db/portviz.db`) + optional
`overlay_market_data.db` + optional `seed/` folder. The manifest records the dataset id, version, as-of date,
provenance (`source`, `license`, `redistribution`), file SHA-256 checksums and coverage. It is validated
on load (schema, checksums, and no rows dated after as-of in any dated table: price history, reference
snapshots, dashboard captures and overlay observations). Datasets are never committed (`/datasets/` is
gitignored) and can be swapped without code changes.

- Synthetic demo (CC0, fictional `Z…` tickers, not real prices): `python tools/build_demo_dataset.py
  [--as-of YYYY-MM-DD]`. Built automatically into `datasets/demo` on first start if missing
  (`EQUALIZER_DEMO_AUTOBUILD=0` disables it; `EQUALIZER_DEMO_AS_OF` pins its date).
- Export of the live cache (Bloomberg machine): `python tools/export_dataset.py --out datasets/desk
  [--as-of YYYY-MM-DD]` (default today; rows dated later are cut from every dated table). Using the app
  live with `EQUALIZER_RECORD_SNAPSHOTS` on (the default) records the
  reference fields and ISIN map that stored mode needs. Exports are marked `bloomberg` / `internal-only` and
  are **refused on a cloud deployment** until redistribution is approved (`--redistribution approved`).
  Portfolios and parameters are seeded only on request (`--seed-portfolios`, `--seed-config`, `--seed-etf`);
  anonymise them first.
- Check a dataset: `python -m helpers.dataset validate <dir> [--cloud]`; `describe <dir>` prints the manifest.

**User data** (portfolios, parameters, overlay book, decision log, named overlay configs, dashboard captures)
lives in a per-session workspace seeded from `seed/`, so concurrent users are isolated. The
**Data & workspace** page uploads portfolios and exports/imports a configuration bundle (parameters, overlay
book, named put-spread configs). Workspaces are temporary and removed after 24 h of inactivity.

| Variable | Purpose |
| --- | --- |
| `EQUALIZER_DATA_MODE` | `live` or `stored` |
| `EQUALIZER_DATASET_DIR` | dataset folder (default `datasets/demo`) |
| `EQUALIZER_DATASET_URL` / `EQUALIZER_DATASET_SHA256` | download a zipped dataset at start-up (checksum required) |
| `EQUALIZER_WORKSPACE_ROOT` | parent folder of session workspaces (default: temp dir) |
| `EQUALIZER_CLOUD` | force cloud rules and limits |
| `EQUALIZER_MAX_GRID`, `EQUALIZER_MAX_CONCURRENT_RUNS`, `EQUALIZER_MAX_BACKTEST_YEARS` | caps for expensive runs (cloud: 8, 1, 12) |

Cost in cloud mode (`python tools/profile_memory.py`, synthetic demo; reports process RSS and peak RSS, add
`--heap` for Python heap via tracemalloc): peak process RSS 351 MB on Linux / Python 3.12 (including the demo
auto-build, an overlay backtest and a 4-run grid) and 297 MB on Windows / Python 3.14. The Streamlit server
peaked at 384 MB RSS in a Linux container after all pages were opened and 3 sessions ran concurrently, well within
the ~1 GB Community Cloud allowance. A 5-year put-spread backtest takes about 30 s on one desktop core, so the
research grid is capped and runs are serialised across sessions.

Community Cloud deployment: repo `LSI91/equalizer`, main file `streamlit_app.py`, Python 3.12 (the Cloud
default; the full test suite passes there without `blpapi` and without network). `blpapi` is installed on
Windows only. Root-level Streamlit secrets become environment variables. Use a private app with invited viewers
while data licensing is open.
