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
