equalizer
Equity analysis tool built on streamlit (based on portviz).

Portfolios: drop bank portfolio exports (`<account>_<dd.mm.yyyy>.xlsx`) in `uploads/portfolios`.
Only equity positions are loaded: categories `Actions`, `Produit structuré action` and `Fonds actions`.
Select one portfolio, or several to aggregate them, with the "Portfolios" selector at the top of the app.
For ETF look-through, place the holdings workbook at `uploads/etf/etf_full_holdings.xlsm`.
Portfolio data, local databases, and the overlay book are not versioned.

Run: `launcher.bat` (uses the `equalizerenv` virtualenv; Bloomberg terminal must be logged on).

## Workflows

Click **Load market data** once per session (Bloomberg snapshot plus the price / IV histories kept in `db/`).
Analysis is then recomputed whenever the selection, the parameters or the overlay book change.

- **Recommendations**: share-first trade sheet from caps, risk limits, signals and bands.
  - Before/after vol, beta and effective N.
  - Implementation alternatives (covered calls, collars, put spreads, cash-secured puts, risk reversals, long-call
    stock replacement, reverse convertibles) are proposed only where the vol regime justifies them; a selected
    alternative replaces its share trade.
  - Package guardrails and the spot x vol stress grid.
  - Send the share trades to Trade Entry, log decisions, or export everything to Excel.
- **Risk & Signals**: risk decomposition, sectors, correlation clusters, factor betas, signal scores and the
  ETF look-through overlap.
- **Vol Dashboard**: IV level, skew, term structure, VRP, events and liquidity, the IV / skew percentile map,
  and the IV history per name.
- **Overlay Book**: listed options and reverse convertibles held against the sleeve (`config/overlays.json`).
  Roll, take-profit and barrier alerts, guardrails and stress for the current book.
- **Decision Log**: logged recommendations and their P&L vs doing nothing (`db/equalizer.db`).
- **Parameters**: every engine setting, grouped by section. Changes apply to the session immediately; **Save**
  persists them to `config/equalizer_params.json`. Reset, download and upload JSON are also available.
  Parameters marked as needing a market-data refresh change the Bloomberg universe or history window.

Tests: `equalizerenv\Scripts\python.exe -m pytest -q tests` (Bloomberg is not needed).
