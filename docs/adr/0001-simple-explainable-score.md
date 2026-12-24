# Simple, explainable stock Score with missing data pulled to neutral

The previous score reweighted over whatever inputs were available, so a stock with one strong input could
look as attractive as one with full evidence, and its logic was hard to explain to relationship managers.
We replaced it with fixed-weight groups (Fundamentals 40, Momentum 30, Risk 10, Analysts 20) whose inputs
are each scored from -1 to +1 on the stock's own numbers and against Bloomberg peers, averaged 50/50.
A missing input keeps its weight and counts as 0, so gaps pull the Score towards neutral instead of
creating trades; below 60% coverage a stock is excluded and listed rather than scored.

## Considered options

- Reweight over available inputs (previous model): rejected, because thin data produced confident scores.
- Impute missing inputs from peers or sector medians: rejected as harder to explain and still trading on
  estimates.
- Rank-based (percentile) scores only: rejected; the absolute half keeps a meaningful 0 when a whole peer
  group is expensive or falling.

## Consequences

- Weights are a judgement call, checked with the exploratory `tools/backtest_scores.py` (quarterly reviews,
  top 20%, 6-month excess return over the S&P 500) and revisited as results come in.
- Analyst ratings cluster above 4 on Bloomberg's 1-5 scale, so the absolute analyst score is mostly positive.
- ETF holdings are no longer scored (previously momentum only).
