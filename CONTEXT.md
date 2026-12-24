# Equalizer

Portfolio equalisation tool for relationship managers: it turns caps, risk limits and stock scores into a
share-first trade sheet, reviewed quarterly.

## Language

**Score**:
A stock's attractiveness for the next 3-6 months, from -100 to +100; 0 means no evidence either way.
_Avoid_: signal (for the total), rating (reserved for the analyst consensus)

**Group**:
One of Fundamentals, Momentum, Risk and Analysts; each has a fixed weight and adds points to the **Score**.

**Input**:
A single measured quantity inside a **Group** (e.g. EPS revisions, 6-month return, analyst rating).

**Absolute half** / **Peer half**:
The two ways each **Input** is scored from -1 to +1: on the stock's own numbers, and against its **Peers**.
The **Score** is their mean.

**Peers**:
The Bloomberg `BLOOMBERG_PEERS` list of a stock, one listing per issuer and no funds; at least three are needed.

**Coverage**:
The weighted share of **Inputs** available across both halves. A missing **Input** counts as 0.

**Rated** / **Excluded**:
A stock is **Rated** when its **Coverage** reaches the minimum (default 60%); otherwise it is **Excluded**,
has no **Score** and is listed with its missing **Inputs**. Funds are never rated.

**Review**:
The quarterly portfolio review; trades are expected to be revisited at least once per review.

## Relationships

- A **Score** is the sum of the points of four **Groups**; each **Group** averages its **Inputs** by fixed shares.
- An **Excluded** stock is treated as neutral by the engine: never an entry, never a score-based exit.
- **Peers** may be **Excluded** themselves and still serve as comparison points.

## Flagged ambiguities

- "Signal" used to mean both a single input and the total score; the total is now **Score**, a part is an
  **Input** or a **Group**.
