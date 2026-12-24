import json
import math
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from helpers import alternatives as alt_mod
from helpers import decision_log as dlog
from helpers import equalizer_context as ec
from helpers import guardrails as gr
from helpers import market_data as md_mod
from helpers import options as opt
from helpers import overlays as ov
from helpers import params as P
from helpers import peers
from helpers import price_store as ps
from helpers import signals as sig
from helpers import stress as stress_mod

NOTE = "XS0000000001"
TICKERS = {"AAA UW Equity": "USD", "BBB SE Equity": "CHF", "CCC SE Equity": "CHF", "DDD SE Equity": "CHF"}
BENCH = "BENCH Index"


def synthetic_market(seed=7) -> md_mod.MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=800)
    market = rng.normal(0, 0.01, len(dates))
    px = {BENCH: 100 * np.exp(np.cumsum(market))}
    for i, t in enumerate(TICKERS):
        beta = 1.6 if t.startswith("AAA") else 0.8
        r = beta * market + rng.normal(0, 0.012 + 0.004 * i, len(dates))
        path = np.exp(np.cumsum(r))
        px[t] = 100 * path / path[-1]
    hist_px = pd.DataFrame(px, index=dates)
    iv = {f: 30.0 for f in md_mod.IV_FIELDS}
    snap = pd.DataFrame({t: {"PX_LAST": 100.0, "CRNCY": c, "GICS_SECTOR_NAME": "Information Technology",
                             "VOLUME_AVG_30D": 5e6, "OPEN_INT_TOTAL_CALL": 1e6, "OPEN_INT_TOTAL_PUT": 1e6, **iv}
                         for t, c in TICKERS.items()}).T
    snap.loc[NOTE, "CRNCY"] = "CHF"
    fx = pd.DataFrame({"USD": 0.8, "EUR": 0.95}, index=dates)
    atm = pd.DataFrame({t: 30 + 5 * np.sin(np.arange(len(dates)) / 50) for t in TICKERS}, index=dates)
    history = {"PX_LAST": hist_px, md_mod.HIST_ATM: atm, md_mod.HIST_PUT: atm + 4, md_mod.HIST_CALL: atm - 2}
    return md_mod.MarketData(snapshot=snap, history=history, fx_history=fx, as_of=dates[-1].strftime("%Y-%m-%d"))


def synthetic_positions() -> pd.DataFrame:
    rows = []
    for t, ccy in TICKERS.items():
        qty = 1000 if t.startswith("AAA") else 300
        mv_local = qty * 100.0
        rows.append({"Ticker": t, "Description": t.split()[0], "ISIN / IBAN": "", "Category": "Actions",
                     "Sector": "Tech", "Issuer": "", "Portfolio": "P1", "Qty": qty, "Price factor": 1.0,
                     "Market price": 100.0, "Position currency": ccy, "Market value (local)": mv_local,
                     "Market value in CHF": mv_local * (0.8 if ccy == "USD" else 1.0)})
    rows.append({"Ticker": NOTE, "Description": "Note", "ISIN / IBAN": NOTE, "Category": "Produit structuré action",
                 "Sector": "", "Issuer": "Bank X", "Portfolio": "P1", "Qty": 20000, "Price factor": 0.01,
                 "Market price": 100.0, "Position currency": "CHF", "Market value (local)": 20000.0,
                 "Market value in CHF": 20000.0})
    return pd.DataFrame(rows)


def engine_values(**overrides) -> dict:
    values = P.defaults()
    values.update({
        "risk.benchmark": BENCH, "risk.factors": BENCH, "risk.max_single_name_pct": 25.0, "risk.max_sector_pct": 100.0,
        "risk.max_beta": 3.0, "risk.max_risk_ratio": 10.0, "risk.max_portfolio_vol_pct": 100.0,
        "risk.max_cluster_pct": 100.0, "exec.min_ticket_chf": 0.0, "portfolio.exit_score_pts": -100.0,
    })
    values.update(overrides)
    return P.normalize(values)


def call_item(ticker, units, strike, spot=100.0, side=-1, T=0.25, source="Alternative"):
    surface = opt.VolSurface({0.25: {0.9: 0.32, 1.0: 0.30, 1.1: 0.29}})
    mkt = opt.MarketInputs(spot=spot, r=0.02, q=0.0, surface=surface, fx_to_chf=1.0)
    return {"Ticker": ticker, "Structure": "Call", "Linked to": "holding", "Source": source,
            "_legs": [opt.Leg("call", side, units, strike=strike, T=T)], "_mkt": mkt, "_note": None}


class OptionsTests(unittest.TestCase):
    def test_put_call_parity(self):
        S, K, T, r, q, v = 100.0, 95.0, 0.5, 0.03, 0.01, 0.25
        c = opt.bs_price("call", S, K, T, r, q, v)
        p = opt.bs_price("put", S, K, T, r, q, v)
        self.assertAlmostEqual(c - p, S * math.exp(-q * T) - K * math.exp(-r * T), places=10)

    def test_normal_matches_scipy_for_scalars_and_arrays(self):
        from scipy.stats import norm
        xs = np.array([-3.0, -0.5, 0.0, 1.2, 4.0])
        np.testing.assert_allclose(opt.norm.cdf(xs), norm.cdf(xs), rtol=1e-12)
        np.testing.assert_allclose([opt.norm.cdf(float(x)) for x in xs], norm.cdf(xs), rtol=1e-12)
        np.testing.assert_allclose([opt.norm.pdf(float(x)) for x in xs], norm.pdf(xs), rtol=1e-12)

    def test_strike_from_delta_round_trip_with_skew(self):
        surface = opt.VolSurface({0.25: {0.9: 0.35, 1.0: 0.30, 1.1: 0.27}})
        for kind, target in (("call", 0.25), ("put", 0.20)):
            K = opt.strike_from_delta(kind, target, 100.0, 0.25, 0.02, 0.0, lambda k: surface.vol(k / 100.0, 0.25))
            d = opt.bs_greeks(kind, 100.0, K, 0.25, 0.02, 0.0, surface.vol(K / 100.0, 0.25))["delta"]
            self.assertAlmostEqual(abs(d), target, places=6)
        self.assertGreater(opt.strike_from_delta("call", 0.25, 100, 0.25, 0.02, 0, lambda k: 0.3), 100)

    def test_down_and_in_put_bounded_by_vanilla(self):
        vanilla = opt.bs_price("put", 100, 100, 1.0, 0.02, 0.0, 0.3)
        dip = opt.down_and_in_put(100, 100, 70, 1.0, 0.02, 0.0, 0.3)
        self.assertGreater(dip, 0.0)
        self.assertLess(dip, vanilla)
        self.assertAlmostEqual(opt.down_and_in_put(100, 100, 100, 1.0, 0.02, 0.0, 0.3), vanilla)


class ParamsTests(unittest.TestCase):
    def test_normalize_clamps_drops_unknown_and_falls_back(self):
        out = P.normalize({"risk.max_beta": 99, "no.such.key": 1, "exec.max_trades": "abc",
                           "vol.note_barrier_type": "bogus"})
        spec = P.SPECS_BY_KEY["risk.max_beta"]
        self.assertEqual(out["risk.max_beta"], spec.max)
        self.assertNotIn("no.such.key", out)
        self.assertEqual(out["exec.max_trades"], P.SPECS_BY_KEY["exec.max_trades"].default)
        self.assertEqual(out["vol.note_barrier_type"], P.SPECS_BY_KEY["vol.note_barrier_type"].default)

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            values = P.defaults()
            values["portfolio.watchlist"] = ["ASML NA Equity"]
            values["portfolio.target_overrides"] = [{"Ticker": "X", "Target %": 2.5}]
            P.save(values, path)
            self.assertEqual(P.load(path), values)
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)[P.VERSION_KEY], P.PARAMS_VERSION)

    def test_legacy_file_resets_scoring_settings_whose_meaning_changed(self):
        legacy = {"signals.w_momentum": 5.0, "signals.w_valuation": 1.0, "signals.z_clip": 2.0,
                  "signals.valuation_years": 5, "signals.revisions_days": 60, "portfolio.tilt_strength": 0.5,
                  "portfolio.exit_score": -1.0, "risk.max_beta": 1.1}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(legacy, fh)
            notes = []
            loaded = P.load(path, notes=notes)
            self.assertEqual(loaded["signals.w_momentum"], P.SPECS_BY_KEY["signals.w_momentum"].default)
            self.assertEqual((loaded["signals.valuation_years"], loaded["signals.revisions_days"]), (5, 60))
            self.assertEqual(loaded["risk.max_beta"], 1.1)
            self.assertIn("signals.w_momentum", notes)
            self.assertIn("portfolio.exit_score", notes)
            self.assertNotIn("signals.valuation_years", notes)
            self.assertIn("signals.w_momentum", P.reset_notice(notes))
            # Once saved, the file is current: the new momentum weight is kept and nothing is reset again.
            P.save({**loaded, "signals.w_momentum": 25.0}, path)
            again = []
            self.assertEqual(P.load(path, notes=again)["signals.w_momentum"], 25.0)
            self.assertEqual(again, [])


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md = synthetic_market()
        cls.positions = synthetic_positions()

    def run_engine(self, values):
        ctx = ec.analyse(self.md, self.positions, values)
        return ctx, ec.recommend(ctx, values)

    def test_single_name_cap_sells_overweight_and_respects_locks(self):
        values = engine_values(**{"portfolio.do_not_trade": ["CCC SE Equity"]})
        ctx, res = self.run_engine(values)
        trades = res["trades"]
        h = ctx["holdings"]
        self.assertEqual(h.at[NOTE, "Kind"], "Structured")
        w_before = h.at["AAA UW Equity", "MV CHF"] / ctx["sleeve"]
        self.assertGreater(w_before, 0.25)
        aaa = trades[trades["Ticker"] == "AAA UW Equity"]
        self.assertEqual(aaa["Action"].tolist(), ["SELL"])
        self.assertLessEqual(res["weights_after"]["AAA UW Equity"], 0.25 + 1e-6)
        self.assertNotIn("CCC SE Equity", trades["Ticker"].tolist())
        self.assertNotIn(NOTE, trades["Ticker"].tolist())

    def test_no_trades_when_within_limits(self):
        values = engine_values(**{"risk.max_single_name_pct": 60.0, "portfolio.tilt_at_full_score": 0.0})
        _, res = self.run_engine(values)
        self.assertTrue(res["trades"].empty or not res["trades"]["On sheet"].any())

    def test_linked_alternative_replaces_its_share_trade(self):
        values = engine_values()
        ctx, res = self.run_engine(values)
        trades = res["trades"]
        rank = int(trades.loc[trades["Ticker"] == "AAA UW Equity", "Rank"].iloc[0])
        intent = trades.loc[trades["Ticker"] == "AAA UW Equity", "Intent"].iloc[0]
        alt = {"Id": 99, "Ticker": "AAA UW Equity", "Intent": intent, "Linked to": "trade", "_legs": [], "_mkt": None}
        h = ctx["holdings"]
        shares_only = ec.build_package(h, trades, [rank], [alt], [])
        replaced = ec.build_package(h, trades, [rank], [alt], [99])
        self.assertEqual(shares_only["share_trades"]["Ticker"].tolist(), ["AAA UW Equity"])
        self.assertTrue(replaced["share_trades"].empty)
        self.assertEqual(replaced["chosen"], [alt])
        self.assertIn("AAA UW Equity", replaced["intent_tickers"])


class AdjustedHistoryTests(unittest.TestCase):
    def test_split_adjustments_are_request_local_and_not_applied_to_fx_or_spot(self):
        equity = "AAA UW Equity"
        request = MagicMock()
        session = MagicMock()
        blpapi = MagicMock()
        session.getService.return_value.createRequest.return_value = request
        session.nextEvent.return_value.eventType.return_value = blpapi.Event.RESPONSE
        with tempfile.TemporaryDirectory() as tmp, patch.object(md_mod.ph, "get_bbg_reference_fields",
                                                               return_value=pd.DataFrame()) as snapshot, \
                patch.object(md_mod.ph, "blpapi", blpapi):
            md_mod.load_market_data([equity], [], "2025-01-02", "2025-01-10", session=session,
                                    db_path=os.path.join(tmp, "cache.db"))
        adjustments = [c.args for c in request.set.call_args_list if c.args[0].startswith("adjustment")]
        self.assertCountEqual(adjustments, [
            ("adjustmentFollowDPDF", False), ("adjustmentSplit", True),
            ("adjustmentNormal", False), ("adjustmentAbnormal", False),
        ])
        snapshot.assert_called_once_with([equity], list(md_mod.SNAPSHOT_FIELDS))

    def test_cache_refetches_only_the_split_ticker_and_preserves_legacy_history(self):
        tickers = ["AAA UW Equity", "BBB SE Equity"]
        start, first_end, split = "2025-01-02", "2025-02-05", "2025-02-06"
        calls = []
        block_rebuild = False

        def vendor(ids, fields, s, e, *, session=None, split_adjusted=False):
            calls.append((tuple(ids), s, split_adjusted))
            if block_rebuild and ids == [tickers[0]] and s == start:
                return {fields[0]: pd.DataFrame()}
            dates = pd.bdate_range(s, e)
            a = np.where((dates >= split) | (split_adjusted and e >= split), 50.0, 100.0)
            b = np.where((dates == first_end) & (e == first_end), 199.0, 200.0)
            return {fields[0]: pd.DataFrame({t: a if t == tickers[0] else b for t in ids}, index=dates)}

        with tempfile.TemporaryDirectory() as tmp, patch.object(md_mod, "fetch_bbg_history", side_effect=vendor):
            db = os.path.join(tmp, "cache.db")
            md_mod.load_history(tickers, ["PX_LAST"], start, first_end, db_path=db)
            md_mod.load_history(tickers, ["PX_LAST"], start, first_end, db_path=db, split_adjusted=True)
            block_rebuild = True
            stale = md_mod.load_history(tickers, ["PX_LAST"], start, split, db_path=db, split_adjusted=True)["PX_LAST"]
            self.assertEqual(stale[tickers[0]].dropna().iloc[-1], 100.0)
            self.assertTrue(pd.isna(stale.at[pd.Timestamp(split), tickers[0]]))
            self.assertEqual(stale.at[pd.Timestamp(first_end), tickers[1]], 200.0)
            block_rebuild = False
            calls.clear()
            # The other ticker now has a newer cached bar, but should still fetch only the shared recent window.
            panel = md_mod.load_history(tickers, ["PX_LAST"], start, split, db_path=db, split_adjusted=True)["PX_LAST"]
            self.assertEqual(panel[tickers[0]].pct_change().min(), 0.0)
            adjusted = md_mod.MarketData(pd.DataFrame(), {"PX_LAST": panel}, pd.DataFrame(), split)
            self.assertEqual(sig.raw_metrics(adjusted, tickers, engine_values()).at[tickers[0], "Drawdown 52w"], 0.0)
            self.assertEqual(calls, [(tuple(tickers), "2025-01-31", True), ((tickers[0],), start, True)])
            original = ps.read_history(tickers, "PX_LAST", start, first_end, db)
            self.assertEqual(original[tickers[0]].iloc[0], 100.0)
            calls.clear()
            md_mod.load_history(tickers, ["PX_LAST"], start, "2025-02-07", db_path=db, split_adjusted=True)
            self.assertEqual(calls, [(tuple(tickers), "2025-02-03", True)])


class ScoreModelTests(unittest.TestCase):
    INPUT_COLUMNS = [i.column for i in sig.INPUTS] + ["Fwd P/E"]

    def raw(self, index, **columns):
        frame = pd.DataFrame({c: np.nan for c in self.INPUT_COLUMNS}, index=list(index))
        for column, values in columns.items():
            frame[column] = values
        return frame

    def values(self, **overrides):
        return P.normalize({**engine_values(), **overrides})

    def test_peer_half_uses_only_named_peers_and_needs_three(self):
        values = self.values(**{"signals.w_fundamentals": 0.0, "signals.w_risk": 0.0, "signals.w_analysts": 0.0,
                                "signals.min_coverage_pct": 0.0})
        raw = self.raw("ABCDEX", **{"Momentum 6m": [0.20, 0.00, 0.10, 0.20, 4.00, -4.00]})
        groups = {"A": ["A", "B", "B", "C", "D"]}
        out = sig.score(raw.loc[["A", "X"]], values, groups, peer_raw=raw.loc[["B", "C", "D", "E"]])
        z = (0.20 - 0.10) / np.std([0.00, 0.10, 0.20])
        # 6m return and relative strength both rank on the 6m return vs peers; trend is missing (0).
        self.assertAlmostEqual(out.at["A", "Peer score"], 100 * 2 / 3 * z / 2)
        self.assertAlmostEqual(out.at["A", "Absolute score"], 100 / 3 * 0.20 / 0.25)
        self.assertAlmostEqual(out.at["A", "Score"], (out.at["A", "Absolute score"] + out.at["A", "Peer score"]) / 2)
        self.assertAlmostEqual(out.at["A", "Momentum"], out.at["A", "Score"])
        self.assertEqual(list(out.index), ["A", "X"])
        too_few = sig.score(raw.loc[["A", "B", "C", "E", "X"]], values, groups)
        self.assertTrue(np.isnan(too_few.at["A", "Peer momentum"]))
        self.assertAlmostEqual(too_few.at["A", "Score"], out.at["A", "Absolute score"] / 2)

    def test_missing_inputs_pull_to_neutral_and_low_coverage_excludes(self):
        full = {i.column: 0.0 for i in sig.INPUTS}
        full.update({"Fwd P/E": 15.0, "Analyst rating": 5.0, "Momentum 6m": 0.25})
        raw = self.raw("ABCDE", **{c: [v] * 5 for c, v in full.items()})
        raw.loc["A", "Fwd P/E z (own hist)"] = np.nan
        raw.loc["E", [c for c in self.INPUT_COLUMNS if c != "Momentum 6m"]] = np.nan
        groups = {"A": ["B", "C", "D"]}
        out = sig.score(raw, self.values(), groups)
        self.assertEqual(out.at["A", "Rating status"], "Rated")
        self.assertAlmostEqual(out.at["A", "Coverage"], 100 - 0.5 * 40 * 0.5)
        self.assertIn("Valuation (own)", out.at["A", "Missing inputs"])
        complete = sig.score(raw.assign(**{"Fwd P/E z (own hist)": 0.0}), self.values(), groups)
        self.assertEqual(complete.at["A", "Coverage"], 100.0)
        self.assertAlmostEqual(out.at["A", "Score"], complete.at["A", "Score"])  # z = 0 and missing both score 0
        self.assertTrue(np.isnan(out.at["E", "Score"]))
        self.assertAlmostEqual(out.at["E", "Coverage"], 0.5 * 30 / 3)
        self.assertTrue(out.at["E", "Rating status"].startswith("Excluded: coverage 5%"))
        self.assertTrue(out.at["E", "Missing inputs"].startswith("No peer comparison"))
        self.assertEqual(list(sig.excluded(out).index), ["B", "C", "D", "E"])
        with_funds = sig.score(raw, self.values(), groups, funds=["E"])
        self.assertEqual(with_funds.at["E", "Rating status"], "Not rated: fund")

    def test_absolute_rules_risk_penalty_and_analyst_direction(self):
        raw = self.raw("ABC", **{"Drawdown 52w": [0.0, -0.10, -0.40], "Analyst rating": [5.0, 3.0, 1.0],
                                  "Analyst chg 1W": [0.20, 0.0, -0.5], "Fwd P/E z (own hist)": [-2.0, 0.0, 4.0]})
        a = sig.absolute_scores(raw)
        self.assertEqual(a["drawdown"].tolist(), [0.0, 0.0, -1.0])
        self.assertEqual(a["analyst_rating"].tolist(), [1.0, 0.0, -1.0])
        self.assertEqual(a["analyst_1w"].tolist(), [1.0, 0.0, -1.0])
        self.assertEqual(a["valuation"].tolist(), [1.0, 0.0, -1.0])

    def test_peer_risk_never_adds_points_and_identical_peers_are_level(self):
        raw = self.raw("ABCDE", **{"Drawdown 52w": [0.0, -0.3, -0.2, -0.25, -0.6], "Analyst chg 1W": 0.0})
        p = sig.peer_scores(raw, {"A": ["B", "C", "D"], "E": ["B", "C", "D"]})
        self.assertEqual(p.at["A", "drawdown"], 0.0)
        self.assertEqual(p.at["E", "drawdown"], -1.0)
        self.assertEqual(p.at["A", "analyst_1w"], 0.0)

    def test_analyst_changes_use_bloomberg_fields_then_same_horizon_history(self):
        today = pd.Timestamp("2026-06-30")
        ratings = pd.DataFrame({"A": [4.0, 4.2, 4.5], "B": [4.0, 4.2, 4.5]},
                               index=pd.to_datetime(["2026-03-01", "2026-06-10", "2026-06-25"]))
        snapshot = pd.DataFrame({"BEST_ANALYST_RATING": [np.nan, 4.6], "BEST_ANALYST_REC_1WK_CHG": [np.nan, 0.05]},
                                index=["A", "B"])
        md = md_mod.MarketData(snapshot, {"BEST_ANALYST_RATING": ratings})
        raw = sig.raw_metrics(md, ["A", "B"], engine_values(), today=today)
        self.assertEqual(raw.at["A", "Analyst rating"], 4.5)
        self.assertAlmostEqual(raw.at["A", "Analyst chg 1W"], 0.3)
        self.assertAlmostEqual(raw.at["A", "Analyst chg 4W"], 0.5)
        self.assertAlmostEqual(raw.at["A", "Analyst chg 3M"], 0.5)
        self.assertEqual(raw.at["B", "Analyst rating"], 4.6)
        self.assertEqual(raw.at["B", "Analyst chg 1W"], 0.05)
        short = md_mod.MarketData(snapshot.iloc[:1], {"BEST_ANALYST_RATING": ratings.iloc[1:]})
        self.assertTrue(np.isnan(sig.raw_metrics(short, ["A"], engine_values(), today=today).at["A", "Analyst chg 3M"]))

    def test_data_age_warns_when_stale_or_unknown(self):
        px = pd.DataFrame({"A": [1.0, 1.0]}, index=pd.to_datetime(["2026-06-01", "2026-06-02"]))
        md = md_mod.MarketData(pd.DataFrame(), {"PX_LAST": px})
        self.assertEqual(sig.data_age(md, engine_values(), today="2026-06-09"), (pd.Timestamp("2026-06-02"), ""))
        self.assertIn("8 days old", sig.data_age(md, engine_values(), today="2026-06-10")[1])
        self.assertIn("unknown", sig.data_age(md_mod.MarketData(pd.DataFrame()), engine_values())[1])


class BacktestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "backtest_scores", os.path.join(os.path.dirname(os.path.dirname(__file__)), "tools", "backtest_scores.py"))
        cls.bt = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.bt  # dataclasses resolve their module by name
        spec.loader.exec_module(cls.bt)

    def test_top_picks_keep_ties_and_skip_unrated(self):
        scores = pd.Series([50, 40, 40, 10, 0, -5, -10, -20, -30, -40, np.nan], index=list("ABCDEFGHIJK"))
        self.assertEqual(list(self.bt.top_picks(scores)), ["A", "B", "C"])  # 20% of 10 rated = 2, plus the tie
        self.assertEqual(len(self.bt.top_picks(pd.Series([np.nan]))), 0)

    def test_grid_sums_to_100_and_can_fix_analysts(self):
        grid = self.bt.weight_grid()
        self.assertIn(dict(fundamentals=40, momentum=30, risk=10, analysts=20), grid)
        self.assertTrue(all(sum(w.values()) == 100 for w in grid))
        self.assertEqual({w["analysts"] for w in self.bt.weight_grid(20)}, {20})

    def test_evaluation_averages_reviews_and_counts_missing_outcomes(self):
        values = P.normalize({**engine_values(), "signals.min_coverage_pct": 0.0})
        names = list("ABCDE")
        absolute = pd.DataFrame(0.0, index=names, columns=[i.name for i in sig.INPUTS])
        absolute["momentum"] = [1.0, 0.5, 0.0, -0.5, -1.0]
        peer = absolute * np.nan
        d1, d2 = pd.Timestamp("2025-03-31"), pd.Timestamp("2025-06-30")
        r1 = self.bt.Review(d1, absolute, peer, set(), {"6m": pd.Series([0.10, 0, 0, 0, 0], index=names)})
        r2 = self.bt.Review(d2, absolute, peer, set(), {"6m": pd.Series([np.nan, 0, 0, 0, 0.5], index=names)})
        per_review = self.bt.evaluate([r1, r2], values)
        self.assertEqual(per_review["picks"].tolist(), [1, 1])
        self.assertEqual(per_review["missing_6m"].tolist(), [0, 1])
        summary = self.bt.summarize(per_review)
        self.assertAlmostEqual(summary["excess_6m"], 0.10)  # the review without outcomes is not a zero
        self.assertEqual(summary["reviews_6m"], 1)
        self.assertAlmostEqual(summary["all_rated_6m"], np.mean([0.02, 0.125]))

    def test_evaluation_starts_after_last_selection_window(self):
        dates = list(pd.date_range("2020-03-31", periods=8, freq="QE"))
        selection, evaluation = self.bt.split_reviews(dates)
        self.assertEqual(selection, dates[:4])
        self.assertEqual(evaluation, dates[5:])  # 2021-06-30 = last selection review + 6 months


class BloombergPeerTests(unittest.TestCase):
    def test_refresh_and_empty_peer_lists_are_cached_and_failures_keep_last_good_list(self):
        a, b = "AAA UW Equity", "BBB SE Equity"
        now = datetime(2026, 12, 1, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp, patch.object(peers, "fetch_bbg_peers") as fetch:
            db = os.path.join(tmp, "cache.db")
            fetch.return_value = {a: ["AAA UW", "CCC  SE", "ccc se Equity"], b: []}
            found = peers.load_peer_lists([a, b], db_path=db, now=now)
            self.assertEqual(found[a].tickers, ("CCC SE Equity",))
            self.assertEqual(found[b].tickers, ())
            self.assertEqual(peers.load_peer_lists([a, b], db_path=db, now=now + timedelta(days=29)), found)
            self.assertEqual(fetch.call_count, 1)

            fetch.return_value = {b: ["DDD SE"]}
            later = now + timedelta(days=30)
            refreshed = peers.load_peer_lists([a, b], db_path=db, now=later)
            self.assertEqual(refreshed[a], found[a])
            self.assertEqual(refreshed[b], peers.PeerList(("DDD SE Equity",), later))
            self.assertEqual(fetch.call_args.args[0], [a, b])

            fetch.side_effect = RuntimeError("offline")
            self.assertEqual(peers.load_peer_lists([b], db_path=db, force=True, now=later),
                             {b: refreshed[b]})
            self.assertEqual(fetch.call_args.args[0], [b])

    def test_external_peers_feed_signals_without_entering_holdings_or_trade_universe(self):
        a = "AAA UW Equity"
        positions = synthetic_positions().iloc[[0, -1]].copy()
        names = ["AAA LN", "P1 US", "P1A US", "P2 US", "P3 US"]
        allowed = ("P1 US Equity", "P2 US Equity", "P3 US Equity")
        identifiers = dict(zip([a, *(name + " Equity" for name in names)], ["A", "A", "P1", "P1", "P2", "P3"]))
        ratios = dict(zip((a, *allowed), (10.0, 15.0, 20.0, 30.0)))
        today = pd.Timestamp("2026-12-01")
        values = {**engine_values(), **{g.weight_key: float(g.name == "fundamentals") for g in sig.GROUPS}}

        def snapshot(tickers, fields):
            return pd.DataFrame([{"Ticker": t, **{f: v for f, v in
                                 {"ID_BB_GLOBAL_COMPANY": identifiers.get(t), "BEST_PE_RATIO": ratios.get(t),
                                  "PX_LAST": 100.0}.items() if f in fields}} for t in tickers])

        px = pd.DataFrame({a: 100.0, **{p: 100.0 for p in allowed}},
                          index=pd.bdate_range(end=today, periods=300))
        pe = pd.DataFrame({a: np.tile([11.0, 13.0], 150)}, index=px.index)

        def history(tickers, fields, *_args, **_kwargs):
            panels = {"PX_LAST": px, "BEST_PE_RATIO": pe}
            return {f: panels[f].reindex(columns=tickers) if f in panels else pd.DataFrame() for f in fields}

        with tempfile.TemporaryDirectory() as tmp, patch.object(peers, "fetch_bbg_peers", return_value={a: names}) as bulk, \
                patch.object(md_mod.ph, "get_bbg_reference_fields", side_effect=snapshot), \
                patch.object(md_mod, "load_history", side_effect=history) as load:
            md = ec.load_market(positions, values, today=today, db_path=os.path.join(tmp, "cache.db"))
        bulk.assert_called_once_with([a], None)
        self.assertEqual(md.peer_groups[a], allowed)
        self.assertTrue(any(c.args[:2] == (list(allowed), ["PX_LAST"]) and c.kwargs["split_adjusted"]
                            for c in load.call_args_list))
        ctx = ec.analyse(md, positions, values, today=today)
        self.assertEqual(list(ctx["signals"].index), [a])
        self.assertEqual(set(ctx["holdings"].index), {a, NOTE})
        self.assertGreater(ctx["signals"].at[a, "Peer score"], 0.0)
        self.assertFalse(set(allowed) & set(ec.recommend(ctx)["targets"].index))


class AlternativeChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ticker = "AAA UW Equity"
        cls.values = engine_values()
        cls.md = synthetic_market()
        cls.h = ec.analyse(cls.md, synthetic_positions(), cls.values)["holdings"]
        cls.vt = pd.DataFrame({"IV pct": [95.0], "Skew pct": [95.0], "Options liquid": [True]}, index=[cls.ticker])

    def test_covered_call_for_trim_keeps_shares_and_compares_with_sale(self):
        trade = pd.Series({"Ticker": self.ticker, "Quantity": 100, "Intent": "Trim"})
        alt, = alt_mod.alternatives_for_trade(trade, self.h, self.md, self.vt, self.values)
        call, = alt["_legs"]
        curve = alt_mod.payoff_curve(alt).set_index("Spot")
        fx = alt["_mkt"].fx_to_chf
        self.assertAlmostEqual(curve.at[100, "Alternative CHF"], call.price * 100 * fx)
        self.assertAlmostEqual(curve.at[80, "Alternative CHF"], (80 - 100 + call.price) * 100 * fx)
        self.assertAlmostEqual(curve.at[call.strike, "Alternative CHF"], curve.at[160, "Alternative CHF"])
        np.testing.assert_array_equal(curve["Shares CHF"], 0.0)
        greeks = alt_mod.greeks_curve(alt).set_index("Spot %")
        self.assertGreater(greeks.iloc[0]["Delta (shares)"], greeks.iloc[-1]["Delta (shares)"])
        self.assertLess(greeks.at[0.0, "Gamma (shares per 1% move)"], 0.0)
        self.assertLess(greeks.at[0.0, "Vega (CHF/vol pt)"], 0.0)
        self.assertGreater(greeks.at[0.0, "Theta (CHF/day)"], 0.0)
        np.testing.assert_array_equal(greeks["Shares only delta"], 0.0)
        self.assertTrue(all(leg.kind != "stock" for leg in alt["_legs"]))

    def test_hold_ideas_compare_with_retaining_shares_not_a_flat_baseline(self):
        ideas = alt_mod.replacement_candidates(self.h, self.md, self.vt, set(), self.values)
        by_structure = {a["Structure"]: a for a in ideas}
        overwrite = by_structure["Covered call"]
        call, = overwrite["_legs"]
        curve = alt_mod.payoff_curve(overwrite).set_index("Spot")
        fx = overwrite["_mkt"].fx_to_chf
        self.assertAlmostEqual(curve.at[80, "Shares CHF"], -20 * call.units * fx)
        self.assertAlmostEqual(curve.at[160, "Shares CHF"], 60 * call.units * fx)
        np.testing.assert_array_equal(alt_mod.greeks_curve(overwrite)["Shares only delta"], call.units)
        replacement = by_structure["Sell shares + risk reversal"]
        curve = alt_mod.payoff_curve(replacement).set_index("Spot")
        stock, *options = replacement["_legs"]
        self.assertAlmostEqual(curve.at[160, "Shares CHF"], 60 * stock.units * fx)
        expected = opt.payoff_at_expiry(options, np.array([160.0]))[0] * fx
        self.assertAlmostEqual(curve.at[160, "Alternative CHF"], expected)

    def test_note_payoff_distinguishes_barrier_monitoring_conventions(self):
        trade = pd.Series({"Ticker": self.ticker, "Quantity": 100, "Intent": "Add"})
        for monitoring in ("continuous", "at_expiry"):
            with self.subTest(monitoring=monitoring):
                values = {**self.values, "vol.note_barrier_type": monitoring, "vol.note_barrier_pct": 70.0}
                note = next(a for a in alt_mod.alternatives_for_trade(trade, self.h, self.md, self.vt, values)
                            if a["_note"])
                curve = alt_mod.payoff_curve(note)
                below = curve.loc[np.isclose(curve["Spot"], 60)].iloc[0]
                above = curve.loc[np.isclose(curve["Spot"], 80)].iloc[0]
                leg, = note["_legs"]
                fx = note["_mkt"].fx_to_chf
                coupon = leg.units * leg.strike * note["_note"]["coupon_pa"] * leg.T * fx
                self.assertAlmostEqual(below["Alternative CHF"], coupon - 40 * leg.units * fx)
                self.assertAlmostEqual(above["Shares CHF"], -20 * leg.units * fx)
                if monitoring == "continuous":
                    self.assertAlmostEqual(above["Alternative CHF"], coupon - 20 * leg.units * fx)
                    self.assertAlmostEqual(above["Barrier not hit CHF"], coupon)
                    self.assertTrue(np.isnan(below["Barrier not hit CHF"]))
                else:
                    self.assertAlmostEqual(above["Alternative CHF"], coupon)
                    self.assertNotIn("Barrier not hit CHF", curve.columns)
                self.assertTrue(np.isfinite(alt_mod.greeks_curve(note).to_numpy()).all())


class PackageRiskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = engine_values()
        cls.ctx = ec.analyse(synthetic_market(), synthetic_positions(), cls.values)
        cls.h = cls.ctx["holdings"]

    def _status(self, guard, check, scope=None):
        rows = guard[guard["Check"] == check]
        if scope is not None:
            rows = rows[rows["Scope"] == scope]
        return rows["Status"].tolist()

    def test_naked_short_call_breaches_and_covered_call_passes(self):
        covered = gr.evaluate(self.h, None, [call_item("BBB SE Equity", 300, 110)], self.values)
        naked = gr.evaluate(self.h, None, [call_item("BBB SE Equity", 500, 110)], self.values)
        self.assertEqual(self._status(covered, "Short calls covered", "BBB SE Equity"), ["OK"])
        self.assertEqual(self._status(naked, "Short calls covered", "BBB SE Equity"), ["BREACH"])

    def test_option_on_unrelated_name_breaches_link_rule(self):
        guard = gr.evaluate(self.h, None, [call_item("ZZZ US Equity", 10, 110, side=1)], self.values)
        self.assertEqual(self._status(guard, "Linked to holding / trade"), ["BREACH"])

    def test_selling_shares_below_delta_band_breaches(self):
        trades = pd.DataFrame({"Ticker": ["AAA UW Equity", "BBB SE Equity"], "QtyDelta": [-1000, -300]})
        guard = gr.evaluate(self.h, trades, [], self.values)
        self.assertEqual(self._status(guard, "Equity delta / sleeve"), ["BREACH"])

    def test_stress_zero_shock_is_zero_and_signs_are_sane(self):
        values = dict(self.values, **{"stress.spot_shocks": "-10, 0", "stress.vol_shocks": "0"})
        grid = stress_mod.stress_grid(self.h, self.h["Qty"].astype(float), [call_item("BBB SE Equity", 300, 110)],
                                      self.ctx["betas"], values)
        self.assertAlmostEqual(grid.loc["+0%", "+0 vol"], 0.0, places=6)
        self.assertLess(grid.loc["-10%", "+0 vol"], 0.0)


class OverlayAndLogTests(unittest.TestCase):
    def test_overlay_monitor_flags_take_profit_and_short_dte(self):
        md = synthetic_market()
        values = engine_values()
        h = ec.analyse(md, synthetic_positions(), values)["holdings"]
        expiry = (pd.Timestamp.today().normalize() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
        book = pd.DataFrame([{"Underlying": "BBB SE Equity", "Instrument": "Call", "Side": "Short", "Quantity": 100,
                              "Strike": 130, "Expiry": expiry, "Entry price": 3.0}])
        mon = ov.monitor(book, h, md, values)
        alerts = mon.at[0, "Alerts"]
        self.assertIn("roll or close", alerts)
        self.assertIn("take profit", alerts)
        self.assertGreater(mon.at[0, "% max profit"], 0.9)

    def test_decision_log_round_trip_and_performance_sign(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "eq.db")
            trades = pd.DataFrame([{"Ticker": "AAA UW Equity", "Intent": "Trim", "Action": "SELL", "Quantity": 100,
                                    "Spot": 100.0, "Currency": "USD", "Notional CHF": -8000.0, "Rationale": "cap"}])
            self.assertEqual(dlog.log_trades(trades, "Accepted", {"k": 1}, db_path=db), 1)
            log = dlog.read(db)
            self.assertAlmostEqual(log.at[0, "fx_to_chf"], 0.8)
            perf = dlog.performance(log, {"AAA UW Equity": 110.0}, {"AAA UW Equity": 0.8})
            # Selling before a +10% move cost 100 x 10 x 0.8 CHF versus doing nothing.
            self.assertAlmostEqual(perf.at[0, "P&L vs do-nothing CHF"], -800.0)
            dlog.update_status(log["id"], "Rejected", db_path=db)
            self.assertEqual(dlog.read(db).at[0, "status"], "Rejected")

    def test_price_store_coverage_keeps_earliest_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "px.db")
            ps.record_coverage(["A"], "PX_LAST", "2024-01-01", db_path=db)
            ps.record_coverage(["A"], "PX_LAST", "2025-01-01", db_path=db)
            ps.record_coverage(["A"], "PX_LAST", "2023-06-01", db_path=db)
            self.assertEqual(ps.read_coverage(["A", "B"], "PX_LAST", db_path=db),
                             {"A": pd.Timestamp("2023-06-01")})


if __name__ == "__main__":
    unittest.main()
