import math
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from helpers import decision_log as dlog
from helpers import equalizer_context as ec
from helpers import guardrails as gr
from helpers import market_data as md_mod
from helpers import options as opt
from helpers import overlays as ov
from helpers import params as P
from helpers import price_store as ps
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
        "risk.max_cluster_pct": 100.0, "exec.min_ticket_chf": 0.0, "portfolio.exit_score": -5.0,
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
        values = engine_values(**{"risk.max_single_name_pct": 60.0, "portfolio.tilt_strength": 0.0})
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
