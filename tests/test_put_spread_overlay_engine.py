"""Integration tests: dynamic put spread overlay engine on synthetic fixtures."""

import unittest

import numpy as np
import pandas as pd

from helpers.put_spread_overlay import analytics as A
from helpers.put_spread_overlay import positions as ps
from helpers.put_spread_overlay.batch import expand_grid, pareto_front, run_grid
from helpers.put_spread_overlay.benchmarks import BENCHMARKS, run_benchmarks
from helpers.put_spread_overlay.config import StrategyConfig
from helpers.put_spread_overlay.engine import run_backtest
from tests.overlay_fixtures import flat_portfolio, make_market_data

NAV = 100_000_000.0


def _run(spot, vix, cfg=None, **kw):
    md = make_market_data(spot, vix, **kw)
    res = run_backtest(cfg or StrategyConfig(), md, flat_portfolio(md, NAV))
    return md, res


def _calm_then_stress(n=260, calm=60, spot0=5000.0, stress_vix=27.0, drop=0.0):
    spot = np.full(n, spot0)
    spot[calm:] = spot0 * (1 - drop)
    vix = np.full(n, 14.0)
    vix[calm:] = stress_vix
    return spot, vix


class ExecutionAndAccumulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md, cls.res = _run(np.full(200, 5000.0), 14.0)
        cls.buys = cls.res.ledger[cls.res.ledger["action"] == "BUY_LONG_PUT"]

    def test_execution_lag_one_session(self):
        cal = self.md.calendar
        for _, r in self.buys.iterrows():
            i_sig, i_exe = cal.get_loc(r["signal_date"]), cal.get_loc(r["execution_date"])
            self.assertEqual(i_exe - i_sig, 1)

    def test_one_purchase_per_month(self):
        months = pd.DatetimeIndex(self.buys["execution_date"]).to_period("M")
        self.assertEqual(len(months), len(set(months)))

    def test_accumulation_sizes_and_strike(self):
        fx = 0.9
        notionals = (self.buys["strike"] * self.buys["quantity"] * 100 * fx).to_numpy()
        np.testing.assert_allclose(notionals[:5], [15e6] + [50e6 / 6] * 4, rtol=1e-9)
        np.testing.assert_allclose(self.buys["strike"], 4500.0)
        d = self.res.daily
        self.assertLessEqual(d["effective_coverage"].max(), 0.50 + 1e-9)
        # the 6-month expiry of the first tranche releases capacity; coverage stays within range afterwards
        self.assertAlmostEqual(d["effective_coverage"].iloc[-1], d["gross_long_coverage"].iloc[-1])

    def test_fixed_strike_and_expiry_preserved(self):
        tr = self.res.tranches
        self.assertTrue((tr["long_strike"] == 4500.0).all())
        exp = pd.to_datetime(tr["expiry_date"])
        self.assertTrue((exp.dt.weekday < 5).all())

    def test_accounting_identity_and_reconciliation(self):
        d = self.res.daily
        np.testing.assert_allclose(d["hedged_nav"], d["original_nav"] + d["cash"] + d["long_option_value"]
                                   - d["short_option_liability"], rtol=0, atol=1e-4)
        self.assertLess(d["reconciliation_error"].abs().max(), 1e-4)
        self.assertEqual(self.res.quality["status"], "VALID")

    def test_purchase_does_not_create_premium_sized_pnl(self):
        d = self.res.daily
        i = d.index.get_loc(pd.Timestamp(self.buys["execution_date"].iloc[0]))
        jump = d["overlay_contribution"].iloc[i] - d["overlay_contribution"].iloc[i - 1]
        cost = self.buys["transaction_cost_usd"].iloc[0] * 0.9
        premium = -self.buys["cash_flow_base"].iloc[0]
        self.assertLess(abs(jump), 0.05 * premium)
        self.assertAlmostEqual(jump, -cost, delta=0.01 * premium)  # same-day theta is small

    def test_expiry_settled_exactly_once(self):
        led = self.res.ledger
        st = led[led["action"] == "EXPIRY_SETTLEMENT"]
        self.assertEqual(st["tranche_id"].nunique(), len(st))
        expired = self.res.tranches[self.res.tranches["position_status"] == ps.EXPIRED]
        self.assertEqual(set(expired["tranche_id"]), set(st["tranche_id"]))
        self.assertGreater(len(st), 0)

    def test_pricing_status_set_on_entry_day(self):
        d = self.res.daily
        first = pd.Timestamp(self.buys["execution_date"].iloc[0])
        self.assertIn(d.loc[first, "pricing_status"], ("OBSERVED", "INTERPOLATED"))


class VixGateTests(unittest.TestCase):
    """Legacy V1 behaviour (minimum_coverage_override disabled)."""

    def test_no_entry_above_threshold_even_below_minimum_coverage(self):
        _, res = _run(np.full(80, 5000.0), 20.0, StrategyConfig.legacy_v1())
        self.assertFalse((res.ledger.get("action", pd.Series(dtype=str)) == "BUY_LONG_PUT").any())
        self.assertTrue(res.daily["below_minimum_coverage"].all())
        causes = res.daily["undercoverage_cause"]
        self.assertEqual(set(causes.iloc[:-1]), {"LEGACY_VIX_RESTRICTION"})
        self.assertEqual(causes.iloc[-1], "END_OF_BACKTEST")

    def test_signal_revalidated_at_execution(self):
        vix = np.full(40, 14.0)
        vix[1] = 18.0  # signal on day 0 at 14, VIX above threshold at execution on day 1
        md, res = _run(np.full(40, 5000.0), vix, StrategyConfig.legacy_v1())
        buys = res.ledger[res.ledger["action"] == "BUY_LONG_PUT"]
        self.assertNotIn(md.calendar[1], set(buys["execution_date"]))
        self.assertIn("LONG_ENTRY_CANCELLED", set(res.events["event"]))
        # a later eligible signal in the same month is allowed
        self.assertEqual(pd.Timestamp(buys["execution_date"].iloc[0]).month, md.calendar[0].month)


class MonetizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spot, vix = _calm_then_stress(n=120, calm=45, stress_vix=27.0)
        cls.md, cls.res = _run(spot, vix)

    def test_unmatched_longs_monetized_in_regime(self):
        tr = self.res.tranches
        spreads = tr[tr["short_quantity"] > 0]
        self.assertGreater(len(spreads), 0)
        self.assertTrue((spreads["short_strike"] <= spreads["long_strike"] * 0.85 + 1e-6).all())
        self.assertTrue((spreads["short_quantity"] == spreads["long_quantity"]).all())
        self.assertTrue((spreads["short_entry_regime"] == 0).all())
        self.assertTrue(spreads["premium_recovery_ratio"].notna().all())
        self.assertTrue((spreads["capped_premium_recovery_ratio"] <= 1.0).all())
        self.assertEqual(self.res.metadata["regime_monetization_counts"], {"0": len(spreads)})

    def test_short_signal_lag_and_no_duplicate(self):
        led = self.res.ledger
        sells = led[led["action"] == "SELL_SHORT_PUT"]
        self.assertEqual(sells["tranche_id"].nunique(), len(sells))
        cal = self.md.calendar
        for _, r in sells.iterrows():
            self.assertGreaterEqual(cal.get_loc(r["execution_date"]) - cal.get_loc(r["signal_date"]), 1)
            self.assertGreaterEqual(self.md.vix.loc[r["signal_date"]], 25.0)

    def test_effective_notional_reflects_recovery(self):
        tr = self.res.tranches
        d = self.res.daily
        last = d.iloc[-1]
        act = tr[tr["position_status"].isin(ps.ACTIVE_STATES)]
        fx = 0.9
        exp = sum(r.long_quantity * 100 * r.long_strike * fx
                  - (r.short_quantity * 100 * r.short_strike * fx * min(r.premium_recovery_ratio, 1.0)
                     if r.short_quantity > 0 else 0.0) for r in act.itertuples())
        self.assertAlmostEqual(last["effective_notional"], exp, delta=1.0)

    def test_short_sale_generates_liability_not_pnl(self):
        d = self.res.daily
        sells = self.res.ledger[self.res.ledger["action"] == "SELL_SHORT_PUT"]
        dte = pd.Timestamp(sells["execution_date"].iloc[0])
        i = d.index.get_loc(dte)
        jump = d["overlay_contribution"].iloc[i] - d["overlay_contribution"].iloc[i - 1]
        self.assertLess(abs(jump), 0.1 * sells.loc[sells["execution_date"] == dte, "cash_flow_base"].sum())


class ExitTests(unittest.TestCase):
    def test_early_exit_after_crash(self):
        n = 160
        spot = np.full(n, 5000.0)
        vix = np.full(n, 14.0)
        vix[40:] = 36.0
        spot[60:] = 2800.0  # deep below both strikes, months before expiry
        md, res = _run(spot, vix)
        tr = res.tranches
        early = tr[tr["position_status"] == ps.CLOSED_EARLY]
        self.assertGreater(len(early), 0)
        self.assertTrue((early["exit_reason"] == "early_exit_spread_value_ratio").all())
        led = res.ledger[res.ledger["action"] == "CLOSE_SPREAD"]
        self.assertEqual(led["tranche_id"].nunique(), len(led))
        cal = md.calendar
        for _, r in led.iterrows():
            self.assertGreaterEqual(cal.get_loc(r["execution_date"]) - cal.get_loc(r["signal_date"]), 1)
        # closed tranches release inventory and are never reopened
        self.assertFalse(res.ledger[(res.ledger["tranche_id"].isin(early["tranche_id"]))
                                    & (res.ledger["execution_date"] > led["execution_date"].max())].shape[0])

    def test_early_exit_disabled(self):
        n = 160
        spot = np.full(n, 5000.0)
        vix = np.full(n, 14.0)
        vix[40:] = 36.0
        spot[60:] = 2800.0
        _, res = _run(spot, vix, StrategyConfig().with_updates({"exit.early_exit_enabled": False}))
        self.assertFalse((res.tranches["position_status"] == ps.CLOSED_EARLY).any())

    def test_expiry_payoff(self):
        n = 200
        spot = np.full(n, 5000.0)
        spot[100:] = 4000.0
        vix = np.full(n, 14.0)
        vix[100:] = 20.0  # no monetisation, no new purchases
        md, res = _run(spot, vix)
        st = res.ledger[res.ledger["action"] == "EXPIRY_SETTLEMENT"]
        first = st.iloc[0]
        tr = res.tranches.set_index("tranche_id").loc[first["tranche_id"]]
        self.assertAlmostEqual(first["cash_flow_usd"], (4500.0 - 4000.0) * tr["long_quantity"] * 100, places=4)


class LookAheadTests(unittest.TestCase):
    def test_future_data_does_not_change_past(self):
        n, k = 160, 100
        spot = 5000.0 * np.exp(np.cumsum(np.r_[0.0, 0.01 * np.sin(np.arange(n - 1))]))
        vix = 14.0 + 12.0 * (np.arange(n) % 50 > 30)
        md1, r1 = _run(spot, vix)
        spot2, vix2 = spot.copy(), vix.copy()
        spot2[k:] *= 0.6
        vix2[k:] = 60.0
        md2, r2 = _run(spot2, vix2)
        cols = ["cash", "long_option_value", "short_option_liability", "effective_notional", "hedged_nav"]
        cut = md1.calendar[k - 1]
        pd.testing.assert_frame_equal(r1.daily.loc[:cut, cols], r2.daily.loc[:cut, cols])
        core = ["execution_date", "signal_date", "tranche_id", "action", "leg", "strike", "quantity", "mid_price",
                "execution_price", "cash_flow_usd", "cash_flow_base", "transaction_cost_usd"]
        l1 = r1.ledger.loc[r1.ledger["execution_date"] <= cut, core]
        l2 = r2.ledger.loc[r2.ledger["execution_date"] <= cut, core]
        pd.testing.assert_frame_equal(l1.reset_index(drop=True), l2.reset_index(drop=True))


class AnalyticsBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spot, vix = _calm_then_stress(n=180, calm=60, stress_vix=31.0, drop=0.15)
        cls.md = make_market_data(spot, vix)
        cls.pf = flat_portfolio(cls.md, NAV)
        cls.cfg = StrategyConfig()

    def test_summary_and_benchmarks(self):
        res = run_backtest(self.cfg, self.md, self.pf)
        s = A.summary(res)
        self.assertIn("cagr", s["hedged"])
        self.assertIn("max_drawdown", s["original"])
        out = run_benchmarks(self.cfg, self.md, self.pf)
        self.assertEqual(set(out), set(BENCHMARKS))
        self.assertIsNone(out["1_unhedged"])
        hl = pd.DataFrame([A.headline_row(k, v) for k, v in out.items() if v is not None])
        self.assertTrue(len(hl) >= 6)

    def test_grid_and_pareto(self):
        grid = {"accumulation.long_put_moneyness": [0.85, 0.9], "accumulation.max_entry_vix": [16.0, 30.0]}
        items = expand_grid(self.cfg, grid)
        self.assertEqual(len(items), 4)
        self.assertTrue(any(c is None for _, c, _ in items))  # 30 >= first regime: invalid, reported not fixed
        df = run_grid(self.cfg, grid, self.md, self.pf)
        self.assertEqual(len(df), 4)
        front = pareto_front(df[df["status"] == "OK"], maximize=["cagr", "max_drawdown"], minimize=[])
        self.assertGreaterEqual(len(front), 1)


if __name__ == "__main__":
    unittest.main()
