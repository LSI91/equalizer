"""V1.1 regression tests: structural minimum coverage, holding period / regime events,
time-dependent premium recovery and recovery execution policies."""

import datetime as dt
import unittest

import numpy as np
import pandas as pd

from helpers.put_spread_overlay import notional as nt
from helpers.put_spread_overlay.config import (
    ConfigValidationError, PremiumRecoveryTargetConfig, StrategyConfig,
)
from helpers.put_spread_overlay.engine import PortfolioInputs, run_backtest
from tests.overlay_fixtures import flat_portfolio, make_market_data

NAV = 100_000_000.0


def _cfg(legacy=False, **upd):
    c = StrategyConfig.legacy_v1() if legacy else StrategyConfig()
    c.enabled = True
    return c.with_updates(upd)


def _run(spot, vix, cfg, start="2020-01-02", pf=None):
    spot = np.broadcast_to(np.asarray(spot, float), np.shape(vix) if np.ndim(vix) else np.shape(spot)).copy()
    md = make_market_data(spot, vix, start=start)
    return md, run_backtest(cfg, md, pf or flat_portfolio(md, NAV))


def _action(res, action):
    L = res.ledger
    return L if L.empty else L[L["action"] == action]


def _buys(res):
    return _action(res, "BUY_LONG_PUT")


def _sells(res):
    return _action(res, "SELL_SHORT_PUT")


# ----------------------------------------------------------------------
class NumericalCaseTests(unittest.TestCase):
    """Numerical cases specified in the V1.1 mandate."""

    def test_mandatory_purchase_at_vix_30(self):
        sz = nt.structural_opportunistic_target(100e6, 8e6, 0.15, 0.50, 6, monthly_eligible=False)
        self.assertAlmostEqual(sz.structural, 7e6)
        self.assertEqual(sz.opportunistic, 0.0)
        self.assertAlmostEqual(sz.total, 7e6)

    def test_effective_notional_and_replenishment_after_monetization(self):
        eff = nt.effective_notional(20e6, 16.5e6, 0.80)
        self.assertAlmostEqual(eff, 6.8e6)
        sz = nt.structural_opportunistic_target(100e6, eff, 0.15, 0.50, 6, monthly_eligible=False)
        self.assertAlmostEqual(sz.structural, 8.2e6)

    def test_optimizer_selects_lowest_strike_meeting_dynamic_target(self):
        opt = nt.optimize_short_strike(4000, [4000, 3950, 3900], [60.0, 42.0, 38.0], ["OBSERVED"] * 3,
                                       all_in_long_premium=100.0, target_recovery=0.40)
        self.assertTrue(opt.ok and opt.optimized)
        self.assertEqual(opt.strike, 3950)
        self.assertAlmostEqual(opt.recovery_ratio, 0.42)
        self.assertAlmostEqual(nt.capped_recovery(opt.recovery_ratio), 0.42)
        # inventory offset uses the actual 42%, not the 40% target
        self.assertAlmostEqual(nt.effective_notional(10e6, 9e6, opt.recovery_ratio), 10e6 - 9e6 * 0.42)

    def test_policies_when_target_not_achievable(self):
        args = (4000, [4000, 3950], [50.0, 40.0], ["OBSERVED"] * 2, 100.0, 0.60)
        oo = nt.optimize_short_strike(*args)
        self.assertTrue(oo.ok)
        self.assertEqual(oo.strike, 4000)  # sold at the regime strike, as in V1
        self.assertFalse(oo.target_met)
        hd = nt.optimize_short_strike(*args, require_target=True)
        self.assertFalse(hd.ok)
        self.assertTrue(hd.reason.startswith("HURDLE"))

    def test_recovery_table_six_month_linear_20pct_floor(self):
        cfg = PremiumRecoveryTargetConfig("time_decay", 1.0, 0.20, 1.0)
        e = pd.Timestamp("2024-01-01")
        x = e + pd.Timedelta(days=180)
        got = [nt.recovery_target(cfg, e, x, e + pd.Timedelta(days=30 * k)) for k in range(7)]
        np.testing.assert_allclose(got, [1.0, 0.8667, 0.7333, 0.60, 0.4667, 0.3333, 0.20], atol=5e-5)


class RecoveryCurveTests(unittest.TestCase):
    e, x = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-07-02")

    def _t(self, valuation, **kw):
        return nt.recovery_target(PremiumRecoveryTargetConfig(**kw), self.e, self.x, valuation)

    def test_endpoints_and_clipping(self):
        self.assertEqual(self._t(self.e), 1.0)
        self.assertEqual(self._t(self.x), 0.20)
        self.assertEqual(self._t(self.x + pd.Timedelta(days=10)), 0.20)
        self.assertEqual(self._t(self.e - pd.Timedelta(days=10)), 1.0)

    def test_fixed_mode_and_zero_exponent_equal_initial(self):
        mid = self.e + pd.Timedelta(days=90)
        self.assertEqual(self._t(mid, mode="fixed", initial_recovery=0.9), 0.9)
        self.assertEqual(self._t(self.x, decay_exponent=0.0), 1.0)  # exponent 0 is fixed, even at expiry
        self.assertEqual(self._t(mid, decay_exponent=0.0, initial_recovery=0.8), 0.8)

    def test_monotone_and_exponent_shape(self):
        days = pd.date_range(self.e, self.x, freq="D")
        for p in (0.5, 1.0, 2.0):
            v = np.array([self._t(d, decay_exponent=p) for d in days])
            self.assertTrue(np.all(np.diff(v) <= 1e-12))
        mid = self.e + (self.x - self.e) / 2
        slow, lin, fast = (self._t(mid, decay_exponent=p) for p in (0.5, 1.0, 2.0))
        self.assertGreater(slow, lin)
        self.assertGreater(lin, fast)

    def test_normalized_by_actual_contract_duration(self):
        cfg = PremiumRecoveryTargetConfig()
        e = pd.Timestamp("2024-01-02")
        # half-way through a 3-month and a 6-month hedge gives the same target
        t3 = nt.recovery_target(cfg, e, e + pd.Timedelta(days=90), e + pd.Timedelta(days=45))
        t6 = nt.recovery_target(cfg, e, e + pd.Timedelta(days=180), e + pd.Timedelta(days=90))
        self.assertAlmostEqual(t3, t6)
        self.assertAlmostEqual(t3, 0.6)


class SizingTests(unittest.TestCase):
    def test_no_double_counting_and_equal_to_v1_when_eligible(self):
        for eff in np.linspace(0, 55e6, 23):
            sz = nt.structural_opportunistic_target(100e6, eff, 0.15, 0.50, 6, monthly_eligible=True)
            v1 = nt.accumulation_target(100e6, eff, 0.15, 0.50, 6)
            self.assertAlmostEqual(sz.total, v1.target_purchase, places=4, msg=eff)
            self.assertLessEqual(eff + sz.total, max(eff, 50e6) + 1e-6)
        sz = nt.structural_opportunistic_target(100e6, 10e6, 0.15, 0.50, 6, True)
        self.assertAlmostEqual(sz.structural, 5e6)
        self.assertAlmostEqual(sz.opportunistic, 100e6 * 0.5 / 6 - 5e6)

    def test_categories(self):
        self.assertEqual(nt.purchase_category(1, 0), "STRUCTURAL_REPLENISHMENT")
        self.assertEqual(nt.purchase_category(0, 1), "OPPORTUNISTIC_MONTHLY_ACCUMULATION")
        self.assertEqual(nt.purchase_category(1, 1), "COMBINED_ACCUMULATION")
        self.assertIsNone(nt.purchase_category(0, 0))


class ConfigTests(unittest.TestCase):
    def test_v11_defaults(self):
        c = StrategyConfig()
        self.assertTrue(c.accumulation.minimum_coverage_override)
        self.assertEqual(c.accumulation.structural_replenishment_frequency, "daily")
        m = c.monetization
        self.assertEqual(m.minimum_long_holding_period_trading_days, 20)
        self.assertFalse(m.require_new_vix_regime_event_after_entry)
        self.assertEqual(m.recovery_execution_policy, "optimization_only")
        self.assertEqual((m.premium_recovery_target.mode, m.premium_recovery_target.initial_recovery,
                          m.premium_recovery_target.minimum_recovery, m.premium_recovery_target.decay_exponent),
                         ("time_decay", 1.0, 0.20, 1.0))
        self.assertEqual(c.validate(), [])
        self.assertEqual(StrategyConfig.legacy_v1().validate(), [])

    def test_invalid_values_reported(self):
        bad = StrategyConfig().with_updates({
            "monetization.premium_recovery_target.minimum_recovery": 1.2,
            "monetization.premium_recovery_target.decay_exponent": -1.0,
            "monetization.premium_recovery_target.mode": "linear",
            "monetization.recovery_execution_policy": "always",
            "monetization.minimum_long_holding_period_trading_days": -1,
            "accumulation.structural_replenishment_frequency": "weekly",
        })
        errs = " | ".join(bad.validate())
        for frag in ("minimum_recovery must be <= initial_recovery", "decay_exponent", "mode must be one of",
                     "recovery_execution_policy", "holding_period", "structural_replenishment_frequency"):
            self.assertIn(frag, errs)
        with self.assertRaises(ConfigValidationError):
            bad.validated()

    def test_v1_dictionary_migrates_to_legacy_behaviour(self):
        d = StrategyConfig().to_dict()["strategy"]
        d.pop("config_version")
        d["accumulation"].pop("minimum_coverage_override")
        for k in ("premium_recovery_target", "recovery_execution_policy",
                  "minimum_long_holding_period_trading_days", "require_new_vix_regime_event_after_entry"):
            d["monetization"].pop(k)
        d["monetization"]["target_premium_recovery"] = 0.8
        c = StrategyConfig.from_dict({"strategy": d})
        self.assertFalse(c.accumulation.minimum_coverage_override)
        self.assertEqual(c.monetization.minimum_long_holding_period_trading_days, 0)
        self.assertEqual(c.monetization.premium_recovery_target.mode, "fixed")
        self.assertEqual(c.monetization.premium_recovery_target.initial_recovery, 0.8)
        self.assertEqual(c.config_version, "1.1")
        d["monetization"]["premium_recovery_target"] = {"mode": "fixed"}
        with self.assertRaises(ConfigValidationError):
            StrategyConfig.from_dict({"strategy": d})

    def test_v11_dictionary_round_trip(self):
        c = StrategyConfig().with_updates({"monetization.premium_recovery_target.decay_exponent": 2.0})
        self.assertEqual(StrategyConfig.from_dict(c.to_dict()), c)


# ----------------------------------------------------------------------
class StructuralReplenishmentTests(unittest.TestCase):
    def test_mandatory_replenishment_above_vix_threshold(self):
        vix = np.full(30, 20.0)
        vix[12:] = 14.0  # still January: the monthly allocation must remain available
        md, res = _run(5000.0, vix, _cfg())
        b = _buys(res)
        first = b.iloc[0]
        self.assertEqual(first["execution_date"], md.calendar[1])
        self.assertEqual(first["purchase_category"], "STRUCTURAL_REPLENISHMENT")
        self.assertTrue(first["vix_above_entry_threshold"])
        self.assertEqual(first["deficit_trigger"], "initial")
        self.assertAlmostEqual(first["coverage_after"], 0.15, places=6)
        jan = b[pd.to_datetime(b["execution_date"]).dt.month == 1]
        self.assertIn("OPPORTUNISTIC_MONTHLY_ACCUMULATION", set(jan["purchase_category"]))
        opp = jan[jan["purchase_category"] == "OPPORTUNISTIC_MONTHLY_ACCUMULATION"].iloc[0]
        self.assertAlmostEqual(opp["coverage_after"] - opp["coverage_before"], 0.50 / 6, places=6)

    def test_legacy_stays_unhedged_above_threshold(self):
        _, res = _run(5000.0, np.full(30, 20.0), _cfg(legacy=True))
        self.assertTrue(_buys(res).empty)

    def test_replenishment_after_expiry_without_gap(self):
        # 2M: the fixture surface cannot reliably price the sub-30-day remainder of a 1M replacement
        cfg = _cfg(**{"accumulation.maturity_months": 2, "monetization.enabled": False})
        md, res = _run(5000.0, np.full(200, 20.0), cfg)
        b = _buys(res)
        self.assertGreaterEqual(len(b), 3)
        self.assertIn("expiry", set(b["deficit_trigger"]))
        d = res.daily.iloc[2:]
        self.assertFalse(d["below_minimum_coverage"].any(), d[d["below_minimum_coverage"]].index[:5])

    def test_replenishment_after_short_monetization(self):
        vix = np.full(140, 14.0)
        vix[45:] = 27.0
        md, res = _run(5000.0, vix, _cfg())
        s = _sells(res)
        self.assertFalse(s.empty)
        b = _buys(res)
        after = b[pd.to_datetime(b["execution_date"]) > pd.to_datetime(s["execution_date"].iloc[0])]
        self.assertFalse(after.empty)
        self.assertEqual(after.iloc[0]["deficit_trigger"], "short_monetization")
        self.assertEqual(after.iloc[0]["purchase_category"], "STRUCTURAL_REPLENISHMENT")
        self.assertGreaterEqual(after.iloc[0]["coverage_after"], 0.15 - 1e-9)

    def test_single_pending_long_order(self):
        cfg = _cfg(**{"execution.execution_lag_trading_days": 3, "accumulation.maturity_months": 1})
        md, res = _run(5000.0, np.full(120, 20.0), cfg)
        ev = res.events
        sig = ev[ev["event"] == "LONG_SIGNAL"]["date"]
        idx = np.array([md.calendar.get_loc(d) for d in sig])
        self.assertTrue((np.diff(idx) >= 3).all())
        self.assertLessEqual(len(_buys(res)), len(sig))

    def test_gross_limit_binds_and_is_classified(self):
        cfg = _cfg(**{"risk_limits.maximum_gross_long_coverage": 0.10})
        _, res = _run(5000.0, np.full(40, 20.0), cfg)
        b = _buys(res)
        self.assertEqual(b.iloc[0]["limited_by"], "gross_long_coverage")
        self.assertAlmostEqual(b.iloc[0]["coverage_after"], 0.10, places=6)
        self.assertIn("RISK_LIMITS", set(res.daily["undercoverage_cause"]))

    def test_sizing_uses_execution_date_inputs(self):
        md = make_market_data(np.full(30, 5000.0), np.full(30, 20.0), start="2020-01-02")
        nav = pd.Series(NAV, index=md.calendar)
        nav.iloc[1:] = 2 * NAV  # NAV doubles between signal (day 0) and execution (day 1)
        pf = PortfolioInputs(nav=nav, sizing_basis=nav)
        res = run_backtest(_cfg(), md, pf)
        b = _buys(res).iloc[0]
        self.assertAlmostEqual(b["structural_notional"], 0.15 * 2 * NAV, delta=1.0)

    def test_tolerance_prevents_dust_trades_from_nav_drift(self):
        md = make_market_data(np.full(60, 5000.0), np.full(60, 20.0), start="2020-01-02")
        nav = pd.Series(NAV * np.linspace(1.0, 1.02, 60), index=md.calendar)
        res = run_backtest(_cfg(), md, PortfolioInputs(nav=nav, sizing_basis=nav))
        self.assertEqual(len(_buys(res)), 1)
        self.assertIn("ROUNDING", set(res.daily["undercoverage_cause"]))


class MonetizationEligibilityTests(unittest.TestCase):
    def _stress(self, n=120, calm=5, v=27.0):
        vix = np.full(n, 14.0)
        vix[calm:] = v
        return vix

    def test_holding_period(self):
        for hold in (0, 20):
            md, res = _run(5000.0, self._stress(), _cfg(**{"monetization.minimum_long_holding_period_trading_days": hold}))
            t = res.tranches.dropna(subset=["short_entry_execution_date"])
            self.assertFalse(t.empty)
            for _, r in t.iterrows():
                self.assertGreaterEqual(r["monetization_elapsed_trading_days"], hold)
            if hold:
                self.assertGreater(res.tranches["holding_blocked_days"].sum(), 0)
                self.assertIn("SHORT_SIGNAL_BLOCKED", set(res.events["event"]))

    def test_regime_event_requirement(self):
        vix = np.full(120, 27.0)
        vix[60:] = 31.0  # upward crossing into the 30-35 regime
        cfg = _cfg(**{"monetization.require_new_vix_regime_event_after_entry": True,
                      "monetization.minimum_long_holding_period_trading_days": 0})
        md, res = _run(5000.0, vix, cfg)
        s = _sells(res)
        self.assertFalse(s.empty)
        self.assertGreaterEqual(pd.Timestamp(s["execution_date"].iloc[0]), md.calendar[61])
        self.assertGreater(res.tranches["regime_event_blocked_days"].sum(), 0)
        # without the requirement the long bought at VIX 27 is monetised immediately
        _, res0 = _run(5000.0, vix, cfg.with_updates({"monetization.require_new_vix_regime_event_after_entry": False}))
        self.assertLess(pd.Timestamp(_sells(res0)["execution_date"].iloc[0]), md.calendar[61])

    def test_hurdle_policy_retains_outright_long(self):
        base = {"monetization.premium_recovery_target.mode": "fixed",
                "monetization.minimum_long_holding_period_trading_days": 0}
        _, oo = _run(5000.0, self._stress(), _cfg(**base))
        _, hd = _run(5000.0, self._stress(), _cfg(**base, **{"monetization.recovery_execution_policy":
                                                            "minimum_recovery_hurdle"}))
        so, sh = _sells(oo), _sells(hd)
        self.assertTrue((so["premium_recovery_ratio"] < 1.0).any())  # sold below target at the regime strike
        self.assertTrue(sh.empty or (sh["premium_recovery_ratio"] >= 1.0 - 1e-12).all())
        self.assertLess(len(sh), len(so))
        self.assertGreater(hd.tranches["hurdle_blocked_days"].sum(), 0)
        held = hd.tranches[hd.tranches["short_entry_execution_date"].isna()]
        self.assertFalse(held.empty)

    def test_time_decay_tracking_and_unchanged_inventory_accounting(self):
        cfg = _cfg(**{"monetization.minimum_long_holding_period_trading_days": 0,
                      "monetization.premium_recovery_target.minimum_recovery": 0.0})
        vix = np.full(100, 14.0)
        vix[70:] = 27.0  # late in the life of the first tranches -> low dynamic target
        md, res = _run(5000.0, vix, cfg)
        s = _sells(res)
        self.assertFalse(s.empty)
        for _, r in s.iterrows():
            self.assertLess(r["dynamic_recovery_target"], 1.0)
            self.assertAlmostEqual(r["recovery_vs_target"], r["premium_recovery_ratio"] / r["dynamic_recovery_target"])
            self.assertEqual(r["capped_premium_recovery_ratio"], min(r["premium_recovery_ratio"], 1.0))
        t = res.tranches[res.tranches["position_status"] == "OPEN_PUT_SPREAD"]
        self.assertFalse(t.empty)
        for _, r in t.iterrows():
            exp = r["current_gross_long_strike_notional"] - r["current_gross_short_strike_notional"] * min(
                r["premium_recovery_ratio"], 1.0)
            self.assertAlmostEqual(r["current_effective_strike_notional"], exp, delta=1e-6)
            self.assertNotAlmostEqual(r["premium_recovery_ratio"], r["dynamic_recovery_target"], places=3)


class AccountingAndTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = 260
        vix = np.full(n, 14.0)
        vix[60:140] = np.linspace(20, 40, 80)
        vix[140:] = 22.0
        spot = 5000 * np.exp(np.concatenate([np.zeros(60), np.linspace(0, -0.30, 80), np.full(n - 140, -0.30)]))
        cls.spot, cls.vix = spot, vix
        cls.md, cls.res = _run(spot, vix, _cfg(**{"exit.early_exit_spread_value_ratio": 0.5}))

    def test_nav_and_cash_reconciliation(self):
        d, L = self.res.daily, self.res.ledger
        self.assertLess(d["reconciliation_error"].abs().max(), 1e-3)
        np.testing.assert_allclose(d["hedged_nav"], d["original_nav"] + d["cash"] + d["long_option_value"]
                                   - d["short_option_liability"], rtol=0, atol=1e-6)
        self.assertAlmostEqual(d["cash"].iloc[-1], L["cash_flow_base"].sum() + d["interest"].sum(), delta=1e-3)
        self.assertIn("STRUCTURAL_REPLENISHMENT", set(_buys(self.res)["purchase_category"]))

    def test_no_look_ahead(self):
        k = 120
        spot2, vix2 = self.spot.copy(), self.vix.copy()
        spot2[k + 1:] *= 0.6
        vix2[k + 1:] = 60.0
        _, res2 = _run(spot2, vix2, self.res.config)
        cut = self.md.calendar[k]
        a = self.res.ledger[pd.to_datetime(self.res.ledger["execution_date"]) <= cut].reset_index(drop=True)
        b = res2.ledger[pd.to_datetime(res2.ledger["execution_date"]) <= cut].reset_index(drop=True)
        common = [c for c in a.columns if c in b.columns]
        self.assertGreater(len(common), 30)
        pd.testing.assert_frame_equal(a[common], b[common])
        pd.testing.assert_frame_equal(self.res.daily.loc[:cut], res2.daily.loc[:cut])

    def test_utilization_tracked_and_consistent(self):
        u = self.res.spread_utilization
        self.assertFalse(u.empty)
        t = self.res.tranches.set_index("tranche_id")
        mx = u.groupby("tranche_id")["utilization"].max()
        for tid, v in mx.items():
            self.assertAlmostEqual(t.loc[tid, "max_spread_utilization"], v)
        self.assertTrue((u["utilization"] <= u["mid_spread_value_ratio"] + 1e-12).all())


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from helpers.put_spread_overlay.pricing import SurfacePricingEngine
        n = 300
        vix = np.full(n, 14.0)
        vix[100:220] = np.concatenate([np.linspace(20, 40, 60), np.linspace(40, 26, 60)])
        spot = 5000 * np.exp(np.concatenate([np.zeros(100), np.linspace(0, -.3, 60), np.linspace(-.3, -.2, 60),
                                             np.full(n - 220, -.2)]))
        cls.md = make_market_data(spot, vix, start="2020-01-02")
        cfg = _cfg(**{"exit.early_exit_spread_value_ratio": 0.5})
        cls.pr = SurfacePricingEngine.from_config(cfg.pricing, cls.md, cache_size=n + 1)
        cls.res = run_backtest(cfg, cls.md, flat_portfolio(cls.md), cls.pr)

    def test_counterfactuals_do_not_mutate_state(self):
        from helpers.put_spread_overlay import diagnostics as dg
        r = self.res
        before = (r.daily.copy(), r.ledger.copy(), r.tranches.copy(), r.events.copy())
        obs = dg.recovery_opportunities(r, self.md, self.pr)
        dg.verify_utilization(r, self.md, self.pr, sample=20)
        dg.hold_to_maturity_counterfactual(r, self.md)
        for a, b in zip(before, (r.daily, r.ledger, r.tranches, r.events)):
            pd.testing.assert_frame_equal(a, b)
        self.assertTrue(obs["counterfactual_after_event"].any())
        # trajectories extend past actual monetisation, and executed rows match the engine's ledger
        ex = obs[obs["executed"]]
        self.assertEqual(len(ex), len(_sells(r)))
        np.testing.assert_allclose(ex["optimized_recovery"], ex["actual_recovery"], rtol=1e-9)
        self.assertTrue((obs["valuation_date"] < obs["expiry_date"]).all())

    def test_buckets_and_utilization(self):
        from helpers.put_spread_overlay import diagnostics as dg
        b = dg.calendar_bucket([0, 2, 3, 181, 400])
        self.assertEqual(list(b), ["0-2", "0-2", "3-5", "181+", "181+"])
        self.assertEqual(list(dg.age_bucket([0.0, 0.05, 0.1, 0.999, 1.0])),
                         ["0-10%", "0-10%", "10-20%", "90-100%", "90-100%"])
        v = dg.verify_utilization(self.res, self.md, self.pr, sample=50)
        self.assertLess(v["max_abs_diff"], 1e-9)
        u = dg.utilization_diagnostics(self.res)
        self.assertEqual(u["executed_exits"], int((self.res.tranches["position_status"] == "CLOSED_EARLY").sum()))
        self.assertGreater(u["executed_exits"], 0)
        rep = dg.replenishment_diagnostics(self.res)
        self.assertIn("early_exit", rep["by_trigger"])
        self.assertIn("short_monetization", rep["by_trigger"])


class LegacyReproducibilityTests(unittest.TestCase):
    """Golden values produced by the V1 engine (commit 7204300) on the same fixture."""

    def test_legacy_config_reproduces_v1(self):
        vix = np.concatenate([np.full(200, 13.0), np.linspace(13, 45, 100), np.full(150, 30.0), np.linspace(30, 12, 100)])
        spot = 4000 * np.concatenate([np.linspace(1, 1.05, 200), np.linspace(1.05, 0.7, 100), np.full(150, 0.7),
                                      np.linspace(0.7, 0.9, 100)])
        cfg = _cfg(legacy=True, **{"execution.allow_fractional_contracts": False,
                                   "exit.early_exit_spread_value_ratio": 0.4,
                                   "monetization.target_premium_recovery": 0.6})
        md = make_market_data(spot, vix, start="2019-01-02")
        res = run_backtest(cfg, md, flat_portfolio(md))
        self.assertEqual(dict(res.ledger["action"].value_counts()),
                         {"BUY_LONG_PUT": 12, "EXPIRY_SETTLEMENT": 6, "SELL_SHORT_PUT": 4, "CLOSE_SPREAD": 4})
        self.assertAlmostEqual(res.daily["cash"].iloc[-1], 1267271.9006121454, delta=1e-4)
        self.assertAlmostEqual(res.daily["hedged_nav"].iloc[-1], 101411374.3129371, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
