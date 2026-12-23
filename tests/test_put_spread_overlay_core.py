"""Unit tests: dynamic put spread overlay (config, pricing, notional, positions, cache)."""

import datetime as dt
import os
import shutil
import tempfile
import unittest

import numpy as np
import pandas as pd

from helpers.put_spread_overlay import bloomberg as bbg
from helpers.put_spread_overlay import config as C
from helpers.put_spread_overlay import market_data as mdm
from helpers.put_spread_overlay import notional as N
from helpers.put_spread_overlay import positions as ps
from helpers.put_spread_overlay import vol_surface as vs
from helpers.put_spread_overlay.pricing import SurfacePricingEngine, TransactionCostModel
from tests.overlay_fixtures import make_market_data


class ConfigValidationTests(unittest.TestCase):
    def test_default_config_is_valid_and_disabled(self):
        cfg = C.StrategyConfig()
        self.assertEqual(cfg.validate(), [])
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.accumulation.long_put_moneyness, 0.90)
        self.assertEqual([r.min_vix for r in cfg.monetization.regimes], [25.0, 30.0, 35.0])

    def _errors(self, **updates):
        return C.StrategyConfig().with_updates(updates).validate()

    def test_invalid_parameters_are_reported_not_corrected(self):
        cases = {
            "accumulation.long_put_moneyness": [0.0, 1.0, 1.2],
            "accumulation.maturity_months": [0, 13],
            "accumulation.max_entry_vix": [25.0, 26.0],
            "monetization.short_quantity_ratio": [0.5],
            "monetization.minimum_allowed_strike_discount": [0.05],
            "exit.early_exit_spread_value_ratio": [0.0, 1.1],
            "accumulation.sizing_basis": ["unknown"],
            "risk_limits.maximum_gross_long_coverage": [0.0, -1.0],
            "execution.execution_lag_trading_days": [0],
        }
        for path, values in cases.items():
            for v in values:
                with self.subTest(path=path, value=v):
                    errs = self._errors(**{path: v})
                    self.assertTrue(errs, f"{path}={v} should be invalid")
                    self.assertEqual(C.get_path(C.StrategyConfig().with_updates({path: v}), path), v)

    def test_min_coverage_above_max(self):
        self.assertTrue(self._errors(**{"accumulation.minimum_effective_coverage": 0.6}))

    def test_regime_rules(self):
        R = C.Regime
        bad = {
            "non increasing vix": [R(25, 0.15), R(25, 0.175)],
            "negative vix": [R(-1, 0.15)],
            "discount below 10%": [R(25, 0.05)],
            "discount 100%": [R(25, 1.0)],
            "decreasing discounts": [R(25, 0.20), R(30, 0.15)],
        }
        for name, regimes in bad.items():
            with self.subTest(name):
                cfg = C.StrategyConfig()
                cfg.monetization.regimes = regimes
                self.assertTrue(cfg.validate())

    def test_validated_raises(self):
        with self.assertRaises(C.ConfigValidationError):
            C.StrategyConfig().with_updates({"accumulation.maturity_months": 24}).validated()

    def test_round_trip_and_unknown_keys(self):
        cfg = C.StrategyConfig().with_updates({"accumulation.maturity_months": 9})
        self.assertEqual(C.StrategyConfig.from_dict(cfg.to_dict()).to_dict(), cfg.to_dict())
        d = cfg.to_dict()
        d["strategy"]["accumulation"]["bogus"] = 1
        with self.assertRaises(Exception):
            C.StrategyConfig.from_dict(d)

    def test_named_config_persistence(self):
        tmp = tempfile.mkdtemp()
        try:
            cfg = C.StrategyConfig().with_updates({"accumulation.long_put_moneyness": 0.85})
            C.save_named_config(cfg, "my test", tmp)
            self.assertIn("my test", C.list_named_configs(tmp))
            self.assertEqual(C.load_named_config("my test", tmp).accumulation.long_put_moneyness, 0.85)
            C.delete_named_config("my test", tmp)
            self.assertNotIn("my test", C.list_named_configs(tmp))
        finally:
            shutil.rmtree(tmp)


class Black76Tests(unittest.TestCase):
    def test_known_value_and_parity(self):
        F, K, DF, sig, tau = 100.0, 95.0, np.exp(-0.05 * 0.5), 0.2, 0.5
        p = float(vs.black76_put(F, K, DF, sig, tau))
        self.assertAlmostEqual(p, 3.27039, places=4)  # hand-computed Black-76 value
        from scipy.stats import norm
        d1 = (np.log(F / K) + 0.5 * sig ** 2 * tau) / (sig * np.sqrt(tau))
        call = DF * (F * norm.cdf(d1) - K * norm.cdf(d1 - sig * np.sqrt(tau)))
        self.assertAlmostEqual(call - p, DF * (F - K), places=10)

    def test_bounds_and_monotonicity(self):
        K = np.linspace(50, 150, 41)
        p = vs.black76_put(100.0, K, 0.98, 0.25, 1.0)
        self.assertTrue(np.all(p >= np.maximum(0.98 * (K - 100.0), 0) - 1e-12))
        self.assertTrue(np.all(p <= 0.98 * K + 1e-12))
        self.assertTrue(np.all(np.diff(p) > 0))
        self.assertTrue(np.all(np.diff(p, 2) >= -1e-10))


class PchipTests(unittest.TestCase):
    def test_matches_scipy_and_nan_outside(self):
        from scipy.interpolate import PchipInterpolator
        x = np.array([-0.6, -0.3, -0.1, 0.0, 0.1, 0.2])
        y = np.array([0.2, 0.12, 0.06, 0.04, 0.035, 0.034])
        xq = np.linspace(-0.6, 0.2, 57)
        np.testing.assert_allclose(vs.Pchip(x, y)(xq), PchipInterpolator(x, y)(xq), atol=1e-14)
        self.assertTrue(np.isnan(vs.Pchip(x, y)(np.array([0.3]))[0]))


class SurfacePricingTests(unittest.TestCase):
    def setUp(self):
        self.md = make_market_data(np.full(30, 5000.0), 15.0)
        self.eng = SurfacePricingEngine(self.md)
        self.d0 = self.md.calendar[0]
        self.exp = self.d0 + pd.DateOffset(months=6)

    def test_statuses_by_domain(self):
        q = self.eng.quote_puts(self.d0, [4500.0, 3000.0, 2300.0, 1000.0], self.exp)
        self.assertIn(q.status[0], vs.RELIABLE_FOR_OPTIMIZATION)
        self.assertIn(q.status[1], vs.RELIABLE_FOR_OPTIMIZATION)
        self.assertEqual(q.status[2], vs.CONTROLLED_EXTRAPOLATION)  # 46% < 50% grid floor, within 5% band
        self.assertEqual(q.status[3], vs.INVALID)  # uncontrolled extrapolation refused
        self.assertTrue(np.isnan(q.mid[3]) or q.status[3] == vs.INVALID)

    def test_deep_itm_controlled_only_when_intrinsic_dominated(self):
        q = self.eng.quote_puts(self.d0, [9000.0], self.exp)  # 180% moneyness, low vol: ~intrinsic
        self.assertEqual(q.status[0], vs.CONTROLLED_EXTRAPOLATION)
        self.assertGreater(q.mid[0], 3900.0)
        md = make_market_data(np.full(5, 5000.0), 90.0)  # very high vol: time value material
        eng = SurfacePricingEngine(md)
        q = eng.quote_puts(md.calendar[0], [8000.0], md.calendar[0] + pd.DateOffset(months=18))
        self.assertEqual(q.status[0], vs.INVALID)

    def test_interpolated_vol_reproduces_input_smile(self):
        # synthetic smile: vol(m) = atm + 0.4 (1 - m) on spot moneyness with zero carry
        tau_days = 180
        exp = self.d0 + pd.Timedelta(days=tau_days)
        q = self.eng.quote_puts(self.d0, [4500.0], exp)
        self.assertAlmostEqual(q.vol[0], 0.15 + 0.4 * 0.1, places=3)

    def test_fixed_absolute_strike_after_spot_move(self):
        md = make_market_data(np.r_[np.full(5, 5000.0), np.full(5, 4500.0)], 15.0)
        eng = SurfacePricingEngine(md)
        exp = md.calendar[0] + pd.DateOffset(months=6)
        q0 = eng.quote_puts(md.calendar[0], [4500.0], exp)
        q1 = eng.quote_puts(md.calendar[-1], [4500.0], exp)
        self.assertGreater(q1.mid[0], q0.mid[0] * 1.5)  # ATM after the drop, not re-struck at 90%
        self.assertAlmostEqual(q1.vol[0], 0.15, places=3)

    def test_transaction_costs(self):
        tc = TransactionCostModel.from_config(C.ExecutionConfig())
        self.assertGreater(tc.ask(10.0), 10.0)
        self.assertLess(tc.bid(10.0), 10.0)
        rc = TransactionCostModel.from_config(C.ExecutionConfig(cost_mode="research"))
        self.assertEqual(rc.ask(10.0), 10.0)
        self.assertEqual(rc.bid(10.0), 10.0)


class EffectiveNotionalTests(unittest.TestCase):
    def test_mandatory_table(self):
        nav = 100_000_000
        long_n = 15_000_000.0
        short_n = long_n * (1 - 0.15)
        self.assertAlmostEqual(short_n, 12_750_000.0)
        expected = {0.0: 15_000_000, 0.25: 11_812_500, 0.5: 8_625_000, 0.75: 5_437_500, 1.0: 2_250_000,
                    1.5: 2_250_000}
        for rec, eff in expected.items():
            with self.subTest(recovery=rec):
                self.assertAlmostEqual(N.effective_notional(long_n, short_n, rec), eff, places=6)
        self.assertAlmostEqual(N.effective_notional(long_n, 0.0, None) / nav, 0.15)

    def test_strike_notional_and_contracts(self):
        self.assertAlmostEqual(N.strike_notional(10, 100, 5400, fx=0.9), 4_860_000.0)
        q = N.contracts_for_notional(4_860_000.0, 5400, 100, 0.9)
        self.assertAlmostEqual(q, 10.0)
        self.assertEqual(N.contracts_for_notional(4_859_000.0, 5400, 100, 0.9, fractional=False), 9.0)

    def test_accumulation_sequence(self):
        nav, eff, purchases = 100e6, 0.0, []
        for _ in range(7):
            t = N.accumulation_target(nav, eff, 0.15, 0.50, 6)
            purchases.append(t.target_purchase)
            eff += t.target_purchase
        np.testing.assert_allclose(purchases, [15e6] + [50e6 / 6] * 4 + [50e6 - 15e6 - 4 * 50e6 / 6, 0.0])
        self.assertAlmostEqual(eff, 50e6)

    def test_select_regime(self):
        regs = C.StrategyConfig().monetization.regimes
        self.assertEqual(N.select_regime(24.99, regs), (None, None))
        self.assertEqual(N.select_regime(25.0, regs)[0], 0)
        self.assertEqual(N.select_regime(32.0, regs)[0], 1)
        self.assertEqual(N.select_regime(50.0, regs)[0], 2)
        self.assertEqual(N.select_regime(float("nan"), regs), (None, None))


class WorkedExampleTests(unittest.TestCase):
    def test_mandatory_worked_example(self):
        long_k, all_in = 5400.0, 100.0
        max_k = long_k * (1 - 0.175)
        self.assertAlmostEqual(max_k, 4455.0)
        strikes = [4455, 4320, 4185, 4104, 4050]
        prem = [175, 141, 115, 102, 94]
        opt = N.optimize_short_strike(max_k, strikes, prem, [vs.INTERPOLATED] * 5, all_in)
        self.assertTrue(opt.ok and opt.optimized)
        self.assertEqual(opt.strike, 4104)
        self.assertAlmostEqual(1 - opt.strike / long_k, 0.24)
        self.assertAlmostEqual(opt.recovery_ratio, 1.02)
        self.assertEqual(N.capped_recovery(opt.recovery_ratio), 1.0)
        self.assertAlmostEqual(opt.net_premium - all_in, 2.0)
        self.assertAlmostEqual(long_k - opt.strike, 1296.0)
        # via the tranche model (1 unit, multiplier 1)
        tr = _open_tranche(long_k, all_in, mult=1.0)
        tr.open_short(date="d1", strike=opt.strike, quantity=1.0, premium=102.0, mid=102.0, cost_usd=0.0, fx=1.0,
                      cash_base=102.0, vix=32.0, regime=1, regime_discount=0.175, net_premium_points=102.0,
                      optimized=True)
        self.assertAlmostEqual(tr.actual_short_strike_discount, 0.24)
        self.assertAlmostEqual(tr.premium_recovery_ratio, 1.02)
        self.assertEqual(tr.capped_premium_recovery_ratio, 1.0)
        self.assertAlmostEqual(tr.maximum_spread_payoff, 1296.0)

    def test_sells_regime_strike_when_target_not_reachable(self):
        opt = N.optimize_short_strike(4455, [4455, 4320], [80, 60], [vs.OBSERVED] * 2, 100.0)
        self.assertEqual(opt.strike, 4455)
        self.assertAlmostEqual(opt.recovery_ratio, 0.8)
        self.assertFalse(opt.optimized)

    def test_invalid_regime_strike_skips_and_never_moves_up(self):
        opt = N.optimize_short_strike(4455, [4455, 4320], [175, 141], [vs.INVALID, vs.OBSERVED], 100.0)
        self.assertFalse(opt.ok)
        self.assertIsNone(opt.strike)
        opt = N.optimize_short_strike(4455, [4500, 4455], [200, 175], [vs.OBSERVED] * 2, 100.0)
        self.assertFalse(opt.ok)

    def test_stops_at_unreliable_pricing(self):
        opt = N.optimize_short_strike(4455, [4455, 4320, 4185, 4104], [175, 141, 115, 102],
                                      [vs.OBSERVED, vs.OBSERVED, vs.CONTROLLED_EXTRAPOLATION, vs.OBSERVED], 100.0)
        self.assertEqual(opt.strike, 4320)

    def test_costs_cannot_push_recovery_below_target(self):
        # gross premium 101 at 4104 but net of costs 99 -> not acceptable
        opt = N.optimize_short_strike(4455, [4455, 4185, 4104], [175, 115, 99], [vs.OBSERVED] * 3, 100.0)
        self.assertEqual(opt.strike, 4185)


def _open_tranche(K=5400.0, prem=100.0, mult=100.0, qty=1.0):
    tr = ps.Tranche("T1", "SPX Index", "d0", mult)
    tr.open_long(date="d0", expiry="d9", strike=K, quantity=qty, premium=prem, mid=prem, cost_usd=0.0, fx=1.0,
                 cash_base=-prem * qty * mult, spot=6000.0, forward=6000.0, vix=14.0, notional_base=K * qty * mult)
    return tr


class TrancheGuardTests(unittest.TestCase):
    def _short(self, tr, **kw):
        args = dict(date="d1", strike=4455.0, quantity=1.0, premium=50.0, mid=50.0, cost_usd=0.0, fx=1.0,
                    cash_base=5000.0, vix=27.0, regime=0, regime_discount=0.15, net_premium_points=50.0,
                    optimized=False)
        args.update(kw)
        tr.open_short(**args)

    def test_duplicate_short(self):
        tr = _open_tranche()
        self._short(tr)
        with self.assertRaises(ps.PositionError):
            self._short(tr)

    def test_short_strike_not_below_long(self):
        with self.assertRaises(ps.PositionError):
            self._short(_open_tranche(), strike=5400.0)

    def test_short_quantity_exceeding_long(self):
        with self.assertRaises(ps.PositionError):
            self._short(_open_tranche(), quantity=1.5)

    def test_no_naked_short(self):
        tr = ps.Tranche("T2", "SPX Index", "d0", 100.0)
        with self.assertRaises(ps.PositionError):
            self._short(tr)

    def test_double_settlement_and_trading_closed(self):
        tr = _open_tranche()
        tr.close(date="d9", state=ps.EXPIRED, reason="maturity", cash_base=0.0)
        self.assertAlmostEqual(tr.realized_pnl, -10_000.0)
        with self.assertRaises(ps.PositionError):
            tr.close(date="d9", state=ps.EXPIRED, reason="maturity", cash_base=0.0)
        with self.assertRaises(ps.PositionError):
            self._short(tr)

    def test_early_close_requires_pending_exit(self):
        tr = _open_tranche()
        self._short(tr)
        with self.assertRaises(ps.PositionError):
            tr.close(date="d5", state=ps.CLOSED_EARLY, reason="x", cash_base=0.0)

    def test_premium_recovery_ratio_uses_all_in_premium(self):
        tr = _open_tranche(prem=100.0)
        tr.long_entry_commission_points = 0.5
        self._short(tr, net_premium_points=80.0)
        self.assertAlmostEqual(tr.premium_recovery_ratio, 80.0 / 100.5)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.cache = mdm.MarketDataCache(os.path.join(self.tmp, "c.db"))
        self.spec = mdm.SeriesSpec("SPX_SPOT", "SPX Index", "PX_LAST", (), "pts", "spot")
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _fetcher(self, fail=False, empty=False, value=1.0):
        def f(sec, fields, a, b, ov):
            self.calls.append((a, b))
            r = bbg.HistResult(sec, fields, ov)
            if fail:
                r.errors.append("simulated failure")
                return r
            if not empty:
                r.data[fields[0]] = {d.date(): value for d in pd.bdate_range(a, b)}
            return r
        return f

    def test_incremental_update_and_reads(self):
        a, b = dt.date(2020, 1, 1), dt.date(2020, 1, 31)
        mdm.update_cache(self.cache, [self.spec], a, b, fetcher=self._fetcher())
        mdm.update_cache(self.cache, [self.spec], a, b, fetcher=self._fetcher())
        self.assertEqual(len(self.calls), 1)  # second call fully served by cache
        mdm.update_cache(self.cache, [self.spec], a, dt.date(2020, 2, 14), fetcher=self._fetcher())
        self.assertEqual(self.calls[-1][0], dt.date(2020, 2, 1))  # only the missing range requested
        self.assertEqual(len(self.cache.read(["SPX_SPOT"], a, dt.date(2020, 2, 14))), 33)

    def test_errors_do_not_write_or_mark_coverage(self):
        a, b = dt.date(2020, 1, 1), dt.date(2020, 1, 31)
        log = mdm.update_cache(self.cache, [self.spec], a, b, fetcher=self._fetcher(fail=True))
        self.assertEqual(log["status"].tolist(), ["ERROR"])
        self.assertEqual(self.cache.missing_ranges("SPX_SPOT", a, b), [(a, b)])

    def test_refresh_does_not_overwrite_with_invalid_or_empty(self):
        a, b = dt.date(2020, 1, 1), dt.date(2020, 1, 31)
        mdm.update_cache(self.cache, [self.spec], a, b, fetcher=self._fetcher(value=1.0))
        mdm.update_cache(self.cache, [self.spec], a, b, refresh=True, fetcher=self._fetcher(fail=True))
        mdm.update_cache(self.cache, [self.spec], a, b, refresh=True, fetcher=self._fetcher(empty=True))
        self.assertTrue((self.cache.read(["SPX_SPOT"], a, b)["SPX_SPOT"] == 1.0).all())
        mdm.update_cache(self.cache, [self.spec], a, b, refresh=True, fetcher=self._fetcher(value=2.0))
        self.assertTrue((self.cache.read(["SPX_SPOT"], a, b)["SPX_SPOT"] == 2.0).all())

    def test_invalidate(self):
        a, b = dt.date(2020, 1, 1), dt.date(2020, 1, 31)
        mdm.update_cache(self.cache, [self.spec], a, b, fetcher=self._fetcher())
        self.cache.invalidate(["SPX_SPOT"])
        self.assertTrue(self.cache.read(["SPX_SPOT"], a, b).empty)
        self.assertEqual(self.cache.missing_ranges("SPX_SPOT", a, b), [(a, b)])


class AsOfAlignmentTests(unittest.TestCase):
    def test_uses_only_past_observations_with_staleness(self):
        cal = pd.bdate_range("2020-01-01", periods=8)
        obs = pd.Series([1.0, 2.0], index=[cal[1], cal[6]])
        v, age = mdm._asof(obs, cal, max_stale=2)
        self.assertTrue(np.isnan(v.iloc[0]))  # no backward fill from the future
        self.assertEqual(v.iloc[1], 1.0)
        self.assertEqual(v.iloc[3], 1.0)
        self.assertEqual(age.iloc[3], 2)
        self.assertTrue(np.isnan(v.iloc[4]))  # stale beyond limit
        self.assertTrue(np.isnan(v.iloc[5]))  # never filled from cal[6]
        self.assertEqual(v.iloc[6], 2.0)

    def test_implausible_forward_curve_rejected_as_a_day(self):
        idx = pd.bdate_range("2022-05-09", periods=4)
        spot = pd.Series(4000.0, index=idx)
        carry = pd.Series([0.01, 0.64, 0.01, 0.08], index=idx)  # day 2: corrupt print; day 4: stressed but plausible
        fwd = pd.DataFrame({t: spot * np.exp(carry * t / 365.0) for t in (30, 180, 360)})
        bad = mdm._implausible_forward_dates(fwd, spot, 0.12)
        self.assertEqual(list(bad), [idx[1]])
        self.assertEqual(len(mdm._implausible_forward_dates(fwd, spot, None)), 0)
        # short-tenor carry alone never triggers rejection
        fwd2 = fwd.copy()
        fwd2.loc[idx[0], 30] = 4000.0 * np.exp(0.5 * 30 / 365.0)
        self.assertEqual(list(mdm._implausible_forward_dates(fwd2, spot, 0.12)), [idx[1]])


if __name__ == "__main__":
    unittest.main()
