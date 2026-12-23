"""Headless Streamlit tests for the overlay GUI (synthetic fixtures, no Bloomberg)."""

import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from helpers.put_spread_overlay import ui
from helpers.put_spread_overlay.benchmarks import run_benchmarks
from helpers.put_spread_overlay.config import StrategyConfig
from helpers.put_spread_overlay.engine import config_hash, run_backtest
from helpers.put_spread_overlay.market_data import MarketDataCache
from tests.overlay_fixtures import flat_portfolio, make_market_data


def _app():
    from helpers.put_spread_overlay.ui import render_overlay_tab

    render_overlay_tab()


class OverlayUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache = MarketDataCache(os.path.join(cls.tmp.name, "c.db"))
        n = 260
        spot = 4000 * np.exp(np.concatenate([np.linspace(0, 0.08, 180), np.linspace(0.08, -0.25, 80)]))
        vix = np.concatenate([np.full(180, 14.0), np.linspace(14, 38, 80)])
        cls.md = make_market_data(spot, vix, start="2021-01-04")
        cls.pf = flat_portfolio(cls.md)
        cls.cfg = StrategyConfig(enabled=True)
        cls.res = run_backtest(cls.cfg, cls.md, cls.pf)
        cls.bench = run_benchmarks(cls.cfg, cls.md, cls.pf, ["1_unhedged", "2_static_monthly_puts"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _at(self, **state):
        at = AppTest.from_function(_app, default_timeout=60)
        for k, v in state.items():
            at.session_state[k] = v
        return at

    def test_no_portfolio_shows_guidance_and_blocks_run(self):
        with mock.patch.object(ui, "_cache", lambda: self.cache):
            at = self._at().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Pre-trade check" in i.value for i in at.info))
        run = [b for b in at.button if b.label == "Run backtest"][0]
        self.assertTrue(run.disabled)

    def test_invalid_config_reported_not_corrected(self):
        bad = StrategyConfig(enabled=True).with_updates({"accumulation.max_entry_vix": 30.0})
        with mock.patch.object(ui, "_cache", lambda: self.cache):
            at = self._at(pso_cfg=bad).run()
        self.assertFalse(at.exception)
        self.assertTrue(any("strictly below the first monetization" in e.value for e in at.error))
        self.assertEqual(at.session_state["pso_cfg"].accumulation.max_entry_vix, 30.0)

    def test_form_submit_updates_config(self):
        with mock.patch.object(ui, "_cache", lambda: self.cache):
            at = self._at().run()
            at.number_input(key="pso_f0_maxvix").set_value(15.0)
            at.toggle(key="pso_f0_enabled").set_value(True)
            at.button(key="FormSubmitter:pso_f0_form-Apply configuration").click().run()
        self.assertFalse(at.exception)
        cfg = at.session_state["pso_cfg"]
        self.assertEqual(cfg.accumulation.max_entry_vix, 15.0)
        self.assertTrue(cfg.enabled)
        self.assertEqual([r.minimum_strike_discount for r in cfg.monetization.regimes], [0.15, 0.175, 0.20])

    def test_dashboard_renders_results(self):
        out = {"res": self.res, "bench": self.bench, "sizing_msg": "test", "md_diag": {}, "hash": config_hash(self.cfg),
               "pf": self.pf, "md_key": None}
        with mock.patch.object(ui, "_cache", lambda: self.cache):
            at = self._at(pso_cfg=self.cfg, pso_result=out).run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertTrue(any("Synthetic backtest" in w.value for w in at.warning))
        self.assertGreaterEqual(len(at.tabs), 14)  # 7 config tabs + 7 dashboard tabs
        labels = {m.label for m in at.metric}
        self.assertTrue({"CAGR hedged", "Tranches", "Net premium"} <= labels, labels)

    def test_v11_widgets_and_legacy_reset(self):
        with mock.patch.object(ui, "_cache", lambda: self.cache):
            at = self._at(pso_cfg=StrategyConfig(enabled=True)).run()
            at.number_input(key="pso_f0_hold").set_value(5)
            at.number_input(key="pso_f0_rmin").set_value(40.0)
            at.number_input(key="pso_f0_rexp").set_value(2.0)
            at.selectbox(key="pso_f0_pol").set_value("minimum_recovery_hurdle")
            at.checkbox(key="pso_f0_rev").check()
            at.button(key="FormSubmitter:pso_f0_form-Apply configuration").click().run()
            self.assertFalse(at.exception, [e.value for e in at.exception])
            m = at.session_state["pso_cfg"].monetization
            self.assertEqual(m.minimum_long_holding_period_trading_days, 5)
            self.assertAlmostEqual(m.premium_recovery_target.minimum_recovery, 0.40)
            self.assertAlmostEqual(m.premium_recovery_target.decay_exponent, 2.0)
            self.assertEqual(m.recovery_execution_policy, "minimum_recovery_hurdle")
            self.assertTrue(m.require_new_vix_regime_event_after_entry)
            at.button(key="pso_reset_v1").click().run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        self.assertEqual(config_hash(at.session_state["pso_cfg"]), config_hash(StrategyConfig.legacy_v1()))

    def test_run_button_end_to_end_from_cache(self):
        """Populate a temporary cache from fixtures, then run through the GUI (offline, no Bloomberg)."""
        from helpers.put_spread_overlay.market_data import IV_MONEYNESS_LEVELS, IV_TENORS_DAYS, fwd_key, iv_key

        md = self.md
        cache = MarketDataCache(os.path.join(self.tmp.name, "e2e.db"))
        d0, d1 = md.calendar[0].date(), md.calendar[-1].date()

        def put(key, s):
            cache.store(key, d0, d1, {k.date(): float(v) for k, v in s.dropna().items()}, ok=True)

        put("SPX_SPOT", md.spot)
        put("VIX", md.vix)
        put("FX_USDCHF", md.fx)
        for tenor in (0.25, 0.5, 1.0, 2.0):
            put(f"USD_RATE_{tenor:g}Y", pd.Series(2.0, index=md.calendar))
        put("CASH_RATE_CHF", pd.Series(1.0, index=md.calendar))
        for t in IV_TENORS_DAYS:
            put(fwd_key(t), md.forwards[t])
            for lvl in IV_MONEYNESS_LEVELS:
                put(iv_key(t, lvl), md.iv[t][lvl / 100.0] * 100.0)
        cr = pd.Series(0.0, index=md.calendar)
        pt = {"current": {"metrics": {"cumulative_returns": cr}, "positions": None}, "new": {"status": "no_trades"}}
        with mock.patch.object(ui, "_cache", lambda: cache), \
                mock.patch.object(ui, "last_completed_session", lambda: d1):
            at = self._at(pso_cfg=self.cfg, pre_trade_portfolio_data=pt).run()
            at.selectbox(key="pso_ccy").set_value("CHF")
            at.button(key="pso_run").click().run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        out = at.session_state["pso_result"]
        self.assertEqual(out["hash"], config_hash(self.cfg))
        self.assertGreater(len(out["res"].ledger), 0)
        self.assertEqual(len(out["res"].daily), len(md.calendar))
        self.assertIn("2_static_monthly_puts", out["bench"])
        with mock.patch.object(ui, "_cache", lambda: cache), \
                mock.patch.object(ui, "last_completed_session", lambda: d1):
            at.button(key="pso_diag_run").click().run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        obs = at.session_state["pso_diag_obs"]
        self.assertGreater(len(obs), 0)
        self.assertIn("available_recovery", obs.columns)

    def test_csv_upload_source_builds_inputs(self):
        dates = pd.bdate_range("2021-01-04", periods=5)
        src = {"cumulative_returns": pd.Series([0, .01, .02, .01, .03], index=dates), "positions": None,
               "initial_nav": 1e8, "flows": None, "description": "x"}
        pf, msg = ui.build_portfolio_inputs(src["cumulative_returns"], src["initial_nav"], "gross_equity_exposure")
        self.assertIsNone(pf)  # never substituted silently
        self.assertIn("unavailable", msg)


if __name__ == "__main__":
    unittest.main()
