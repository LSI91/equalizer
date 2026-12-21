import math
import unittest

from helpers.financing import FinancingState


class FinancingStateTests(unittest.TestCase):
    def make_state(self, **overrides):
        values = {
            "liquid_portfolio_nav": 500_000,
            "gross_cash": 100_000,
            "loan_outstanding": 200_000,
            "collateral_lending_value": 300_000,
            "minimum_coverage_ratio": 1.2,
        }
        values.update(overrides)
        return FinancingState(**values)

    def test_normal_positive_loan_case(self):
        state = self.make_state()

        self.assertEqual(state.collateral_market_value, 500_000)
        self.assertEqual(state.effective_lending_rate, 0.6)
        self.assertEqual(state.borrowing_headroom, 100_000)
        self.assertEqual(state.coverage_ratio, 1.5)
        self.assertEqual(state.market_value_coverage, 2.5)
        self.assertEqual(state.haircut_buffer, 200_000)
        self.assertEqual(state.bank_risk_ratio, 0.5)
        self.assertAlmostEqual(state.ratio_headroom, 0.3)
        self.assertAlmostEqual(state.lending_value_headroom, 60_000)

    def test_zero_loan_has_explicit_unlevered_state(self):
        state = self.make_state(loan_outstanding=0)

        self.assertTrue(state.is_unlevered)
        self.assertIsNone(state.coverage_ratio)
        self.assertIsNone(state.market_value_coverage)
        self.assertEqual(state.borrowing_headroom, 300_000)
        self.assertIsNone(state.ratio_headroom)
        self.assertIsNone(state.lending_value_loss_to_floor)
        self.assertEqual(state.maximum_additional_borrowing, 250_000)
        self.assertTrue(state.stressed_coverage(-1).floor_satisfied)

    def test_numeric_inputs_are_normalized(self):
        state = self.make_state(
            liquid_portfolio_nav="500000",
            gross_cash="100000",
            loan_outstanding="200000",
            collateral_lending_value="300000",
            minimum_coverage_ratio="1.2",
        )

        self.assertEqual(state.loan_outstanding, 200000.0)
        self.assertEqual(state.minimum_coverage_ratio, 1.2)
        self.assertIsInstance(state.loan_outstanding, float)
        self.assertIsInstance(state.minimum_coverage_ratio, float)

    def test_zero_lending_value_has_no_percentage_loss_denominator(self):
        state = self.make_state(collateral_lending_value=0)

        self.assertEqual(state.effective_lending_rate, 0)
        self.assertEqual(state.haircut_buffer, 500_000)
        self.assertEqual(state.bank_risk_ratio, -0.4)
        self.assertIsNone(state.lending_value_loss_to_floor_pct)

    def test_zero_collateral_has_zero_effective_lending_rate(self):
        state = self.make_state(
            liquid_portfolio_nav=0,
            gross_cash=0,
            loan_outstanding=0,
            collateral_lending_value=0,
        )

        self.assertEqual(state.effective_lending_rate, 0)

    def test_coverage_exactly_at_floor(self):
        state = self.make_state(collateral_lending_value=240_000)

        self.assertEqual(state.coverage_ratio, 1.2)
        self.assertEqual(state.ratio_headroom, 0)
        self.assertEqual(state.lending_value_loss_to_floor, 0)
        self.assertEqual(state.lending_value_loss_to_floor_pct, 0)

    def test_coverage_below_floor_has_negative_headroom_and_no_loss_budget(self):
        state = self.make_state(collateral_lending_value=190_000)

        self.assertLess(state.ratio_headroom, 0)
        self.assertLess(state.lending_value_headroom, 0)
        self.assertLess(state.borrowing_headroom, 0)
        self.assertEqual(state.lending_value_loss_to_floor, 0)
        self.assertFalse(state.stressed_coverage(0).floor_satisfied)

    def test_additional_borrowing_capacity_is_floor_constrained(self):
        state = self.make_state()

        self.assertAlmostEqual(state.maximum_additional_borrowing, 50_000)
        self.assertGreaterEqual(state.maximum_additional_borrowing, 0)

    def test_sole_account_bank_statement_calibration(self):
        state = self.make_state(
            liquid_portfolio_nav=490_110.50,
            bank_collateral_market_value=490_110.50,
            collateral_lending_value_before_haircuts=326_200.89,
            collateral_lending_value=322_038.89,
            loan_outstanding=200_733.33,
            approved_credit_limit=250_000,
        )

        self.assertAlmostEqual(state.bank_coverage_ratio, 1.6043, places=4)
        self.assertAlmostEqual(state.reported_haircuts, 4_162.00, places=2)
        self.assertAlmostEqual(state.borrowing_headroom, 121_305.56, places=2)
        self.assertAlmostEqual(state.approved_line_remaining_capacity, 49_266.67, places=2)
        self.assertAlmostEqual(state.max_ead_at_bank_threshold, 292_762.627, places=2)
        self.assertAlmostEqual(state.bank_threshold_headroom, 92_029.297, places=2)
        self.assertAlmostEqual(state.effective_drawable_capacity, 49_266.67, places=2)
        self.assertEqual(state.binding_constraint, "CREDIT LIMIT")

    def test_zero_approved_line_has_no_drawable_capacity(self):
        state = self.make_state(
            loan_outstanding=0,
            collateral_lending_value=191_649.15,
            approved_credit_limit=0,
        )

        self.assertIsNone(state.bank_coverage_ratio)
        self.assertEqual(state.borrowing_headroom, 191_649.15)
        self.assertEqual(state.approved_line_remaining_capacity, 0)
        self.assertEqual(state.effective_drawable_capacity, 0)
        self.assertEqual(state.binding_constraint, "CREDIT LIMIT")

    def test_bank_coverage_can_bind_before_approved_line(self):
        state = self.make_state(
            collateral_lending_value=300_000,
            loan_outstanding=200_000,
            approved_credit_limit=400_000,
        )

        self.assertAlmostEqual(state.bank_threshold_headroom, 72_727.2727, places=3)
        self.assertAlmostEqual(state.approved_line_remaining_capacity, 200_000)
        self.assertAlmostEqual(state.effective_drawable_capacity, 72_727.2727, places=3)
        self.assertEqual(state.binding_constraint, "BANK COVERAGE")

    def test_market_drawdown_reduces_bank_lending_value_and_capacity(self):
        state = self.make_state(
            collateral_lending_value_before_haircuts=300_000,
            collateral_lending_value=300_000,
            approved_credit_limit=400_000,
        )
        stressed = state.stressed_coverage(-0.20)

        self.assertAlmostEqual(stressed.lending_value, 240_000)
        self.assertAlmostEqual(stressed.bank_threshold_headroom, 18_181.8182, places=3)
        self.assertAlmostEqual(stressed.effective_drawable_capacity, 18_181.8182, places=3)

    def test_stress_keeps_portfolio_nav_separate_from_pledged_collateral_value(self):
        state = self.make_state(
            bank_collateral_market_value=400_000,
            collateral_lending_value=240_000,
        )

        stressed = state.stressed_coverage(-0.20)

        self.assertEqual(stressed.state.liquid_portfolio_nav, 400_000)
        self.assertEqual(stressed.market_value, 320_000)
        self.assertEqual(stressed.lending_value, 192_000)

    def test_additional_haircut_reduces_post_haircut_lending_value(self):
        state = self.make_state(
            collateral_lending_value_before_haircuts=300_000,
            collateral_lending_value=290_000,
        )
        stressed = state.stressed_coverage(0, additional_haircut=20_000)

        self.assertEqual(stressed.lending_value, 270_000)
        self.assertEqual(stressed.state.reported_haircuts, 30_000)

    def test_raw_headroom_is_distinct_from_bank_threshold_capacity(self):
        state = self.make_state(
            collateral_lending_value=300_000,
            loan_outstanding=200_000,
        )

        self.assertEqual(state.borrowing_headroom, 100_000)
        self.assertAlmostEqual(state.bank_threshold_headroom, 72_727.2727, places=3)
        self.assertGreater(state.borrowing_headroom, state.bank_threshold_headroom)

    def test_lending_value_loss_to_floor_is_available_in_chf_and_percent(self):
        state = self.make_state()

        self.assertEqual(state.lending_value_loss_to_floor, 60_000)
        self.assertAlmostEqual(state.lending_value_loss_to_floor_pct, 0.2)

    def test_configurable_lending_value_shock(self):
        stressed = self.make_state().stressed_coverage(-0.15)

        self.assertEqual(stressed.market_value, 425_000)
        self.assertEqual(stressed.lending_value, 255_000)
        self.assertEqual(stressed.coverage_ratio, 1.275)
        self.assertEqual(stressed.market_value_coverage, 2.125)
        self.assertEqual(stressed.borrowing_headroom, 55_000)
        self.assertEqual(stressed.haircut_buffer, 170_000)
        self.assertAlmostEqual(stressed.bank_risk_ratio, 55_000 / 170_000)
        self.assertTrue(stressed.floor_satisfied)
        self.assertLess(stressed.coverage_ratio, self.make_state().coverage_ratio)

    def test_documented_bank_risk_ratio_examples(self):
        scenarios = [
            (4_750_000, 3_250_000, 3_000_000, 17),
            (4_200_000, 2_900_000, 3_000_000, -8),
            (3_750_000, 2_600_000, 3_000_000, -35),
            (3_300_000, 2_300_000, 3_000_000, -70),
        ]

        for market_value, lending_value, engagement, expected_percent in scenarios:
            with self.subTest(
                market_value=market_value,
                lending_value=lending_value,
                engagement=engagement,
            ):
                state = self.make_state(
                    liquid_portfolio_nav=market_value,
                    collateral_lending_value=lending_value,
                    loan_outstanding=engagement,
                )
                self.assertEqual(round(state.bank_risk_ratio * 100), expected_percent)

    def test_lending_rate_percentage_is_not_treated_as_chf_lending_value(self):
        state = self.make_state(
            liquid_portfolio_nav=719_208,
            collateral_lending_value=359_604,
            loan_outstanding=400_702,
        )

        self.assertEqual(state.effective_lending_rate, 0.5)
        self.assertEqual(state.collateral_lending_value, 359_604)
        self.assertEqual(state.borrowing_headroom, -41_098)
        self.assertAlmostEqual(state.lending_value_coverage, 359_604 / 400_702)
        self.assertAlmostEqual(state.lending_value_coverage, 0.8974350015722408)

    def test_zero_haircut_buffer_bank_risk_ratio_is_explicit(self):
        positive_bufferless = self.make_state(
            liquid_portfolio_nav=300_000,
            collateral_lending_value=300_000,
            loan_outstanding=200_000,
        )
        exhausted_bufferless = self.make_state(
            liquid_portfolio_nav=300_000,
            collateral_lending_value=300_000,
            loan_outstanding=300_000,
        )

        self.assertEqual(positive_bufferless.bank_risk_ratio, math.inf)
        self.assertIsNone(exhausted_bufferless.bank_risk_ratio)

    def test_invalid_inputs_fail_explicitly(self):
        invalid_states = [
            {"loan_outstanding": -1},
            {"collateral_lending_value": float("nan")},
            {"collateral_lending_value": 500_001},
            {"gross_cash": None},
            {"minimum_coverage_ratio": 0},
            {"minimum_coverage_ratio": float("inf")},
        ]
        for override in invalid_states:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    self.make_state(**override)

        with self.assertRaises(ValueError):
            self.make_state().stressed_coverage(-1.01)

        with self.assertRaises(ValueError):
            self.make_state().stressed_coverage(1e308)

        self.assertTrue(math.isfinite(self.make_state().coverage_ratio))


if __name__ == "__main__":
    unittest.main()