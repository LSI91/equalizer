import unittest

from helpers.financing import FinancingState
from helpers.property_capacity import AcquisitionProposal, evaluate_acquisition


class PropertyCapacityTests(unittest.TestCase):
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

    def make_proposal(self, **overrides):
        values = {
            "property_purchase_price": 500_000,
            "equity_contribution": 50_000,
            "acquisition_costs": 5_000,
            "incremental_portfolio_borrowing": 0,
            "collateral_lending_value_reduction": 30_000,
        }
        values.update(overrides)
        return AcquisitionProposal(**values)

    def test_all_cash_equity_contribution(self):
        result = evaluate_acquisition(self.make_state(), self.make_proposal())

        self.assertEqual(result.total_cash_requirement, 55_000)
        self.assertEqual(result.post_acquisition_gross_cash, 45_000)
        self.assertEqual(result.post_acquisition_loan, 200_000)
        self.assertTrue(result.cash_feasible_before_borrowing)
        self.assertTrue(result.cash_feasible_after_borrowing)

    def test_partial_incremental_borrowing(self):
        result = evaluate_acquisition(
            self.make_state(),
            self.make_proposal(incremental_portfolio_borrowing=25_000),
        )

        self.assertEqual(result.post_acquisition_gross_cash, 70_000)
        self.assertEqual(result.post_acquisition_loan, 225_000)
        self.assertEqual(result.loan_change, 25_000)

    def test_acquisition_at_current_cash_limit(self):
        result = evaluate_acquisition(
            self.make_state(),
            self.make_proposal(equity_contribution=95_000, acquisition_costs=5_000),
        )

        self.assertEqual(result.post_acquisition_gross_cash, 0)
        self.assertTrue(result.cash_feasible_before_borrowing)
        self.assertIsNotNone(result.post_financing_state)

    def test_negative_cash_is_infeasible(self):
        result = evaluate_acquisition(
            self.make_state(),
            self.make_proposal(equity_contribution=150_000),
        )

        self.assertFalse(result.cash_feasible_before_borrowing)
        self.assertFalse(result.cash_feasible_after_borrowing)
        self.assertIsNone(result.post_financing_state)
        self.assertIsNone(result.financing_floor_feasible)

    def test_collateral_lending_value_reduction(self):
        result = evaluate_acquisition(self.make_state(), self.make_proposal())

        self.assertEqual(result.post_acquisition_lending_value, 270_000)

    def test_coverage_exactly_at_floor(self):
        result = evaluate_acquisition(
            self.make_state(),
            self.make_proposal(
                incremental_portfolio_borrowing=25_000,
                collateral_lending_value_reduction=30_000,
            ),
        )

        self.assertEqual(result.post_financing_state.coverage_ratio, 1.2)
        self.assertTrue(result.financing_floor_feasible)

    def test_coverage_below_floor(self):
        result = evaluate_acquisition(
            self.make_state(),
            self.make_proposal(
                incremental_portfolio_borrowing=25_000,
                collateral_lending_value_reduction=60_000,
            ),
        )

        self.assertFalse(result.financing_floor_feasible)

    def test_stressed_post_acquisition_coverage(self):
        result = evaluate_acquisition(
            self.make_state(), self.make_proposal(stress_shock=-0.15)
        )

        self.assertEqual(result.stressed_coverage.market_value, 378_250)
        self.assertAlmostEqual(result.stressed_coverage.lending_value, 229_500)
        self.assertAlmostEqual(result.stressed_coverage.coverage_ratio, 1.1475)
        self.assertEqual(result.stressed_coverage.market_value_coverage, 1.89125)
        self.assertAlmostEqual(result.stressed_coverage.borrowing_headroom, 29_500)
        self.assertAlmostEqual(result.stressed_coverage.haircut_buffer, 148_750)
        self.assertAlmostEqual(result.stressed_coverage.bank_risk_ratio, 29_500 / 148_750)
        self.assertFalse(result.stress_floor_feasible)

    def test_zero_existing_loan(self):
        result = evaluate_acquisition(
            self.make_state(loan_outstanding=0), self.make_proposal()
        )

        self.assertTrue(result.post_financing_state.is_unlevered)
        self.assertTrue(result.financing_floor_feasible)

    def test_invalid_inputs(self):
        invalid_proposals = [
            {"property_purchase_price": -1},
            {"equity_contribution": 501_000},
            {"acquisition_costs": float("nan")},
        ]
        for override in invalid_proposals:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    self.make_proposal(**override)

        with self.assertRaises(ValueError):
            evaluate_acquisition(
                self.make_state(),
                self.make_proposal(incremental_portfolio_borrowing=56_000),
            )
        with self.assertRaises(ValueError):
            evaluate_acquisition(
                self.make_state(),
                self.make_proposal(collateral_lending_value_reduction=300_001),
            )

    def test_post_loan_invariant(self):
        state = self.make_state()
        borrowing = 25_000
        result = evaluate_acquisition(
            state, self.make_proposal(incremental_portfolio_borrowing=borrowing)
        )

        self.assertEqual(result.post_acquisition_loan, state.loan_outstanding + borrowing)

    def test_property_value_is_not_added_to_liquid_nav(self):
        state = self.make_state()
        result = evaluate_acquisition(state, self.make_proposal())

        self.assertEqual(result.post_acquisition_liquid_nav, 445_000)
        self.assertEqual(result.liquid_nav_change, -55_000)

    def test_cash_percentage_output(self):
        result = evaluate_acquisition(self.make_state(), self.make_proposal())

        self.assertAlmostEqual(result.post_acquisition_cash_pct_liquid_nav, 45_000 / 445_000)

    def test_zero_nav_has_no_cash_percentage(self):
        result = evaluate_acquisition(
            self.make_state(
                liquid_portfolio_nav=55_000,
                gross_cash=55_000,
                loan_outstanding=0,
                collateral_lending_value=0,
            ),
            self.make_proposal(collateral_lending_value_reduction=0),
        )

        self.assertIsNone(result.post_acquisition_cash_pct_liquid_nav)

    def test_borrowing_above_transaction_requirement_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_acquisition(
                self.make_state(),
                self.make_proposal(incremental_portfolio_borrowing=55_001),
            )

    def test_financing_floor_is_none_without_valid_post_state(self):
        result = evaluate_acquisition(
            self.make_state(), self.make_proposal(equity_contribution=150_000)
        )

        self.assertIsNone(result.financing_floor_feasible)

    def test_current_and_post_acquisition_states_remain_separate(self):
        current_state = self.make_state()
        result = evaluate_acquisition(
            current_state,
            self.make_proposal(
                incremental_portfolio_borrowing=25_000,
                collateral_lending_value_reduction=30_000,
                stress_shock=-0.1,
            ),
        )

        self.assertEqual(current_state.collateral_market_value, 500_000)
        self.assertEqual(current_state.collateral_lending_value, 300_000)
        self.assertEqual(current_state.loan_outstanding, 200_000)
        self.assertEqual(current_state.borrowing_headroom, 100_000)

        self.assertEqual(result.post_financing_state.collateral_market_value, 470_000)
        self.assertEqual(result.post_financing_state.collateral_lending_value, 270_000)
        self.assertEqual(result.post_financing_state.loan_outstanding, 225_000)
        self.assertEqual(result.post_financing_state.borrowing_headroom, 45_000)

        self.assertEqual(current_state.stressed_coverage(-0.1).market_value, 450_000)
        self.assertEqual(result.stressed_coverage.market_value, 423_000)

    def test_post_acquisition_recomputes_bank_capacity_from_post_transaction_values(self):
        current_state = self.make_state(
            bank_collateral_market_value=500_000,
            collateral_lending_value_before_haircuts=300_000,
            approved_credit_limit=350_000,
        )
        result = evaluate_acquisition(
            current_state,
            self.make_proposal(
                collateral_market_value_reduction=55_000,
                collateral_lending_value_reduction=33_000,
            ),
        )
        post = result.post_financing_state

        self.assertEqual(result.post_acquisition_bank_collateral_market_value, 445_000)
        self.assertEqual(post.collateral_market_value, 445_000)
        self.assertEqual(post.collateral_lending_value, 267_000)
        self.assertEqual(post.borrowing_headroom, 67_000)
        self.assertEqual(post.approved_line_remaining_capacity, 150_000)
        self.assertAlmostEqual(post.bank_threshold_headroom, 42_727.2727, places=3)
        self.assertAlmostEqual(post.effective_drawable_capacity, 42_727.2727, places=3)

    def test_post_acquisition_stress_applies_additional_haircut(self):
        result = evaluate_acquisition(
            self.make_state(
                collateral_lending_value_before_haircuts=300_000,
                approved_credit_limit=350_000,
            ),
            self.make_proposal(
                stress_shock=-0.10,
                stress_additional_haircut=10_000,
            ),
        )

        self.assertAlmostEqual(result.stressed_coverage.lending_value, 233_000)

    def test_post_acquisition_cannot_remove_more_collateral_than_exists(self):
        with self.assertRaisesRegex(ValueError, "market_value_reduction"):
            evaluate_acquisition(
                self.make_state(),
                self.make_proposal(collateral_market_value_reduction=500_001),
            )


if __name__ == "__main__":
    unittest.main()