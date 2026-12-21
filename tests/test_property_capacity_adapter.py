import unittest

import pandas as pd

from helpers.property_capacity_adapter import derive_portfolio_snapshot


def portfolio_rows():
    return pd.DataFrame(
        [
            {
                "Ticker": "CH123",
                "Description": "Cash account",
                "Asset class": "Liquidity",
                "Market value in CHF": 100_000,
            },
            {
                "Ticker": "CSPX LN Equity",
                "Description": "Global equity ETF",
                "Asset class": "Equities",
                "Market value in CHF": 300_000,
            },
            {
                "Ticker": "LOAN-1",
                "Description": "Fixed Advance CHF",
                "Asset class": "Liquidity",
                "Market value in CHF": -200_000,
            },
        ]
    )


class PropertyCapacityAdapterTests(unittest.TestCase):
    def test_derives_nav_excluding_fixed_advance(self):
        snapshot = derive_portfolio_snapshot(portfolio_rows(), collateral_lending_value=200_000)

        self.assertEqual(snapshot.liquid_portfolio_nav, 400_000)
        self.assertEqual(snapshot.state.liquid_portfolio_nav, 400_000)

    def test_derives_gross_cash_without_netting_loan(self):
        snapshot = derive_portfolio_snapshot(portfolio_rows(), collateral_lending_value=200_000)

        self.assertEqual(snapshot.gross_cash, 100_000)
        self.assertEqual(snapshot.state.gross_cash, 100_000)

    def test_normalizes_expected_negative_loan_sign(self):
        snapshot = derive_portfolio_snapshot(portfolio_rows(), collateral_lending_value=200_000)

        self.assertEqual(snapshot.loan_outstanding, 200_000)
        self.assertIn("EAD proxy", snapshot.warnings[0])

    def test_statement_gross_ead_overrides_fixed_advance_proxy(self):
        snapshot = derive_portfolio_snapshot(
            portfolio_rows(),
            collateral_lending_value=200_000,
            gross_ead=205_000,
        )

        self.assertEqual(snapshot.loan_outstanding, 200_000)
        self.assertEqual(snapshot.state.loan_outstanding, 205_000)
        self.assertFalse(any("EAD proxy" in warning for warning in snapshot.warnings))

    def test_mortgage_rows_are_excluded_from_lombard_state(self):
        positions = pd.concat(
            [
                portfolio_rows(),
                pd.DataFrame(
                    [
                        {
                            "Ticker": "PROPERTY-1",
                            "Description": "Mortgage collateral",
                            "Asset class": "Real Estate",
                            "Market value in CHF": 900_000,
                        },
                        {
                            "Ticker": "MORTGAGE-1",
                            "Description": "Mortgage loan",
                            "Asset class": "Liability",
                            "Market value in CHF": -800_000,
                        },
                    ]
                ),
            ],
            ignore_index=True,
        )

        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertEqual(snapshot.liquid_portfolio_nav, 400_000)
        self.assertEqual(snapshot.loan_outstanding, 200_000)

    def test_zero_fixed_advance_is_valid_unlevered_state(self):
        positions = portfolio_rows().iloc[:2].copy()
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertEqual(snapshot.loan_outstanding, 0)
        self.assertTrue(snapshot.state.is_unlevered)

    def test_mixed_fixed_advance_signs_are_ambiguous(self):
        positions = pd.concat(
            [portfolio_rows(), portfolio_rows().iloc[[2]].assign(**{"Market value in CHF": 50_000})],
            ignore_index=True,
        )
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNone(snapshot.state)
        self.assertIn("mixed accounting signs", snapshot.warnings[0])

    def test_positive_fixed_advance_sign_is_ambiguous(self):
        positions = portfolio_rows().copy()
        positions.loc[2, "Market value in CHF"] = 200_000
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNone(snapshot.state)
        self.assertIn("expected negative accounting sign", snapshot.warnings[0])

    def test_missing_description_is_unavailable(self):
        positions = portfolio_rows().drop(columns=["Description"])
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNone(snapshot.state)
        self.assertIn("Description", snapshot.missing_fields)

    def test_missing_market_value_is_unavailable(self):
        positions = portfolio_rows().drop(columns=["Market value in CHF"])
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNone(snapshot.state)
        self.assertIn("Market value in CHF", snapshot.missing_fields)

    def test_missing_classification_value_is_unavailable(self):
        positions = portfolio_rows().copy()
        positions["Description"] = None
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNone(snapshot.state)
        self.assertIn("classification", snapshot.warnings[0])

    def test_incomplete_ordinary_security_metadata_is_allowed(self):
        positions = portfolio_rows().copy()
        positions.loc[1, "Asset class"] = None
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNotNone(snapshot.state)
        self.assertEqual(snapshot.liquid_portfolio_nav, 400_000)

    def test_non_numeric_market_value_is_unavailable(self):
        positions = portfolio_rows().copy()
        positions["Market value in CHF"] = positions["Market value in CHF"].astype(object)
        positions.loc[0, "Market value in CHF"] = "unknown"
        snapshot = derive_portfolio_snapshot(positions, collateral_lending_value=200_000)

        self.assertIsNone(snapshot.state)
        self.assertTrue(snapshot.warnings)

    def test_lending_value_is_not_inferred_from_nav(self):
        snapshot = derive_portfolio_snapshot(portfolio_rows())

        self.assertIsNone(snapshot.state)
        self.assertEqual(snapshot.loan_outstanding, 200_000)
        self.assertIn("Collateral lending value", snapshot.warnings[0])

    def test_lending_value_above_market_value_is_rejected(self):
        snapshot = derive_portfolio_snapshot(
            portfolio_rows(), collateral_lending_value=500_000
        )

        self.assertIsNone(snapshot.state)
        self.assertIn("cannot exceed collateral market value", snapshot.warnings[0])

    def test_non_numeric_lending_value_is_reported_as_warning(self):
        snapshot = derive_portfolio_snapshot(
            portfolio_rows(), collateral_lending_value="unknown"
        )

        self.assertIsNone(snapshot.state)
        self.assertIn("finite non-negative number", snapshot.warnings[0])


if __name__ == "__main__":
    unittest.main()