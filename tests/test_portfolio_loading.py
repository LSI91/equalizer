import os
import tempfile
import unittest
from unittest import mock

import pandas as pd

from helpers import PortfolioHelpers as ph

HEADER = [
    "ISIN", "Nom du titre", "Monnaie", "Quantité", "Prix du marché", "Montant",
    "Montant (référence) CHF", "Secteur",
]


def _blank(**values):
    row = {col: None for col in HEADER}
    row.update(values)
    return row


def bank_export_rows(equity_qty, structured_qty):
    return [
        _blank(ISIN="Liquidité"),
        _blank(**{"Nom du titre": "Liquidité"}),
        _blank(**{"Nom du titre": "Cash account - CHF", "Monnaie": "CHF", "Quantité": 1000, "Montant (référence) CHF": 1000}),
        _blank(ISIN="Obligations"),
        _blank(**{"Nom du titre": "Obligations"}),
        _blank(ISIN="US912828XX11", **{"Nom du titre": "UST 2030", "Monnaie": "USD", "Quantité": 5000, "Montant (référence) CHF": 4000}),
        _blank(ISIN="Actions"),
        _blank(**{"Nom du titre": "Actions"}),
        _blank(ISIN="US0378331005", **{"Nom du titre": "Apple Inc.", "Monnaie": "USD", "Quantité": equity_qty, "Prix du marché": 200.0, "Montant (référence) CHF": equity_qty * 160.0, "Secteur": "Technology"}),
        _blank(**{"Nom du titre": "Produit structuré action"}),
        _blank(ISIN="XS3199500367", **{"Nom du titre": "BNP Express Certificate", "Monnaie": "USD", "Quantité": structured_qty, "Prix du marché": 70.0, "Montant (référence) CHF": structured_qty * 0.56}),
        _blank(**{"Nom du titre": "Fonds actions"}),
        _blank(ISIN="US92189F6768", **{"Nom du titre": "VanEck Semiconductor ETF - SMH", "Monnaie": "USD", "Quantité": 10, "Prix du marché": 450.0, "Montant (référence) CHF": 3600}),
        _blank(ISIN="Investissements Alternatifs"),
        _blank(**{"Nom du titre": "Fonds immobilier"}),
        _blank(ISIN="CH0000000001", **{"Nom du titre": "Swiss Property Fund", "Monnaie": "CHF", "Quantité": 50, "Montant (référence) CHF": 5000}),
        _blank(ISIN="TOTAL"),
    ]


class BankPortfolioLoadingTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = self._tmp.name
        pd.DataFrame(bank_export_rows(100, 300_000), columns=HEADER).to_excel(
            os.path.join(self.path, "0044733_03.12.2026.xlsx"), index=False
        )
        pd.DataFrame(bank_export_rows(40, 200_000), columns=HEADER).to_excel(
            os.path.join(self.path, "0924050_03.12.2026.xlsx"), index=False
        )
        # Keep the loader offline and away from uploads/etf/etf_tickers.csv.
        patches = [
            mock.patch.object(ph, "get_full_bbg_tickers_from_isins", side_effect=lambda ids: list(ids)),
            mock.patch.object(ph, "get_fund_type", side_effect=RuntimeError("offline")),
        ]
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_equity_categories_are_kept(self):
        df = ph.read_bank_portfolio_xlsx(os.path.join(self.path, "0044733_03.12.2026.xlsx"))

        self.assertEqual(
            sorted(df["Category"]), ["Actions", "Fonds actions", "Produit structuré action"]
        )
        self.assertEqual(set(df["Asset class"]), {"Equities"})
        self.assertEqual(set(df["Portfolio"]), {"0044733"})
        factors = dict(zip(df["Ticker"], df["Price factor"]))
        self.assertEqual(factors["XS3199500367"], 0.01)
        self.assertEqual(factors["US0378331005"], 1.0)

    def test_single_portfolio_selection(self):
        df = ph.concatenate_portfolio_csvs(path=self.path, portfolios=["0924050_03.12.2026.xlsx"])

        apple = df.set_index("Ticker").loc["US0378331005"]
        self.assertEqual(apple["Qty"], 40)
        self.assertEqual(apple["Portfolio"], "0924050")
        self.assertEqual(len(df), 3)

    def test_combined_selection_sums_positions_but_not_unit_columns(self):
        df = ph.concatenate_portfolio_csvs(path=self.path, portfolios=None).set_index("Ticker")

        self.assertEqual(df.loc["US0378331005", "Qty"], 140)
        self.assertAlmostEqual(df.loc["US0378331005", "Market value in CHF"], 140 * 160.0)
        self.assertEqual(df.loc["US0378331005", "Portfolio"], "0044733, 0924050")
        self.assertEqual(df.loc["XS3199500367", "Qty"], 500_000)
        self.assertEqual(df.loc["XS3199500367", "Price factor"], 0.01)
        self.assertEqual(df.loc["XS3199500367", "Market price"], 70.0)


if __name__ == "__main__":
    unittest.main()
