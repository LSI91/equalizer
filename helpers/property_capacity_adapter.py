"""Adapt normalized portfolio rows into the financing domain model."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .financing import FinancingState


FIXED_ADVANCE_PREFIX = "fixed advance"
DEFAULT_MINIMUM_COVERAGE_RATIO = 1.2
DEFAULT_BANK_MINIMUM_COVERAGE_RATIO = 1.10


@dataclass(frozen=True)
class PortfolioFinancingSnapshot:
    """Derived portfolio financing values plus source-quality diagnostics."""

    state: FinancingState | None
    liquid_portfolio_nav: float | None
    gross_cash: float | None
    loan_outstanding: float | None
    missing_fields: tuple[str, ...]
    warnings: tuple[str, ...]


def _missing_columns(positions: pd.DataFrame) -> tuple[str, ...]:
    required = {"Market value in CHF", "Description", "Asset class"}
    identifier_columns = {"Ticker", "ISIN / IBAN"}
    missing = sorted(required.difference(positions.columns))
    if not identifier_columns.intersection(positions.columns):
        missing.append("Ticker or ISIN / IBAN")
    return tuple(missing)


def _fixed_advance_mask(positions: pd.DataFrame) -> pd.Series:
    descriptions = positions["Description"].astype("string").str.strip().str.lower()
    return descriptions.str.startswith(FIXED_ADVANCE_PREFIX, na=False)


def _mortgage_mask(positions: pd.DataFrame) -> pd.Series:
    descriptions = positions["Description"].astype("string").str.strip()
    return descriptions.str.contains(r"mortgage|hypothek", case=False, na=False)


def derive_portfolio_snapshot(
    positions: pd.DataFrame,
    collateral_lending_value: float | None = None,
    minimum_coverage_ratio: float = DEFAULT_MINIMUM_COVERAGE_RATIO,
    approved_credit_limit: float | None = None,
    bank_minimum_coverage_ratio: float = DEFAULT_BANK_MINIMUM_COVERAGE_RATIO,
    collateral_lending_value_before_haircuts: float | None = None,
    bank_collateral_market_value: float | None = None,
    gross_ead: float | None = None,
) -> PortfolioFinancingSnapshot:
    """Derive a financing state from the normalized live portfolio frame.

    Fixed advances are expected to be negative accounting rows. A positive or
    mixed-sign fixed-advance set is ambiguous and is never inferred as debt.
    Lending values and bank EAD remain explicit caller-supplied statement values.
    If gross EAD is omitted, fixed advances are used as a clearly warned proxy.
    """
    if positions is None or not isinstance(positions, pd.DataFrame):
        return PortfolioFinancingSnapshot(
            state=None,
            liquid_portfolio_nav=None,
            gross_cash=None,
            loan_outstanding=None,
            missing_fields=("positions DataFrame",),
            warnings=(),
        )

    missing = _missing_columns(positions)
    if missing:
        return PortfolioFinancingSnapshot(
            state=None,
            liquid_portfolio_nav=None,
            gross_cash=None,
            loan_outstanding=None,
            missing_fields=missing,
            warnings=(),
        )

    identifier_column = "ISIN / IBAN" if "ISIN / IBAN" in positions.columns else "Ticker"
    descriptions = positions["Description"].astype("string").str.strip()
    asset_class = positions["Asset class"].astype("string").str.strip()
    identifiers = positions[identifier_column].astype("string").str.strip()
    treasury_bills = descriptions.str.contains("Treasury Bills", case=False, na=False)
    liquidity_rows = asset_class.str.casefold().eq("liquidity")
    swiss_identifiers = identifiers.str.startswith("CH", na=False)

    classification_ambiguous = descriptions.isna().all() or (
        descriptions.isna() & liquidity_rows & ~swiss_identifiers
    ).any() or (
        asset_class.isna() & swiss_identifiers & ~treasury_bills
    ).any() or (
        identifiers.isna() & liquidity_rows & ~treasury_bills
    ).any()
    if classification_ambiguous:
        return PortfolioFinancingSnapshot(
            state=None,
            liquid_portfolio_nav=None,
            gross_cash=None,
            loan_outstanding=None,
            missing_fields=(),
            warnings=("Portfolio classification fields contain missing rows.",),
        )

    values = pd.to_numeric(positions["Market value in CHF"], errors="coerce")
    if values.isna().any():
        return PortfolioFinancingSnapshot(
            state=None,
            liquid_portfolio_nav=None,
            gross_cash=None,
            loan_outstanding=None,
            missing_fields=(),
            warnings=("Market value in CHF contains missing or non-numeric rows.",),
        )

    loan_mask = _fixed_advance_mask(positions)
    mortgage_mask = _mortgage_mask(positions)
    loan_values = values.loc[loan_mask]
    non_zero_loan_values = loan_values[loan_values != 0]
    if (non_zero_loan_values > 0).any() and (non_zero_loan_values < 0).any():
        return PortfolioFinancingSnapshot(
            state=None,
            liquid_portfolio_nav=None,
            gross_cash=None,
            loan_outstanding=None,
            missing_fields=(),
            warnings=("Fixed Advance rows have mixed accounting signs.",),
        )
    if (non_zero_loan_values > 0).any():
        return PortfolioFinancingSnapshot(
            state=None,
            liquid_portfolio_nav=None,
            gross_cash=None,
            loan_outstanding=None,
            missing_fields=(),
            warnings=("Fixed Advance rows do not use the expected negative accounting sign.",),
        )

    loan_outstanding = float(-non_zero_loan_values.sum())
    non_loan = ~loan_mask & ~mortgage_mask
    liquid_nav = float(values.loc[non_loan].sum())

    cash_mask = (~loan_mask) & (
        (asset_class.str.casefold().eq("liquidity") & identifiers.str.startswith("CH", na=False))
        | descriptions.str.contains("Treasury Bills", case=False, na=False)
    )
    gross_cash = float(values.loc[cash_mask].sum())

    warnings = []
    state = None
    if collateral_lending_value is None:
        warnings.append("Collateral lending value is required as an explicit assumption.")
    else:
        try:
            state = FinancingState(
                liquid_portfolio_nav=liquid_nav,
                gross_cash=gross_cash,
                loan_outstanding=(loan_outstanding if gross_ead is None else gross_ead),
                collateral_lending_value=collateral_lending_value,
                minimum_coverage_ratio=minimum_coverage_ratio,
                approved_credit_limit=approved_credit_limit,
                bank_minimum_coverage_ratio=bank_minimum_coverage_ratio,
                collateral_lending_value_before_haircuts=collateral_lending_value_before_haircuts,
                bank_collateral_market_value=bank_collateral_market_value,
            )
            if gross_ead is None:
                warnings.append(
                    "Gross EAD is not entered; fixed-advance rows are used as an EAD proxy."
                )
        except (TypeError, ValueError) as error:
            warnings.append(str(error))

    return PortfolioFinancingSnapshot(
        state=state,
        liquid_portfolio_nav=liquid_nav,
        gross_cash=gross_cash,
        loan_outstanding=loan_outstanding,
        missing_fields=(),
        warnings=tuple(warnings),
    )