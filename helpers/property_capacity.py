"""Pure property-acquisition capacity calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .financing import FinancingState, StressedCoverage


def _validate_non_negative(name: str, value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative number") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class AcquisitionProposal:
    """Explicit inputs for one property acquisition transaction."""

    property_purchase_price: float
    equity_contribution: float
    acquisition_costs: float
    incremental_portfolio_borrowing: float
    collateral_lending_value_reduction: float
    collateral_market_value_reduction: float = 0.0
    stress_shock: float | None = None
    stress_additional_haircut: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "property_purchase_price",
            "equity_contribution",
            "acquisition_costs",
            "incremental_portfolio_borrowing",
            "collateral_lending_value_reduction",
            "collateral_market_value_reduction",
            "stress_additional_haircut",
        ):
            object.__setattr__(self, name, _validate_non_negative(name, getattr(self, name)))

        if self.equity_contribution > self.property_purchase_price:
            raise ValueError("equity_contribution cannot exceed property_purchase_price")


@dataclass(frozen=True)
class AcquisitionCapacityResult:
    """Mechanical post-acquisition liquidity and financing results."""

    total_cash_requirement: float
    cash_after_outflow: float
    post_acquisition_gross_cash: float
    post_acquisition_liquid_nav: float
    post_acquisition_loan: float
    post_acquisition_lending_value: float
    post_acquisition_bank_collateral_market_value: float | None
    post_acquisition_cash_pct_liquid_nav: float | None
    post_financing_state: FinancingState | None
    cash_feasible_before_borrowing: bool
    cash_feasible_after_borrowing: bool
    financing_floor_feasible: bool | None
    stress_floor_feasible: bool | None
    stressed_coverage: StressedCoverage | None
    liquid_nav_change: float
    loan_change: float


def evaluate_acquisition(
    current_state: FinancingState,
    proposal: AcquisitionProposal,
) -> AcquisitionCapacityResult:
    """Evaluate one acquisition against the current liquid financing state."""
    if proposal.incremental_portfolio_borrowing > (
        proposal.equity_contribution + proposal.acquisition_costs
    ):
        raise ValueError(
            "incremental_portfolio_borrowing cannot exceed total_cash_requirement"
        )
    if proposal.collateral_lending_value_reduction > current_state.collateral_lending_value:
        raise ValueError(
            "collateral_lending_value_reduction cannot exceed current collateral lending value"
        )
    if (
        proposal.collateral_market_value_reduction
        > current_state.collateral_market_value
    ):
        raise ValueError(
            "collateral_market_value_reduction cannot exceed current collateral market value"
        )

    if proposal.stress_shock is not None:
        current_state.stressed_coverage(
            proposal.stress_shock,
            additional_haircut=proposal.stress_additional_haircut,
        )

    total_cash_requirement = proposal.equity_contribution + proposal.acquisition_costs
    cash_after_outflow = current_state.gross_cash - total_cash_requirement
    post_cash = cash_after_outflow + proposal.incremental_portfolio_borrowing
    post_nav = current_state.liquid_portfolio_nav - total_cash_requirement + proposal.incremental_portfolio_borrowing
    post_loan = current_state.loan_outstanding + proposal.incremental_portfolio_borrowing
    post_lending_value = (
        current_state.collateral_lending_value
        - proposal.collateral_lending_value_reduction
    )
    post_bank_market_value = None
    if current_state.bank_collateral_market_value is not None:
        post_bank_market_value = max(
            0.0,
            current_state.bank_collateral_market_value
            - proposal.collateral_market_value_reduction,
        )
    post_lending_value_before_haircuts = None
    if current_state.collateral_lending_value_before_haircuts is not None:
        post_lending_value_before_haircuts = max(
            post_lending_value,
            current_state.collateral_lending_value_before_haircuts
            - proposal.collateral_lending_value_reduction,
        )
    cash_feasible_before = cash_after_outflow >= 0
    cash_feasible_after = post_cash >= 0
    post_state = None
    if cash_feasible_after and post_nav >= 0:
        post_state = FinancingState(
            liquid_portfolio_nav=post_nav,
            gross_cash=post_cash,
            loan_outstanding=post_loan,
            collateral_lending_value=post_lending_value,
            minimum_coverage_ratio=current_state.minimum_coverage_ratio,
            approved_credit_limit=current_state.approved_credit_limit,
            bank_minimum_coverage_ratio=current_state.bank_minimum_coverage_ratio,
            collateral_lending_value_before_haircuts=post_lending_value_before_haircuts,
            bank_collateral_market_value=post_bank_market_value,
        )

    financing_floor_feasible = None
    stress_floor_feasible = None
    stressed_coverage = None
    cash_pct = None
    if post_state is not None:
        financing_floor_feasible = (
            post_state.is_unlevered
            or post_state.coverage_ratio >= post_state.minimum_coverage_ratio
        )
        if post_state.liquid_portfolio_nav > 0:
            cash_pct = post_state.gross_cash / post_state.liquid_portfolio_nav
        if proposal.stress_shock is not None:
            stressed_coverage = post_state.stressed_coverage(
                proposal.stress_shock,
                additional_haircut=proposal.stress_additional_haircut,
            )
            stress_floor_feasible = stressed_coverage.floor_satisfied

    return AcquisitionCapacityResult(
        total_cash_requirement=total_cash_requirement,
        cash_after_outflow=cash_after_outflow,
        post_acquisition_gross_cash=post_cash,
        post_acquisition_liquid_nav=post_nav,
        post_acquisition_loan=post_loan,
        post_acquisition_lending_value=post_lending_value,
        post_acquisition_bank_collateral_market_value=post_bank_market_value,
        post_acquisition_cash_pct_liquid_nav=cash_pct,
        post_financing_state=post_state,
        cash_feasible_before_borrowing=cash_feasible_before,
        cash_feasible_after_borrowing=cash_feasible_after,
        financing_floor_feasible=financing_floor_feasible,
        stress_floor_feasible=stress_floor_feasible,
        stressed_coverage=stressed_coverage,
        liquid_nav_change=post_nav - current_state.liquid_portfolio_nav,
        loan_change=post_loan - current_state.loan_outstanding,
    )