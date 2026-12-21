"""Pure calculations for portfolio-backed household financing."""

from __future__ import annotations

from dataclasses import dataclass
import math


def _validate_finite_non_negative(name: str, value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite non-negative number") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class StressedCoverage:
    """Financing state after a proportional collateral-market-value shock."""

    shock: float
    state: "FinancingState"
    floor_satisfied: bool

    @property
    def market_value(self) -> float:
        return self.state.collateral_market_value

    @property
    def lending_value(self) -> float:
        return self.state.collateral_lending_value

    @property
    def loan_outstanding(self) -> float:
        return self.state.loan_outstanding

    @property
    def effective_lending_rate(self) -> float | None:
        return self.state.effective_lending_rate

    @property
    def coverage_ratio(self) -> float | None:
        return self.state.lending_value_coverage

    @property
    def lending_value_coverage(self) -> float | None:
        return self.state.lending_value_coverage

    @property
    def market_value_coverage(self) -> float | None:
        return self.state.market_value_coverage

    @property
    def borrowing_headroom(self) -> float:
        return self.state.borrowing_headroom

    @property
    def haircut_buffer(self) -> float:
        return self.state.haircut_buffer

    @property
    def bank_risk_ratio(self) -> float | None:
        return self.state.bank_risk_ratio

    @property
    def bank_coverage_ratio(self) -> float | None:
        return self.state.bank_coverage_ratio

    @property
    def bank_minimum_coverage_ratio(self) -> float:
        return self.state.bank_minimum_coverage_ratio

    @property
    def bank_threshold_headroom(self) -> float:
        return self.state.bank_threshold_headroom

    @property
    def approved_line_remaining_capacity(self) -> float | None:
        return self.state.approved_line_remaining_capacity

    @property
    def effective_drawable_capacity(self) -> float | None:
        return self.state.effective_drawable_capacity

    @property
    def raw_collateral_headroom(self) -> float:
        return self.state.borrowing_headroom

    @property
    def binding_constraint(self) -> str:
        return self.state.binding_constraint


@dataclass(frozen=True)
class FinancingState:
    """Current portfolio-backed financing state.

    ``loan_outstanding`` is a positive economic amount, regardless of how a
    source portfolio export represents the loan's accounting sign.
    """

    liquid_portfolio_nav: float
    gross_cash: float
    loan_outstanding: float
    collateral_lending_value: float
    minimum_coverage_ratio: float
    approved_credit_limit: float | None = None
    bank_minimum_coverage_ratio: float = 1.10
    collateral_lending_value_before_haircuts: float | None = None
    bank_collateral_market_value: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "liquid_portfolio_nav",
            "gross_cash",
            "loan_outstanding",
            "collateral_lending_value",
        ):
            normalized = _validate_finite_non_negative(name, getattr(self, name))
            object.__setattr__(self, name, normalized)

        for name in (
            "approved_credit_limit",
            "collateral_lending_value_before_haircuts",
            "bank_collateral_market_value",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _validate_finite_non_negative(name, value))

        try:
            floor = float(self.minimum_coverage_ratio)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "minimum_coverage_ratio must be a finite positive number"
            ) from error
        if not math.isfinite(floor) or floor <= 0:
            raise ValueError("minimum_coverage_ratio must be a finite positive number")
        object.__setattr__(self, "minimum_coverage_ratio", floor)
        try:
            bank_floor = float(self.bank_minimum_coverage_ratio)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "bank_minimum_coverage_ratio must be a finite positive number"
            ) from error
        if not math.isfinite(bank_floor) or bank_floor <= 0:
            raise ValueError("bank_minimum_coverage_ratio must be a finite positive number")
        object.__setattr__(self, "bank_minimum_coverage_ratio", bank_floor)
        if self.collateral_lending_value > self.collateral_market_value:
            raise ValueError(
                "collateral_lending_value cannot exceed collateral market value"
            )
        if (
            self.collateral_lending_value_before_haircuts is not None
            and self.collateral_lending_value_before_haircuts
            < self.collateral_lending_value
        ):
            raise ValueError(
                "collateral_lending_value_before_haircuts cannot be less than the after-haircuts value"
            )

    @property
    def collateral_market_value(self) -> float:
        """Current market value of pledged liquid collateral."""
        if self.bank_collateral_market_value is not None:
            return self.bank_collateral_market_value
        return self.liquid_portfolio_nav

    @property
    def collateral_market_value_chf(self) -> float:
        return self.collateral_market_value

    @property
    def effective_lending_rate(self) -> float | None:
        """Aggregate lending value as a share of collateral market value."""
        if self.collateral_market_value == 0:
            if self.collateral_lending_value == 0:
                return 0.0
            return None
        return self.collateral_lending_value / self.collateral_market_value

    @property
    def borrowing_headroom(self) -> float:
        """Borrowing headroom in CHF before engagement reaches lending value."""
        return self.collateral_lending_value - self.loan_outstanding

    @property
    def borrowing_headroom_chf(self) -> float:
        return self.borrowing_headroom

    @property
    def is_unlevered(self) -> bool:
        """Whether the portfolio has no portfolio-backed loan outstanding."""
        return self.loan_outstanding == 0

    @property
    def coverage_ratio(self) -> float | None:
        """Collateral lending value divided by loan outstanding.

        ``None`` is the explicit state for an unlevered portfolio; there is no
        meaningful finite coverage ratio when no loan exists.
        """
        if self.loan_outstanding == 0:
            return None
        return self.collateral_lending_value / self.loan_outstanding

    @property
    def lending_value_coverage(self) -> float | None:
        """Collateral lending value divided by loan outstanding."""
        return self.coverage_ratio

    @property
    def market_value_coverage(self) -> float | None:
        """Collateral market value divided by loan outstanding."""
        if self.loan_outstanding == 0:
            return None
        return self.collateral_market_value / self.loan_outstanding

    @property
    def haircut_buffer(self) -> float:
        """Market value cushion absorbed by lending haircuts."""
        return self.collateral_market_value - self.collateral_lending_value

    @property
    def reported_haircuts(self) -> float | None:
        """Reported haircut amount, when the pre-haircut value is available."""
        if self.collateral_lending_value_before_haircuts is None:
            return None
        return (
            self.collateral_lending_value_before_haircuts
            - self.collateral_lending_value
        )

    @property
    def haircut_buffer_chf(self) -> float:
        return self.haircut_buffer

    @property
    def bank_risk_ratio(self) -> float | None:
        """Bank risk ratio based on lending-value and haircut buffers."""
        denominator = self.haircut_buffer
        numerator = self.borrowing_headroom
        if denominator == 0:
            if numerator > 0:
                return math.inf
            if numerator < 0:
                return -math.inf
            return None
        return numerator / denominator

    @property
    def ratio_headroom(self) -> float | None:
        """Coverage ratio above the internal floor, or ``None`` without debt."""
        if self.coverage_ratio is None:
            return None
        return self.coverage_ratio - self.minimum_coverage_ratio

    @property
    def lending_value_headroom(self) -> float:
        """Lending-value headroom above the lending value required by the floor."""
        return self.collateral_lending_value - (
            self.loan_outstanding * self.minimum_coverage_ratio
        )

    @property
    def maximum_additional_borrowing(self) -> float:
        """Additional borrowing capacity while preserving the internal floor."""
        return max(
            0.0,
            self.collateral_lending_value / self.minimum_coverage_ratio
            - self.loan_outstanding,
        )

    @property
    def bank_coverage_ratio(self) -> float | None:
        """Bank coverage based on post-haircut lending value, not market NAV."""
        return self.coverage_ratio

    @property
    def max_ead_at_bank_threshold(self) -> float:
        return self.collateral_lending_value / self.bank_minimum_coverage_ratio

    @property
    def bank_threshold_headroom(self) -> float:
        return max(self.max_ead_at_bank_threshold - self.loan_outstanding, 0.0)

    @property
    def approved_line_remaining_capacity(self) -> float | None:
        if self.approved_credit_limit is None:
            return None
        return max(self.approved_credit_limit - self.loan_outstanding, 0.0)

    @property
    def effective_drawable_capacity(self) -> float | None:
        """Capacity constrained by both the approved line and bank coverage."""
        if self.approved_credit_limit is None:
            return None
        maximum_ead = min(
            self.approved_credit_limit,
            self.max_ead_at_bank_threshold,
        )
        return max(maximum_ead - self.loan_outstanding, 0.0)

    @property
    def binding_constraint(self) -> str:
        if self.approved_credit_limit is None:
            return "UNKNOWN FACILITY"
        if self.approved_credit_limit <= self.max_ead_at_bank_threshold:
            return "CREDIT LIMIT"
        return "BANK COVERAGE"

    @property
    def lending_value_loss_to_floor(self) -> float | None:
        """Lending value that can be lost before reaching the internal floor."""
        if self.loan_outstanding == 0:
            return None
        return max(0.0, self.lending_value_headroom)

    @property
    def lending_value_loss_to_floor_pct(self) -> float | None:
        """Loss-to-floor as a proportion of current lending value."""
        loss = self.lending_value_loss_to_floor
        if loss is None:
            return None
        if self.collateral_lending_value == 0:
            return None
        return loss / self.collateral_lending_value

    def stressed_coverage(
        self,
        shock: float,
        additional_haircut: float = 0.0,
    ) -> StressedCoverage:
        """Return financing metrics after a proportional collateral-value shock.

        A shock of ``-1`` is permitted and produces zero lending value. Shocks
        below ``-1`` are rejected because they would create negative collateral.
        """
        try:
            shock = float(shock)
        except (TypeError, ValueError) as error:
            raise ValueError("shock must be finite and no less than -1") from error
        if not math.isfinite(shock) or shock < -1:
            raise ValueError("shock must be finite and no less than -1")
        additional_haircut = _validate_finite_non_negative(
            "additional_haircut", additional_haircut
        )

        market_value = self.liquid_portfolio_nav * (1 + shock)
        if not math.isfinite(market_value):
            raise ValueError("shock produces a non-finite portfolio market value")
        bank_market_value = self.collateral_market_value * (1 + shock)
        if not math.isfinite(bank_market_value):
            raise ValueError("shock produces a non-finite collateral market value")
        if self.collateral_lending_value_before_haircuts is None:
            lending_value = bank_market_value * (self.effective_lending_rate or 0.0)
            pre_haircut_lending_value = None
            lending_value = max(0.0, lending_value - additional_haircut)
        else:
            pre_haircut_rate = (
                self.collateral_lending_value_before_haircuts
                / self.collateral_market_value
                if self.collateral_market_value
                else 0.0
            )
            haircut_rate = (
                (self.reported_haircuts or 0.0) / self.collateral_market_value
                if self.collateral_market_value
                else 0.0
            )
            pre_haircut_lending_value = bank_market_value * pre_haircut_rate
            lending_value = max(
                0.0,
                pre_haircut_lending_value
                - bank_market_value * haircut_rate
                - additional_haircut,
            )
            pre_haircut_lending_value = max(pre_haircut_lending_value, lending_value)
        stressed_state = FinancingState(
            liquid_portfolio_nav=market_value,
            gross_cash=self.gross_cash,
            loan_outstanding=self.loan_outstanding,
            collateral_lending_value=lending_value,
            minimum_coverage_ratio=self.minimum_coverage_ratio,
            approved_credit_limit=self.approved_credit_limit,
            bank_minimum_coverage_ratio=self.bank_minimum_coverage_ratio,
            collateral_lending_value_before_haircuts=pre_haircut_lending_value,
            bank_collateral_market_value=bank_market_value,
        )
        coverage_ratio = stressed_state.coverage_ratio
        floor_satisfied = (
            True
            if stressed_state.loan_outstanding == 0
            else coverage_ratio >= stressed_state.minimum_coverage_ratio
        )
        return StressedCoverage(
            shock=shock,
            state=stressed_state,
            floor_satisfied=floor_satisfied,
        )