
"""
core/simplex_analysis.py

Post-solution analysis and independent verification
of simplex results.

This module is independent of Streamlit and Plotly.
"""

from dataclasses import dataclass
from math import isclose, isfinite, fsum

import numpy as np

from core.models import (
    AlternativeOptimaStatus,
    LPProblem,
    SimplexResult,
    SolutionStatus,
)

from core.solver import solve_lp

from core.validation import require_valid_problem


DEFAULT_TOLERANCE = 1e-9

DEFAULT_RELATIVE_TOLERANCE = 1e-9


# ============================================================
# DATA MODELS
# ============================================================

@dataclass(frozen=True)
class FeasibilityReport:
    """Numerical feasibility of a decision vector."""

    is_feasible: bool

    max_constraint_violation: float = 0.0

    max_non_negativity_violation: float = 0.0

    violated_constraints: tuple[int, ...] = ()

    message: str = ""


@dataclass(frozen=True)
class AlternativeOptimaReport:
    """Analysis of alternative optimal solutions."""

    status: AlternativeOptimaStatus

    candidate_variables: tuple[str, ...] = ()

    alternative_solution: tuple[float, ...] | None = None

    direction: tuple[float, ...] | None = None

    message: str = ""

    @property
    def has_alternative(self) -> bool:

        return (
            self.status
            == AlternativeOptimaStatus.MULTIPLE
        )


@dataclass(frozen=True)
class VerificationReport:
    """Comparison with an independent reference solver."""

    simplex_status: SolutionStatus

    reference_status: SolutionStatus

    status_matches: bool

    objective_matches: bool | None = None

    feasibility: FeasibilityReport | None = None

    objective_error: float | None = None

    message: str = ""

    @property
    def is_verified(self) -> bool:

        if not self.status_matches:
            return False

        if self.simplex_status == SolutionStatus.OPTIMAL:

            return (
                self.objective_matches is True
                and self.feasibility is not None
                and self.feasibility.is_feasible
            )

        return self.simplex_status in (
            SolutionStatus.INFEASIBLE,
            SolutionStatus.UNBOUNDED,
        )


# ============================================================
# NUMERICAL UTILITIES
# ============================================================

def validate_tolerances(
    tolerance: float,
    relative_tolerance: float,
) -> None:

    for value in (tolerance, relative_tolerance):

        if not isfinite(value) or value < 0:

            raise ValueError(
                "Tolerances must be finite "
                "and non-negative."
            )


def calculate_objective_value(
    problem: LPProblem,
    values: tuple[float, ...],
) -> float:
    """Evaluate the original objective function."""

    if len(values) != problem.n_variables:

        raise ValueError(
            "Incorrect number of decision variables."
        )

    return float(
        fsum(
            coefficient * value
            for coefficient, value in zip(
                problem.objective,
                values,
            )
        )
    )


# ============================================================
# FEASIBILITY ANALYSIS
# ============================================================

def check_solution_feasibility(
    problem: LPProblem,
    values: tuple[float, ...],
    tolerance: float = DEFAULT_TOLERANCE,
    relative_tolerance: float = (
        DEFAULT_RELATIVE_TOLERANCE
    ),
) -> FeasibilityReport:
    """Check feasibility against the original LP."""

    require_valid_problem(problem)

    validate_tolerances(
        tolerance,
        relative_tolerance,
    )

    if len(values) != problem.n_variables:

        raise ValueError(
            "Incorrect number of decision variables."
        )

    if not all(isfinite(value) for value in values):

        return FeasibilityReport(
            is_feasible=False,
            message="Non-finite decision variable values.",
        )

    non_negativity_violation = max(
        (max(0.0, -value) for value in values),
        default=0.0,
    )

    max_violation = 0.0

    violated = []

    for index, constraint in enumerate(
        problem.constraints
    ):

        lhs = fsum(
            coefficient * value
            for coefficient, value in zip(
                constraint.coefficients,
                values,
            )
        )

        rhs = constraint.rhs

        if constraint.sense == "<=":

            violation = max(0.0, lhs - rhs)

        elif constraint.sense == ">=":

            violation = max(0.0, rhs - lhs)

        else:

            violation = abs(lhs - rhs)

        max_violation = max(
            max_violation,
            violation,
        )

        allowed_error = (
            tolerance
            + relative_tolerance
            * max(abs(lhs), abs(rhs))
        )

        if violation > allowed_error:

            violated.append(index)

    feasible = (
        not violated
        and non_negativity_violation <= tolerance
    )

    return FeasibilityReport(
        is_feasible=feasible,
        max_constraint_violation=max_violation,
        max_non_negativity_violation=(
            non_negativity_violation
        ),
        violated_constraints=tuple(violated),
        message=(
            "The solution satisfies all constraints."
            if feasible
            else "The solution violates one or more constraints."
        ),
    )


# ============================================================
# ALTERNATIVE OPTIMA
# ============================================================

def find_zero_reduced_cost_columns(
    result: SimplexResult,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[int, ...]:
    """Find non-basic columns with zero reduced costs."""

    validate_tolerances(tolerance, 0.0)

    step = result.final_step

    if (
        result.status != SolutionStatus.OPTIMAL
        or step is None
        or step.phase != 2
    ):

        return ()

    return tuple(
        column
        for column in step.non_basic_columns
        if abs(
            step.tableau[-1][column]
        ) <= tolerance
    )


def analyse_alternative_optima(
    problem: LPProblem,
    result: SimplexResult,
    tolerance: float = DEFAULT_TOLERANCE,
    relative_tolerance: float = (
        DEFAULT_RELATIVE_TOLERANCE
    ),
) -> AlternativeOptimaReport:
    """Analyse alternative optima using the final tableau.

    A distinct feasible decision vector with an equal
    objective value provides a constructive certificate
    of alternative optimal solutions.

    Degenerate candidates are reported as inconclusive
    rather than incorrectly classified as unique.
    """

    require_valid_problem(problem)

    validate_tolerances(
        tolerance,
        relative_tolerance,
    )

    step = result.final_step

    if (
        result.status != SolutionStatus.OPTIMAL
        or step is None
        or step.phase != 2
        or result.solution.values is None
        or result.solution.objective_value is None
    ):

        return AlternativeOptimaReport(
            status=AlternativeOptimaStatus.NOT_APPLICABLE,
            message="No optimal Phase II solution is available.",
        )

    matrix = np.asarray(
        step.tableau,
        dtype=float,
    )

    n = problem.n_variables

    n_columns = len(step.column_names)

    original = np.asarray(
        result.solution.values,
        dtype=float,
    )

    candidates = find_zero_reduced_cost_columns(
        result,
        tolerance,
    )

    candidate_names = tuple(
        step.column_names[column]
        for column in candidates
    )

    if not candidates:

        return AlternativeOptimaReport(
            status=AlternativeOptimaStatus.UNIQUE,
            message=(
                "No non-basic variable has a "
                "zero reduced cost."
            ),
        )

    # Examine each zero-reduced-cost direction.

    for column in candidates:

        direction = np.zeros(
            n_columns,
            dtype=float,
        )

        direction[column] = 1.0

        for row, basic_column in enumerate(
            step.basis
        ):

            direction[basic_column] = (
                -matrix[row, column]
            )

        decision_direction = direction[:n]

        if not np.any(
            np.abs(decision_direction) > tolerance
        ):

            continue

        ratios = []

        for row in range(len(step.basis)):

            coefficient = matrix[row, column]

            if coefficient > tolerance:

                ratios.append(
                    max(0.0, matrix[row, -1])
                    / coefficient
                )

        # A finite ratio gives an adjacent basis.
        # Without a limiting ratio, investigate a
        # unit step along a possible optimal ray.

        theta = min(ratios) if ratios else 1.0

        if theta <= tolerance:

            continue

        alternative = (
            original
            + theta * decision_direction
        )

        alternative_values = tuple(
            float(value)
            for value in alternative
        )

        if np.allclose(
            alternative,
            original,
            atol=tolerance,
            rtol=relative_tolerance,
        ):

            continue

        feasibility = check_solution_feasibility(
            problem,
            alternative_values,
            tolerance,
            relative_tolerance,
        )

        if not feasibility.is_feasible:

            continue

        objective = calculate_objective_value(
            problem,
            alternative_values,
        )

        if not isclose(
            objective,
            result.solution.objective_value,
            abs_tol=tolerance,
            rel_tol=relative_tolerance,
        ):

            continue

        return AlternativeOptimaReport(
            status=AlternativeOptimaStatus.MULTIPLE,
            candidate_variables=candidate_names,
            alternative_solution=alternative_values,
            direction=tuple(
                float(value)
                for value in decision_direction
            ),
            message=(
                "A distinct feasible solution with "
                "the same objective value was found."
            ),
        )

    return AlternativeOptimaReport(
        status=AlternativeOptimaStatus.INCONCLUSIVE,
        candidate_variables=candidate_names,
        message=(
            "Zero reduced costs were found, but no "
            "distinct optimal decision vector could "
            "be established by a single basis exchange."
        ),
    )


# ============================================================
# INDEPENDENT SCIPY VERIFICATION
# ============================================================

def verify_simplex_result(
    problem: LPProblem,
    result: SimplexResult,
    tolerance: float = DEFAULT_TOLERANCE,
    relative_tolerance: float = (
        DEFAULT_RELATIVE_TOLERANCE
    ),
) -> VerificationReport:
    """Verify a simplex result using SciPy's LP solver."""

    require_valid_problem(problem)

    validate_tolerances(
        tolerance,
        relative_tolerance,
    )

    reference = solve_lp(problem)

    status_matches = (
        result.status == reference.status
    )

    objective_matches = None

    objective_error = None

    feasibility = None

    if (
        result.status == SolutionStatus.OPTIMAL
        and result.solution.values is not None
    ):

        feasibility = check_solution_feasibility(
            problem,
            result.solution.values,
            tolerance,
            relative_tolerance,
        )

    if (
        result.status == SolutionStatus.OPTIMAL
        and reference.status == SolutionStatus.OPTIMAL
        and result.solution.objective_value is not None
        and reference.objective_value is not None
        and result.solution.values is not None
    ):

        actual_objective = calculate_objective_value(
            problem,
            result.solution.values,
        )

        reported_objective = (
            result.solution.objective_value
        )

        objective_error = abs(
            actual_objective
            - reference.objective_value
        )

        objective_matches = (
            isclose(
                actual_objective,
                reference.objective_value,
                abs_tol=tolerance,
                rel_tol=relative_tolerance,
            )
            and isclose(
                actual_objective,
                reported_objective,
                abs_tol=tolerance,
                rel_tol=relative_tolerance,
            )
        )

    report = VerificationReport(
        simplex_status=result.status,
        reference_status=reference.status,
        status_matches=status_matches,
        objective_matches=objective_matches,
        feasibility=feasibility,
        objective_error=objective_error,
    )

    return VerificationReport(
        simplex_status=report.simplex_status,
        reference_status=report.reference_status,
        status_matches=report.status_matches,
        objective_matches=report.objective_matches,
        feasibility=report.feasibility,
        objective_error=report.objective_error,
        message=(
            "The simplex result agrees with SciPy."
            if report.is_verified
            else "The simplex result could not be verified."
        ),
    )
