
"""
core/solver.py

Numerical and graphical solution methods for linear
programming problems.

The numerical solver uses scipy.optimize.linprog.
The graphical solver evaluates feasible vertices and
uses the numerical solver to verify the solution status.

This module is independent of Streamlit and Plotly.
"""

from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
from scipy.optimize import linprog

from core.models import (
    LPProblem,
    LPSolution,
    SolutionStatus,
)

from core.validation import require_valid_problem

from core.geometry import (
    Point,
    DEFAULT_TOLERANCE,
    calculate_vertices,
    evaluate_objective,
)


# ============================================================
# CONSTANTS
# ============================================================

OBJECTIVE_TOLERANCE = 1e-9


# ============================================================
# DATA MODELS
# ============================================================

@dataclass(frozen=True)
class VertexEvaluation:
    """Objective evaluation of a feasible vertex."""

    point: Point
    objective_value: float
    is_optimal: bool = False


# ============================================================
# SCIPY STATUS MAPPING
# ============================================================

SCIPY_STATUS_MAP = {
    0: SolutionStatus.OPTIMAL,
    1: SolutionStatus.ITERATION_LIMIT,
    2: SolutionStatus.INFEASIBLE,
    3: SolutionStatus.UNBOUNDED,
    4: SolutionStatus.NUMERICAL_ERROR,
}


# ============================================================
# SCIPY INPUT CONVERSION
# ============================================================

def _prepare_linprog_input(
    problem: LPProblem,
) -> dict:
    """Convert an LPProblem to SciPy linprog arguments."""

    # Objective function

    c = np.asarray(
        problem.objective,
        dtype=float,
    )

    # SciPy minimises by default.

    if problem.sense == "max":
        c = -c

    # Initialise constraint matrices.

    A_ub = []
    b_ub = []

    A_eq = []
    b_eq = []

    for constraint in problem.constraints:

        coefficients = np.asarray(
            constraint.coefficients,
            dtype=float,
        )

        rhs = float(constraint.rhs)

        if constraint.sense == "<=":

            A_ub.append(coefficients)
            b_ub.append(rhs)

        elif constraint.sense == ">=":

            A_ub.append(-coefficients)
            b_ub.append(-rhs)

        elif constraint.sense == "=":

            A_eq.append(coefficients)
            b_eq.append(rhs)

    return {
        "c": c,

        "A_ub": (
            np.asarray(A_ub, dtype=float)
            if A_ub else None
        ),

        "b_ub": (
            np.asarray(b_ub, dtype=float)
            if b_ub else None
        ),

        "A_eq": (
            np.asarray(A_eq, dtype=float)
            if A_eq else None
        ),

        "b_eq": (
            np.asarray(b_eq, dtype=float)
            if b_eq else None
        ),

        "bounds": [
            (0, None)
            for _ in range(problem.n_variables)
        ],
    }


# ============================================================
# GENERAL NUMERICAL SOLVER
# ============================================================

def solve_lp(
    problem: LPProblem,
) -> LPSolution:
    """Solve a general LP problem using SciPy HiGHS.

    Supports maximisation, minimisation and all three
    constraint senses.

    Decision variables are assumed to be non-negative.
    """

    require_valid_problem(problem)

    arguments = _prepare_linprog_input(problem)

    result = linprog(
        **arguments,
        method="highs",
    )

    status = SCIPY_STATUS_MAP.get(
        result.status,
        SolutionStatus.NUMERICAL_ERROR,
    )

    # Non-optimal solution statuses.

    if status != SolutionStatus.OPTIMAL:

        return LPSolution(
            status=status,
            message=str(result.message),
        )

    # Convert NumPy values to native Python floats.
    # Preserve numerical precision.

    values = tuple(
        float(value)
        for value in result.x
    )

    # Evaluate the original objective function.
    # This avoids sign conversion errors.

    objective_value = float(
        np.dot(problem.objective, values)
    )

    return LPSolution(
        status=SolutionStatus.OPTIMAL,
        values=values,
        objective_value=objective_value,
        message="An optimal solution was found.",
    )


# ============================================================
# OBJECTIVE VALUE COMPARISON
# ============================================================

def _objectives_equal(
    value1: float,
    value2: float,
    tolerance: float = OBJECTIVE_TOLERANCE,
) -> bool:
    """Compare objective values within numerical tolerance."""

    return isclose(
        value1,
        value2,
        rel_tol=tolerance,
        abs_tol=tolerance,
    )


def _validate_tolerance(
    tolerance: float,
) -> None:
    """Validate a numerical comparison tolerance."""

    if not isfinite(tolerance) or tolerance < 0:

        raise ValueError(
            "Tolerance must be finite and non-negative."
        )


# ============================================================
# VERTEX EVALUATION
# ============================================================

def evaluate_vertices(
    problem: LPProblem,
    solution: LPSolution | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    objective_tolerance: float = OBJECTIVE_TOLERANCE,
) -> list[VertexEvaluation]:
    """Evaluate the objective at every feasible vertex.

    Optimal vertices are identified using a numerical
    reference solution.

    An existing solution can be supplied to avoid
    solving the same LP problem again.
    """

    require_valid_problem(problem, graphical=True)

    _validate_tolerance(tolerance)
    _validate_tolerance(objective_tolerance)

    if solution is None:
        solution = solve_lp(problem)

    vertices = calculate_vertices(
        problem,
        tolerance=tolerance,
    )

    evaluations = []

    for point in vertices:

        objective_value = evaluate_objective(
            point,
            problem,
        )

        is_optimal = (
            solution.is_optimal
            and solution.objective_value is not None
            and _objectives_equal(
                objective_value,
                solution.objective_value,
                objective_tolerance,
            )
        )

        evaluations.append(
            VertexEvaluation(
                point=point,
                objective_value=objective_value,
                is_optimal=is_optimal,
            )
        )

    return evaluations


# ============================================================
# OPTIMAL VERTICES
# ============================================================

def find_optimal_vertices(
    problem: LPProblem,
    solution: LPSolution | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    objective_tolerance: float = OBJECTIVE_TOLERANCE,
) -> list[Point]:
    """Return all feasible vertices with optimal value."""

    evaluations = evaluate_vertices(
        problem,
        solution=solution,
        tolerance=tolerance,
        objective_tolerance=objective_tolerance,
    )

    return [
        evaluation.point
        for evaluation in evaluations
        if evaluation.is_optimal
    ]


# ============================================================
# GRAPHICAL SOLVER
# ============================================================

def solve_graphical(
    problem: LPProblem,
    tolerance: float = DEFAULT_TOLERANCE,
    objective_tolerance: float = OBJECTIVE_TOLERANCE,
) -> LPSolution:
    """Solve a two-dimensional LP using feasible vertices.

    SciPy is used to establish the global solution status
    and verify the graphical result.

    If several vertices are optimal, one representative
    optimal vertex is returned.
    """

    require_valid_problem(problem, graphical=True)

    _validate_tolerance(tolerance)
    _validate_tolerance(objective_tolerance)

    # Establish the global solution status.

    reference = solve_lp(problem)

    if not reference.is_optimal:
        return reference

    # Evaluate all feasible vertices.

    evaluations = evaluate_vertices(
        problem,
        solution=reference,
        tolerance=tolerance,
        objective_tolerance=objective_tolerance,
    )

    if not evaluations:

        return LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
            message=(
                "The numerical solver found an optimum, "
                "but no feasible vertices were detected."
            ),
        )

    # Select the best vertex.

    if problem.sense == "max":

        best = max(
            evaluations,
            key=lambda item: item.objective_value,
        )

    else:

        best = min(
            evaluations,
            key=lambda item: item.objective_value,
        )

    # Verify the graphical result.

    if (
        reference.objective_value is None
        or not _objectives_equal(
            best.objective_value,
            reference.objective_value,
            objective_tolerance,
        )
    ):

        return LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
            message=(
                "The graphical and numerical solutions "
                "do not agree within numerical tolerance."
            ),
        )

    optimal_count = sum(
        item.is_optimal
        for item in evaluations
    )

    if optimal_count > 1:

        message = (
            f"{optimal_count} optimal vertices found. "
            "One representative optimal vertex "
            "is returned."
        )

    else:

        message = (
            "An optimal vertex was found and verified "
            "by the numerical solver."
        )

    return LPSolution(
        status=SolutionStatus.OPTIMAL,
        values=best.point,
        objective_value=best.objective_value,
        message=message,
    )
