
"""
core/simplex.py

Educational implementation of the simplex algorithm.

Development stage 1:
- Maximisation problems
- Less-than-or-equal constraints
- Non-negative right-hand sides
- Non-negative decision variables
- Slack variables
- Dantzig's rule and Bland's rule
- Complete iteration history

The algorithm is independent of Streamlit, Plotly
and SciPy.
"""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal

import numpy as np

from core.models import (
    Constraint,
    LPProblem,
    LPSolution,
    SimplexStep,
    SimplexResult,
    SolutionStatus,
    VariableType,
    StepType
)

from core.validation import require_valid_problem


# ============================================================
# CONFIGURATION
# ============================================================

PivotRule = Literal["dantzig", "bland"]

DEFAULT_TOLERANCE = 1e-9

DEFAULT_MAX_ITERATIONS = 1000


@dataclass(frozen=True)
class SimplexOptions:
    """Configuration of the simplex algorithm."""

    tolerance: float = DEFAULT_TOLERANCE

    max_iterations: int = DEFAULT_MAX_ITERATIONS

    pivot_rule: PivotRule = "dantzig"

    prevent_cycling: bool = True

    def __post_init__(self):

        if (
            not isfinite(self.tolerance)
            or self.tolerance <= 0
        ):
            raise ValueError(
                "Tolerance must be finite and positive."
            )

        if (
            type(self.max_iterations) is not int
            or self.max_iterations < 0
        ):
            raise ValueError(
                "Maximum iterations must be "
                "a non-negative integer."
            )

        if self.pivot_rule not in ("dantzig", "bland"):
            raise ValueError("Unknown pivot rule.")


DEFAULT_SIMPLEX_OPTIONS = SimplexOptions()


# ============================================================
# INTERNAL TABLEAU MODEL
# ============================================================

@dataclass
class SimplexTableau:
    """Mutable working representation of a simplex tableau.

    The final row contains the objective function.
    The final column contains the right-hand side.

    Basis indices refer to variable columns,
    excluding the RHS column.
    """

    matrix: np.ndarray
    column_names: tuple[str, ...]
    basis: list[int]
    n_decision_variables: int
    artificial_columns: tuple[int, ...] = ()
    phase: Literal[1,2] = 2
    objective_multiplier: float = 1.0
    variable_types: tuple[VariableType, ...] = ()

    @property
    def n_constraints(self) -> int:

        return self.matrix.shape[0] - 1

    @property
    def n_variables(self) -> int:

        return self.matrix.shape[1] - 1

    @property
    def objective_row(self) -> np.ndarray:

        return self.matrix[-1, :-1]

    @property
    def rhs(self) -> np.ndarray:

        return self.matrix[:-1, -1]

    @property
    def objective_value(self) -> float:

        return float(self.matrix[-1, -1])

    @property
    def basic_variables(self) -> tuple[str, ...]:

        return tuple(
            self.column_names[index]
            for index in self.basis
        )


# ============================================================
# SUPPORTED PROBLEMS
# ============================================================

class UnsupportedSimplexProblemError(ValueError):
    """Raised when a valid LP requires a later simplex stage."""


def get_unsupported_reasons(
    problem: LPProblem,
) -> tuple[str, ...]:
    """Return reasons why stage 1 cannot solve the problem."""

    require_valid_problem(problem)

    reasons = []

    if problem.sense != "max":

        reasons.append(
            "Stage 1 supports maximisation problems only."
        )

    for index, constraint in enumerate(
        problem.constraints
    ):

        name = constraint.name or f"C{index + 1}"

        if constraint.sense != "<=":

            reasons.append(
                f"{name}: only <= constraints are supported."
            )

        if constraint.rhs < 0:

            reasons.append(
                f"{name}: the right-hand side "
                "must be non-negative."
            )

    return tuple(reasons)


def is_supported_problem(
    problem: LPProblem,
) -> bool:
    """Check whether the problem is supported in stage 1."""

    return not get_unsupported_reasons(problem)


def require_supported_problem(
    problem: LPProblem,
) -> None:
    """Reject valid but currently unsupported LP problems."""

    reasons = get_unsupported_reasons(problem)

    if reasons:

        raise UnsupportedSimplexProblemError(
            "\n".join(reasons)
        )


# ============================================================
# VARIABLE NAMES
# ============================================================

def create_slack_names(
    problem: LPProblem,
) -> tuple[str, ...]:
    """Generate unique slack variable names."""

    used_names = set(problem.variables)

    names = []

    index = 1

    while len(names) < problem.n_constraints:

        candidate = f"s{index}"

        if candidate not in used_names:

            names.append(candidate)

            used_names.add(candidate)

        index += 1

    return tuple(names)

# ============================================================
# PROBLEM NORMALISATION
# ============================================================

def normalise_constraint(
    constraint: Constraint,
) -> Constraint:
    """Ensure that the right-hand side is non-negative."""

    if constraint.rhs >= 0:
        return constraint

    reversed_senses = {
        "<=": ">=",
        ">=": "<=",
        "=": "=",
    }

    return replace(
        constraint,
        coefficients=tuple(
            -value
            for value in constraint.coefficients
        ),
        sense=reversed_senses[constraint.sense],
        rhs=-constraint.rhs,
    )


def normalise_problem(
    problem: LPProblem,
) -> LPProblem:
    """Return an equivalent LP with non-negative RHS values."""

    require_valid_problem(problem)

    return replace(
        problem,
        constraints=tuple(
            normalise_constraint(constraint)
            for constraint in problem.constraints
        ),
    )


def requires_phase_one(
    problem: LPProblem,
) -> bool:
    """Check whether artificial variables are required."""

    normalised = normalise_problem(problem)

    return any(
        constraint.sense in (">=", "=")
        for constraint in normalised.constraints
    )

# ============================================================
# INITIAL TABLEAU
# ============================================================

def create_initial_tableau(
    problem: LPProblem,
) -> SimplexTableau:
    """Construct the initial slack-basis tableau."""

    require_supported_problem(problem)

    n = problem.n_variables

    m = problem.n_constraints

    # n decision variables
    # m slack variables
    # 1 RHS column
    # m constraint rows
    # 1 objective row

    matrix = np.zeros(
        (m + 1, n + m + 1),
        dtype=float,
    )

    for index, constraint in enumerate(
        problem.constraints
    ):

        matrix[index, :n] = (
            constraint.coefficients
        )

        matrix[index, n + index] = 1.0

        matrix[index, -1] = constraint.rhs

    # Z - c1*x1 - ... - cn*xn = 0

    matrix[-1, :n] = -np.asarray(
        problem.objective,
        dtype=float,
    )

    column_names = (
        problem.variables
        + create_slack_names(problem)
    )

    basis = list(
        range(n, n + m)
    )

    return SimplexTableau(
        matrix=matrix,
        column_names=column_names,
        basis=basis,
        n_decision_variables=n,
        variable_types=(
            (VariableType.DECISION,) * problem.n_variables
            + (VariableType.SLACK,) * problem.n_constraints
        ),
    )


# ============================================================
# GENERAL STANDARD FORM
# ============================================================

def _next_variable_name(
    prefix: str,
    used_names: set[str],
) -> str:
    """Generate a unique auxiliary variable name."""

    index = 1

    while f"{prefix}{index}" in used_names:
        index += 1

    name = f"{prefix}{index}"

    used_names.add(name)

    return name


def set_tableau_objective(
    tableau: SimplexTableau,
    costs: tuple[float, ...],
) -> None:
    """Install an objective in canonical tableau form.

    The supplied costs represent a maximisation
    objective. Basic variable coefficients are
    eliminated from the objective row.
    """

    if len(costs) != tableau.n_variables:
        raise ValueError(
            "One objective coefficient is required "
            "per tableau variable."
        )

    objective_row = np.zeros(
        tableau.n_variables + 1,
        dtype=float,
    )

    objective_row[:-1] = -np.asarray(
        costs,
        dtype=float,
    )

    with np.errstate(
        over="raise",
        invalid="raise",
    ):

        for row, column in enumerate(tableau.basis):

            coefficient = objective_row[column]

            objective_row -= (
                coefficient * tableau.matrix[row, :]
            )

    if not np.all(np.isfinite(objective_row)):
        raise FloatingPointError(
            "Non-finite objective row encountered."
        )

    objective_row[tableau.basis] = 0.0

    tableau.matrix[-1, :] = objective_row


def restore_original_objective(
    tableau: SimplexTableau,
    problem: LPProblem,
) -> None:
    """Restore the original LP objective for Phase II."""

    multiplier = (
        1.0 if problem.sense == "max" else -1.0
    )

    costs = tuple(
        multiplier * coefficient
        for coefficient in problem.objective
    )

    costs += (0.0,) * (
        tableau.n_variables
        - tableau.n_decision_variables
    )

    set_tableau_objective(
        tableau,
        costs,
    )

    tableau.phase = 2

    tableau.objective_multiplier = multiplier


def create_standard_tableau(
    problem: LPProblem,
) -> SimplexTableau:
    """Construct a tableau for a general LP problem.

    Column order:
        1. Original decision variables
        2. Slack and surplus variables
        3. Artificial variables
        4. RHS

    If artificial variables are required, install
    the Phase I objective. Otherwise, install the
    original objective directly.
    """

    problem = normalise_problem(problem)

    n = problem.n_variables
    m = problem.n_constraints

    names = list(problem.variables)

    variable_types = [
        VariableType.DECISION
    ] * n

    used_names = set(names)

    auxiliary_columns: dict[int, int] = {}

    artificial_columns: dict[int, int] = {}

    # --------------------------------------------------------
    # 1. Slack and surplus columns
    # --------------------------------------------------------

    for row, constraint in enumerate(
        problem.constraints
    ):

        if constraint.sense in ("<=", ">="):

            auxiliary_columns[row] = len(names)

            names.append(
                _next_variable_name(
                    "s",
                    used_names,
                )
            )

            variable_types.append(
                VariableType.SLACK
                if constraint.sense == "<="
                else VariableType.SURPLUS
            )

    # --------------------------------------------------------
    # 2. Artificial columns
    # --------------------------------------------------------

    for row, constraint in enumerate(
        problem.constraints
    ):

        if constraint.sense in (">=", "="):

            artificial_columns[row] = len(names)

            names.append(
                _next_variable_name(
                    "a",
                    used_names,
                )
            )

            variable_types.append(
                VariableType.ARTIFICIAL
            )

    # --------------------------------------------------------
    # 3. Construct the constraint rows
    # --------------------------------------------------------

    matrix = np.zeros(
        (m + 1, len(names) + 1),
        dtype=float,
    )

    basis = []

    for row, constraint in enumerate(
        problem.constraints
    ):

        matrix[row, :n] = constraint.coefficients

        matrix[row, -1] = constraint.rhs

        if constraint.sense == "<=":

            column = auxiliary_columns[row]

            matrix[row, column] = 1.0

            basis.append(column)

        elif constraint.sense == ">=":

            surplus = auxiliary_columns[row]

            artificial = artificial_columns[row]

            matrix[row, surplus] = -1.0

            matrix[row, artificial] = 1.0

            basis.append(artificial)

        else:

            artificial = artificial_columns[row]

            matrix[row, artificial] = 1.0

            basis.append(artificial)

    tableau = SimplexTableau(
        matrix=matrix,
        column_names=tuple(names),
        basis=basis,
        n_decision_variables=n,
        artificial_columns=tuple(
            artificial_columns.values()
        ),
        variable_types=tuple(variable_types),
    )

    # --------------------------------------------------------
    # 4. Install the appropriate objective
    # --------------------------------------------------------

    if tableau.artificial_columns:

        costs = [0.0] * tableau.n_variables

        for column in tableau.artificial_columns:

            costs[column] = -1.0

        set_tableau_objective(
            tableau,
            tuple(costs),
        )

        tableau.phase = 1

        # Display W = sum of artificial variables,
        # although the internal objective is -W.

        tableau.objective_multiplier = -1.0

    else:

        restore_original_objective(
            tableau,
            problem,
        )

    return tableau


def calculate_artificial_sum(
    tableau: SimplexTableau,
) -> float:
    """Return the sum of all artificial variable values."""

    values = extract_full_solution(tableau)

    return float(
        sum(
            values[column]
            for column in tableau.artificial_columns
        )
    )


# ============================================================
# SOLUTION EXTRACTION
# ============================================================

def extract_full_solution(
    tableau: SimplexTableau,
) -> tuple[float, ...]:
    """Extract decision and slack variable values."""

    values = np.zeros(
        tableau.n_variables,
        dtype=float,
    )

    for row, column in enumerate(
        tableau.basis
    ):

        values[column] = tableau.matrix[row, -1]

    return tuple(
        float(value)
        for value in values
    )


def extract_decision_solution(
    tableau: SimplexTableau,
) -> tuple[float, ...]:
    """Extract the original decision variables only."""

    values = extract_full_solution(tableau)

    return values[
        :tableau.n_decision_variables
    ]


def calculate_reduced_costs(
    tableau: SimplexTableau,
) -> tuple[float, ...]:
    """Return reduced costs using the Cj - Zj convention."""

    return tuple(
        float(-value)
        for value in tableau.objective_row
    )


# ============================================================
# ENTERING VARIABLE
# ============================================================

def select_entering_variable(
    tableau: SimplexTableau,
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> int | None:
    """Select an improving non-basic variable.

    Dantzig:
        Most negative objective-row coefficient.

    Bland:
        Lowest-index eligible variable.

    Returns None when no improving column exists.
    """

    objective_row = tableau.objective_row

    basic_columns = set(tableau.basis)

    candidates = [
        index
        for index, coefficient
        in enumerate(objective_row)
        if (
            coefficient < -options.tolerance
            and index not in basic_columns
        )
    ]

    if not candidates:

        return None

    if options.pivot_rule == "bland":

        return min(candidates)

    return min(
        candidates,
        key=lambda index: (
            objective_row[index],
            index,
        ),
    )


# ============================================================
# RATIO TEST
# ============================================================

def calculate_ratios(
    tableau: SimplexTableau,
    entering_column: int,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[float | None, ...]:
    """Calculate RHS / pivot-column coefficient.

    Only strictly positive coefficients above
    the numerical tolerance are eligible.

    None indicates an ineligible constraint row.
    """

    if not 0 <= entering_column < tableau.n_variables:

        raise IndexError(
            "Invalid entering variable column."
        )

    ratios = []

    for row in range(tableau.n_constraints):

        coefficient = tableau.matrix[
            row,
            entering_column,
        ]

        rhs = tableau.matrix[row, -1]

        if coefficient <= tolerance:

            ratios.append(None)

            continue

        if rhs < -tolerance:

            raise FloatingPointError(
                "The current basis is not feasible."
            )

        # Correct small negative RHS values caused
        # by floating-point arithmetic.

        rhs = max(0.0, float(rhs))

        ratio = rhs / float(coefficient)

        if not isfinite(ratio):

            raise FloatingPointError(
                "Non-finite ratio encountered."
            )

        ratios.append(ratio)

    return tuple(ratios)


# ============================================================
# LEAVING VARIABLE
# ============================================================

def select_leaving_variable(
    tableau: SimplexTableau,
    ratios: tuple[float | None, ...],
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> int | None:
    """Select the leaving row using the minimum ratio test."""

    if len(ratios) != tableau.n_constraints:

        raise ValueError(
            "One ratio is required per constraint row."
        )

    candidates = [
        (row, ratio)
        for row, ratio in enumerate(ratios)
        if ratio is not None
    ]

    if not candidates:

        return None

    minimum_ratio = min(
        ratio
        for _, ratio in candidates
    )

    # Exact ties are used here to avoid choosing
    # a larger ratio that could violate feasibility.

    tied_rows = [
        row
        for row, ratio in candidates
        if ratio == minimum_ratio
    ]

    if options.pivot_rule == "bland":

        return min(
            tied_rows,
            key=lambda row: tableau.basis[row],
        )

    return min(tied_rows)


# ============================================================
# PIVOT OPERATION
# ============================================================


def perform_pivot(
    tableau: SimplexTableau,
    pivot_row: int,
    pivot_column: int,
    tolerance: float = DEFAULT_TOLERANCE,
    *,
    allow_negative: bool = False,
) -> None:
    """Perform a Gauss-Jordan pivot operation in place.

    Negative pivots are allowed only for zero-RHS
    basis exchanges during the Phase I transition.
    """

    if not 0 <= pivot_row < tableau.n_constraints:
        raise IndexError("Invalid pivot row.")

    if not 0 <= pivot_column < tableau.n_variables:
        raise IndexError("Invalid pivot column.")

    if pivot_column in tableau.basis:
        raise ValueError(
            "Entering variable is already basic."
        )

    pivot_value = tableau.matrix[
        pivot_row,
        pivot_column,
    ]

    if allow_negative:

        if abs(pivot_value) <= tolerance:
            raise ValueError(
                "Pivot element is too small."
            )

        if tableau.phase != 1:
            raise ValueError(
                "Signed pivots are restricted to Phase I."
            )

        if abs(
            tableau.matrix[pivot_row, -1]
        ) > tolerance:

            raise ValueError(
                "A signed basis exchange requires "
                "a zero right-hand side."
            )

    elif pivot_value <= tolerance:

        raise ValueError(
            "Pivot element must be positive "
            "and greater than the tolerance."
        )

    matrix = tableau.matrix.copy()

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
    ):

        matrix[pivot_row, :] /= pivot_value

        for row in range(matrix.shape[0]):

            if row == pivot_row:
                continue

            factor = matrix[row, pivot_column]

            matrix[row, :] -= (
                factor * matrix[pivot_row, :]
            )

    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError(
            "Non-finite tableau values encountered."
        )

    matrix[:, pivot_column] = 0.0

    matrix[pivot_row, pivot_column] = 1.0

    rhs = matrix[:-1, -1]

    if np.any(rhs < -tolerance):
        raise FloatingPointError(
            "Pivot operation produced "
            "an infeasible basis."
        )

    rhs[
        (rhs < 0.0)
        & (rhs >= -tolerance)
    ] = 0.0

    tableau.matrix = matrix

    tableau.basis[pivot_row] = pivot_column


# ============================================================
# DEGENERACY
# ============================================================

def is_degenerate_basis(
    tableau: SimplexTableau,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Check whether a basic variable is zero."""

    rhs = tableau.matrix[:-1, -1]

    return bool(
        np.any(np.abs(rhs) <= tolerance)
    )


def is_degenerate_pivot(
    tableau: SimplexTableau,
    pivot_row: int | None,
    pivot_column: int | None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Check whether a pivot has zero step length."""

    if pivot_row is None or pivot_column is None:
        return False

    pivot_value = tableau.matrix[
        pivot_row,
        pivot_column,
    ]

    if abs(pivot_value) <= tolerance:
        return False

    rhs = tableau.matrix[pivot_row, -1]

    return bool(
        abs(rhs / pivot_value) <= tolerance
    )

# ============================================================
# TABLEAU SNAPSHOTS
# ============================================================

def create_simplex_step(
    tableau: SimplexTableau,
    iteration: int,
    pivot_row: int | None = None,
    pivot_column: int | None = None,
    ratios: tuple[float | None, ...] = (),
    explanation: str = "",
    step_type: StepType | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> SimplexStep:
    """Create an immutable snapshot of the current tableau.

    Pivot information describes the operation that
    will transform this tableau into the next one.
    """

    pivot_value = None

    entering_variable = None

    leaving_variable = None

    if pivot_column is not None:

        entering_variable = (
            tableau.column_names[pivot_column]
        )

    if pivot_row is not None:

        leaving_variable = tableau.column_names[
            tableau.basis[pivot_row]
        ]

    if (
        pivot_row is not None
        and pivot_column is not None
    ):

        pivot_value = float(
            tableau.matrix[pivot_row, pivot_column]
        )


    if step_type is None:

        if (
            pivot_row is not None
            and pivot_column is not None
        ):

            step_type = StepType.PIVOT

        else:

            step_type = StepType.SNAPSHOT


    return SimplexStep(
        iteration=iteration,

        tableau=tuple(
            tuple(float(value) for value in row)
            for row in tableau.matrix
        ),

        column_names=tableau.column_names,

        basis=tuple(tableau.basis),

        solution=extract_decision_solution(tableau),

        objective_value=(
            tableau.objective_multiplier
            * tableau.objective_value
        ),

        phase=tableau.phase,

        pivot_row=pivot_row,

        pivot_column=pivot_column,

        pivot_value=pivot_value,

        entering_variable=entering_variable,

        leaving_variable=leaving_variable,

        ratios=ratios,

        reduced_costs=calculate_reduced_costs(tableau),

        explanation=explanation,

        variable_types=tableau.variable_types,

        step_type=step_type,

        is_degenerate=is_degenerate_basis(
            tableau,
            tolerance,
        ),

        is_degenerate_pivot=is_degenerate_pivot(
            tableau,
            pivot_row,
            pivot_column,
            tolerance,
        ),

    )


# ============================================================
# PHASE I CLEANUP
# ============================================================

def find_artificial_basic_row(
    tableau: SimplexTableau,
) -> int | None:
    """Find a row with an artificial basic variable."""

    artificial = set(tableau.artificial_columns)

    for row, column in enumerate(tableau.basis):

        if column in artificial:
            return row

    return None


def find_replacement_column(
    tableau: SimplexTableau,
    row: int,
    tolerance: float = DEFAULT_TOLERANCE,
) -> int | None:
    """Find a non-artificial replacement basic variable."""

    artificial = set(tableau.artificial_columns)

    basic = set(tableau.basis)

    candidates = [
        column
        for column in range(tableau.n_variables)
        if (
            column not in artificial
            and column not in basic
            and abs(
                tableau.matrix[row, column]
            ) > tolerance
        )
    ]

    if not candidates:
        return None

    return min(candidates)


def remove_constraint_row(
    tableau: SimplexTableau,
    row: int,
) -> None:
    """Remove a redundant constraint row."""

    if not 0 <= row < tableau.n_constraints:
        raise IndexError("Invalid constraint row.")

    tableau.matrix = np.delete(
        tableau.matrix,
        row,
        axis=0,
    )

    tableau.basis.pop(row)


def remove_artificial_columns(
    tableau: SimplexTableau,
) -> None:
    """Remove artificial columns and remap basis indices."""

    artificial = set(tableau.artificial_columns)

    if any(
        column in artificial
        for column in tableau.basis
    ):
        raise ValueError(
            "Artificial variables remain in the basis."
        )

    keep = [
        column
        for column in range(tableau.n_variables)
        if column not in artificial
    ]

    mapping = {
        old: new
        for new, old in enumerate(keep)
    }

    tableau.matrix = tableau.matrix[
        :,
        keep + [tableau.n_variables],
    ]

    tableau.column_names = tuple(
        tableau.column_names[column]
        for column in keep
    )

    tableau.basis = [
        mapping[column]
        for column in tableau.basis
    ]

    if tableau.variable_types:
        tableau.variable_types = tuple(
            tableau.variable_types[column]
            for column in keep
        )

    tableau.artificial_columns = ()

def cleanup_phase_one(
    tableau: SimplexTableau,
    steps: list[SimplexStep],
    iteration: int,
    options: SimplexOptions,
) -> tuple[int, SolutionStatus | None, str]:
    """Remove artificial variables from the basis.

    Cleanup pivots count towards the global
    simplex iteration limit.
    """

    tolerance = options.tolerance

    while True:

        row = find_artificial_basic_row(tableau)

        if row is None:
            break

        rhs = tableau.matrix[row, -1]

        if abs(rhs) > tolerance:

            return (
                iteration,
                SolutionStatus.NUMERICAL_ERROR,
                "A positive artificial basic variable "
                "remains after Phase I.",
            )

        column = find_replacement_column(
            tableau,
            row,
            tolerance,
        )

        leaving = tableau.column_names[
            tableau.basis[row]
        ]

        # ----------------------------------------------------
        # Case 1: redundant row
        # ----------------------------------------------------

        if column is None:

            non_artificial = [
                index
                for index in range(tableau.n_variables)
                if index not in tableau.artificial_columns
            ]

            if any(
                abs(tableau.matrix[row, index])
                > tolerance
                for index in non_artificial
            ):

                return (
                    iteration,
                    SolutionStatus.NUMERICAL_ERROR,
                    "The artificial basic variable "
                    "could not be removed safely.",
                )

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=(
                        f"The row containing {leaving} "
                        "is redundant and will be removed."
                    ),
                    step_type=StepType.REDUNDANT_ROW,
                )
            )

            remove_constraint_row(
                tableau,
                row,
            )

            continue

        # ----------------------------------------------------
        # Case 2: degenerate basis exchange
        # ----------------------------------------------------

        if iteration >= options.max_iterations:

            return (
                iteration,
                SolutionStatus.ITERATION_LIMIT,
                "Iteration limit reached during "
                "Phase I cleanup.",
            )

        entering = tableau.column_names[column]

        step = create_simplex_step(
            tableau,
            iteration=iteration,
            pivot_row=row,
            pivot_column=column,
            explanation=(
                f"{entering} replaces {leaving} "
                "in the basis. This is a zero-RHS "
                "basis exchange during Phase I cleanup."
            ),
            step_type=StepType.CLEANUP_PIVOT,
        )

        try:

            perform_pivot(
                tableau,
                pivot_row=row,
                pivot_column=column,
                tolerance=tolerance,
                allow_negative=True,
            )

        except (FloatingPointError, ValueError) as error:

            return (
                iteration,
                SolutionStatus.NUMERICAL_ERROR,
                str(error),
            )

        steps.append(step)

        iteration += 1

    remove_artificial_columns(tableau)

    return iteration, None, ""


# ============================================================
# EXPLANATIONS
# ============================================================

def create_pivot_explanation(
    tableau: SimplexTableau,
    entering_column: int,
    leaving_row: int,
    ratios: tuple[float | None, ...],
    pivot_rule: PivotRule,
) -> str:
    """Create an educational explanation of a pivot."""

    entering = tableau.column_names[
        entering_column
    ]

    leaving = tableau.column_names[
        tableau.basis[leaving_row]
    ]

    ratio = ratios[leaving_row]

    pivot = tableau.matrix[
        leaving_row,
        entering_column,
    ]

    rule_name = (
        "Dantzig's rule"
        if pivot_rule == "dantzig"
        else "Bland's rule"
    )

    explanation = (
        f"{entering} enters the basis according to "
        f"{rule_name}. "
        f"{leaving} leaves the basis because it "
        f"has the minimum eligible ratio "
        f"({ratio:.6g}). "
        f"The pivot element is {pivot:.6g}."
    )

    if ratio == 0.0:

        explanation += (
            " This is a degenerate pivot: "
            "the objective value does not improve."
        )

    return explanation


# ============================================================
# RESULT CONSTRUCTION
# ============================================================

def _create_result(
    tableau: SimplexTableau,
    steps: list[SimplexStep],
    status: SolutionStatus,
    message: str,
) -> SimplexResult:
    """Construct the final simplex result."""

    if steps:
        steps[-1] = replace(
            steps[-1],
            step_type=STATUS_STEP_TYPES[status],
        )

    if status == SolutionStatus.OPTIMAL:

        solution = LPSolution(
            status=status,
            values=extract_decision_solution(tableau),
            objective_value=(
              tableau.objective_multiplier
              * tableau.objective_value  
            ),
            message=message,
        )

    else:

        solution = LPSolution(
            status=status,
            message=message,
        )

    return SimplexResult(
        solution=solution,
        steps=tuple(steps),
    )



# ============================================================
# REUSABLE SIMPLEX ITERATION LOOP
# ============================================================

STATUS_STEP_TYPES = {
    SolutionStatus.OPTIMAL:
        StepType.OPTIMAL,

    SolutionStatus.INFEASIBLE:
        StepType.INFEASIBLE,

    SolutionStatus.UNBOUNDED:
        StepType.UNBOUNDED,

    SolutionStatus.ITERATION_LIMIT:
        StepType.ITERATION_LIMIT,

    SolutionStatus.NUMERICAL_ERROR:
        StepType.NUMERICAL_ERROR,
}


# ============================================================
# NUMERICAL TABLEAU VALIDATION
# ============================================================

def validate_tableau(
    tableau: SimplexTableau,
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    """Validate structural and numerical tableau invariants.

    Raises FloatingPointError when an invariant is violated.
    """

    matrix = tableau.matrix

    if matrix.ndim != 2:

        raise FloatingPointError(
            "The tableau must be two-dimensional."
        )

    n_rows = len(tableau.basis)

    n_columns = len(tableau.column_names)

    if matrix.shape != (
        n_rows + 1,
        n_columns + 1,
    ):

        raise FloatingPointError(
            "Invalid tableau dimensions."
        )

    if not np.all(np.isfinite(matrix)):

        raise FloatingPointError(
            "The tableau contains non-finite values."
        )

    if len(set(tableau.basis)) != n_rows:

        raise FloatingPointError(
            "Duplicate basic variables detected."
        )

    if any(
        column < 0 or column >= n_columns
        for column in tableau.basis
    ):

        raise FloatingPointError(
            "Invalid basis column index."
        )

    if not (
        0 < tableau.n_decision_variables
        <= n_columns
    ):

        raise FloatingPointError(
            "Invalid number of decision variables."
        )

    if tableau.variable_types:

        if len(tableau.variable_types) != n_columns:

            raise FloatingPointError(
                "Variable metadata does not match "
                "the tableau dimensions."
            )

        expected_artificial = tuple(
            index
            for index, variable_type in enumerate(
                tableau.variable_types
            )
            if variable_type == VariableType.ARTIFICIAL
        )

        if expected_artificial != tableau.artificial_columns:

            raise FloatingPointError(
                "Inconsistent artificial variable metadata."
            )

    if tableau.phase == 2 and tableau.artificial_columns:

        raise FloatingPointError(
            "Artificial variables remain in Phase II."
        )

    if np.any(matrix[:-1, -1] < -tolerance):

        raise FloatingPointError(
            "The tableau contains negative basic values."
        )

    basis = list(tableau.basis)

    if not np.allclose(
        matrix[:-1, basis],
        np.eye(n_rows),
        atol=tolerance,
        rtol=0.0,
    ):

        raise FloatingPointError(
            "The basis is not in canonical form."
        )

    if not np.allclose(
        matrix[-1, basis],
        0.0,
        atol=tolerance,
        rtol=0.0,
    ):

        raise FloatingPointError(
            "Basic variables have non-zero reduced costs."
        )

def run_simplex_iterations(
    tableau: SimplexTableau,
    steps: list[SimplexStep],
    iteration: int,
    options: SimplexOptions,
) -> tuple[SolutionStatus, int, str]:
    """Run primal simplex iterations on an existing tableau.

    Used by both Phase I and Phase II.

    The iteration counter is shared between phases.
    """

    visited_bases: set[tuple[int, ...]] = set()

    active_options = options

    while True:

        try:

            validate_tableau(
                tableau,
                options.tolerance,
            )

        except FloatingPointError as error:

            message = str(error)

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                    step_type=StepType.NUMERICAL_ERROR,
                    tolerance=options.tolerance,
                )
            )

            return (
                SolutionStatus.NUMERICAL_ERROR,
                iteration,
                message,
            )

        # ----------------------------------------------------
        # 1. Cycling prevention
        # ----------------------------------------------------

        signature = tuple(sorted(tableau.basis))

        switched_to_bland = False

        if (
            options.prevent_cycling
            and signature in visited_bases
            and active_options.pivot_rule != "bland"
        ):

            active_options = replace(
                options,
                pivot_rule="bland",
            )

            switched_to_bland = True

        visited_bases.add(signature)

        # ----------------------------------------------------
        # 2. Select entering variable
        # ----------------------------------------------------

        entering = select_entering_variable(
            tableau,
            active_options,
        )

        # ----------------------------------------------------
        # 3. Check optimality
        # ----------------------------------------------------

        if entering is None:

            message = (
                "Phase I auxiliary objective optimised."
                if tableau.phase == 1
                else (
                    "An optimal solution was found. "
                    "No improving reduced costs remain."
                )
            )

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                )
            )

            return (
                SolutionStatus.OPTIMAL,
                iteration,
                message,
            )

        # ----------------------------------------------------
        # 4. Ratio test
        # ----------------------------------------------------

        try:

            ratios = calculate_ratios(
                tableau,
                entering,
                options.tolerance,
            )

        except FloatingPointError as error:

            message = str(error)

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                )
            )

            return (
                SolutionStatus.NUMERICAL_ERROR,
                iteration,
                message,
            )

        leaving = select_leaving_variable(
            tableau,
            ratios,
            active_options,
        )

        # ----------------------------------------------------
        # 5. Check unboundedness
        # ----------------------------------------------------

        if leaving is None:

            entering_name = tableau.column_names[
                entering
            ]

            message = (
                "The objective function is unbounded. "
                f"{entering_name} can increase without "
                "violating the current constraints."
            )

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    pivot_column=entering,
                    ratios=ratios,
                    explanation=message,
                )
            )

            return (
                SolutionStatus.UNBOUNDED,
                iteration,
                message,
            )

        # ----------------------------------------------------
        # 6. Check iteration limit
        # ----------------------------------------------------

        if iteration >= options.max_iterations:

            message = (
                "The maximum number of simplex "
                "iterations was reached."
            )

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                )
            )

            return (
                SolutionStatus.ITERATION_LIMIT,
                iteration,
                message,
            )

        # ----------------------------------------------------
        # 7. Record the next pivot
        # ----------------------------------------------------

        explanation = create_pivot_explanation(
            tableau,
            entering,
            leaving,
            ratios,
            active_options.pivot_rule,
        )

        if switched_to_bland:

            explanation = (
                "A repeated basis was detected. "
                "Switching to Bland's rule to "
                "prevent cycling. "
                + explanation
            )

        step = create_simplex_step(
            tableau,
            iteration=iteration,
            pivot_row=leaving,
            pivot_column=entering,
            ratios=ratios,
            explanation=explanation,
        )

        # ----------------------------------------------------
        # 8. Perform pivot
        # ----------------------------------------------------

        try:

            perform_pivot(
                tableau,
                pivot_row=leaving,
                pivot_column=entering,
                tolerance=options.tolerance,
            )

        except FloatingPointError as error:

            message = str(error)

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                )
            )

            return (
                SolutionStatus.NUMERICAL_ERROR,
                iteration,
                message,
            )

        steps.append(step)

        iteration += 1


# ============================================================
# TWO-PHASE SIMPLEX ALGORITHM
# ============================================================

def solve_simplex(
    problem: LPProblem,
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> SimplexResult:
    """Solve a general LP using the two-phase simplex method.

    Supports:
        - Maximisation and minimisation
        - <=, >= and equality constraints
        - Negative right-hand sides
        - Slack, surplus and artificial variables
        - Infeasible and unbounded problems

    Phase I is skipped whenever an initial feasible
    slack basis is available.
    """

    require_valid_problem(problem)

    steps: list[SimplexStep] = []

    iteration = 0

    try:

        tableau = create_standard_tableau(problem)

    except FloatingPointError as error:

        return SimplexResult(
            solution=LPSolution(
                status=SolutionStatus.NUMERICAL_ERROR,
                message=str(error),
            ),
        )

    # ========================================================
    # PHASE I
    # ========================================================

    if tableau.phase == 1:

        status, iteration, message = (
            run_simplex_iterations(
                tableau,
                steps,
                iteration,
                options,
            )
        )

        # The Phase I maximisation objective is
        # bounded above by zero.

        if status == SolutionStatus.UNBOUNDED:

            message = (
                "The Phase I auxiliary problem was "
                "unexpectedly classified as unbounded."
            )

            steps[-1] = replace(
                steps[-1],
                explanation=message,
            )

            return _create_result(
                tableau,
                steps,
                SolutionStatus.NUMERICAL_ERROR,
                message,
            )

        if status != SolutionStatus.OPTIMAL:

            return _create_result(
                tableau,
                steps,
                status,
                message,
            )

        # ----------------------------------------------------
        # Check feasibility of the original LP
        # ----------------------------------------------------

        artificial_sum = calculate_artificial_sum(
            tableau
        )

        if artificial_sum > options.tolerance:

            message = (
                "No feasible solution exists. "
                "The minimum sum of artificial "
                f"variables is {artificial_sum:.6g}, "
                "which is greater than zero."
            )

            steps[-1] = replace(
                steps[-1],
                explanation=message,
            )

            return _create_result(
                tableau,
                steps,
                SolutionStatus.INFEASIBLE,
                message,
            )

        steps[-1] = replace(
            steps[-1],
            explanation=(
                "Phase I completed successfully. "
                "All artificial variables are zero "
                "within the numerical tolerance. "
                "A feasible basis has been found."
            ),
            step_type=StepType.PHASE_TRANSITION,
        )

        # ----------------------------------------------------
        # Remove artificial variables
        # ----------------------------------------------------

        iteration, cleanup_status, message = (
            cleanup_phase_one(
                tableau,
                steps,
                iteration,
                options,
            )
        )

        if cleanup_status is not None:

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                )
            )

            return _create_result(
                tableau,
                steps,
                cleanup_status,
                message,
            )

        # ----------------------------------------------------
        # Restore the original objective
        # ----------------------------------------------------

        try:

            restore_original_objective(
                tableau,
                problem,
            )

        except FloatingPointError as error:

            message = str(error)

            steps.append(
                create_simplex_step(
                    tableau,
                    iteration=iteration,
                    explanation=message,
                )
            )

            return _create_result(
                tableau,
                steps,
                SolutionStatus.NUMERICAL_ERROR,
                message,
            )

    # ========================================================
    # PHASE II
    # ========================================================

    status, iteration, message = (
        run_simplex_iterations(
            tableau,
            steps,
            iteration,
            options,
        )
    )

    return _create_result(
        tableau,
        steps,
        status,
        message,
    )
