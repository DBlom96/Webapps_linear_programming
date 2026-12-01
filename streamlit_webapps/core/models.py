
"""
core/models.py

Central data models for linear programming problems,
solutions and simplex iterations.

This module is independent of Streamlit, NumPy,
SciPy and Plotly.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Literal


# ============================================================
# TYPE DEFINITIONS
# ============================================================

ConstraintSense = Literal["<=", ">=", "="]
ObjectiveSense = Literal["max", "min"]

Vector = tuple[float, ...]
Matrix = tuple[tuple[float, ...], ...]


class SolutionStatus(str, Enum):
    """Possible outcomes of a linear programming algorithm."""

    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    ITERATION_LIMIT = "iteration_limit"
    NUMERICAL_ERROR = "numerical_error"


class VariableType(str, Enum):
    """Mathematical role of a tableau variable."""

    DECISION = "decision"
    SLACK = "slack"
    SURPLUS = "surplus"
    ARTIFICIAL = "artificial"


class StepType(str, Enum):
    """Type of operation associated with a simplex step."""

    PIVOT = "pivot"
    CLEANUP_PIVOT = "cleanup_pivot"
    REDUNDANT_ROW = "redundant_row"
    PHASE_TRANSITION = "phase_transition"
    OPTIMAL = "optimal"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    ITERATION_LIMIT = "iteration_limit"
    NUMERICAL_ERROR = "numerical_error"
    SNAPSHOT = "snapshot"


class AlternativeOptimaStatus(str, Enum):
    """Classification of alternative optimal solutions."""

    NOT_APPLICABLE = "not_applicable"
    UNIQUE = "unique"
    MULTIPLE = "multiple"
    INCONCLUSIVE = "inconclusive"


# ============================================================
# LINEAR PROGRAMMING PROBLEM
# ============================================================

@dataclass(frozen=True)
class Constraint:
    """Representation of a single linear constraint."""

    coefficients: Vector
    sense: ConstraintSense
    rhs: float
    name: str = ""


@dataclass(frozen=True)
class LPProblem:
    """Representation of a linear programming problem.

    All decision variables are assumed to be non-negative.
    """

    objective: Vector
    constraints: tuple[Constraint, ...]
    sense: ObjectiveSense = "max"
    variable_names: tuple[str, ...] = ()
    name: str = ""
    description: str = ""

    @property
    def n_variables(self) -> int:
        """Number of decision variables."""

        return len(self.objective)

    @property
    def n_constraints(self) -> int:
        """Number of constraints."""

        return len(self.constraints)

    @property
    def is_2d(self) -> bool:
        """Whether the problem has exactly two variables."""

        return self.n_variables == 2

    @property
    def variables(self) -> tuple[str, ...]:
        """Return custom or automatically generated names."""

        if self.variable_names:
            return self.variable_names

        return tuple(
            f"x{i + 1}"
            for i in range(self.n_variables)
        )


# ============================================================
# LINEAR PROGRAMMING SOLUTION
# ============================================================

@dataclass(frozen=True)
class LPSolution:
    """Result of solving a linear programming problem."""

    status: SolutionStatus
    values: Vector | None = None
    objective_value: float | None = None
    message: str = ""

    @property
    def is_optimal(self) -> bool:
        """Whether an optimal solution was found."""

        return self.status == SolutionStatus.OPTIMAL


# ============================================================
# SIMPLEX ITERATION
# ============================================================

@dataclass(frozen=True)
class SimplexStep:
    """Snapshot of a single simplex iteration.

    Pivot information refers to the operation leading
    from this tableau to the next tableau.

    Row and column indices are zero-based.
    """

    iteration: int
    tableau: Matrix
    column_names: tuple[str, ...]
    basis: tuple[int, ...]

    solution: Vector
    objective_value: float

    phase: Literal[1, 2] = 2

    pivot_row: int | None = None
    pivot_column: int | None = None
    pivot_value: float | None = None

    entering_variable: str | None = None
    leaving_variable: str | None = None

    ratios: tuple[float | None, ...] = ()
    reduced_costs: Vector = ()

    explanation: str = ""

    variable_types: tuple[VariableType, ...] = ()
    step_type: StepType = StepType.SNAPSHOT
    is_degenerate: bool = False
    is_degenerate_pivot: bool = False

    @property
    def basic_variables(self) -> tuple[str, ...]:
        """Names of the current basic variables."""

        return tuple(
            self.column_names[index]
            for index in self.basis
        )

    
    @property
    def non_basic_columns(self) -> tuple[int, ...]:
        """Return the indices of all non-basic variables."""

        basic = set(self.basis)

        return tuple(
            column
            for column in range(len(self.column_names))
            if column not in basic
        )

    @property
    def artificial_variables(self) -> tuple[str, ...]:
        """Return the names of all artificial variables."""

        return tuple(
            name
            for name, variable_type in zip(
                self.column_names,
                self.variable_types,
            )
            if variable_type == VariableType.ARTIFICIAL
        )

    @property
    def has_pivot(self) -> bool:
        """Check whether this step describes a pivot."""

        return (
            self.pivot_row is not None
            and self.pivot_column is not None
        )

    @property
    def is_phase_transition(self) -> bool:
        """Check whether this step marks a phase transition."""

        return self.step_type == StepType.PHASE_TRANSITION



# ============================================================
# SIMPLEX RESULT
# ============================================================

@dataclass(frozen=True)
class SimplexResult:
    """Complete result of the simplex algorithm."""

    solution: LPSolution
    steps: tuple[SimplexStep, ...] = ()

    @property
    def n_iterations(self) -> int:
        """Number of recorded pivot iterations."""

        return sum(
            step.pivot_row is not None
            and step.pivot_column is not None
            for step in self.steps
        )

    @property
    def final_step(self) -> SimplexStep | None:
        """Return the final recorded simplex step."""

        return self.steps[-1] if self.steps else None

    @property
    def status(self) -> SolutionStatus:
        """Return the final solution status."""

        return self.solution.status


    @property
    def phase_one_steps(self) -> tuple[SimplexStep, ...]:
        """Return all Phase I steps."""

        return tuple(
            step
            for step in self.steps
            if step.phase == 1
        )

    @property
    def phase_two_steps(self) -> tuple[SimplexStep, ...]:
        """Return all Phase II steps."""

        return tuple(
            step
            for step in self.steps
            if step.phase == 2
        )

    @property
    def degenerate_steps(self) -> tuple[SimplexStep, ...]:
        """Return all degenerate basic solutions."""

        return tuple(
            step
            for step in self.steps
            if step.is_degenerate
        )

    @property
    def degenerate_pivots(self) -> tuple[SimplexStep, ...]:
        """Return all zero-length pivot operations."""

        return tuple(
            step
            for step in self.steps
            if step.is_degenerate_pivot
        )

    @property
    def used_phase_one(self) -> bool:
        """Check whether Phase I was required."""

        return bool(self.phase_one_steps)

    @property
    def n_phase_one_iterations(self) -> int:
        """Return the number of Phase I pivots."""

        return sum(
            step.has_pivot
            for step in self.phase_one_steps
        )

    @property
    def n_phase_two_iterations(self) -> int:
        """Return the number of Phase II pivots."""

        return sum(
            step.has_pivot
            for step in self.phase_two_steps
        )
