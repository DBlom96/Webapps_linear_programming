
"""
core/validation.py

Structural validation of linear programming problems.

Validation checks the input structure and numerical
values, not the feasibility or boundedness of the problem.

This module is independent of Streamlit, NumPy,
SciPy and Plotly.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Literal

from core.models import Constraint, LPProblem


# ============================================================
# TYPE DEFINITIONS
# ============================================================

Severity = Literal["error", "warning"]


# ============================================================
# VALIDATION MODELS
# ============================================================

@dataclass(frozen=True)
class ValidationIssue:
    """Representation of a single validation issue."""

    message: str
    severity: Severity = "error"
    field: str = ""


@dataclass(frozen=True)
class ValidationResult:
    """Complete result of validating an LP problem."""

    issues: tuple[ValidationIssue, ...] = ()

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """Return all validation errors."""

        return tuple(
            issue for issue in self.issues
            if issue.severity == "error"
        )

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """Return all validation warnings."""

        return tuple(
            issue for issue in self.issues
            if issue.severity == "warning"
        )

    @property
    def is_valid(self) -> bool:
        """Whether the problem contains no errors."""

        return not self.errors

    @property
    def has_warnings(self) -> bool:
        """Whether the problem contains warnings."""

        return bool(self.warnings)


# ============================================================
# CUSTOM EXCEPTION
# ============================================================

class LPValidationError(ValueError):
    """Raised when an LP problem fails validation."""

    def __init__(self, result: ValidationResult):

        self.result = result

        message = "\n".join(
            f"{issue.field}: {issue.message}"
            if issue.field else issue.message
            for issue in result.errors
        )

        super().__init__(message)


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

def is_valid_number(value: object) -> bool:
    """Check whether a value is a finite real number.

    Boolean values are explicitly excluded.
    """

    if isinstance(value, bool):
        return False

    if not isinstance(value, Real):
        return False

    try:
        return isfinite(value)

    except (TypeError, ValueError, OverflowError):
        return False


def validate_coefficients(
    coefficients: tuple[float, ...],
    field: str,
) -> list[ValidationIssue]:
    """Validate a sequence of numerical coefficients."""

    issues = []

    for index, value in enumerate(coefficients):

        if not is_valid_number(value):

            issues.append(
                ValidationIssue(
                    message=(
                        f"Coefficient {index + 1} "
                        "must be a finite real number."
                    ),
                    field=f"{field}[{index}]",
                )
            )

    return issues


# ============================================================
# OBJECTIVE FUNCTION VALIDATION
# ============================================================

def validate_objective(
    problem: LPProblem,
) -> list[ValidationIssue]:
    """Validate the objective function."""

    issues = []

    if problem.n_variables == 0:

        issues.append(
            ValidationIssue(
                message=(
                    "At least one decision variable "
                    "is required."
                ),
                field="objective",
            )
        )

    issues.extend(
        validate_coefficients(
            problem.objective,
            field="objective",
        )
    )

    if problem.sense not in ("max", "min"):

        issues.append(
            ValidationIssue(
                message=(
                    "Objective sense must be "
                    "'max' or 'min'."
                ),
                field="sense",
            )
        )

    if (
        problem.objective
        and all(
            is_valid_number(value)
            for value in problem.objective
        )
        and all(
            value == 0
            for value in problem.objective
        )
    ):

        issues.append(
            ValidationIssue(
                message=(
                    "All objective coefficients are zero. "
                    "The objective function is constant."
                ),
                severity="warning",
                field="objective",
            )
        )

    return issues


# ============================================================
# VARIABLE NAME VALIDATION
# ============================================================

def validate_variable_names(
    problem: LPProblem,
) -> list[ValidationIssue]:
    """Validate optional decision variable names."""

    issues = []

    if not problem.variable_names:
        return issues

    if len(problem.variable_names) != problem.n_variables:

        issues.append(
            ValidationIssue(
                message=(
                    "The number of variable names must "
                    "match the number of decision variables."
                ),
                field="variable_names",
            )
        )

    valid_names = []

    for index, name in enumerate(problem.variable_names):

        if not isinstance(name, str) or not name.strip():

            issues.append(
                ValidationIssue(
                    message=(
                        "Variable names must be "
                        "non-empty strings."
                    ),
                    field=f"variable_names[{index}]",
                )
            )

        else:
            valid_names.append(name.strip())

    if len(set(valid_names)) != len(valid_names):

        issues.append(
            ValidationIssue(
                message="Variable names must be unique.",
                field="variable_names",
            )
        )

    return issues


# ============================================================
# INDIVIDUAL CONSTRAINT VALIDATION
# ============================================================

def validate_constraint(
    constraint: Constraint,
    n_variables: int,
    index: int = 0,
) -> list[ValidationIssue]:
    """Validate an individual linear constraint."""

    issues = []

    field = f"constraints[{index}]"
    label = constraint.name or f"C{index + 1}"

    # Check the number of coefficients.

    if len(constraint.coefficients) != n_variables:

        issues.append(
            ValidationIssue(
                message=(
                    f"{label}: expected {n_variables} "
                    f"coefficients, received "
                    f"{len(constraint.coefficients)}."
                ),
                field=f"{field}.coefficients",
            )
        )

    # Check numerical coefficients.

    issues.extend(
        validate_coefficients(
            constraint.coefficients,
            field=f"{field}.coefficients",
        )
    )

    # Check the constraint sense.

    if constraint.sense not in ("<=", ">=", "="):

        issues.append(
            ValidationIssue(
                message=(
                    f"{label}: constraint sense must "
                    "be '<=', '>=' or '='."
                ),
                field=f"{field}.sense",
            )
        )

    # Check the right-hand side.

    if not is_valid_number(constraint.rhs):

        issues.append(
            ValidationIssue(
                message=(
                    f"{label}: the right-hand side "
                    "must be a finite real number."
                ),
                field=f"{field}.rhs",
            )
        )

    # Detect constraints with only zero coefficients.

    if (
        constraint.coefficients
        and all(
            is_valid_number(value)
            for value in constraint.coefficients
        )
        and all(
            value == 0
            for value in constraint.coefficients
        )
    ):

        issues.append(
            ValidationIssue(
                message=(
                    f"{label}: all coefficients are zero. "
                    "The constraint is either redundant "
                    "or makes the problem infeasible."
                ),
                severity="warning",
                field=f"{field}.coefficients",
            )
        )

    return issues


# ============================================================
# COMPLETE LP PROBLEM VALIDATION
# ============================================================

def validate_problem(
    problem: LPProblem,
) -> ValidationResult:
    """Perform general structural validation."""

    issues = []

    if not isinstance(problem, LPProblem):

        return ValidationResult(
            issues=(
                ValidationIssue(
                    message="Expected an LPProblem object.",
                    field="problem",
                ),
            )
        )

    issues.extend(validate_objective(problem))

    issues.extend(validate_variable_names(problem))

    if not problem.constraints:

        issues.append(
            ValidationIssue(
                message=(
                    "No explicit constraints were provided. "
                    "Only non-negativity constraints apply."
                ),
                severity="warning",
                field="constraints",
            )
        )

    for index, constraint in enumerate(problem.constraints):

        if not isinstance(constraint, Constraint):

            issues.append(
                ValidationIssue(
                    message="Expected a Constraint object.",
                    field=f"constraints[{index}]",
                )
            )

            continue

        issues.extend(
            validate_constraint(
                constraint=constraint,
                n_variables=problem.n_variables,
                index=index,
            )
        )

    return ValidationResult(issues=tuple(issues))


# ============================================================
# METHOD-SPECIFIC VALIDATION
# ============================================================

def validate_graphical_problem(
    problem: LPProblem,
) -> ValidationResult:
    """Validate a problem for the graphical method."""

    result = validate_problem(problem)

    if not isinstance(problem, LPProblem):
        return result

    issues = list(result.issues)

    if not problem.is_2d:

        issues.append(
            ValidationIssue(
                message=(
                    "The graphical method requires "
                    "exactly two decision variables."
                ),
                field="objective",
            )
        )

    return ValidationResult(issues=tuple(issues))


# ============================================================
# EXCEPTION-BASED VALIDATION
# ============================================================

def require_valid_problem(
    problem: LPProblem,
    graphical: bool = False,
) -> ValidationResult:
    """Validate a problem and raise an exception on errors.

    Warnings do not prevent further processing.
    """

    if graphical:
        result = validate_graphical_problem(problem)

    else:
        result = validate_problem(problem)

    if not result.is_valid:
        raise LPValidationError(result)

    return result
