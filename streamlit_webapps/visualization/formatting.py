
"""
visualization/formatting.py

Reusable formatting functions for linear programming
problems, solutions, coordinates and simplex tableaus.

Formatting changes the presentation of numerical
values, not their underlying numerical representation.

This module is independent of Streamlit and Plotly.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import isclose, isfinite, isnan
from typing import Literal, Sequence

from core.models import (
    Constraint,
    LPProblem,
    SolutionStatus,
)


# ============================================================
# TYPE DEFINITIONS
# ============================================================

NumberFormat = Literal[
    "decimal",
    "fraction",
    "scientific",
]


# ============================================================
# FORMATTING CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class FormatOptions:
    """Central configuration for numerical presentation."""

    mode: NumberFormat = "decimal"

    decimals: int = 4

    max_denominator: int = 1000

    tolerance: float = 1e-9

    trim_zeros: bool = True

    unicode_subscripts: bool = True

    def __post_init__(self):

        if self.mode not in (
            "decimal",
            "fraction",
            "scientific",
        ):
            raise ValueError("Unknown number format.")

        if (
            not isinstance(self.decimals, int)
            or isinstance(self.decimals, bool)
            or self.decimals < 0
        ):
            raise ValueError(
                "Decimals must be a non-negative integer."
            )

        if (
            not isinstance(self.max_denominator, int)
            or isinstance(self.max_denominator, bool)
            or self.max_denominator < 1
        ):
            raise ValueError(
                "Maximum denominator must be "
                "a positive integer."
            )

        if (
            not isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError(
                "Tolerance must be finite and non-negative."
            )


DEFAULT_FORMAT = FormatOptions()

FRACTION_FORMAT = FormatOptions(
    mode="fraction",
)

SCIENTIFIC_FORMAT = FormatOptions(
    mode="scientific",
)


# ============================================================
# UNICODE SYMBOLS
# ============================================================

SUBSCRIPT_TRANSLATION = str.maketrans(
    "0123456789",
    "₀₁₂₃₄₅₆₇₈₉",
)

CONSTRAINT_SYMBOLS = {
    "<=": "≤",
    ">=": "≥",
    "=": "=",
}


# ============================================================
# SOLUTION STATUS LABELS
# ============================================================

STATUS_LABELS = {
    SolutionStatus.OPTIMAL:
        "Optimal solution found",

    SolutionStatus.INFEASIBLE:
        "No feasible solution exists",

    SolutionStatus.UNBOUNDED:
        "The objective function is unbounded",

    SolutionStatus.ITERATION_LIMIT:
        "Iteration limit reached",

    SolutionStatus.NUMERICAL_ERROR:
        "Numerical error encountered",
}


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _format_special_number(
    value: float,
) -> str | None:
    """Return a label for NaN or infinity."""

    if isnan(value):
        return "NaN"

    if value == float("inf"):
        return "∞"

    if value == float("-inf"):
        return "-∞"

    return None


def _format_decimal(
    value: float,
    options: FormatOptions,
) -> str:
    """Format a number using decimal notation."""

    result = f"{value:.{options.decimals}f}"

    # Prevent negative zero in the displayed value.

    if float(result) == 0:
        result = f"{0:.{options.decimals}f}"

    if options.trim_zeros and "." in result:

        result = result.rstrip("0").rstrip(".")

    return result


def _format_scientific(
    value: float,
    options: FormatOptions,
) -> str:
    """Format a number using scientific notation."""

    if value == 0:
        value = 0.0

    return f"{value:.{options.decimals}e}"


# ============================================================
# FRACTION FORMATTING
# ============================================================

def format_fraction(
    value: float,
    options: FormatOptions = FRACTION_FORMAT,
) -> str:
    """Format a number as a rational approximation.

    Falls back to decimal notation if no sufficiently
    accurate fraction can be found.
    """

    value = float(value)

    special = _format_special_number(value)

    if special is not None:
        return special

    fraction = Fraction(value).limit_denominator(
        options.max_denominator
    )

    approximation = float(fraction)

    # Avoid replacing a non-zero number by zero.

    if value != 0 and fraction.numerator == 0:

        return _format_decimal(value, options)

    if not isclose(
        value,
        approximation,
        rel_tol=options.tolerance,
        abs_tol=options.tolerance,
    ):

        return _format_decimal(value, options)

    if fraction.denominator == 1:

        return str(fraction.numerator)

    return (
        f"{fraction.numerator}/"
        f"{fraction.denominator}"
    )


# ============================================================
# GENERAL NUMBER FORMATTING
# ============================================================

def format_number(
    value: float,
    options: FormatOptions = DEFAULT_FORMAT,
) -> str:
    """Format a number according to the selected mode."""

    value = float(value)

    special = _format_special_number(value)

    if special is not None:
        return special

    if options.mode == "fraction":

        return format_fraction(value, options)

    if options.mode == "scientific":

        return _format_scientific(value, options)

    return _format_decimal(value, options)


# ============================================================
# VARIABLE FORMATTING
# ============================================================

def format_variable(
    name: str,
    options: FormatOptions = DEFAULT_FORMAT,
) -> str:
    """Convert trailing digits to Unicode subscripts.

    Examples:
        x1  -> x₁
        x12 -> x₁₂
        s3  -> s₃
    """

    if not options.unicode_subscripts:
        return name

    index = len(name)

    while (
        index > 0
        and name[index - 1] in "0123456789"
    ):

        index -= 1

    prefix = name[:index]
    suffix = name[index:]

    if not prefix or not suffix:
        return name

    return (
        prefix
        + suffix.translate(SUBSCRIPT_TRANSLATION)
    )


# ============================================================
# COORDINATE AND VECTOR FORMATTING
# ============================================================

def format_point(
    point: Sequence[float],
    options: FormatOptions = DEFAULT_FORMAT,
) -> str:
    """Format a point or vector as a coordinate tuple."""

    values = [
        format_number(value, options)
        for value in point
    ]

    return "(" + ", ".join(values) + ")"


# ============================================================
# LINEAR EXPRESSIONS
# ============================================================

def format_linear_expression(
    coefficients: Sequence[float],
    variable_names: Sequence[str] | None = None,
    options: FormatOptions = DEFAULT_FORMAT,
) -> str:
    """Format a linear expression.

    Examples:
        (3, 5)  -> 3x₁ + 5x₂
        (1, -2) -> x₁ - 2x₂
        (0, 1)  -> x₂
        (0, 0)  -> 0
    """

    if variable_names is None:

        variable_names = tuple(
            f"x{i + 1}"
            for i in range(len(coefficients))
        )

    if len(coefficients) != len(variable_names):

        raise ValueError(
            "The number of coefficients must match "
            "the number of variable names."
        )

    terms = []

    for coefficient, name in zip(
        coefficients,
        variable_names,
    ):

        coefficient = float(coefficient)

        if not isfinite(coefficient):

            raise ValueError(
                "Expression coefficients must be finite."
            )

        # Skip exact zero coefficients.

        if coefficient == 0:
            continue

        magnitude = abs(coefficient)

        variable = format_variable(
            name,
            options,
        )

        # Omit coefficients equal to one.

        if magnitude == 1:

            term = variable

        else:

            number = format_number(
                magnitude,
                options,
            )

            # Avoid displaying a non-zero term as 0x.

            if number == "0" or (
                options.mode != "scientific"
                and "/" not in number
                and float(number) == 0
            ):

                number = _format_scientific(
                    magnitude,
                    options,
                )

            # Use parentheses around fractional
            # coefficients to avoid ambiguity.

            if "/" in number:

                term = f"({number}){variable}"

            else:

                term = f"{number}{variable}"

        # Format the sign of the first term.

        if not terms:

            if coefficient < 0:

                terms.append(f"-{term}")

            else:

                terms.append(term)

        # Format signs of subsequent terms.

        elif coefficient < 0:

            terms.append(f" - {term}")

        else:

            terms.append(f" + {term}")

    if not terms:
        return "0"

    return "".join(terms)


# ============================================================
# CONSTRAINT FORMATTING
# ============================================================

def format_constraint(
    constraint: Constraint,
    variable_names: Sequence[str] | None = None,
    options: FormatOptions = DEFAULT_FORMAT,
    include_name: bool = False,
) -> str:
    """Format a complete linear constraint."""

    lhs = format_linear_expression(
        constraint.coefficients,
        variable_names,
        options,
    )

    symbol = CONSTRAINT_SYMBOLS.get(
        constraint.sense,
        constraint.sense,
    )

    rhs = format_number(
        constraint.rhs,
        options,
    )

    expression = f"{lhs} {symbol} {rhs}"

    if include_name and constraint.name:

        return f"{constraint.name}: {expression}"

    return expression


# ============================================================
# OBJECTIVE FUNCTION FORMATTING
# ============================================================

def format_objective(
    problem: LPProblem,
    options: FormatOptions = DEFAULT_FORMAT,
    include_sense: bool = True,
) -> str:
    """Format the objective function of an LP problem."""

    expression = format_linear_expression(
        problem.objective,
        problem.variables,
        options,
    )

    result = f"Z = {expression}"

    if include_sense:

        sense = {
            "max": "Maximise",
            "min": "Minimise",
        }[problem.sense]

        result = f"{sense} {result}"

    return result


# ============================================================
# COMPLETE LP PROBLEM FORMATTING
# ============================================================

def format_problem(
    problem: LPProblem,
    options: FormatOptions = DEFAULT_FORMAT,
    include_constraint_names: bool = False,
    include_non_negativity: bool = True,
) -> str:
    """Format a complete LP problem as multiline text."""

    lines = [
        format_objective(problem, options),
    ]

    constraints = [
        format_constraint(
            constraint,
            variable_names=problem.variables,
            options=options,
            include_name=include_constraint_names,
        )
        for constraint in problem.constraints
    ]

    if include_non_negativity:

        variables = ", ".join(
            format_variable(name, options)
            for name in problem.variables
        )

        constraints.append(f"{variables} ≥ 0")

    if constraints:

        lines.append("")
        lines.append("Subject to:")

        lines.extend(
            f"    {constraint}"
            for constraint in constraints
        )

    return "\n".join(lines)


# ============================================================
# SOLUTION STATUS FORMATTING
# ============================================================

def format_solution_status(
    status: SolutionStatus,
) -> str:
    """Return a human-readable solution status."""

    return STATUS_LABELS[status]


# ============================================================
# MATRIX AND TABLEAU FORMATTING
# ============================================================

def format_matrix(
    matrix: Sequence[Sequence[float]],
    options: FormatOptions = DEFAULT_FORMAT,
) -> list[list[str]]:
    """Format all numerical entries in a matrix.

    Returns a new matrix containing strings.
    The original matrix remains unchanged.
    """

    return [
        [
            format_number(value, options)
            for value in row
        ]
        for row in matrix
    ]
