
"""
tests/test_formatting.py

Unit tests for reusable LP formatting functions.
"""

import pytest

from core.models import (
    Constraint,
    LPProblem,
    SolutionStatus,
)

from examples.lp_problems import get_problem

from visualization.formatting import (
    FormatOptions,
    FRACTION_FORMAT,
    format_number,
    format_fraction,
    format_variable,
    format_point,
    format_linear_expression,
    format_constraint,
    format_objective,
    format_problem,
    format_solution_status,
    format_matrix,
)


# ============================================================
# DECIMAL FORMATTING
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (3.0, "3"),
        (3.0000000000000004, "3"),
        (1.9999999999999998, "2"),
        (1 / 3, "0.3333"),
        (-1 / 3, "-0.3333"),
        (1.25, "1.25"),
        (-1e-15, "0"),
        (1234.56789, "1234.5679"),
    ],
)
def test_decimal_formatting(value, expected):

    assert format_number(value) == expected


def test_fixed_decimal_places():

    options = FormatOptions(
        decimals=2,
        trim_zeros=False,
    )

    assert format_number(3, options) == "3.00"


def test_custom_decimal_places():

    options = FormatOptions(decimals=2)

    assert format_number(1 / 3, options) == "0.33"


# ============================================================
# FRACTION FORMATTING
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (0, "0"),
        (3, "3"),
        (1 / 3, "1/3"),
        (2 / 3, "2/3"),
        (-1 / 3, "-1/3"),
        (1.25, "5/4"),
        (0.125, "1/8"),
        (3.0000000000000004, "3"),
    ],
)
def test_fraction_formatting(value, expected):

    assert format_fraction(value) == expected


def test_fraction_mode():

    assert format_number(
        1 / 3,
        FRACTION_FORMAT,
    ) == "1/3"


def test_fraction_fallback():

    options = FormatOptions(
        mode="fraction",
        max_denominator=2,
        decimals=4,
    )

    assert format_number(
        1 / 3,
        options,
    ) == "0.3333"


# ============================================================
# SCIENTIFIC NOTATION
# ============================================================

def test_scientific_notation():

    options = FormatOptions(
        mode="scientific",
        decimals=2,
    )

    assert format_number(
        0.00001,
        options,
    ) == "1.00e-05"


# ============================================================
# SPECIAL NUMBERS
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (float("inf"), "∞"),
        (float("-inf"), "-∞"),
        (float("nan"), "NaN"),
    ],
)
def test_special_numbers(value, expected):

    assert format_number(value) == expected


# ============================================================
# VARIABLE FORMATTING
# ============================================================

@pytest.mark.parametrize(
    "name, expected",
    [
        ("x1", "x₁"),
        ("x2", "x₂"),
        ("x12", "x₁₂"),
        ("s3", "s₃"),
        ("a10", "a₁₀"),
        ("profit", "profit"),
    ],
)
def test_variable_formatting(name, expected):

    assert format_variable(name) == expected


def test_disable_unicode_subscripts():

    options = FormatOptions(
        unicode_subscripts=False,
    )

    assert format_variable(
        "x1",
        options,
    ) == "x1"


# ============================================================
# POINT FORMATTING
# ============================================================

def test_format_point():

    assert format_point(
        (2.0, 6.0)
    ) == "(2, 6)"


def test_format_fraction_point():

    assert format_point(
        (1 / 3, 2 / 3),
        FRACTION_FORMAT,
    ) == "(1/3, 2/3)"


# ============================================================
# LINEAR EXPRESSIONS
# ============================================================

@pytest.mark.parametrize(
    "coefficients, expected",
    [
        ((3, 5), "3x₁ + 5x₂"),
        ((1, 2), "x₁ + 2x₂"),
        ((-1, 2), "-x₁ + 2x₂"),
        ((3, -5), "3x₁ - 5x₂"),
        ((0, 5), "5x₂"),
        ((0, -1), "-x₂"),
        ((0, 0), "0"),
        ((1, -1, 2), "x₁ - x₂ + 2x₃"),
    ],
)
def test_linear_expression(
    coefficients,
    expected,
):

    assert format_linear_expression(
        coefficients
    ) == expected


def test_custom_variable_names():

    assert format_linear_expression(
        (3, 5),
        variable_names=("a", "b"),
    ) == "3a + 5b"


def test_fraction_expression():

    assert format_linear_expression(
        (0.5, 2 / 3),
        options=FRACTION_FORMAT,
    ) == "(1/2)x₁ + (2/3)x₂"


def test_small_nonzero_coefficient():

    assert format_linear_expression(
        (1e-8, 1)
    ) == "1.0000e-08x₁ + x₂"


def test_invalid_variable_count():

    with pytest.raises(ValueError):

        format_linear_expression(
            (3, 5),
            variable_names=("x1",),
        )


# ============================================================
# CONSTRAINT FORMATTING
# ============================================================

@pytest.mark.parametrize(
    "sense, symbol",
    [
        ("<=", "≤"),
        (">=", "≥"),
        ("=", "="),
    ],
)
def test_constraint_formatting(sense, symbol):

    constraint = Constraint(
        coefficients=(3, 2),
        sense=sense,
        rhs=18,
    )

    assert format_constraint(
        constraint
    ) == f"3x₁ + 2x₂ {symbol} 18"


def test_named_constraint():

    constraint = Constraint(
        coefficients=(1, 0),
        sense="<=",
        rhs=4,
        name="C1",
    )

    assert format_constraint(
        constraint,
        include_name=True,
    ) == "C1: x₁ ≤ 4"


# ============================================================
# OBJECTIVE FORMATTING
# ============================================================

@pytest.mark.parametrize(
    "sense, label",
    [
        ("max", "Maximise"),
        ("min", "Minimise"),
    ],
)
def test_objective_formatting(sense, label):

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
        sense=sense,
    )

    assert format_objective(
        problem
    ) == f"{label} Z = 3x₁ + 5x₂"


def test_objective_without_sense():

    problem = get_problem("basic_max")

    assert format_objective(
        problem,
        include_sense=False,
    ) == "Z = 3x₁ + 5x₂"


# ============================================================
# COMPLETE PROBLEM FORMATTING
# ============================================================

def test_complete_problem():

    problem = get_problem("basic_max")

    expected = (
        "Maximise Z = 3x₁ + 5x₂\n"
        "\n"
        "Subject to:\n"
        "    x₁ ≤ 4\n"
        "    2x₂ ≤ 12\n"
        "    3x₁ + 2x₂ ≤ 18\n"
        "    x₁, x₂ ≥ 0"
    )

    assert format_problem(problem) == expected


def test_problem_without_non_negativity():

    problem = get_problem("basic_max")

    result = format_problem(
        problem,
        include_non_negativity=False,
    )

    assert "x₁, x₂ ≥ 0" not in result


# ============================================================
# SOLUTION STATUS FORMATTING
# ============================================================

@pytest.mark.parametrize(
    "status",
    list(SolutionStatus),
)
def test_solution_status_formatting(status):

    result = format_solution_status(status)

    assert isinstance(result, str)
    assert result


# ============================================================
# MATRIX FORMATTING
# ============================================================

def test_decimal_matrix():

    matrix = (
        (1, 0, 1 / 3),
        (0, 1, 2 / 3),
    )

    assert format_matrix(matrix) == [
        ["1", "0", "0.3333"],
        ["0", "1", "0.6667"],
    ]


def test_fraction_matrix():

    matrix = (
        (1, 0, 1 / 3),
        (0, 1, 2 / 3),
    )

    assert format_matrix(
        matrix,
        FRACTION_FORMAT,
    ) == [
        ["1", "0", "1/3"],
        ["0", "1", "2/3"],
    ]


def test_matrix_not_modified():

    matrix = [
        [1.0, 1 / 3],
        [2.0, 2 / 3],
    ]

    original = [
        row.copy()
        for row in matrix
    ]

    format_matrix(matrix, FRACTION_FORMAT)

    assert matrix == original


# ============================================================
# INVALID FORMATTING OPTIONS
# ============================================================

@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "invalid"},
        {"decimals": -1},
        {"decimals": 1.5},
        {"decimals": True},
        {"max_denominator": 0},
        {"max_denominator": 2.5},
        {"tolerance": -1},
        {"tolerance": float("nan")},
        {"tolerance": float("inf")},
    ],
)
def test_invalid_format_options(kwargs):

    with pytest.raises(ValueError):

        FormatOptions(**kwargs)
