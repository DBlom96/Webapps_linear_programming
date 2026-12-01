
"""
tests/test_geometry.py

Unit tests for two-dimensional LP geometry.
"""

import pytest

from core.models import Constraint, LPProblem

from core.geometry import (
    _clean_number, _clean_point,
    calculate_intersection,
    satisfies_constraint,
    is_feasible,
    calculate_vertices,
    evaluate_objective,
    calculate_feasible_region,
    calculate_constraint_line,
    calculate_objective_line,
    calculate_plot_bounds,
    get_boundary_constraints,
)

from core.validation import LPValidationError

from examples.lp_problems import get_problem


# ============================================================
# HELPER FUNCTION
# ============================================================

def assert_points_equal(actual, expected):
    """Compare point collections independent of ordering."""

    assert len(actual) == len(expected)

    for point in expected:

        assert any(
            candidate == pytest.approx(point)
            for candidate in actual
        ), f"Expected point {point} not found."


# ============================================================
# INTERSECTIONS
# ============================================================

def test_calculate_intersection():

    c1 = Constraint((3, 2), "<=", 18)
    c2 = Constraint((0, 2), "<=", 12)

    result = calculate_intersection(c1, c2)

    assert result == pytest.approx((2, 6))


def test_parallel_lines():

    c1 = Constraint((1, 1), "<=", 4)
    c2 = Constraint((2, 2), "<=", 10)

    assert calculate_intersection(c1, c2) is None


def test_coincident_lines():

    c1 = Constraint((1, 1), "<=", 4)
    c2 = Constraint((2, 2), "<=", 8)

    assert calculate_intersection(c1, c2) is None


def test_scaled_constraint():

    c1 = Constraint((3e-12, 2e-12), "<=", 18e-12)
    c2 = Constraint((0, 2), "<=", 12)

    assert calculate_intersection(
        c1, c2
    ) == pytest.approx((2, 6))


# ============================================================
# BOUNDARY CONSTRAINTS
# ============================================================

def test_non_negativity_constraints():

    problem = get_problem("basic_max")

    constraints = get_boundary_constraints(problem)

    assert len(constraints) == 5

    assert constraints[-2].coefficients == (1, 0)
    assert constraints[-1].coefficients == (0, 1)

    assert constraints[-2].sense == ">="
    assert constraints[-1].sense == ">="


# ============================================================
# FEASIBILITY
# ============================================================

@pytest.mark.parametrize(
    "point, expected",
    [
        ((0, 0), True),
        ((2, 6), True),
        ((4, 3), True),
        ((4, 6), False),
        ((-1, 2), False),
        ((2, -1), False),
        ((6, 0), False),
    ],
)
def test_is_feasible(point, expected):

    problem = get_problem("basic_max")

    assert is_feasible(point, problem) == expected


@pytest.mark.parametrize(
    "sense, point, expected",
    [
        ("<=", (1, 2), True),
        ("<=", (3, 3), False),
        (">=", (3, 3), True),
        (">=", (1, 2), False),
        ("=", (2, 2), True),
        ("=", (2, 3), False),
    ],
)
def test_satisfies_constraint(sense, point, expected):

    constraint = Constraint((1, 1), sense, 4)

    assert satisfies_constraint(
        point, constraint
    ) == expected


# ============================================================
# FEASIBLE VERTICES
# ============================================================

@pytest.mark.parametrize(
    "problem_id, expected",
    [
        (
            "basic_max",
            [(0, 0), (4, 0), (4, 3), (2, 6), (0, 6)],
        ),
        (
            "basic_min",
            [(0, 4), (2, 2), (6, 0)],
        ),
        (
            "redundant",
            [(0, 0), (4, 0), (4, 3), (0, 3)],
        ),
        (
            "multiple_optima",
            [(0, 0), (4, 0), (4, 2), (2, 4), (0, 4)],
        ),
        (
            "infeasible",
            [],
        ),
        (
            "unbounded",
            [(0, 4), (4, 0)],
        ),
        (
            "degenerate",
            [(0, 0), (2, 0), (2, 2), (0, 2)],
        ),
        (
            "mixed_constraints",
            [(2, 3), (4, 2)],
        ),
    ],
)
def test_calculate_vertices(problem_id, expected):

    problem = get_problem(problem_id)

    vertices = calculate_vertices(problem)

    assert_points_equal(vertices, expected)


# ============================================================
# OBJECTIVE FUNCTION
# ============================================================

def test_evaluate_objective():

    problem = get_problem("basic_max")

    assert evaluate_objective(
        (2, 6), problem
    ) == pytest.approx(36)


# ============================================================
# FEASIBLE REGION
# ============================================================

def test_bounded_feasible_region():

    problem = get_problem("basic_max")

    region = calculate_feasible_region(
        problem,
        bounds=(0, 10, 0, 10),
    )

    expected = [
        (0, 0),
        (4, 0),
        (4, 3),
        (2, 6),
        (0, 6),
    ]

    assert_points_equal(region, expected)


def test_unbounded_feasible_region():

    problem = get_problem("unbounded")

    region = calculate_feasible_region(
        problem,
        bounds=(0, 10, 0, 10),
    )

    expected = [
        (0, 4),
        (4, 0),
        (10, 0),
        (10, 10),
        (0, 10),
    ]

    assert_points_equal(region, expected)


def test_infeasible_region():

    problem = get_problem("infeasible")

    region = calculate_feasible_region(
        problem,
        bounds=(0, 10, 0, 10),
    )

    assert region == []


def test_equality_feasible_region():

    problem = get_problem("mixed_constraints")

    region = calculate_feasible_region(
        problem,
        bounds=(0, 10, 0, 10),
    )

    assert_points_equal(
        region,
        [(2, 3), (4, 2)],
    )


def test_single_point_region():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1, 0), "=", 2),
            Constraint((0, 1), "=", 3),
        ),
    )

    region = calculate_feasible_region(
        problem,
        bounds=(0, 10, 0, 10),
    )

    assert_points_equal(region, [(2, 3)])


def test_no_explicit_constraints():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
    )

    region = calculate_feasible_region(
        problem,
        bounds=(-5, 10, -5, 10),
    )

    assert_points_equal(
        region,
        [(0, 0), (10, 0), (10, 10), (0, 10)],
    )


def test_contradictory_zero_constraint():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((0, 0), "<=", -1),
        ),
    )

    assert calculate_vertices(problem) == []

    assert calculate_feasible_region(
        problem,
        bounds=(0, 10, 0, 10),
    ) == []


# ============================================================
# CONSTRAINT LINES
# ============================================================

@pytest.mark.parametrize(
    "constraint, expected",
    [
        (
            Constraint((1, 0), "<=", 4),
            [(4, 0), (4, 10)],
        ),
        (
            Constraint((0, 1), "<=", 6),
            [(0, 6), (10, 6)],
        ),
        (
            Constraint((1, 1), "<=", 6),
            [(0, 6), (6, 0)],
        ),
        (
            Constraint((1, 0), "<=", 0),
            [(0, 0), (0, 10)],
        ),
    ],
)
def test_constraint_line(constraint, expected):

    line = calculate_constraint_line(
        constraint,
        bounds=(0, 10, 0, 10),
    )

    assert line is not None

    assert_points_equal(list(line), expected)


def test_constraint_outside_plot():

    constraint = Constraint((1, 0), "<=", 20)

    assert calculate_constraint_line(
        constraint,
        bounds=(0, 10, 0, 10),
    ) is None


# ============================================================
# OBJECTIVE LINE
# ============================================================

def test_objective_line():

    problem = get_problem("basic_max")

    line = calculate_objective_line(
        problem,
        objective_value=30,
        bounds=(0, 10, 0, 10),
    )

    assert line is not None

    assert_points_equal(
        list(line),
        [(0, 6), (10, 0)],
    )


def test_constant_objective_line():

    problem = LPProblem(
        objective=(0, 0),
        constraints=(),
    )

    assert calculate_objective_line(
        problem,
        objective_value=0,
        bounds=(0, 10, 0, 10),
    ) is None


# ============================================================
# PLOT BOUNDS
# ============================================================

def test_plot_bounds():

    problem = get_problem("basic_max")

    bounds = calculate_plot_bounds(problem)

    assert bounds == pytest.approx(
        (0, 6.9, 0, 10.35)
    )


def test_invalid_plot_bounds():

    problem = get_problem("basic_max")

    with pytest.raises(ValueError):

        calculate_feasible_region(
            problem,
            bounds=(10, 0, 0, 10),
        )


# ============================================================
# VALIDATION
# ============================================================

def test_three_dimensional_problem():

    problem = LPProblem(
        objective=(3, 5, 2),
        constraints=(),
    )

    with pytest.raises(LPValidationError):

        calculate_vertices(problem)

# ============================================================
# FLOATING-POINT CLEANING
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (3.0000000000000004, 3.0),
        (1.9999999999999998, 2.0),
        (-1e-15, 0.0),
        (5.000000000000001, 5.0),
        (3.0001, 3.0001),
        (1 / 3, 1 / 3),
    ],
)
def test_clean_number(value, expected):

    assert _clean_number(value) == expected


def test_clean_point():

    point = (
        1.9999999999999998,
        3.0000000000000004,
    )

    assert _clean_point(point) == (2.0, 3.0)