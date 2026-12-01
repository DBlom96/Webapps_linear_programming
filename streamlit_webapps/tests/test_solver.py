
"""
tests/test_solver.py

Unit tests for numerical and graphical LP solvers.
"""

import pytest

from core.models import (
    Constraint,
    LPProblem,
    SolutionStatus,
)

from core.solver import (
    solve_lp,
    solve_graphical,
    evaluate_vertices,
    find_optimal_vertices,
)

from core.validation import LPValidationError

from examples.lp_problems import get_problem


# ============================================================
# REFERENCE SOLUTIONS
# ============================================================

REFERENCE_SOLUTIONS = [
    (
        "basic_max",
        SolutionStatus.OPTIMAL,
        36.0,
    ),
    (
        "basic_min",
        SolutionStatus.OPTIMAL,
        8.0,
    ),
    (
        "redundant",
        SolutionStatus.OPTIMAL,
        18.0,
    ),
    (
        "multiple_optima",
        SolutionStatus.OPTIMAL,
        12.0,
    ),
    (
        "infeasible",
        SolutionStatus.INFEASIBLE,
        None,
    ),
    (
        "unbounded",
        SolutionStatus.UNBOUNDED,
        None,
    ),
    (
        "degenerate",
        SolutionStatus.OPTIMAL,
        10.0,
    ),
    (
        "mixed_constraints",
        SolutionStatus.OPTIMAL,
        22.0,
    ),
]


# ============================================================
# NUMERICAL AND GRAPHICAL SOLVERS
# ============================================================

@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
@pytest.mark.parametrize(
    "problem_id, expected_status, expected_value",
    REFERENCE_SOLUTIONS,
)
def test_reference_solutions(
    solver,
    problem_id,
    expected_status,
    expected_value,
):

    problem = get_problem(problem_id)

    solution = solver(problem)

    assert solution.status == expected_status

    if expected_value is None:

        assert solution.values is None
        assert solution.objective_value is None

    else:

        assert solution.values is not None

        assert solution.objective_value == pytest.approx(
            expected_value
        )


# ============================================================
# EXACT OPTIMAL COORDINATES
# ============================================================

@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
@pytest.mark.parametrize(
    "problem_id, expected_point",
    [
        ("basic_max", (2, 6)),
        ("basic_min", (0, 4)),
        ("redundant", (4, 3)),
        ("degenerate", (2, 2)),
        ("mixed_constraints", (4, 2)),
    ],
)
def test_optimal_coordinates(
    solver,
    problem_id,
    expected_point,
):

    solution = solver(get_problem(problem_id))

    assert solution.is_optimal

    assert solution.values == pytest.approx(
        expected_point
    )


# ============================================================
# VERTEX EVALUATION
# ============================================================

def test_evaluate_vertices():

    problem = get_problem("basic_max")

    evaluations = evaluate_vertices(problem)

    assert len(evaluations) == 5

    values = sorted(
        item.objective_value
        for item in evaluations
    )

    assert values == pytest.approx(
        [0, 12, 27, 30, 36]
    )

    optimal = [
        item
        for item in evaluations
        if item.is_optimal
    ]

    assert len(optimal) == 1

    assert optimal[0].point == pytest.approx(
        (2, 6)
    )


def test_evaluate_vertices_existing_solution():

    problem = get_problem("basic_max")

    solution = solve_lp(problem)

    evaluations = evaluate_vertices(
        problem,
        solution=solution,
    )

    assert len(evaluations) == 5

    assert sum(
        item.is_optimal
        for item in evaluations
    ) == 1


def test_evaluate_unbounded_vertices():

    problem = get_problem("unbounded")

    evaluations = evaluate_vertices(problem)

    assert len(evaluations) == 2

    assert not any(
        item.is_optimal
        for item in evaluations
    )


def test_evaluate_infeasible_vertices():

    problem = get_problem("infeasible")

    assert evaluate_vertices(problem) == []


# ============================================================
# OPTIMAL VERTICES
# ============================================================

def test_unique_optimal_vertex():

    problem = get_problem("basic_max")

    vertices = find_optimal_vertices(problem)

    assert len(vertices) == 1

    assert vertices[0] == pytest.approx(
        (2, 6)
    )


def test_multiple_optimal_vertices():

    problem = get_problem("multiple_optima")

    vertices = find_optimal_vertices(problem)

    assert len(vertices) == 2

    expected = [(2, 4), (4, 2)]

    for point in expected:

        assert any(
            candidate == pytest.approx(point)
            for candidate in vertices
        )


@pytest.mark.parametrize(
    "problem_id",
    ["infeasible", "unbounded"],
)
def test_no_optimal_vertices(problem_id):

    problem = get_problem(problem_id)

    assert find_optimal_vertices(problem) == []


# ============================================================
# MORE THAN TWO VARIABLES
# ============================================================

def test_three_dimensional_lp():

    problem = LPProblem(
        objective=(3, 5, 2),
        constraints=(
            Constraint((1, 1, 1), "<=", 10),
        ),
        sense="max",
    )

    solution = solve_lp(problem)

    assert solution.is_optimal

    assert solution.values == pytest.approx(
        (0, 10, 0)
    )

    assert solution.objective_value == pytest.approx(
        50
    )


def test_graphical_solver_rejects_3d():

    problem = LPProblem(
        objective=(3, 5, 2),
        constraints=(
            Constraint((1, 1, 1), "<=", 10),
        ),
    )

    with pytest.raises(LPValidationError):

        solve_graphical(problem)


# ============================================================
# SPECIAL CASES
# ============================================================

@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_negative_rhs(solver):

    problem = LPProblem(
        objective=(1, 1),
        constraints=(
            Constraint((-1, -1), "<=", -4),
        ),
        sense="min",
    )

    solution = solver(problem)

    assert solution.is_optimal

    assert solution.objective_value == pytest.approx(
        4
    )


@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_equality_constraint(solver):

    problem = LPProblem(
        objective=(3, 2),
        constraints=(
            Constraint((1, 1), "=", 5),
        ),
        sense="max",
    )

    solution = solver(problem)

    assert solution.is_optimal

    assert solution.values == pytest.approx(
        (5, 0)
    )

    assert solution.objective_value == pytest.approx(
        15
    )


@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_zero_objective(solver):

    problem = LPProblem(
        objective=(0, 0),
        constraints=(
            Constraint((1, 1), "<=", 5),
        ),
    )

    solution = solver(problem)

    assert solution.is_optimal

    assert solution.objective_value == pytest.approx(
        0
    )


@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_no_constraints_maximisation(solver):

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
        sense="max",
    )

    solution = solver(problem)

    assert solution.status == SolutionStatus.UNBOUNDED


@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_no_constraints_minimisation(solver):

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
        sense="min",
    )

    solution = solver(problem)

    assert solution.is_optimal

    assert solution.values == pytest.approx(
        (0, 0)
    )

    assert solution.objective_value == pytest.approx(
        0
    )


@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_unbounded_region_finite_optimum(solver):

    problem = LPProblem(
        objective=(1, 1),
        constraints=(
            Constraint((1, 1), ">=", 4),
        ),
        sense="min",
    )

    solution = solver(problem)

    assert solution.is_optimal

    assert solution.objective_value == pytest.approx(
        4
    )


@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_contradictory_zero_constraint(solver):

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((0, 0), "<=", -1),
        ),
    )

    solution = solver(problem)

    assert solution.status == SolutionStatus.INFEASIBLE


# ============================================================
# VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "solver",
    [solve_lp, solve_graphical],
)
def test_invalid_problem(solver):

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1, 2, 3), "<=", 10),
        ),
    )

    with pytest.raises(LPValidationError):

        solver(problem)
