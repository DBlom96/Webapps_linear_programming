
"""
tests/test_simplex.py

Tests for stage 1 of the educational simplex solver.
"""

from dataclasses import replace

import numpy as np
import pytest

from core.models import (
    Constraint,
    LPProblem,
    SolutionStatus,
)

from core.solver import solve_lp

from core.simplex import (
    SimplexOptions,
    UnsupportedSimplexProblemError,
    get_unsupported_reasons,
    is_supported_problem,
    create_slack_names,
    create_initial_tableau,
    extract_full_solution,
    extract_decision_solution,
    calculate_reduced_costs,
    select_entering_variable,
    calculate_ratios,
    select_leaving_variable,
    perform_pivot,
    create_simplex_step,
    solve_simplex,
)

from examples.lp_problems import get_problem


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def problem():

    return get_problem("basic_max")


@pytest.fixture
def tableau(problem):

    return create_initial_tableau(problem)


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_options():

    options = SimplexOptions()

    assert options.tolerance == 1e-9

    assert options.max_iterations == 1000

    assert options.pivot_rule == "dantzig"

    assert options.prevent_cycling


@pytest.mark.parametrize(
    "changes",
    [
        {"tolerance": 0},
        {"tolerance": -1},
        {"tolerance": float("nan")},
        {"tolerance": float("inf")},
        {"max_iterations": -1},
        {"max_iterations": 1.5},
        {"max_iterations": True},
        {"pivot_rule": "unknown"},
    ],
)
def test_invalid_options(changes):

    with pytest.raises(ValueError):

        SimplexOptions(**changes)


# ============================================================
# SUPPORTED PROBLEMS
# ============================================================

@pytest.mark.parametrize(
    "problem_id, expected",
    [
        ("basic_max", True),
        ("basic_min", False),
        ("redundant", True),
        ("multiple_optima", True),
        ("infeasible", False),
        ("unbounded", False),
        ("degenerate", True),
        ("mixed_constraints", False),
    ],
)
def test_supported_problems(
    problem_id,
    expected,
):

    assert is_supported_problem(
        get_problem(problem_id)
    ) == expected


def test_negative_rhs(problem):

    updated = replace(
        problem,
        constraints=(
            Constraint((1, 0), "<=", -1),
        ),
    )

    assert not is_supported_problem(updated)

    assert len(
        get_unsupported_reasons(updated)
    ) == 1


@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_min",
        "infeasible",
        "unbounded",
        "mixed_constraints",
    ],
)
def test_reject_unsupported_problem(problem_id):

    with pytest.raises(
        UnsupportedSimplexProblemError
    ):

        create_initial_tableau(
            get_problem(problem_id)
        )


# ============================================================
# SLACK VARIABLE NAMES
# ============================================================

def test_slack_names(problem):

    assert create_slack_names(problem) == (
        "s1",
        "s2",
        "s3",
    )


def test_slack_name_collision(problem):

    updated = replace(
        problem,
        variable_names=("s1", "s3"),
    )

    assert create_slack_names(updated) == (
        "s2",
        "s4",
        "s5",
    )


# ============================================================
# INITIAL TABLEAU
# ============================================================

def test_initial_tableau_shape(tableau):

    assert tableau.matrix.shape == (4, 6)

    assert tableau.n_constraints == 3

    assert tableau.n_variables == 5


def test_initial_tableau_values(tableau):

    expected = np.array(
        [
            [1, 0, 1, 0, 0, 4],
            [0, 2, 0, 1, 0, 12],
            [3, 2, 0, 0, 1, 18],
            [-3, -5, 0, 0, 0, 0],
        ],
        dtype=float,
    )

    np.testing.assert_allclose(
        tableau.matrix,
        expected,
    )


def test_initial_basis(tableau):

    assert tableau.basis == [2, 3, 4]

    assert tableau.basic_variables == (
        "s1",
        "s2",
        "s3",
    )


def test_initial_column_names(tableau):

    assert tableau.column_names == (
        "x1",
        "x2",
        "s1",
        "s2",
        "s3",
    )


def test_initial_objective_row(tableau):

    np.testing.assert_allclose(
        tableau.objective_row,
        [-3, -5, 0, 0, 0],
    )


def test_initial_rhs(tableau):

    np.testing.assert_allclose(
        tableau.rhs,
        [4, 12, 18],
    )


# ============================================================
# SOLUTION EXTRACTION
# ============================================================

def test_initial_full_solution(tableau):

    assert extract_full_solution(tableau) == (
        0, 0, 4, 12, 18
    )


def test_initial_decision_solution(tableau):

    assert extract_decision_solution(
        tableau
    ) == (0, 0)


def test_initial_objective_value(tableau):

    assert tableau.objective_value == 0


def test_initial_reduced_costs(tableau):

    assert calculate_reduced_costs(
        tableau
    ) == (3, 5, 0, 0, 0)


# ============================================================
# ENTERING VARIABLE
# ============================================================

def test_dantzig_entering_variable(tableau):

    assert select_entering_variable(
        tableau
    ) == 1


def test_bland_entering_variable(tableau):

    options = SimplexOptions(
        pivot_rule="bland"
    )

    assert select_entering_variable(
        tableau,
        options,
    ) == 0


def test_no_entering_variable(tableau):

    tableau.matrix[-1, :-1] = 0

    assert select_entering_variable(
        tableau
    ) is None


def test_entering_variable_tolerance(tableau):

    tableau.matrix[-1, :-1] = 0

    tableau.matrix[-1, 0] = -1e-12

    assert select_entering_variable(
        tableau
    ) is None


# ============================================================
# RATIO TEST
# ============================================================

def test_first_ratio_test(tableau):

    assert calculate_ratios(
        tableau,
        entering_column=1,
    ) == (None, 6.0, 9.0)


def test_second_ratio_test(tableau):

    perform_pivot(tableau, 1, 1)

    assert calculate_ratios(
        tableau,
        entering_column=0,
    ) == (4.0, None, 2.0)


def test_zero_ratio(tableau):

    tableau.matrix[1, -1] = 0

    ratios = calculate_ratios(
        tableau,
        entering_column=1,
    )

    assert ratios[1] == 0


def test_negative_pivot_column(tableau):

    tableau.matrix[:-1, 1] = -1

    assert calculate_ratios(
        tableau,
        entering_column=1,
    ) == (None, None, None)


def test_invalid_ratio_column(tableau):

    with pytest.raises(IndexError):

        calculate_ratios(
            tableau,
            entering_column=99,
        )


# ============================================================
# LEAVING VARIABLE
# ============================================================

def test_select_leaving_variable(tableau):

    ratios = calculate_ratios(
        tableau,
        entering_column=1,
    )

    assert select_leaving_variable(
        tableau,
        ratios,
    ) == 1


def test_no_leaving_variable(tableau):

    assert select_leaving_variable(
        tableau,
        (None, None, None),
    ) is None


def test_dantzig_ratio_tie(tableau):

    assert select_leaving_variable(
        tableau,
        (2.0, 2.0, 3.0),
    ) == 0


def test_bland_ratio_tie(tableau):

    tableau.basis = [4, 2, 3]

    options = SimplexOptions(
        pivot_rule="bland"
    )

    assert select_leaving_variable(
        tableau,
        (2.0, 2.0, 3.0),
        options,
    ) == 1


# ============================================================
# PIVOT OPERATIONS
# ============================================================

def test_first_pivot(tableau):

    perform_pivot(
        tableau,
        pivot_row=1,
        pivot_column=1,
    )

    expected = np.array(
        [
            [1, 0, 1, 0, 0, 4],
            [0, 1, 0, 0.5, 0, 6],
            [3, 0, 0, -1, 1, 6],
            [-3, 0, 0, 2.5, 0, 30],
        ]
    )

    np.testing.assert_allclose(
        tableau.matrix,
        expected,
        atol=1e-9,
    )


def test_first_pivot_basis(tableau):

    perform_pivot(tableau, 1, 1)

    assert tableau.basis == [2, 1, 4]

    assert tableau.basic_variables == (
        "s1",
        "x2",
        "s3",
    )


def test_first_pivot_solution(tableau):

    perform_pivot(tableau, 1, 1)

    assert extract_decision_solution(
        tableau
    ) == pytest.approx((0, 6))

    assert tableau.objective_value == (
        pytest.approx(30)
    )


def test_second_pivot(tableau):

    perform_pivot(tableau, 1, 1)

    perform_pivot(tableau, 2, 0)

    expected = np.array(
        [
            [0, 0, 1, 1/3, -1/3, 2],
            [0, 1, 0, 1/2, 0, 6],
            [1, 0, 0, -1/3, 1/3, 2],
            [0, 0, 0, 3/2, 1, 36],
        ]
    )

    np.testing.assert_allclose(
        tableau.matrix,
        expected,
        atol=1e-9,
    )


def test_final_basis(tableau):

    perform_pivot(tableau, 1, 1)

    perform_pivot(tableau, 2, 0)

    assert tableau.basis == [2, 1, 0]


def test_pivot_column_is_unit_vector(tableau):

    perform_pivot(tableau, 1, 1)

    np.testing.assert_allclose(
        tableau.matrix[:, 1],
        [0, 1, 0, 0],
    )


def test_zero_pivot_rejected(tableau):

    with pytest.raises(ValueError):

        perform_pivot(tableau, 0, 1)


def test_basic_entering_variable_rejected(tableau):

    with pytest.raises(ValueError):

        perform_pivot(tableau, 0, 2)


@pytest.mark.parametrize(
    "row, column",
    [
        (-1, 1),
        (3, 1),
        (1, -1),
        (1, 5),
    ],
)
def test_invalid_pivot_indices(
    tableau,
    row,
    column,
):

    with pytest.raises(IndexError):

        perform_pivot(
            tableau,
            row,
            column,
        )


# ============================================================
# SIMPLEX STEP SNAPSHOTS
# ============================================================

def test_initial_step(tableau):

    step = create_simplex_step(
        tableau,
        iteration=0,
        pivot_row=1,
        pivot_column=1,
        ratios=(None, 6.0, 9.0),
    )

    assert step.iteration == 0

    assert step.phase == 2

    assert step.solution == (0, 0)

    assert step.objective_value == 0

    assert step.pivot_value == 2

    assert step.entering_variable == "x2"

    assert step.leaving_variable == "s2"

    assert step.basic_variables == (
        "s1",
        "s2",
        "s3",
    )


def test_snapshot_is_independent(tableau):

    step = create_simplex_step(
        tableau,
        iteration=0,
    )

    perform_pivot(tableau, 1, 1)

    assert step.tableau[-1][-1] == 0

    assert step.basis == (2, 3, 4)

    assert tableau.objective_value == 30


def test_snapshot_reduced_costs(tableau):

    step = create_simplex_step(
        tableau,
        iteration=0,
    )

    assert step.reduced_costs == (
        3, 5, 0, 0, 0
    )


# ============================================================
# COMPLETE SIMPLEX ALGORITHM
# ============================================================

def test_basic_max_solution(problem):

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((2, 6))
    )

    assert result.solution.objective_value == (
        pytest.approx(36)
    )


def test_basic_max_iterations(problem):

    result = solve_simplex(problem)

    assert result.n_iterations == 2

    assert len(result.steps) == 3


def test_basic_max_path(problem):

    result = solve_simplex(problem)

    expected = [
        (0, 0),
        (0, 6),
        (2, 6),
    ]

    for step, point in zip(
        result.steps,
        expected,
        strict=True,
    ):

        assert step.solution == pytest.approx(
            point
        )


def test_objective_progression(problem):

    result = solve_simplex(problem)

    values = [
        step.objective_value
        for step in result.steps
    ]

    assert values == pytest.approx(
        [0, 30, 36]
    )


def test_pivot_metadata(problem):

    result = solve_simplex(problem)

    first, second, final = result.steps

    assert first.entering_variable == "x2"

    assert first.leaving_variable == "s2"

    assert first.pivot_value == 2

    assert second.entering_variable == "x1"

    assert second.leaving_variable == "s3"

    assert second.pivot_value == 3

    assert final.pivot_row is None

    assert final.pivot_column is None


def test_final_step(problem):

    result = solve_simplex(problem)

    assert result.final_step == result.steps[-1]

    assert result.final_step.objective_value == (
        pytest.approx(36)
    )


# ============================================================
# OTHER SUPPORTED EXAMPLES
# ============================================================

@pytest.mark.parametrize(
    "problem_id, expected_point, expected_z",
    [
        ("redundant", (4, 3), 18),
        ("degenerate", (2, 2), 10),
    ],
)
def test_supported_examples(
    problem_id,
    expected_point,
    expected_z,
):

    result = solve_simplex(
        get_problem(problem_id)
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx(expected_point)
    )

    assert result.solution.objective_value == (
        pytest.approx(expected_z)
    )


def test_multiple_optimal_solutions():

    result = solve_simplex(
        get_problem("multiple_optima")
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == (
        pytest.approx(12)
    )

    x1, x2 = result.solution.values

    assert x1 + x2 == pytest.approx(6)

    assert 2 <= x1 <= 4

    assert 2 <= x2 <= 4


# ============================================================
# UNBOUNDED PROBLEMS
# ============================================================

def test_unbounded_problem():

    problem = LPProblem(
        objective=(3, 2),
        constraints=(
            Constraint((1, -1), "<=", 4),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == (
        SolutionStatus.UNBOUNDED
    )

    assert result.solution.values is None

    assert result.solution.objective_value is None

    assert result.final_step.pivot_row is None

    assert result.final_step.pivot_column is not None


def test_unbounded_without_constraints():

    problem = LPProblem(
        objective=(3, 2),
        constraints=(),
    )

    result = solve_simplex(problem)

    assert result.status == (
        SolutionStatus.UNBOUNDED
    )

    assert result.n_iterations == 0


# ============================================================
# SPECIAL CASES
# ============================================================

def test_zero_objective(problem):

    updated = replace(
        problem,
        objective=(0, 0),
    )

    result = solve_simplex(updated)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == 0

    assert result.n_iterations == 0


def test_negative_objective(problem):

    updated = replace(
        problem,
        objective=(-3, -5),
    )

    result = solve_simplex(updated)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (0, 0)

    assert result.solution.objective_value == 0


def test_optimal_without_constraints():

    problem = LPProblem(
        objective=(-3, -2),
        constraints=(),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (0, 0)


def test_zero_rhs():

    problem = LPProblem(
        objective=(1, 1),
        constraints=(
            Constraint((1, 0), "<=", 0),
            Constraint((0, 1), "<=", 2),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((0, 2))
    )

    assert result.solution.objective_value == (
        pytest.approx(2)
    )


def test_three_decision_variables():

    problem = LPProblem(
        objective=(1, 2, 3),
        constraints=(
            Constraint((1, 0, 0), "<=", 2),
            Constraint((0, 1, 0), "<=", 3),
            Constraint((0, 0, 1), "<=", 4),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((2, 3, 4))
    )

    assert result.solution.objective_value == (
        pytest.approx(20)
    )


# ============================================================
# ITERATION LIMIT
# ============================================================

@pytest.mark.parametrize(
    "limit",
    [0, 1],
)
def test_iteration_limit(problem, limit):

    result = solve_simplex(
        problem,
        SimplexOptions(
            max_iterations=limit,
        ),
    )

    assert result.status == (
        SolutionStatus.ITERATION_LIMIT
    )

    assert result.n_iterations == limit

    assert len(result.steps) == limit + 1


def test_exact_iteration_limit(problem):

    result = solve_simplex(
        problem,
        SimplexOptions(
            max_iterations=2,
        ),
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.n_iterations == 2


# ============================================================
# CYCLING
# ============================================================

@pytest.fixture
def cycling_problem():
    """Classic cycling example for Dantzig's rule."""

    return LPProblem(
        objective=(10, -57, -9, -24),
        constraints=(
            Constraint(
                (0.5, -5.5, -2.5, 9),
                "<=",
                0,
            ),
            Constraint(
                (0.5, -1.5, -0.5, 1),
                "<=",
                0,
            ),
            Constraint(
                (1, 0, 0, 0),
                "<=",
                1,
            ),
        ),
    )


def test_cycling_without_prevention(
    cycling_problem,
):

    result = solve_simplex(
        cycling_problem,
        SimplexOptions(
            max_iterations=20,
            prevent_cycling=False,
        ),
    )

    assert result.status == (
        SolutionStatus.ITERATION_LIMIT
    )


def test_automatic_cycling_prevention(
    cycling_problem,
):

    result = solve_simplex(
        cycling_problem,
        SimplexOptions(
            max_iterations=100,
            prevent_cycling=True,
        ),
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == (
        pytest.approx(1)
    )

    assert any(
        "Switching to Bland" in step.explanation
        for step in result.steps
    )


def test_bland_rule_cycling_problem(
    cycling_problem,
):

    result = solve_simplex(
        cycling_problem,
        SimplexOptions(
            pivot_rule="bland",
            max_iterations=100,
        ),
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == (
        pytest.approx(1)
    )


# ============================================================
# VERIFICATION AGAINST SCIPY
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_max",
        "redundant",
        "multiple_optima",
        "degenerate",
    ],
)
@pytest.mark.parametrize(
    "pivot_rule",
    ["dantzig", "bland"],
)
def test_against_scipy(
    problem_id,
    pivot_rule,
):

    problem = get_problem(problem_id)

    reference = solve_lp(problem)

    result = solve_simplex(
        problem,
        SimplexOptions(
            pivot_rule=pivot_rule,
        ),
    )

    assert result.status == reference.status

    assert result.solution.objective_value == (
        pytest.approx(
            reference.objective_value
        )
    )


# ============================================================
# MATHEMATICAL INVARIANTS
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_max",
        "redundant",
        "multiple_optima",
        "degenerate",
    ],
)
def test_basis_columns_remain_identity(
    problem_id,
):

    result = solve_simplex(
        get_problem(problem_id)
    )

    for step in result.steps:

        matrix = np.asarray(
            step.tableau
        )

        basis_matrix = matrix[
            :-1,
            list(step.basis),
        ]

        expected = np.eye(
            len(step.basis)
        )

        np.testing.assert_allclose(
            basis_matrix,
            expected,
            atol=1e-9,
        )

        np.testing.assert_allclose(
            matrix[-1, list(step.basis)],
            0,
            atol=1e-9,
        )


@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_max",
        "redundant",
        "multiple_optima",
        "degenerate",
    ],
)
def test_all_intermediate_solutions_feasible(
    problem_id,
):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    for step in result.steps:

        values = np.asarray(
            step.solution
        )

        assert np.all(
            values >= -1e-9
        )

        for constraint in problem.constraints:

            lhs = np.dot(
                constraint.coefficients,
                values,
            )

            assert lhs <= constraint.rhs + 1e-9


@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_max",
        "redundant",
        "multiple_optima",
        "degenerate",
    ],
)
def test_objective_values_consistent(
    problem_id,
):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    for step in result.steps:

        expected = np.dot(
            problem.objective,
            step.solution,
        )

        assert step.objective_value == (
            pytest.approx(expected)
        )


def test_objective_never_decreases(problem):

    result = solve_simplex(problem)

    values = [
        step.objective_value
        for step in result.steps
    ]

    assert all(
        current >= previous - 1e-9
        for previous, current
        in zip(values, values[1:])
    )
