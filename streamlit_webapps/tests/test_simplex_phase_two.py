
"""
tests/test_simplex_phase_two.py

Tests for the two-phase simplex algorithm.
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
    normalise_constraint,
    normalise_problem,
    requires_phase_one,
    create_standard_tableau,
    calculate_artificial_sum,
    set_tableau_objective,
    extract_full_solution,
    restore_original_objective,
    remove_artificial_columns,
    perform_pivot,
    solve_simplex,
)

from examples.lp_problems import get_problem


# ============================================================
# NORMALISATION
# ============================================================

@pytest.mark.parametrize(
    "sense, expected_sense",
    [
        ("<=", ">="),
        (">=", "<="),
        ("=", "="),
    ],
)
def test_negative_rhs_normalisation(
    sense,
    expected_sense,
):

    constraint = Constraint(
        coefficients=(-2, 3),
        sense=sense,
        rhs=-6,
        name="C1",
    )

    result = normalise_constraint(constraint)

    assert result.coefficients == (2, -3)
    assert result.sense == expected_sense
    assert result.rhs == 6
    assert result.name == "C1"


@pytest.mark.parametrize("rhs", [0, 5])
def test_non_negative_rhs_unchanged(rhs):

    constraint = Constraint(
        (1, 2),
        "<=",
        rhs,
    )

    assert normalise_constraint(
        constraint
    ) == constraint


def test_normalise_problem_preserves_original():

    problem = LPProblem(
        objective=(1, 2),
        constraints=(
            Constraint((-1, 0), "<=", -3),
        ),
    )

    normalised = normalise_problem(problem)

    assert problem.constraints[0].rhs == -3
    assert normalised.constraints[0].rhs == 3

    assert normalised.constraints[0].sense == ">="

    assert normalised.objective == problem.objective


# ============================================================
# PHASE I REQUIREMENT
# ============================================================

@pytest.mark.parametrize(
    "problem_id, expected",
    [
        ("basic_max", False),
        ("basic_min", True),
        ("redundant", False),
        ("multiple_optima", False),
        ("infeasible", True),
        ("unbounded", True),
        ("degenerate", False),
        ("mixed_constraints", True),
    ],
)
def test_requires_phase_one(
    problem_id,
    expected,
):

    assert requires_phase_one(
        get_problem(problem_id)
    ) == expected


# ============================================================
# GENERAL TABLEAU
# ============================================================

def test_standard_max_tableau():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    assert tableau.phase == 2

    assert tableau.artificial_columns == ()

    assert tableau.basis == [2, 3, 4]

    np.testing.assert_allclose(
        tableau.matrix,
        [
            [1, 0, 1, 0, 0, 4],
            [0, 2, 0, 1, 0, 12],
            [3, 2, 0, 0, 1, 18],
            [-3, -5, 0, 0, 0, 0],
        ],
    )


def test_standard_min_tableau():

    tableau = create_standard_tableau(
        get_problem("basic_min")
    )

    assert tableau.phase == 1

    assert tableau.column_names == (
        "x1", "x2", "s1", "s2", "a1", "a2"
    )

    assert tableau.basis == [4, 5]

    assert tableau.artificial_columns == (4, 5)

    np.testing.assert_allclose(
        tableau.matrix,
        [
            [1, 1, -1, 0, 1, 0, 4],
            [1, 2, 0, -1, 0, 1, 6],
            [-2, -3, 1, 1, 0, 0, -10],
        ],
    )


def test_artificial_sum():

    tableau = create_standard_tableau(
        get_problem("basic_min")
    )

    assert calculate_artificial_sum(
        tableau
    ) == pytest.approx(10)


def test_mixed_tableau():

    tableau = create_standard_tableau(
        get_problem("mixed_constraints")
    )

    assert tableau.phase == 1

    assert tableau.column_names == (
        "x1", "x2", "s1", "s2", "a1", "a2"
    )

    assert tableau.basis == [2, 4, 5]

    np.testing.assert_allclose(
        tableau.matrix,
        [
            [1, 1, 1, 0, 0, 0, 6],
            [1, 0, 0, -1, 1, 0, 2],
            [1, 2, 0, 0, 0, 1, 8],
            [-2, -2, 0, 1, 0, 0, -10],
        ],
    )


def test_auxiliary_names_are_unique():

    problem = replace(
        get_problem("basic_min"),
        variable_names=("s1", "a1"),
    )

    tableau = create_standard_tableau(problem)

    assert len(tableau.column_names) == len(
        set(tableau.column_names)
    )


def test_minimisation_without_artificial_variables():

    problem = LPProblem(
        objective=(-3, -2),
        sense="min",
        constraints=(
            Constraint((1, 0), "<=", 4),
            Constraint((0, 1), "<=", 3),
        ),
    )

    tableau = create_standard_tableau(problem)

    assert tableau.phase == 2

    assert tableau.objective_multiplier == -1

    assert tableau.artificial_columns == ()


def test_invalid_objective_length():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    with pytest.raises(ValueError):

        set_tableau_objective(
            tableau,
            (1, 2),
        )


# ============================================================
# CANONICAL OBJECTIVE
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_max",
        "basic_min",
        "mixed_constraints",
    ],
)
def test_initial_basis_is_canonical(problem_id):

    tableau = create_standard_tableau(
        get_problem(problem_id)
    )

    np.testing.assert_allclose(
        tableau.matrix[:-1, tableau.basis],
        np.eye(tableau.n_constraints),
        atol=1e-9,
    )

    np.testing.assert_allclose(
        tableau.matrix[-1, tableau.basis],
        0,
        atol=1e-9,
    )


def test_restore_minimisation_objective():

    problem = get_problem("basic_min")

    tableau = create_standard_tableau(problem)

    perform_pivot(tableau, 1, 1)

    perform_pivot(tableau, 0, 0)

    remove_artificial_columns(tableau)

    restore_original_objective(
        tableau,
        problem,
    )

    assert tableau.phase == 2

    assert tableau.objective_multiplier == -1

    np.testing.assert_allclose(
        tableau.matrix[-1],
        [0, 0, 4, -1, -10],
        atol=1e-9,
    )


# ============================================================
# ALL EXISTING EXAMPLES
# ============================================================

@pytest.mark.parametrize(
    "problem_id, expected_z",
    [
        ("basic_max", 36),
        ("basic_min", 8),
        ("redundant", 18),
        ("multiple_optima", 12),
        ("degenerate", 10),
        ("mixed_constraints", 22),
    ],
)
@pytest.mark.parametrize(
    "pivot_rule",
    ["dantzig", "bland"],
)
def test_optimal_examples(
    problem_id,
    expected_z,
    pivot_rule,
):

    problem = get_problem(problem_id)

    result = solve_simplex(
        problem,
        SimplexOptions(
            pivot_rule=pivot_rule,
        ),
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == (
        pytest.approx(expected_z)
    )


@pytest.mark.parametrize(
    "problem_id, expected_status",
    [
        ("infeasible", SolutionStatus.INFEASIBLE),
        ("unbounded", SolutionStatus.UNBOUNDED),
    ],
)
@pytest.mark.parametrize(
    "pivot_rule",
    ["dantzig", "bland"],
)
def test_non_optimal_examples(
    problem_id,
    expected_status,
    pivot_rule,
):

    result = solve_simplex(
        get_problem(problem_id),
        SimplexOptions(
            pivot_rule=pivot_rule,
        ),
    )

    assert result.status == expected_status

    assert result.solution.values is None

    assert result.solution.objective_value is None


def test_basic_min_solution():

    result = solve_simplex(
        get_problem("basic_min")
    )

    assert result.solution.values == (
        pytest.approx((0, 4))
    )


def test_mixed_solution():

    result = solve_simplex(
        get_problem("mixed_constraints")
    )

    assert result.solution.values == (
        pytest.approx((4, 2))
    )


# ============================================================
# PHASE HISTORY
# ============================================================

def test_phase_one_skipped():

    result = solve_simplex(
        get_problem("basic_max")
    )

    assert all(
        step.phase == 2
        for step in result.steps
    )

    assert result.n_iterations == 2

    assert len(result.steps) == 3


def test_both_phases_present():

    result = solve_simplex(
        get_problem("basic_min")
    )

    phases = [
        step.phase
        for step in result.steps
    ]

    assert phases == [1, 1, 1, 2, 2]

    assert result.n_iterations == 3


def test_phase_one_objective_progression():

    result = solve_simplex(
        get_problem("basic_min")
    )

    values = [
        step.objective_value
        for step in result.steps
        if step.phase == 1
    ]

    assert values == pytest.approx(
        [10, 1, 0]
    )


def test_phase_two_objective_progression():

    result = solve_simplex(
        get_problem("basic_min")
    )

    values = [
        step.objective_value
        for step in result.steps
        if step.phase == 2
    ]

    assert values == pytest.approx(
        [10, 8]
    )


def test_artificial_columns_removed():

    result = solve_simplex(
        get_problem("basic_min")
    )

    for step in result.steps:

        if step.phase == 2:

            assert step.column_names == (
                "x1", "x2", "s1", "s2"
            )


def test_infeasible_problem_never_reaches_phase_two():

    result = solve_simplex(
        get_problem("infeasible")
    )

    assert all(
        step.phase == 1
        for step in result.steps
    )


def test_infeasible_artificial_objective():

    result = solve_simplex(
        get_problem("infeasible")
    )

    assert result.final_step.objective_value == (
        pytest.approx(2)
    )


# ============================================================
# NEGATIVE RHS
# ============================================================

def test_negative_rhs_feasible():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "<=", -2),
            Constraint((1,), "<=", 5),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((5,))
    )


def test_negative_rhs_infeasible():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", -1),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.INFEASIBLE


def test_negative_rhs_no_artificial_needed():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), ">=", -4),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((4,))
    )

    assert all(
        step.phase == 2
        for step in result.steps
    )


# ============================================================
# EQUALITY CONSTRAINTS
# ============================================================

def test_single_equality():

    problem = LPProblem(
        objective=(3, 2),
        constraints=(
            Constraint((1, 1), "=", 4),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((4, 0))
    )

    assert result.solution.objective_value == (
        pytest.approx(12)
    )


def test_contradictory_equalities():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "=", 2),
            Constraint((1,), "=", 3),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.INFEASIBLE


def test_redundant_equalities():

    problem = LPProblem(
        objective=(3, 2),
        constraints=(
            Constraint((1, 1), "=", 4),
            Constraint((2, 2), "=", 8),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == (
        pytest.approx(12)
    )

    # One redundant row must have been removed.

    assert len(result.final_step.basis) == 1

    assert len(result.final_step.tableau) == 2


def test_zero_equality():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((0,), "=", 0),
            Constraint((1,), "<=", 4),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((4,))
    )


def test_impossible_zero_equality():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((0,), "=", 1),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.INFEASIBLE


# ============================================================
# PHASE I CLEANUP
# ============================================================

def test_negative_cleanup_pivot():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((0,))
    )

    assert any(
        step.pivot_value is not None
        and step.pivot_value < 0
        for step in result.steps
    )

    assert result.n_iterations == 1


def test_cleanup_respects_iteration_limit():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    result = solve_simplex(
        problem,
        SimplexOptions(
            max_iterations=0,
        ),
    )

    assert result.status == (
        SolutionStatus.ITERATION_LIMIT
    )

    assert result.n_iterations == 0


def test_cannot_remove_basic_artificial_columns():

    tableau = create_standard_tableau(
        get_problem("basic_min")
    )

    with pytest.raises(ValueError):

        remove_artificial_columns(tableau)


# ============================================================
# GLOBAL ITERATION LIMIT
# ============================================================

@pytest.mark.parametrize("limit", [0, 1, 2])
def test_global_iteration_limit(limit):

    result = solve_simplex(
        get_problem("basic_min"),
        SimplexOptions(
            max_iterations=limit,
        ),
    )

    assert result.status == (
        SolutionStatus.ITERATION_LIMIT
    )

    assert result.n_iterations == limit


def test_exact_global_iteration_limit():

    result = solve_simplex(
        get_problem("basic_min"),
        SimplexOptions(
            max_iterations=3,
        ),
    )

    assert result.status == SolutionStatus.OPTIMAL

    assert result.n_iterations == 3


# ============================================================
# ADDITIONAL MINIMISATION PROBLEMS
# ============================================================

def test_minimisation_without_phase_one():

    problem = LPProblem(
        objective=(-3, -2),
        sense="min",
        constraints=(
            Constraint((1, 0), "<=", 4),
            Constraint((0, 1), "<=", 3),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.values == (
        pytest.approx((4, 3))
    )

    assert result.solution.objective_value == (
        pytest.approx(-18)
    )


def test_unbounded_minimisation():

    problem = LPProblem(
        objective=(-1,),
        sense="min",
        constraints=(),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.UNBOUNDED


def test_minimisation_zero_objective():

    problem = replace(
        get_problem("basic_min"),
        objective=(0, 0),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.OPTIMAL

    assert result.solution.objective_value == 0


# ============================================================
# SCIPY VERIFICATION
# ============================================================

ALL_EXAMPLE_IDS = [
    "basic_max",
    "basic_min",
    "redundant",
    "multiple_optima",
    "infeasible",
    "unbounded",
    "degenerate",
    "mixed_constraints",
]


@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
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

    if reference.is_optimal:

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
    ALL_EXAMPLE_IDS,
)
def test_canonical_basis_throughout(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    for step in result.steps:

        matrix = np.asarray(step.tableau)

        basis = list(step.basis)

        np.testing.assert_allclose(
            matrix[:-1, basis],
            np.eye(len(basis)),
            atol=1e-9,
        )

        np.testing.assert_allclose(
            matrix[-1, basis],
            0,
            atol=1e-9,
        )

        assert np.all(
            matrix[:-1, -1] >= -1e-9
        )


@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_phase_two_solutions_are_feasible(
    problem_id,
):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    for step in result.steps:

        if step.phase != 2:
            continue

        values = np.asarray(step.solution)

        assert np.all(values >= -1e-9)

        for constraint in problem.constraints:

            lhs = np.dot(
                constraint.coefficients,
                values,
            )

            if constraint.sense == "<=":

                assert lhs <= (
                    constraint.rhs + 1e-9
                )

            elif constraint.sense == ">=":

                assert lhs >= (
                    constraint.rhs - 1e-9
                )

            else:

                assert lhs == pytest.approx(
                    constraint.rhs,
                    abs=1e-9,
                )


@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_phase_two_objective_consistency(
    problem_id,
):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    for step in result.steps:

        if step.phase != 2:
            continue

        expected = np.dot(
            problem.objective,
            step.solution,
        )

        assert step.objective_value == (
            pytest.approx(expected)
        )


@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_objective_progression_by_phase(
    problem_id,
):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    for phase in (1, 2):

        values = [
            step.objective_value
            for step in result.steps
            if step.phase == phase
        ]

        minimise = (
            phase == 1
            or problem.sense == "min"
        )

        for previous, current in zip(
            values,
            values[1:],
        ):

            if minimise:

                assert current <= previous + 1e-9

            else:

                assert current >= previous - 1e-9
