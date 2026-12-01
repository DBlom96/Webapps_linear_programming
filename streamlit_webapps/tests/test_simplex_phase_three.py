
"""
tests/test_simplex_phase_three.py

Tests for simplex metadata, degeneracy,
numerical validation and solution analysis.
"""

from dataclasses import replace

import numpy as np
import pytest

from core.models import (
    AlternativeOptimaStatus,
    Constraint,
    LPProblem,
    SolutionStatus,
    StepType,
    VariableType,
)

from core.simplex import (
    SimplexOptions,
    create_initial_tableau,
    create_standard_tableau,
    is_degenerate_basis,
    is_degenerate_pivot,
    remove_artificial_columns,
    perform_pivot,
    validate_tableau,
    solve_simplex,
)

from core.simplex_analysis import (
    analyse_alternative_optima,
    calculate_objective_value,
    check_solution_feasibility,
    find_zero_reduced_cost_columns,
    verify_simplex_result,
)

from examples.lp_problems import get_problem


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


# ============================================================
# VARIABLE METADATA
# ============================================================

def test_standard_variable_types():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    assert tableau.variable_types == (
        VariableType.DECISION,
        VariableType.DECISION,
        VariableType.SLACK,
        VariableType.SLACK,
        VariableType.SLACK,
    )


def test_legacy_tableau_variable_types():

    tableau = create_initial_tableau(
        get_problem("basic_max")
    )

    assert tableau.variable_types == (
        VariableType.DECISION,
        VariableType.DECISION,
        VariableType.SLACK,
        VariableType.SLACK,
        VariableType.SLACK,
    )


def test_minimisation_variable_types():

    tableau = create_standard_tableau(
        get_problem("basic_min")
    )

    assert tableau.variable_types == (
        VariableType.DECISION,
        VariableType.DECISION,
        VariableType.SURPLUS,
        VariableType.SURPLUS,
        VariableType.ARTIFICIAL,
        VariableType.ARTIFICIAL,
    )


def test_mixed_variable_types():

    tableau = create_standard_tableau(
        get_problem("mixed_constraints")
    )

    assert tableau.variable_types == (
        VariableType.DECISION,
        VariableType.DECISION,
        VariableType.SLACK,
        VariableType.SURPLUS,
        VariableType.ARTIFICIAL,
        VariableType.ARTIFICIAL,
    )


def test_custom_variable_names():

    problem = replace(
        get_problem("basic_min"),
        variable_names=("a1", "s1"),
    )

    tableau = create_standard_tableau(problem)

    assert tableau.variable_types[:2] == (
        VariableType.DECISION,
        VariableType.DECISION,
    )


def test_artificial_metadata_removed():

    tableau = create_standard_tableau(
        get_problem("basic_min")
    )

    perform_pivot(tableau, 1, 1)

    perform_pivot(tableau, 0, 0)

    remove_artificial_columns(tableau)

    assert VariableType.ARTIFICIAL not in (
        tableau.variable_types
    )

    assert len(tableau.variable_types) == 4


@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_step_metadata_dimensions(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    for step in result.steps:

        assert len(step.variable_types) == len(
            step.column_names
        )


# ============================================================
# STEP CLASSIFICATION
# ============================================================

def test_regular_pivot_type():

    result = solve_simplex(
        get_problem("basic_max")
    )

    assert result.steps[0].step_type == (
        StepType.PIVOT
    )


@pytest.mark.parametrize(
    "problem_id, expected_type",
    [
        ("basic_max", StepType.OPTIMAL),
        ("basic_min", StepType.OPTIMAL),
        ("infeasible", StepType.INFEASIBLE),
        ("unbounded", StepType.UNBOUNDED),
    ],
)
def test_terminal_step_type(
    problem_id,
    expected_type,
):

    result = solve_simplex(
        get_problem(problem_id)
    )

    assert result.final_step.step_type == (
        expected_type
    )


def test_phase_transition_type():

    result = solve_simplex(
        get_problem("basic_min")
    )

    transitions = [
        step
        for step in result.steps
        if step.is_phase_transition
    ]

    assert len(transitions) == 1

    assert transitions[0].phase == 1


def test_cleanup_pivot_type():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    result = solve_simplex(problem)

    assert any(
        step.step_type == StepType.CLEANUP_PIVOT
        for step in result.steps
    )


def test_redundant_row_type():

    problem = LPProblem(
        objective=(1, 2),
        constraints=(
            Constraint((1, 1), "=", 4),
            Constraint((2, 2), "=", 8),
        ),
    )

    result = solve_simplex(problem)

    assert any(
        step.step_type == StepType.REDUNDANT_ROW
        for step in result.steps
    )


def test_iteration_limit_type():

    result = solve_simplex(
        get_problem("basic_max"),
        SimplexOptions(max_iterations=0),
    )

    assert result.final_step.step_type == (
        StepType.ITERATION_LIMIT
    )


# ============================================================
# DEGENERACY
# ============================================================

def test_non_degenerate_initial_basis():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    assert not is_degenerate_basis(tableau)


def test_degenerate_initial_basis():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 0),
        ),
    )

    tableau = create_standard_tableau(problem)

    assert is_degenerate_basis(tableau)


def test_zero_length_pivot():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 0),
        ),
    )

    tableau = create_standard_tableau(problem)

    assert is_degenerate_pivot(
        tableau,
        pivot_row=0,
        pivot_column=0,
    )


def test_regular_pivot_not_degenerate():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    assert not is_degenerate_pivot(
        tableau,
        pivot_row=1,
        pivot_column=1,
    )


def test_degenerate_example():

    result = solve_simplex(
        get_problem("degenerate")
    )

    assert result.final_step.is_degenerate

    assert result.degenerate_steps


def test_degenerate_pivot_recorded():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 0),
        ),
    )

    result = solve_simplex(problem)

    assert result.n_iterations == 1

    assert len(result.degenerate_pivots) == 1


def test_cleanup_pivot_is_degenerate():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    result = solve_simplex(problem)

    cleanup = next(
        step
        for step in result.steps
        if step.step_type == StepType.CLEANUP_PIVOT
    )

    assert cleanup.is_degenerate_pivot


# ============================================================
# RESULT PROPERTIES
# ============================================================

def test_phase_one_properties():

    result = solve_simplex(
        get_problem("basic_min")
    )

    assert result.used_phase_one

    assert len(result.phase_one_steps) == 3

    assert len(result.phase_two_steps) == 2

    assert result.n_phase_one_iterations == 2

    assert result.n_phase_two_iterations == 1


def test_phase_one_not_used():

    result = solve_simplex(
        get_problem("basic_max")
    )

    assert not result.used_phase_one

    assert result.phase_one_steps == ()

    assert result.n_phase_one_iterations == 0


@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_iteration_count_consistency(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    assert result.n_iterations == (
        result.n_phase_one_iterations
        + result.n_phase_two_iterations
    )


# ============================================================
# NUMERICAL TABLEAU VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_valid_initial_tableaus(problem_id):

    tableau = create_standard_tableau(
        get_problem(problem_id)
    )

    validate_tableau(tableau)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_tableau_rejected(value):

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    tableau.matrix[0, 0] = value

    with pytest.raises(FloatingPointError):

        validate_tableau(tableau)


def test_negative_rhs_rejected():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    tableau.matrix[0, -1] = -1.0

    with pytest.raises(FloatingPointError):

        validate_tableau(tableau)


def test_duplicate_basis_rejected():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    tableau.basis[1] = tableau.basis[0]

    with pytest.raises(FloatingPointError):

        validate_tableau(tableau)


def test_non_canonical_basis_rejected():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    column = tableau.basis[0]

    tableau.matrix[0, column] = 2.0

    with pytest.raises(FloatingPointError):

        validate_tableau(tableau)


def test_non_canonical_objective_rejected():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    column = tableau.basis[0]

    tableau.matrix[-1, column] = 1.0

    with pytest.raises(FloatingPointError):

        validate_tableau(tableau)


def test_invalid_metadata_rejected():

    tableau = create_standard_tableau(
        get_problem("basic_max")
    )

    tableau.variable_types = (
        VariableType.DECISION,
    )

    with pytest.raises(FloatingPointError):

        validate_tableau(tableau)


# ============================================================
# FEASIBILITY
# ============================================================

def test_feasible_solution():

    report = check_solution_feasibility(
        get_problem("basic_max"),
        (2, 6),
    )

    assert report.is_feasible

    assert report.max_constraint_violation == 0


def test_infeasible_solution():

    report = check_solution_feasibility(
        get_problem("basic_max"),
        (5, 6),
    )

    assert not report.is_feasible

    assert report.violated_constraints == (0, 2)

    assert report.max_constraint_violation == (
        pytest.approx(9)
    )


def test_negative_decision_variable():

    report = check_solution_feasibility(
        get_problem("basic_max"),
        (-1, 0),
    )

    assert not report.is_feasible

    assert report.max_non_negativity_violation == 1


def test_equality_constraint_feasibility():

    report = check_solution_feasibility(
        get_problem("mixed_constraints"),
        (4, 2),
    )

    assert report.is_feasible


def test_non_finite_solution():

    report = check_solution_feasibility(
        get_problem("basic_max"),
        (np.nan, 2),
    )

    assert not report.is_feasible


def test_invalid_solution_dimension():

    with pytest.raises(ValueError):

        check_solution_feasibility(
            get_problem("basic_max"),
            (1,),
        )


def test_relative_tolerance():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 1e9),
        ),
    )

    report = check_solution_feasibility(
        problem,
        (1e9 + 0.1,),
    )

    assert report.is_feasible


def test_original_objective_value():

    assert calculate_objective_value(
        get_problem("basic_max"),
        (2, 6),
    ) == pytest.approx(36)


# ============================================================
# ALTERNATIVE OPTIMA
# ============================================================

def test_unique_optimum():

    problem = get_problem("basic_max")

    result = solve_simplex(problem)

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.status == (
        AlternativeOptimaStatus.UNIQUE
    )


@pytest.mark.parametrize(
    "pivot_rule",
    ["dantzig", "bland"],
)
def test_multiple_optima(pivot_rule):

    problem = get_problem("multiple_optima")

    result = solve_simplex(
        problem,
        SimplexOptions(pivot_rule=pivot_rule),
    )

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.has_alternative

    assert report.alternative_solution is not None

    assert not np.allclose(
        report.alternative_solution,
        result.solution.values,
    )

    assert calculate_objective_value(
        problem,
        report.alternative_solution,
    ) == pytest.approx(12)

    assert check_solution_feasibility(
        problem,
        report.alternative_solution,
    ).is_feasible


def test_zero_reduced_cost_candidates():

    result = solve_simplex(
        get_problem("multiple_optima")
    )

    assert find_zero_reduced_cost_columns(result)


def test_degenerate_candidate_not_proof():

    problem = LPProblem(
        objective=(1, 0),
        constraints=(
            Constraint((1, 0), "<=", 1),
            Constraint((0, 1), "<=", 0),
        ),
    )

    result = solve_simplex(problem)

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.status == (
        AlternativeOptimaStatus.INCONCLUSIVE
    )


def test_unbounded_optimal_face():

    problem = LPProblem(
        objective=(1, 0),
        constraints=(
            Constraint((1, 0), "<=", 1),
        ),
    )

    result = solve_simplex(problem)

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.has_alternative

    assert report.alternative_solution[0] == (
        pytest.approx(1)
    )

    assert report.alternative_solution[1] > 0


@pytest.mark.parametrize(
    "problem_id",
    ["infeasible", "unbounded"],
)
def test_alternative_analysis_not_applicable(
    problem_id,
):

    problem = get_problem(problem_id)

    report = analyse_alternative_optima(
        problem,
        solve_simplex(problem),
    )

    assert report.status == (
        AlternativeOptimaStatus.NOT_APPLICABLE
    )


def test_analysis_does_not_modify_result():

    problem = get_problem("multiple_optima")

    result = solve_simplex(problem)

    original_steps = result.steps

    analyse_alternative_optima(problem, result)

    assert result.steps == original_steps


# ============================================================
# INDEPENDENT VERIFICATION
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    ALL_EXAMPLE_IDS,
)
def test_verify_examples(problem_id):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    report = verify_simplex_result(
        problem,
        result,
    )

    assert report.is_verified, report.message


def test_verify_incorrect_objective():

    problem = get_problem("basic_max")

    result = solve_simplex(problem)

    incorrect = replace(
        result,
        solution=replace(
            result.solution,
            objective_value=100,
        ),
    )

    report = verify_simplex_result(
        problem,
        incorrect,
    )

    assert not report.is_verified

    assert report.objective_matches is False


def test_verify_incorrect_decision_vector():

    problem = get_problem("basic_max")

    result = solve_simplex(problem)

    incorrect = replace(
        result,
        solution=replace(
            result.solution,
            values=(100, 100),
        ),
    )

    report = verify_simplex_result(
        problem,
        incorrect,
    )

    assert not report.is_verified

    assert not report.feasibility.is_feasible


def test_iteration_limit_not_verified():

    problem = get_problem("basic_max")

    result = solve_simplex(
        problem,
        SimplexOptions(max_iterations=0),
    )

    report = verify_simplex_result(
        problem,
        result,
    )

    assert not report.is_verified


# ============================================================
# REPRODUCIBLE GENERATED LP PROBLEMS
# ============================================================

def generate_bounded_problem(
    seed: int,
    n_variables: int = 2,
) -> LPProblem:
    """Generate a feasible, bounded LP with mixed constraints.

    A known feasible point is used to construct the
    constraints. Explicit upper bounds guarantee
    boundedness.
    """

    rng = np.random.default_rng(seed)

    feasible_point = rng.integers(
        0,
        6,
        size=n_variables,
    )

    objective = tuple(
        float(value)
        for value in rng.integers(
            -5,
            6,
            size=n_variables,
        )
    )

    constraints = []

    # Explicit upper bounds.

    for column in range(n_variables):

        coefficients = np.zeros(n_variables)

        coefficients[column] = 1.0

        upper_bound = (
            feasible_point[column]
            + rng.integers(1, 6)
        )

        constraints.append(
            Constraint(
                coefficients=tuple(
                    float(value)
                    for value in coefficients
                ),
                sense="<=",
                rhs=float(upper_bound),
            )
        )

    # Additional mixed constraints.

    for _ in range(4):

        coefficients = rng.integers(
            -4,
            5,
            size=n_variables,
        )

        lhs = float(
            np.dot(
                coefficients,
                feasible_point,
            )
        )

        sense = str(
            rng.choice(["<=", ">=", "="])
        )

        margin = float(rng.integers(0, 5))

        if sense == "<=":

            rhs = lhs + margin

        elif sense == ">=":

            rhs = lhs - margin

        else:

            rhs = lhs

        constraints.append(
            Constraint(
                coefficients=tuple(
                    float(value)
                    for value in coefficients
                ),
                sense=sense,
                rhs=rhs,
            )
        )

    return LPProblem(
        objective=objective,
        constraints=tuple(constraints),
        sense="max" if seed % 2 == 0 else "min",
        name=f"Generated problem {seed}",
    )


@pytest.mark.parametrize("seed", range(50))
@pytest.mark.parametrize(
    "pivot_rule",
    ["dantzig", "bland"],
)
def test_generated_two_dimensional_problems(
    seed,
    pivot_rule,
):

    problem = generate_bounded_problem(
        seed,
        n_variables=2,
    )

    result = solve_simplex(
        problem,
        SimplexOptions(
            pivot_rule=pivot_rule,
            max_iterations=500,
        ),
    )

    assert result.status == SolutionStatus.OPTIMAL

    report = verify_simplex_result(
        problem,
        result,
        tolerance=1e-7,
        relative_tolerance=1e-7,
    )

    assert report.is_verified, (
        f"Seed {seed}, rule {pivot_rule}: "
        f"{report.message}"
    )


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize(
    "n_variables",
    [3, 5],
)
def test_generated_higher_dimensional_problems(
    seed,
    n_variables,
):

    problem = generate_bounded_problem(
        seed,
        n_variables=n_variables,
    )

    result = solve_simplex(
        problem,
        SimplexOptions(max_iterations=500),
    )

    assert result.status == SolutionStatus.OPTIMAL

    report = verify_simplex_result(
        problem,
        result,
        tolerance=1e-7,
        relative_tolerance=1e-7,
    )

    assert report.is_verified


@pytest.mark.parametrize("seed", range(20))
def test_generated_infeasible_problems(seed):

    problem = generate_bounded_problem(seed)

    problem = replace(
        problem,
        constraints=problem.constraints + (
            Constraint((1, 0), "<=", 1),
            Constraint((1, 0), ">=", 2),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.INFEASIBLE

    assert verify_simplex_result(
        problem,
        result,
    ).is_verified


@pytest.mark.parametrize("seed", range(20))
def test_generated_unbounded_problems(seed):

    rng = np.random.default_rng(seed)

    lower_bound = float(
        rng.integers(0, 10)
    )

    coefficient = float(
        rng.integers(1, 10)
    )

    problem = LPProblem(
        objective=(coefficient, 1),
        constraints=(
            Constraint(
                (1, 0),
                ">=",
                lower_bound,
            ),
            Constraint(
                (0, 1),
                "<=",
                5,
            ),
        ),
    )

    result = solve_simplex(problem)

    assert result.status == SolutionStatus.UNBOUNDED

    assert verify_simplex_result(
        problem,
        result,
    ).is_verified
