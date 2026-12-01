
"""
tests/test_validation.py

Unit tests for the LP validation module.
"""

import pytest

from core.models import Constraint, LPProblem

from core.validation import (
    LPValidationError,
    is_valid_number,
    validate_problem,
    validate_graphical_problem,
    require_valid_problem,
)

from examples.lp_problems import get_all_problems


# ============================================================
# PREDEFINED EXAMPLES
# ============================================================

@pytest.mark.parametrize(
    "problem_id, problem",
    list(get_all_problems().items()),
)
def test_predefined_problems(problem_id, problem):

    result = validate_problem(problem)

    assert result.is_valid, (
        f"Example '{problem_id}' failed validation."
    )


# ============================================================
# NUMERICAL VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "value",
    [0, 1, -1, 2.5, -3.5],
)
def test_valid_numbers(value):

    assert is_valid_number(value)


@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
        "5",
        None,
        True,
    ],
)
def test_invalid_numbers(value):

    assert not is_valid_number(value)


# ============================================================
# INVALID PROBLEMS
# ============================================================

def test_empty_objective():

    problem = LPProblem(
        objective=(),
        constraints=(),
    )

    result = validate_problem(problem)

    assert not result.is_valid


def test_incorrect_coefficient_count():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1, 2, 3), "<=", 10),
        ),
    )

    result = validate_problem(problem)

    assert not result.is_valid
    assert len(result.errors) == 1


def test_invalid_constraint_sense():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1, 2), ">", 10),
        ),
    )

    result = validate_problem(problem)

    assert not result.is_valid


def test_invalid_objective_sense():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
        sense="maximize",
    )

    result = validate_problem(problem)

    assert not result.is_valid


def test_invalid_rhs():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1, 2), "<=", float("inf")),
        ),
    )

    result = validate_problem(problem)

    assert not result.is_valid


def test_duplicate_variable_names():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
        variable_names=("x", "x"),
    )

    result = validate_problem(problem)

    assert not result.is_valid


# ============================================================
# WARNINGS
# ============================================================

def test_zero_objective():

    problem = LPProblem(
        objective=(0, 0),
        constraints=(
            Constraint((1, 1), "<=", 10),
        ),
    )

    result = validate_problem(problem)

    assert result.is_valid
    assert result.has_warnings


def test_zero_constraint():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((0, 0), "<=", 10),
        ),
    )

    result = validate_problem(problem)

    assert result.is_valid
    assert result.has_warnings


def test_no_constraints():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(),
    )

    result = validate_problem(problem)

    assert result.is_valid
    assert result.has_warnings


# ============================================================
# GRAPHICAL METHOD
# ============================================================

def test_graphical_problem_2d():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1, 1), "<=", 10),
        ),
    )

    result = validate_graphical_problem(problem)

    assert result.is_valid


def test_graphical_problem_3d():

    problem = LPProblem(
        objective=(3, 5, 2),
        constraints=(
            Constraint((1, 1, 1), "<=", 10),
        ),
    )

    assert validate_problem(problem).is_valid

    assert not validate_graphical_problem(
        problem
    ).is_valid


# ============================================================
# EXCEPTION HANDLING
# ============================================================

def test_validation_exception():

    problem = LPProblem(
        objective=(3, 5),
        constraints=(
            Constraint((1,), "<=", 10),
        ),
    )

    with pytest.raises(LPValidationError):
        require_valid_problem(problem)


def test_warnings_do_not_raise_exception():

    problem = LPProblem(
        objective=(0, 0),
        constraints=(),
    )

    result = require_valid_problem(problem)

    assert result.is_valid
    assert result.has_warnings
