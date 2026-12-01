
"""
tests/test_simplex_settings.py

Tests for shared solver settings and LP dimensions.
"""

from dataclasses import replace

import pytest

import components.simplex_settings as settings

from core.simplex import (
    DEFAULT_SIMPLEX_OPTIONS,
    SimplexOptions,
    solve_simplex,
)

from core.validation import validate_problem

from examples.lp_problems import get_problem


@pytest.fixture(autouse=True)
def isolated_session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        settings.st,
        "session_state",
        state,
    )

    return state


@pytest.fixture
def problem():

    return get_problem("basic_max")


# ============================================================
# SOLVER SETTINGS
# ============================================================

def test_default_settings():

    assert (
        settings.get_simplex_options()
        == DEFAULT_SIMPLEX_OPTIONS
    )


def test_settings_initialised(
    isolated_session,
):

    settings.get_simplex_options()

    assert (
        settings.SIMPLEX_OPTIONS_KEY
        in isolated_session
    )


def test_set_settings():

    options = SimplexOptions(
        pivot_rule="bland",
    )

    settings.set_simplex_options(options)

    assert (
        settings.get_simplex_options()
        == options
    )


def test_invalid_settings_type():

    with pytest.raises(TypeError):

        settings.set_simplex_options({})


@pytest.mark.parametrize(
    "changes",
    [
        {"pivot_rule": "bland"},
        {"tolerance": 1e-7},
        {"max_iterations": 50},
        {"prevent_cycling": False},
    ],
)
def test_update_settings(changes):

    updated = settings.update_simplex_options(
        **changes
    )

    assert updated == replace(
        DEFAULT_SIMPLEX_OPTIONS,
        **changes,
    )

    assert (
        settings.get_simplex_options()
        == updated
    )


def test_update_preserves_other_settings():

    settings.update_simplex_options(
        pivot_rule="bland",
    )

    updated = settings.update_simplex_options(
        tolerance=1e-7,
    )

    assert updated.pivot_rule == "bland"

    assert updated.tolerance == 1e-7


def test_invalid_update_preserves_settings():

    original = settings.get_simplex_options()

    with pytest.raises(ValueError):

        settings.update_simplex_options(
            tolerance=-1,
        )

    assert (
        settings.get_simplex_options()
        == original
    )


def test_reset_settings():

    settings.update_simplex_options(
        pivot_rule="bland",
        max_iterations=50,
    )

    settings.reset_simplex_options()

    assert (
        settings.get_simplex_options()
        == DEFAULT_SIMPLEX_OPTIONS
    )


# ============================================================
# VARIABLE COUNT
# ============================================================

@pytest.mark.parametrize(
    "count",
    [2, 3, 5, 10],
)
def test_valid_variable_count(count):

    settings.validate_variable_count(count)


@pytest.mark.parametrize(
    "count",
    [-1, 0, 1, 11],
)
def test_invalid_variable_count(count):

    with pytest.raises(ValueError):

        settings.validate_variable_count(count)


@pytest.mark.parametrize(
    "count",
    [True, False, 2.5, "3"],
)
def test_invalid_variable_count_type(count):

    with pytest.raises(TypeError):

        settings.validate_variable_count(count)


# ============================================================
# COEFFICIENT RESIZING
# ============================================================

def test_extend_coefficients():

    assert settings.resize_coefficients(
        (3, 5),
        4,
    ) == (3, 5, 0, 0)


def test_truncate_coefficients():

    assert settings.resize_coefficients(
        (3, 5, 4),
        2,
    ) == (3, 5)


def test_unchanged_coefficients():

    assert settings.resize_coefficients(
        (3, 5),
        2,
    ) == (3, 5)


def test_invalid_coefficient_dimension():

    with pytest.raises(ValueError):

        settings.resize_coefficients(
            (3, 5),
            0,
        )


# ============================================================
# VARIABLE NAMES
# ============================================================

def test_extend_variable_names():

    assert settings.resize_variable_names(
        ("x1", "x2"),
        4,
    ) == ("x1", "x2", "x3", "x4")


def test_truncate_variable_names():

    assert settings.resize_variable_names(
        ("x1", "x2", "x3"),
        2,
    ) == ("x1", "x2")


def test_custom_variable_names():

    assert settings.resize_variable_names(
        ("production", "transport"),
        3,
    ) == ("production", "transport", "x1")


def test_variable_name_collision():

    names = settings.resize_variable_names(
        ("x1", "x3"),
        4,
    )

    assert names == (
        "x1",
        "x3",
        "x2",
        "x4",
    )

    assert len(set(names)) == 4


def test_invalid_name_dimension():

    with pytest.raises(ValueError):

        settings.resize_variable_names(
            ("x1", "x2"),
            0,
        )


# ============================================================
# PROBLEM RESIZING
# ============================================================

def test_unchanged_problem(problem):

    resized = settings.resize_problem(
        problem,
        2,
    )

    assert resized is problem


def test_extend_problem(problem):

    resized = settings.resize_problem(
        problem,
        3,
    )

    assert resized.n_variables == 3

    assert resized.objective == (
        3, 5, 0
    )


def test_extend_constraints(problem):

    resized = settings.resize_problem(
        problem,
        3,
    )

    for original, modified in zip(
        problem.constraints,
        resized.constraints,
    ):

        assert modified.coefficients == (
            original.coefficients + (0,)
        )

        assert modified.rhs == original.rhs

        assert modified.sense == original.sense

        assert modified.name == original.name


def test_problem_metadata_preserved(problem):

    resized = settings.resize_problem(
        problem,
        4,
    )

    assert resized.name == problem.name

    assert (
        resized.description
        == problem.description
    )

    assert resized.sense == problem.sense


def test_resized_problem_valid(problem):

    resized = settings.resize_problem(
        problem,
        5,
    )

    assert validate_problem(
        resized
    ).is_valid


def test_original_problem_unchanged(problem):

    settings.resize_problem(
        problem,
        5,
    )

    assert problem.n_variables == 2

    assert problem.objective == (3, 5)


def test_reduce_problem(problem):

    extended = settings.resize_problem(
        problem,
        4,
    )

    reduced = settings.resize_problem(
        extended,
        2,
    )

    assert reduced.objective == (
        problem.objective
    )

    assert reduced.constraints == (
        problem.constraints
    )

    assert reduced.variables == (
        problem.variables
    )


def test_resize_preserves_objective_value(problem):

    original = solve_simplex(problem)

    extended = solve_simplex(
        settings.resize_problem(
            problem,
            3,
        )
    )

    assert extended.solution.is_optimal

    assert extended.solution.objective_value == (
        pytest.approx(
            original.solution.objective_value
        )
    )

    assert len(
        extended.solution.values
    ) == 3


@pytest.mark.parametrize(
    "count",
    [3, 4, 5, 10],
)
def test_resized_problem_dimensions(
    problem,
    count,
):

    resized = settings.resize_problem(
        problem,
        count,
    )

    assert len(resized.objective) == count

    assert len(resized.variables) == count

    assert all(
        len(constraint.coefficients) == count
        for constraint in resized.constraints
    )


def test_invalid_problem_dimension(problem):

    with pytest.raises(ValueError):

        settings.resize_problem(
            problem,
            11,
        )
