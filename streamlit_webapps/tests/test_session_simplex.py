
"""
tests/test_session_simplex.py

Tests for session-specific simplex result caching,
cache invalidation and simplex context management.
"""

from dataclasses import replace
from unittest.mock import Mock

import pytest

import components.session as session

from core.models import (
    Constraint,
    SimplexResult,
    SolutionStatus,
)

from core.simplex import (
    DEFAULT_SIMPLEX_OPTIONS,
    SimplexOptions,
    solve_simplex,
)

from examples.lp_problems import get_problem


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(autouse=True)
def isolated_session(monkeypatch):
    """Provide an isolated Streamlit session."""

    state = {}

    monkeypatch.setattr(
        session.st,
        "session_state",
        state,
    )

    session.initialise_session()

    return state


@pytest.fixture
def problem():

    return get_problem("basic_max")


@pytest.fixture
def solver_mock(monkeypatch):
    """Count solver calls while using the real solver."""

    mock = Mock(wraps=solve_simplex)

    monkeypatch.setattr(
        session,
        "solve_simplex",
        mock,
    )

    return mock


# ============================================================
# INITIALISATION
# ============================================================

def test_simplex_cache_initialised(
    isolated_session,
):

    assert (
        session.SIMPLEX_CACHE_KEY
        in isolated_session
    )

    assert session.get_simplex_cache_size() == 0


def test_simplex_context_initialised(
    isolated_session,
):

    assert (
        isolated_session[
            session.SIMPLEX_CONTEXT_KEY
        ]
        is None
    )


def test_initialisation_preserves_cache(problem):

    result = session.get_cached_simplex_result(
        problem
    )

    session.initialise_session()

    cached = session.get_cached_simplex_result(
        problem
    )

    assert cached is result


def test_initialisation_preserves_context(
    problem,
    isolated_session,
):

    session.synchronise_simplex_context(problem)

    original = isolated_session[
        session.SIMPLEX_CONTEXT_KEY
    ]

    session.initialise_session()

    assert isolated_session[
        session.SIMPLEX_CONTEXT_KEY
    ] == original


# ============================================================
# OPTIONS SIGNATURE
# ============================================================

def test_default_options_signature():

    signature = (
        session.get_simplex_options_signature()
    )

    assert signature == (
        DEFAULT_SIMPLEX_OPTIONS.pivot_rule,
        DEFAULT_SIMPLEX_OPTIONS.tolerance,
        DEFAULT_SIMPLEX_OPTIONS.max_iterations,
        DEFAULT_SIMPLEX_OPTIONS.prevent_cycling,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"pivot_rule": "bland"},
        {"tolerance": 1e-7},
        {"max_iterations": 50},
        {"prevent_cycling": False},
    ],
)
def test_options_signature_changes(changes):

    modified = replace(
        DEFAULT_SIMPLEX_OPTIONS,
        **changes,
    )

    assert (
        session.get_simplex_options_signature(
            modified
        )
        != session.get_simplex_options_signature()
    )


def test_identical_options_signature():

    first = SimplexOptions()
    second = SimplexOptions()

    assert (
        session.get_simplex_options_signature(
            first
        )
        == session.get_simplex_options_signature(
            second
        )
    )


# ============================================================
# CACHE KEYS
# ============================================================

def test_cache_key_is_hashable(problem):

    key = session.get_simplex_cache_key(problem)

    assert isinstance(hash(key), int)


def test_identical_problem_keys(problem):

    duplicate = replace(problem)

    assert (
        session.get_simplex_cache_key(problem)
        == session.get_simplex_cache_key(duplicate)
    )


def test_problem_name_does_not_change_key(problem):

    modified = replace(
        problem,
        name="Another problem name",
    )

    assert (
        session.get_simplex_cache_key(problem)
        == session.get_simplex_cache_key(modified)
    )


def test_description_does_not_change_key(problem):

    modified = replace(
        problem,
        description="Another description",
    )

    assert (
        session.get_simplex_cache_key(problem)
        == session.get_simplex_cache_key(modified)
    )


def test_constraint_name_does_not_change_key(problem):

    constraints = tuple(
        replace(
            constraint,
            name=f"New constraint {index}",
        )
        for index, constraint
        in enumerate(problem.constraints)
    )

    modified = replace(
        problem,
        constraints=constraints,
    )

    assert (
        session.get_simplex_cache_key(problem)
        == session.get_simplex_cache_key(modified)
    )


def test_effective_variable_names(problem):

    implicit = replace(
        problem,
        variable_names=(),
    )

    explicit = replace(
        problem,
        variable_names=("x1", "x2"),
    )

    assert (
        session.get_simplex_cache_key(implicit)
        == session.get_simplex_cache_key(explicit)
    )


def test_variable_names_change_key(problem):

    modified = replace(
        problem,
        variable_names=("production", "transport"),
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_objective_changes_key(problem):

    modified = replace(
        problem,
        objective=(4, 5),
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_objective_sense_changes_key(problem):

    modified = replace(
        problem,
        sense="min",
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_constraint_rhs_changes_key(problem):

    first = replace(
        problem.constraints[0],
        rhs=10,
    )

    modified = replace(
        problem,
        constraints=(
            first,
        ) + problem.constraints[1:],
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_constraint_coefficients_change_key(problem):

    first = replace(
        problem.constraints[0],
        coefficients=(2, 0),
    )

    modified = replace(
        problem,
        constraints=(
            first,
        ) + problem.constraints[1:],
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_constraint_sense_changes_key(problem):

    first = replace(
        problem.constraints[0],
        sense=">=",
    )

    modified = replace(
        problem,
        constraints=(
            first,
        ) + problem.constraints[1:],
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_additional_constraint_changes_key(problem):

    modified = replace(
        problem,
        constraints=problem.constraints + (
            Constraint(
                (1, 1),
                "<=",
                10,
            ),
        ),
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


def test_constraint_order_changes_key(problem):

    modified = replace(
        problem,
        constraints=tuple(
            reversed(problem.constraints)
        ),
    )

    assert (
        session.get_simplex_cache_key(problem)
        != session.get_simplex_cache_key(modified)
    )


# ============================================================
# BASIC CACHING
# ============================================================

def test_first_call_solves_problem(
    problem,
    solver_mock,
):

    result = session.get_cached_simplex_result(
        problem
    )

    assert isinstance(result, SimplexResult)

    assert result.status == SolutionStatus.OPTIMAL

    assert solver_mock.call_count == 1

    assert session.get_simplex_cache_size() == 1


def test_second_call_uses_cache(
    problem,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem
    )

    second = session.get_cached_simplex_result(
        problem
    )

    assert first is second

    assert solver_mock.call_count == 1


def test_equivalent_problem_uses_cache(
    problem,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem
    )

    second = session.get_cached_simplex_result(
        replace(problem)
    )

    assert first is second

    assert solver_mock.call_count == 1


def test_default_active_problem(solver_mock):

    active = session.get_active_problem()

    first = session.get_cached_simplex_result()

    second = session.get_cached_simplex_result(
        active
    )

    assert first is second

    assert solver_mock.call_count == 1


def test_cache_contains_complete_history(problem):

    result = session.get_cached_simplex_result(
        problem
    )

    assert result.steps

    assert result.n_iterations == 2

    assert result.solution.values == (
        pytest.approx((2, 6))
    )

    assert result.solution.objective_value == (
        pytest.approx(36)
    )


def test_different_problems_are_cached(
    solver_mock,
):

    first = session.get_cached_simplex_result(
        get_problem("basic_max")
    )

    second = session.get_cached_simplex_result(
        get_problem("basic_min")
    )

    assert first is not second

    assert solver_mock.call_count == 2

    assert session.get_simplex_cache_size() == 2


def test_name_change_reuses_result(
    problem,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem
    )

    second = session.get_cached_simplex_result(
        replace(problem, name="Renamed")
    )

    assert first is second

    assert solver_mock.call_count == 1


def test_variable_name_change_requires_new_result(
    problem,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem
    )

    modified = replace(
        problem,
        variable_names=("production", "transport"),
    )

    second = session.get_cached_simplex_result(
        modified
    )

    assert first is not second

    assert solver_mock.call_count == 2

    assert second.steps[0].column_names[:2] == (
        "production",
        "transport",
    )


# ============================================================
# SOLVER OPTIONS
# ============================================================

@pytest.mark.parametrize(
    "changes",
    [
        {"pivot_rule": "bland"},
        {"tolerance": 1e-7},
        {"max_iterations": 50},
        {"prevent_cycling": False},
    ],
)
def test_changed_options_require_new_result(
    problem,
    solver_mock,
    changes,
):

    first = session.get_cached_simplex_result(
        problem
    )

    options = replace(
        DEFAULT_SIMPLEX_OPTIONS,
        **changes,
    )

    second = session.get_cached_simplex_result(
        problem,
        options,
    )

    assert first is not second

    assert solver_mock.call_count == 2

    assert session.get_simplex_cache_size() == 2


def test_identical_options_reuse_result(
    problem,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem,
        SimplexOptions(),
    )

    second = session.get_cached_simplex_result(
        problem,
        SimplexOptions(),
    )

    assert first is second

    assert solver_mock.call_count == 1


def test_pivot_rules_have_different_histories(
    problem,
):

    dantzig = session.get_cached_simplex_result(
        problem,
        SimplexOptions(pivot_rule="dantzig"),
    )

    bland = session.get_cached_simplex_result(
        problem,
        SimplexOptions(pivot_rule="bland"),
    )

    assert dantzig.steps != bland.steps

    assert dantzig.solution.objective_value == (
        pytest.approx(
            bland.solution.objective_value
        )
    )


def test_iteration_limit_is_cached(
    problem,
    solver_mock,
):

    options = SimplexOptions(
        max_iterations=0,
    )

    first = session.get_cached_simplex_result(
        problem,
        options,
    )

    second = session.get_cached_simplex_result(
        problem,
        options,
    )

    assert first.status == (
        SolutionStatus.ITERATION_LIMIT
    )

    assert first is second

    assert solver_mock.call_count == 1


# ============================================================
# NON-OPTIMAL RESULTS
# ============================================================

@pytest.mark.parametrize(
    "problem_id, expected_status",
    [
        (
            "infeasible",
            SolutionStatus.INFEASIBLE,
        ),
        (
            "unbounded",
            SolutionStatus.UNBOUNDED,
        ),
    ],
)
def test_non_optimal_results_are_cached(
    problem_id,
    expected_status,
    solver_mock,
):

    problem = get_problem(problem_id)

    first = session.get_cached_simplex_result(
        problem
    )

    second = session.get_cached_simplex_result(
        problem
    )

    assert first.status == expected_status

    assert first is second

    assert solver_mock.call_count == 1


def test_solver_exception_not_cached(
    problem,
    monkeypatch,
):

    failing_solver = Mock(
        side_effect=RuntimeError(
            "Unexpected solver failure"
        )
    )

    monkeypatch.setattr(
        session,
        "solve_simplex",
        failing_solver,
    )

    with pytest.raises(RuntimeError):

        session.get_cached_simplex_result(
            problem
        )

    assert session.get_simplex_cache_size() == 0


# ============================================================
# CACHE INSPECTION AND CLEARING
# ============================================================

def test_cache_miss_inspection(
    problem,
    solver_mock,
):

    assert not session.is_simplex_result_cached(
        problem
    )

    assert solver_mock.call_count == 0


def test_cache_hit_inspection(
    problem,
    solver_mock,
):

    session.get_cached_simplex_result(problem)

    assert session.is_simplex_result_cached(
        problem
    )

    assert solver_mock.call_count == 1


def test_cache_inspection_respects_options(problem):

    session.get_cached_simplex_result(problem)

    assert not session.is_simplex_result_cached(
        problem,
        SimplexOptions(pivot_rule="bland"),
    )


def test_clear_simplex_cache(problem):

    session.get_cached_simplex_result(problem)

    session.clear_simplex_cache()

    assert session.get_simplex_cache_size() == 0

    assert not session.is_simplex_result_cached(
        problem
    )


def test_clear_cache_requires_recomputation(
    problem,
    solver_mock,
):

    session.get_cached_simplex_result(problem)

    session.clear_simplex_cache()

    session.get_cached_simplex_result(problem)

    assert solver_mock.call_count == 2


def test_clear_empty_cache():

    session.clear_simplex_cache()

    assert session.get_simplex_cache_size() == 0


# ============================================================
# LRU CACHE
# ============================================================

def test_cache_size_limit(monkeypatch):

    monkeypatch.setattr(
        session,
        "MAX_SIMPLEX_CACHE_SIZE",
        2,
    )

    for problem_id in (
        "basic_max",
        "basic_min",
        "redundant",
    ):

        session.get_cached_simplex_result(
            get_problem(problem_id)
        )

    assert session.get_simplex_cache_size() == 2


def test_oldest_entry_evicted(monkeypatch):

    monkeypatch.setattr(
        session,
        "MAX_SIMPLEX_CACHE_SIZE",
        2,
    )

    first = get_problem("basic_max")
    second = get_problem("basic_min")
    third = get_problem("redundant")

    session.get_cached_simplex_result(first)
    session.get_cached_simplex_result(second)
    session.get_cached_simplex_result(third)

    assert not session.is_simplex_result_cached(
        first
    )

    assert session.is_simplex_result_cached(second)

    assert session.is_simplex_result_cached(third)


def test_cache_hit_updates_lru_order(monkeypatch):

    monkeypatch.setattr(
        session,
        "MAX_SIMPLEX_CACHE_SIZE",
        2,
    )

    first = get_problem("basic_max")
    second = get_problem("basic_min")
    third = get_problem("redundant")

    session.get_cached_simplex_result(first)
    session.get_cached_simplex_result(second)

    # First is now most recently used.

    session.get_cached_simplex_result(first)

    session.get_cached_simplex_result(third)

    assert session.is_simplex_result_cached(first)

    assert not session.is_simplex_result_cached(
        second
    )

    assert session.is_simplex_result_cached(third)


def test_cache_inspection_does_not_update_lru(
    monkeypatch,
):

    monkeypatch.setattr(
        session,
        "MAX_SIMPLEX_CACHE_SIZE",
        2,
    )

    first = get_problem("basic_max")
    second = get_problem("basic_min")
    third = get_problem("redundant")

    session.get_cached_simplex_result(first)
    session.get_cached_simplex_result(second)

    assert session.is_simplex_result_cached(first)

    session.get_cached_simplex_result(third)

    assert not session.is_simplex_result_cached(
        first
    )


def test_evicted_result_is_recomputed(
    monkeypatch,
    solver_mock,
):

    monkeypatch.setattr(
        session,
        "MAX_SIMPLEX_CACHE_SIZE",
        1,
    )

    first = get_problem("basic_max")
    second = get_problem("basic_min")

    session.get_cached_simplex_result(first)
    session.get_cached_simplex_result(second)
    session.get_cached_simplex_result(first)

    assert solver_mock.call_count == 3


# ============================================================
# ACTIVE PROBLEM INTEGRATION
# ============================================================

def test_active_problem_change_uses_new_result(
    solver_mock,
):

    session.set_active_problem(
        get_problem("basic_max")
    )

    first = session.get_cached_simplex_result()

    session.set_active_problem(
        get_problem("basic_min")
    )

    second = session.get_cached_simplex_result()

    assert first is not second

    assert solver_mock.call_count == 2


def test_return_to_previous_problem_reuses_cache(
    solver_mock,
):

    first_problem = get_problem("basic_max")
    second_problem = get_problem("basic_min")

    session.set_active_problem(first_problem)

    first = session.get_cached_simplex_result()

    session.set_active_problem(second_problem)

    session.get_cached_simplex_result()

    session.set_active_problem(first_problem)

    repeated = session.get_cached_simplex_result()

    assert first is repeated

    assert solver_mock.call_count == 2


def test_display_preferences_do_not_invalidate_cache(
    problem,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem
    )

    session.update_display_preferences(
        theme="dark",
        number_mode="fraction",
    )

    second = session.get_cached_simplex_result(
        problem
    )

    assert first is second

    assert solver_mock.call_count == 1


def test_navigation_does_not_invalidate_cache(
    problem,
    solver_mock,
):

    result = session.get_cached_simplex_result(
        problem
    )

    session.set_simplex_step(
        1,
        len(result.steps),
    )

    repeated = session.get_cached_simplex_result(
        problem
    )

    assert repeated is result

    assert solver_mock.call_count == 1


# ============================================================
# SIMPLEX CONTEXT
# ============================================================

def test_initial_context_changes(problem):

    assert session.synchronise_simplex_context(
        problem
    )


def test_same_context_unchanged(problem):

    session.synchronise_simplex_context(problem)

    assert not session.synchronise_simplex_context(
        problem
    )


def test_context_does_not_call_solver(
    problem,
    solver_mock,
):

    session.synchronise_simplex_context(problem)

    assert solver_mock.call_count == 0

    assert session.get_simplex_cache_size() == 0


def test_same_context_preserves_progress(problem):

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    session.synchronise_simplex_context(problem)

    assert (
        session.get_simplex_progress().step_index
        == 2
    )


def test_changed_problem_resets_progress(problem):

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    changed = session.synchronise_simplex_context(
        get_problem("basic_min")
    )

    assert changed

    assert (
        session.get_simplex_progress().step_index
        == 0
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"pivot_rule": "bland"},
        {"tolerance": 1e-7},
        {"max_iterations": 50},
        {"prevent_cycling": False},
    ],
)
def test_changed_options_reset_progress(
    problem,
    changes,
):

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    options = replace(
        DEFAULT_SIMPLEX_OPTIONS,
        **changes,
    )

    changed = session.synchronise_simplex_context(
        problem,
        options,
    )

    assert changed

    assert (
        session.get_simplex_progress().step_index
        == 0
    )


def test_name_change_preserves_progress(problem):

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    changed = session.synchronise_simplex_context(
        replace(problem, name="Renamed")
    )

    assert not changed

    assert (
        session.get_simplex_progress().step_index
        == 2
    )


def test_variable_name_change_resets_progress(
    problem,
):

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    modified = replace(
        problem,
        variable_names=("production", "transport"),
    )

    assert session.synchronise_simplex_context(
        modified
    )

    assert (
        session.get_simplex_progress().step_index
        == 0
    )


def test_context_change_preserves_cached_results(
    problem,
):

    session.synchronise_simplex_context(problem)

    session.get_cached_simplex_result(problem)

    session.synchronise_simplex_context(
        get_problem("basic_min")
    )

    assert session.is_simplex_result_cached(
        problem
    )


def test_reset_simplex_context(
    problem,
    isolated_session,
):

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    session.reset_simplex_context()

    assert isolated_session[
        session.SIMPLEX_CONTEXT_KEY
    ] is None

    assert (
        session.get_simplex_progress().step_index
        == 0
    )


# ============================================================
# CACHE INDEPENDENCE
# ============================================================

def test_simplex_and_solution_cache_independent(
    problem,
):

    session.get_cached_solution(problem)

    session.get_cached_simplex_result(problem)

    assert session.get_solution_cache_size() == 1

    assert session.get_simplex_cache_size() == 1


def test_clear_solution_cache_preserves_simplex(
    problem,
):

    session.get_cached_solution(problem)

    session.get_cached_simplex_result(problem)

    session.clear_solution_cache()

    assert session.get_solution_cache_size() == 0

    assert session.get_simplex_cache_size() == 1


def test_clear_simplex_cache_preserves_solution(
    problem,
):

    session.get_cached_solution(problem)

    session.get_cached_simplex_result(problem)

    session.clear_simplex_cache()

    assert session.get_solution_cache_size() == 1

    assert session.get_simplex_cache_size() == 0


def test_application_reset_clears_simplex_cache(
    problem,
):

    session.get_cached_simplex_result(problem)

    session.synchronise_simplex_context(problem)

    session.set_simplex_step(2, 3)

    session.reset_application_state()

    assert session.get_simplex_cache_size() == 0

    assert (
        session.get_simplex_progress().step_index
        == 0
    )


def test_separate_sessions_have_separate_caches(
    problem,
    monkeypatch,
    solver_mock,
):

    first = session.get_cached_simplex_result(
        problem
    )

    # Simulate another Streamlit user session.

    monkeypatch.setattr(
        session.st,
        "session_state",
        {},
    )

    session.initialise_session()

    assert session.get_simplex_cache_size() == 0

    second = session.get_cached_simplex_result(
        problem
    )

    assert first is not second

    assert solver_mock.call_count == 2


# ============================================================
# ALL EXAMPLE PROBLEMS
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_max",
        "basic_min",
        "redundant",
        "multiple_optima",
        "infeasible",
        "unbounded",
        "degenerate",
        "mixed_constraints",
    ],
)
def test_all_examples_match_direct_solver(
    problem_id,
):

    problem = get_problem(problem_id)

    direct = solve_simplex(problem)

    cached = session.get_cached_simplex_result(
        problem
    )

    assert cached == direct

    assert (
        session.get_cached_simplex_result(problem)
        is cached
    )
