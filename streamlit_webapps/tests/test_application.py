
"""
tests/test_application.py

Tests for application-level state management.
"""

import pytest

from components import application

from components.session import (
    get_active_problem,
    set_active_problem,
    get_display_preferences,
    update_display_preferences,
    get_simplex_progress,
    update_simplex_progress,
    get_cached_solution,
    get_cached_simplex_result,
    get_solution_cache_size,
    get_simplex_cache_size,
    mathematically_equal,
)

from components.simplex_settings import (
    get_simplex_options,
    update_simplex_options,
    resize_problem,
)

from components.graphical_settings import (
    get_graphical_preferences,
    update_graphical_preferences,
    DEFAULT_GRAPHICAL_PREFERENCES,
)

from core.simplex import (
    DEFAULT_SIMPLEX_OPTIONS,
)

from examples.lp_problems import (
    get_default_problem,
    get_problem,
)


@pytest.fixture
def session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        application.st,
        "session_state",
        state,
    )

    return state


# ============================================================
# INITIALISATION
# ============================================================

def test_initialise_application(session):

    application.initialise_application()

    assert mathematically_equal(
        get_active_problem(),
        get_default_problem(),
    )


def test_initial_application_revision(session):

    assert (
        application.get_application_revision()
        == 0
    )


def test_initialise_solver_options(session):

    application.initialise_application()

    assert (
        get_simplex_options()
        == DEFAULT_SIMPLEX_OPTIONS
    )


def test_initialise_graphical_preferences(session):

    application.initialise_application()

    assert (
        get_graphical_preferences()
        == DEFAULT_GRAPHICAL_PREFERENCES
    )


def test_initialisation_is_idempotent(session):

    application.initialise_application()

    problem = get_problem("basic_min")

    set_active_problem(problem)

    update_simplex_options(
        pivot_rule="bland",
    )

    application.initialise_application()

    assert mathematically_equal(
        get_active_problem(),
        problem,
    )

    assert (
        get_simplex_options().pivot_rule
        == "bland"
    )


# ============================================================
# APPLICATION SUMMARY
# ============================================================

def test_default_application_summary(session):

    summary = (
        application.get_application_summary()
    )

    assert summary.n_variables == 2

    assert summary.n_constraints == 3

    assert summary.objective_sense == "max"

    assert summary.graphical_supported

    assert summary.solution_cache_size == 0

    assert summary.simplex_cache_size == 0


def test_summary_reflects_active_problem(session):

    application.initialise_application()

    set_active_problem(
        get_problem("basic_min")
    )

    summary = (
        application.get_application_summary()
    )

    assert summary.objective_sense == "min"

    assert summary.n_constraints == 2


def test_summary_multidimensional_problem(session):

    application.initialise_application()

    problem = resize_problem(
        get_active_problem(),
        3,
    )

    set_active_problem(problem)

    summary = (
        application.get_application_summary()
    )

    assert summary.n_variables == 3

    assert not summary.graphical_supported


def test_summary_reflects_solver_options(session):

    application.initialise_application()

    update_simplex_options(
        pivot_rule="bland",
    )

    summary = (
        application.get_application_summary()
    )

    assert summary.pivot_rule == "bland"


def test_summary_reflects_display_preferences(session):

    application.initialise_application()

    update_display_preferences(
        theme="dark",
        number_mode="fraction",
    )

    summary = (
        application.get_application_summary()
    )

    assert summary.theme == "dark"

    assert summary.number_mode == "fraction"


def test_summary_reflects_cache_sizes(session):

    application.initialise_application()

    get_cached_solution()

    get_cached_simplex_result()

    summary = (
        application.get_application_summary()
    )

    assert summary.solution_cache_size == 1

    assert summary.simplex_cache_size == 1


def test_summary_reflects_simplex_progress(session):

    application.initialise_application()

    update_simplex_progress(
        step_index=2,
    )

    summary = (
        application.get_application_summary()
    )

    assert summary.simplex_step_index == 2


# ============================================================
# PAGE WIDGET STATE
# ============================================================

def test_clear_page_widget_state(session):

    session.update(
        {
            "graphical__theme": "dark",
            "simplex_method__dimension": 3,
            "graphical_simplex__plot__show_path": False,
        }
    )

    application.clear_page_widget_state()

    assert not session


def test_clear_preserves_unrelated_state(session):

    session.update(
        {
            "graphical__theme": "dark",
            "unrelated_key": "preserve",
            "lp_app__example": 123,
        }
    )

    application.clear_page_widget_state()

    assert session == {
        "unrelated_key": "preserve",
        "lp_app__example": 123,
    }


# ============================================================
# COMPLETE APPLICATION RESET
# ============================================================

def test_reset_restores_default_problem(session):

    application.initialise_application()

    set_active_problem(
        get_problem("basic_min")
    )

    application.reset_application()

    assert mathematically_equal(
        get_active_problem(),
        get_default_problem(),
    )


def test_reset_restores_solver_options(session):

    application.initialise_application()

    update_simplex_options(
        pivot_rule="bland",
        max_iterations=50,
    )

    application.reset_application()

    assert (
        get_simplex_options()
        == DEFAULT_SIMPLEX_OPTIONS
    )


def test_reset_restores_display_preferences(session):

    application.initialise_application()

    update_display_preferences(
        theme="dark",
        number_mode="fraction",
        reveal_solution=False,
    )

    application.reset_application()

    preferences = (
        get_display_preferences()
    )

    assert preferences.theme == "light"

    assert preferences.number_mode == "decimal"

    assert preferences.reveal_solution


def test_reset_restores_graphical_preferences(session):

    application.initialise_application()

    update_graphical_preferences(
        show_future_path=True,
        show_path=False,
    )

    application.reset_application()

    assert (
        get_graphical_preferences()
        == DEFAULT_GRAPHICAL_PREFERENCES
    )


def test_reset_clears_solution_cache(session):

    application.initialise_application()

    get_cached_solution()

    assert get_solution_cache_size() == 1

    application.reset_application()

    assert get_solution_cache_size() == 0


def test_reset_clears_simplex_cache(session):

    application.initialise_application()

    get_cached_simplex_result()

    assert get_simplex_cache_size() == 1

    application.reset_application()

    assert get_simplex_cache_size() == 0


def test_reset_restores_simplex_progress(session):

    application.initialise_application()

    update_simplex_progress(
        step_index=2,
        show_pivot=False,
    )

    application.reset_application()

    progress = get_simplex_progress()

    assert progress.step_index == 0

    assert progress.show_pivot


def test_reset_clears_exercise_state(session):

    application.initialise_application()

    key = (
        "simplex_method__controls"
        "__exercise_0_0__revealed"
    )

    session[key] = True

    application.reset_application()

    assert key not in session


def test_reset_increments_application_revision(session):

    application.initialise_application()

    application.reset_application()

    assert (
        application.get_application_revision()
        == 1
    )

    application.reset_application()

    assert (
        application.get_application_revision()
        == 2
    )


def test_reset_preserves_unrelated_state(session):

    application.initialise_application()

    session["unrelated_key"] = "preserve"

    application.reset_application()

    assert session[
        "unrelated_key"
    ] == "preserve"


def test_complete_reset(session):

    application.initialise_application()

    set_active_problem(
        get_problem("basic_min")
    )

    update_simplex_options(
        pivot_rule="bland",
    )

    update_display_preferences(
        theme="dark",
    )

    update_graphical_preferences(
        show_future_path=True,
    )

    get_cached_solution()

    get_cached_simplex_result()

    update_simplex_progress(
        step_index=2,
    )

    application.reset_application()

    summary = (
        application.get_application_summary()
    )

    assert summary.n_variables == 2

    assert summary.objective_sense == "max"

    assert summary.pivot_rule == "dantzig"

    assert summary.theme == "light"

    assert summary.solution_cache_size == 0

    assert summary.simplex_cache_size == 0

    assert summary.simplex_step_index == 0

    assert summary.application_revision == 1
