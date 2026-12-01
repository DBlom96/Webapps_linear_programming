
"""
tests/test_simplex_method.py

Unit and Streamlit integration tests for the
algebraic simplex page.
"""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

from core.models import (
    Constraint,
    LPProblem,
    SolutionStatus,
)

from core.simplex import solve_simplex

from core.simplex_analysis import (
    verify_simplex_result,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from components.session import (
    SIMPLEX_CACHE_KEY,
    SIMPLEX_PROGRESS_KEY,
)

from components.simplex_settings import (
    SIMPLEX_OPTIONS_KEY,
)

from examples.lp_problems import get_problem

from visualization.formatting import (
    FRACTION_FORMAT,
    format_point,
)

page = import_module(
    "pages.02_simplex_method"
)


PAGE_PATH = (
    Path(__file__).resolve().parents[1]
    / "pages"
    / "02_simplex_method.py"
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def problem():

    return get_problem("basic_max")


@pytest.fixture
def result(problem):

    return solve_simplex(problem)


@pytest.fixture
def app():

    return AppTest.from_file(
        str(PAGE_PATH),
        default_timeout=30,
    ).run()


def create_state(
    result,
    index=0,
    mode="demonstration",
):

    return SimplexControlsState(
        step_index=index,
        step=result.steps[index],
        mode=mode,
        pivot_revealed=(
            mode == "demonstration"
        ),
    )


def find_widget(
    widgets,
    label,
):
    """Find a widget by its displayed label."""

    matches = [
        widget
        for widget in widgets
        if widget.label == label
    ]

    assert len(matches) == 1, (
        f"Expected one widget labelled {label!r}, "
        f"found {len(matches)}."
    )

    return matches[0]


def all_messages(elements):

    return [
        element.value
        for element in elements
    ]


# ============================================================
# FORMATTING
# ============================================================

def test_format_two_variables():

    assert page.format_solution_vector(
        (2, 6)
    ) == "(2, 6)"


def test_format_three_variables():

    assert page.format_solution_vector(
        (0, 6, 2)
    ) == "(0, 6, 2)"


def test_format_fraction_vector():

    assert page.format_solution_vector(
        (0.5, 1.25, 2),
        FRACTION_FORMAT,
    ) == "(1/2, 5/4, 2)"


def test_existing_point_format_supports_nd():

    assert format_point(
        (1, 2, 3)
    ) == "(1, 2, 3)"


# ============================================================
# RESULT VISIBILITY
# ============================================================

def test_demonstration_reveals_results(result):

    state = create_state(
        result,
        mode="demonstration",
    )

    assert page.can_reveal_results(
        result,
        state,
    )


def test_practice_conceals_results(result):

    state = create_state(
        result,
        mode="practice",
    )

    assert not page.can_reveal_results(
        result,
        state,
    )


def test_practice_final_step_reveals_results(
    result,
):

    state = create_state(
        result,
        index=len(result.steps) - 1,
        mode="practice",
    )

    assert page.can_reveal_results(
        result,
        state,
    )


def test_global_hide_solution(result):

    state = create_state(result)

    assert not page.can_reveal_results(
        result,
        state,
        reveal_solution=False,
    )


def test_missing_controls_state(result):

    assert not page.can_reveal_results(
        result,
        None,
    )


# ============================================================
# MULTIDIMENSIONAL SOLVER INTEGRATION
# ============================================================

def test_three_variable_problem():

    problem = LPProblem(
        objective=(3, 5, 4),
        constraints=(
            Constraint(
                (1, 0, 0), "<=", 4
            ),
            Constraint(
                (0, 1, 0), "<=", 6
            ),
            Constraint(
                (0, 0, 1), "<=", 3
            ),
            Constraint(
                (1, 1, 1), "<=", 8
            ),
        ),
        sense="max",
    )

    result = solve_simplex(problem)

    assert result.status == (
        SolutionStatus.OPTIMAL
    )

    assert result.solution.values == (
        pytest.approx((0, 6, 2))
    )

    assert result.solution.objective_value == (
        pytest.approx(38)
    )

    assert verify_simplex_result(
        problem,
        result,
    ).is_verified


# ============================================================
# PAGE INITIALISATION
# ============================================================

def test_page_starts_without_exception(app):

    assert not app.exception


def test_page_title(app):

    assert any(
        title.value == "Simplex method"
        for title in app.title
    )


def test_page_sections(app):

    headers = [
        header.value
        for header in app.header
    ]

    assert "1. Problem definition" in headers

    assert "2. Simplex iterations" in headers

    assert "3. Results and analysis" in headers


def test_simplex_cache_created(app):

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


def test_initial_solver_settings(app):

    options = app.session_state[
        SIMPLEX_OPTIONS_KEY
    ]

    assert options.pivot_rule == "dantzig"


def test_initial_navigation(app):

    progress = app.session_state[
        SIMPLEX_PROGRESS_KEY
    ]

    assert progress.step_index == 0


# ============================================================
# CACHE AND NAVIGATION
# ============================================================

def test_rerun_reuses_result(app):

    cache = app.session_state[
        SIMPLEX_CACHE_KEY
    ]

    original = next(
        iter(cache.values())
    )

    app.run()

    assert not app.exception

    repeated = next(
        iter(
            app.session_state[
                SIMPLEX_CACHE_KEY
            ].values()
        )
    )

    assert repeated is original


def test_next_iteration(app):

    find_widget(
        app.button,
        "Next",
    ).click().run()

    assert not app.exception

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 1


def test_navigation_reuses_cache(app):

    find_widget(
        app.button,
        "Next",
    ).click().run()

    assert not app.exception

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


# ============================================================
# SOLVER SETTINGS INTEGRATION
# ============================================================

def test_change_pivot_rule(app):

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    assert not app.exception

    assert app.session_state[
        SIMPLEX_OPTIONS_KEY
    ].pivot_rule == "bland"

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 2


def test_pivot_rule_resets_navigation(app):

    find_widget(
        app.button,
        "Next",
    ).click().run()

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 1

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    assert not app.exception

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 0


def test_return_to_previous_pivot_rule(app):

    pivot = find_widget(
        app.radio,
        "Pivot rule",
    )

    pivot.set_value("bland").run()

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("dantzig").run()

    assert not app.exception

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 2


def test_reset_solver_settings(app):

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    find_widget(
        app.button,
        "Reset solver settings",
    ).click().run()

    assert not app.exception

    assert app.session_state[
        SIMPLEX_OPTIONS_KEY
    ].pivot_rule == "dantzig"


# ============================================================
# DISPLAY SETTINGS
# ============================================================

def test_change_number_format(app):

    find_widget(
        app.radio,
        "Number format",
    ).set_value("fraction").run()

    assert not app.exception

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


def test_change_theme(app):

    find_widget(
        app.selectbox,
        "Visualisation theme",
    ).set_value("dark").run()

    assert not app.exception

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


def test_hide_final_solution(app):

    find_widget(
        app.checkbox,
        "Show final solution",
    ).uncheck().run()

    assert not app.exception

    assert any(
        "Final results are currently hidden"
        in message
        for message in all_messages(app.info)
    )

    assert not any(
        button.label == "Verify with SciPy"
        for button in app.button
    )


# ============================================================
# DIMENSION INTEGRATION
# ============================================================


def test_increase_problem_dimension(app):

    from components.session import ACTIVE_PROBLEM_KEY

    find_widget(
        app.number_input,
        "Number of decision variables",
    ).set_value(3).run()

    assert not app.exception

    assert find_widget(
        app.number_input,
        "Number of decision variables",
    ).value == 3

    assert not find_widget(
        app.button,
        "Apply dimension",
    ).disabled

    find_widget(
        app.button,
        "Apply dimension",
    ).click().run()

    assert not app.exception

    active_problem = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    assert active_problem.n_variables == 3, (
        "The active problem was not resized."
    )

    results = list(
        app.session_state[
            SIMPLEX_CACHE_KEY
        ].values()
    )

    assert any(
        result.solution.values is not None
        and len(result.solution.values) == 3
        for result in results
    ), (
        "No three-variable solution was found "
        "in the simplex cache."
    )

def test_reduce_problem_dimension(app):

    find_widget(
        app.number_input,
        "Number of decision variables",
    ).set_value(3).run()

    find_widget(
        app.button,
        "Apply dimension",
    ).click().run()

    find_widget(
        app.number_input,
        "Number of decision variables",
    ).set_value(2).run()

    find_widget(
        app.button,
        "Apply dimension",
    ).click().run()

    assert not app.exception

    assert find_widget(
        app.number_input,
        "Number of decision variables",
    ).value == 2


# ============================================================
# VERIFICATION
# ============================================================

def test_independent_verification(app):

    find_widget(
        app.button,
        "Verify with SciPy",
    ).click().run()

    assert not app.exception

    assert any(
        "independently verified" in message
        for message in all_messages(app.success)
    )


# ============================================================
# APPLICATION RESET
# ============================================================

def test_application_reset(app):

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    find_widget(
        app.button,
        "Reset application",
    ).click().run()

    assert not app.exception

    assert app.session_state[
        SIMPLEX_OPTIONS_KEY
    ].pivot_rule == "dantzig"

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 0

    # The page calculates the default result again
    # immediately after the application reset.

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


# ============================================================
# EXAMPLE PROBLEMS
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
def test_example_problem_integration(
    problem_id,
):

    problem = get_problem(problem_id)

    result = solve_simplex(problem)

    assert result.steps

    state = create_state(
        result,
        index=len(result.steps) - 1,
        mode="practice",
    )

    assert page.can_reveal_results(
        result,
        state,
    )

    assert verify_simplex_result(
        problem,
        result,
    ).is_verified
