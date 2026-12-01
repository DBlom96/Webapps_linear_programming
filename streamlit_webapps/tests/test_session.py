
"""
tests/test_session.py

Tests for shared application state,
problem signatures, solution caching,
simplex navigation and input synchronisation.
"""

from dataclasses import replace

import pytest

from streamlit.testing.v1 import AppTest

from examples.lp_problems import get_problem

from components.session import (
    DisplayPreferences,
    SimplexProgress,
    get_problem_signature,
    mathematically_equal,
)


# ============================================================
# PROBLEM SIGNATURE
# ============================================================

def test_problem_signature():

    problem = get_problem("basic_max")

    signature = get_problem_signature(
        problem
    )

    assert signature == (
        "max",
        (3.0, 5.0),
        (
            ((1.0, 0.0), "<=", 4.0),
            ((0.0, 2.0), "<=", 12.0),
            ((3.0, 2.0), "<=", 18.0),
        ),
    )


def test_signature_is_hashable():

    problem = get_problem("basic_max")

    signature = get_problem_signature(
        problem
    )

    assert isinstance(
        hash(signature),
        int,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "New name"},
        {"description": "New description"},
        {"variable_names": ("a", "b")},
    ],
)
def test_presentation_changes(changes):

    original = get_problem("basic_max")

    updated = replace(
        original,
        **changes,
    )

    assert mathematically_equal(
        original,
        updated,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"objective": (7, 5)},
        {"objective": (3.0000000001, 5)},
        {"sense": "min"},
        {"constraints": ()},
    ],
)
def test_mathematical_changes(changes):

    original = get_problem("basic_max")

    updated = replace(
        original,
        **changes,
    )

    assert not mathematically_equal(
        original,
        updated,
    )


def test_constraint_rhs_change():

    original = get_problem("basic_max")

    constraint = replace(
        original.constraints[0],
        rhs=8,
    )

    updated = replace(
        original,
        constraints=(
            constraint,
            *original.constraints[1:],
        ),
    )

    assert not mathematically_equal(
        original,
        updated,
    )


def test_constraint_order_change():

    original = get_problem("basic_max")

    updated = replace(
        original,
        constraints=tuple(
            reversed(original.constraints)
        ),
    )

    assert not mathematically_equal(
        original,
        updated,
    )


def test_constraint_name_change():

    original = get_problem("basic_max")

    constraint = replace(
        original.constraints[0],
        name="Resource constraint",
    )

    updated = replace(
        original,
        constraints=(
            constraint,
            *original.constraints[1:],
        ),
    )

    assert mathematically_equal(
        original,
        updated,
    )


# ============================================================
# CONFIGURATION MODELS
# ============================================================

def test_default_display_preferences():

    preferences = DisplayPreferences()

    assert preferences.theme == "light"

    assert preferences.number_mode == "decimal"

    assert preferences.reveal_solution


@pytest.mark.parametrize(
    "changes",
    [
        {"theme": "unknown"},
        {"number_mode": "unknown"},
    ],
)
def test_invalid_display_preferences(changes):

    with pytest.raises(ValueError):

        DisplayPreferences(**changes)


def test_default_simplex_progress():

    progress = SimplexProgress()

    assert progress.step_index == 0

    assert progress.show_pivot

    assert progress.show_ratios


@pytest.mark.parametrize(
    "index",
    [-1, 1.5, True],
)
def test_invalid_simplex_index(index):

    with pytest.raises(ValueError):

        SimplexProgress(
            step_index=index,
        )


# ============================================================
# STREAMLIT TEST APPLICATION
# ============================================================

def session_test_app():

    from dataclasses import replace

    import streamlit as st

    from components.session import (
        initialise_session,
        get_active_problem,
        set_active_problem,
        get_problem_revision,
        get_mathematical_revision,
        get_cached_solution,
        get_solution_cache_size,
        clear_solution_cache,
        get_simplex_progress,
        next_simplex_step,
        previous_simplex_step,
        first_simplex_step,
        last_simplex_step,
        get_display_preferences,
        update_display_preferences,
        reset_application_state,
    )

    initialise_session()

    def change_objective():

        problem = get_active_problem()

        set_active_problem(
            replace(
                problem,
                objective=(7, 5),
            )
        )

    def rename_problem():

        problem = get_active_problem()

        set_active_problem(
            replace(
                problem,
                name="Renamed problem",
            )
        )

    def change_theme():

        update_display_preferences(
            theme="dark",
        )

    st.button(
        "Change objective",
        key="change_objective",
        on_click=change_objective,
    )

    st.button(
        "Rename problem",
        key="rename_problem",
        on_click=rename_problem,
    )

    st.button(
        "Change theme",
        key="change_theme",
        on_click=change_theme,
    )

    st.button(
        "Next",
        key="next",
        on_click=next_simplex_step,
        args=(3,),
    )

    st.button(
        "Previous",
        key="previous",
        on_click=previous_simplex_step,
        args=(3,),
    )

    st.button(
        "First",
        key="first",
        on_click=first_simplex_step,
        args=(3,),
    )

    st.button(
        "Last",
        key="last",
        on_click=last_simplex_step,
        args=(3,),
    )

    st.button(
        "Clear cache",
        key="clear_cache",
        on_click=clear_solution_cache,
    )

    st.button(
        "Reset",
        key="reset",
        on_click=reset_application_state,
    )

    method = st.selectbox(
        "Solver",
        options=[
            "numerical",
            "graphical",
        ],
        key="solver_method",
    )

    solve = st.checkbox(
        "Solve problem",
        value=True,
        key="solve_problem",
    )

    problem = get_active_problem()

    solution = None

    if solve:

        solution = get_cached_solution(
            problem,
            method=method,
        )

    # Expose the application state for assertions.

    st.session_state["test_problem"] = problem

    st.session_state["test_solution"] = solution

    st.session_state["test_revision"] = (
        get_problem_revision()
    )

    st.session_state["test_math_revision"] = (
        get_mathematical_revision()
    )

    st.session_state["test_cache_size"] = (
        get_solution_cache_size()
    )

    st.session_state["test_progress"] = (
        get_simplex_progress()
    )

    st.session_state["test_preferences"] = (
        get_display_preferences()
    )


@pytest.fixture
def app():

    return AppTest.from_function(
        session_test_app,
        default_timeout=10,
    ).run()


# ============================================================
# SESSION INITIALISATION
# ============================================================

def test_session_initialisation(app):

    assert len(app.exception) == 0

    assert app.session_state[
        "test_problem"
    ] == get_problem("basic_max")

    assert app.session_state[
        "test_revision"
    ] == 0

    assert app.session_state[
        "test_math_revision"
    ] == 0

    assert app.session_state[
        "test_cache_size"
    ] == 1


def test_session_persistence(app):

    app.run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_revision"
    ] == 0

    assert app.session_state[
        "test_cache_size"
    ] == 1


# ============================================================
# PROBLEM UPDATES
# ============================================================

def test_update_objective(app):

    app.button(
        key="change_objective"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_problem"
    ].objective == (7, 5)

    assert app.session_state[
        "test_revision"
    ] == 1

    assert app.session_state[
        "test_math_revision"
    ] == 1

    assert app.session_state[
        "test_cache_size"
    ] == 2

    assert app.session_state[
        "test_solution"
    ].objective_value == pytest.approx(44)


def test_rename_problem(app):

    app.button(
        key="rename_problem"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_problem"
    ].name == "Renamed problem"

    assert app.session_state[
        "test_revision"
    ] == 1

    assert app.session_state[
        "test_math_revision"
    ] == 0

    assert app.session_state[
        "test_cache_size"
    ] == 1


def test_unchanged_problem(app):

    for _ in range(2):

        app.button(
            key="change_objective"
        ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_revision"
    ] == 1

    assert app.session_state[
        "test_math_revision"
    ] == 1


# ============================================================
# SOLUTION CACHE
# ============================================================

def test_separate_solver_cache(app):

    app.selectbox(
        key="solver_method"
    ).select("graphical").run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_cache_size"
    ] == 2

    assert app.session_state[
        "test_solution"
    ].objective_value == pytest.approx(36)


def test_reuse_cached_solution(app):

    app.selectbox(
        key="solver_method"
    ).select("graphical").run()

    app.selectbox(
        key="solver_method"
    ).select("numerical").run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_cache_size"
    ] == 2


def test_clear_cache(app):

    app.checkbox(
        key="solve_problem"
    ).set_value(False).run()

    app.button(
        key="clear_cache"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_cache_size"
    ] == 0


# ============================================================
# SIMPLEX NAVIGATION
# ============================================================

def test_next_simplex_step(app):

    app.button(
        key="next"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 1


def test_previous_simplex_step(app):

    app.button(
        key="next"
    ).click().run()

    app.button(
        key="previous"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 0


def test_first_simplex_step(app):

    app.button(
        key="last"
    ).click().run()

    app.button(
        key="first"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 0


def test_last_simplex_step(app):

    app.button(
        key="last"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 2


def test_upper_step_boundary(app):

    for _ in range(4):

        app.button(
            key="next"
        ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 2


def test_lower_step_boundary(app):

    app.button(
        key="previous"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 0


def test_reset_progress_on_problem_change(app):

    app.button(
        key="last"
    ).click().run()

    app.button(
        key="change_objective"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 0


def test_preserve_progress_on_rename(app):

    app.button(
        key="last"
    ).click().run()

    app.button(
        key="rename_problem"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 2


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def test_update_theme(app):

    app.button(
        key="change_theme"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_preferences"
    ].theme == "dark"

    assert app.session_state[
        "test_revision"
    ] == 0

    assert app.session_state[
        "test_cache_size"
    ] == 1


def test_preserve_progress_on_theme_change(app):

    app.button(
        key="last"
    ).click().run()

    app.button(
        key="change_theme"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_progress"
    ].step_index == 2


# ============================================================
# APPLICATION RESET
# ============================================================

def test_reset_application(app):

    app.button(
        key="change_objective"
    ).click().run()

    app.button(
        key="change_theme"
    ).click().run()

    app.button(
        key="last"
    ).click().run()

    app.checkbox(
        key="solve_problem"
    ).set_value(False).run()

    app.button(
        key="reset"
    ).click().run()

    assert len(app.exception) == 0

    assert app.session_state[
        "test_problem"
    ] == get_problem("basic_max")

    assert app.session_state[
        "test_preferences"
    ].theme == "light"

    assert app.session_state[
        "test_progress"
    ].step_index == 0

    assert app.session_state[
        "test_cache_size"
    ] == 0

    assert app.session_state[
        "test_revision"
    ] == 2

    assert app.session_state[
        "test_math_revision"
    ] == 2


# ============================================================
# INPUT SYNCHRONISATION TEST APPLICATION
# ============================================================

def synchronisation_test_app():

    import streamlit as st

    from components.problem_input import (
        render_problem_input,
    )

    from components.session import (
        initialise_session,
        synchronise_problem_input,
        commit_problem_input,
        get_active_problem,
    )

    initialise_session()

    page = st.radio(
        "Page",
        options=[
            "graphical",
            "simplex",
        ],
        key="test_page",
    )

    synchronise_problem_input(
        prefix=page,
    )

    problem = render_problem_input(
        prefix=page,
    )

    commit_problem_input(
        problem,
        prefix=page,
    )

    st.session_state["test_problem"] = (
        get_active_problem()
    )


@pytest.fixture
def sync_app():

    return AppTest.from_function(
        synchronisation_test_app,
        default_timeout=10,
    ).run()


# ============================================================
# INPUT SYNCHRONISATION
# ============================================================

def test_input_initialisation(sync_app):

    assert len(sync_app.exception) == 0

    assert sync_app.session_state[
        "test_problem"
    ].objective == (3, 5)


def test_commit_input(sync_app):

    sync_app.number_input(
        key="graphical__objective_0"
    ).set_value(7.0).run()

    assert len(sync_app.exception) == 0

    assert sync_app.session_state[
        "test_problem"
    ].objective == (7, 5)


def test_switch_page(sync_app):

    sync_app.number_input(
        key="graphical__objective_0"
    ).set_value(7.0).run()

    sync_app.radio(
        key="test_page"
    ).set_value("simplex").run()

    assert len(sync_app.exception) == 0

    assert sync_app.number_input(
        key="simplex__objective_0"
    ).value == 7.0


def test_switch_back(sync_app):

    sync_app.radio(
        key="test_page"
    ).set_value("simplex").run()

    sync_app.number_input(
        key="simplex__objective_0"
    ).set_value(9.0).run()

    sync_app.radio(
        key="test_page"
    ).set_value("graphical").run()

    assert len(sync_app.exception) == 0

    assert sync_app.number_input(
        key="graphical__objective_0"
    ).value == 9.0


def test_add_constraint_and_switch(sync_app):

    sync_app.button(
        key="graphical__add_constraint"
    ).click().run()

    sync_app.radio(
        key="test_page"
    ).set_value("simplex").run()

    assert len(sync_app.exception) == 0

    assert sync_app.session_state[
        "test_problem"
    ].n_constraints == 4

    assert sync_app.number_input(
        key="simplex__constraint_3_rhs"
    ).value == 10.0



def test_select_example_and_switch(sync_app):

    # Select a minimisation example.

    sync_app.selectbox(
        key="graphical__example"
    ).select("basic_min").run()

    assert len(sync_app.exception) == 0

    # Verify the active problem BEFORE switching.

    problem = sync_app.session_state[
        "test_problem"
    ]

    assert problem.sense == "min", (
        "Example selection did not update "
        "the active problem."
    )

    assert problem.objective == (3, 2)

    assert problem.n_constraints == 2

    # Switch to the simplex page.

    sync_app.radio(
        key="test_page"
    ).set_value("simplex").run()

    assert len(sync_app.exception) == 0

    # Verify the active problem AFTER switching.

    problem = sync_app.session_state[
        "test_problem"
    ]

    assert problem.sense == "min", (
        "The active problem was not preserved "
        "when switching pages."
    )

    assert problem.objective == (3, 2)

    assert problem.n_constraints == 2

    assert sync_app.number_input(
        key="simplex__objective_0"
    ).value == 3.0

    assert sync_app.number_input(
        key="simplex__objective_1"
    ).value == 2.0
