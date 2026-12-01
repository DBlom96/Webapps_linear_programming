
"""
tests/test_app.py

Integration tests for the central Streamlit
application and shared page state.
"""

from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

from components.application import (
    APPLICATION_REVISION_KEY,
)

from components.session import (
    ACTIVE_PROBLEM_KEY,
    SIMPLEX_CACHE_KEY,
    SIMPLEX_PROGRESS_KEY,
    mathematically_equal,
)

from components.simplex_settings import (
    SIMPLEX_OPTIONS_KEY,
    resize_problem,
)

from components.graphical_settings import (
    PLOT_PREFERENCES_KEY,
)

from examples.lp_problems import (
    get_default_problem,
)


PROJECT_ROOT = (
    Path(__file__).resolve().parents[1]
)

APP_PATH = PROJECT_ROOT / "app.py"


@pytest.fixture
def app():

    return AppTest.from_file(
        str(APP_PATH),
        default_timeout=30,
    ).run()


def find_widget(widgets, label):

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


def assert_no_exceptions(app):

    assert not app.exception


# ============================================================
# APPLICATION INITIALISATION
# ============================================================

def test_application_starts(app):

    assert_no_exceptions(app)


def test_home_page_title(app):

    assert not app.exception

    banners = [
        item.value
        for item in app.markdown
        if 'class="lp-page-banner"' in item.value
    ]

    assert len(banners) == 1

    assert (
        "Linear Programming Learning Environment"
        in banners[0]
    )



def test_home_page_sections(app):

    assert not app.exception

    captions = [
        item.value
        for item in app.caption
    ]

    headers = [
        item.value
        for item in app.header
    ]

    subheaders = [
        item.value
        for item in app.subheader
    ]

    assert (
        "ACTIVE LINEAR PROGRAMMING PROBLEM"
        in captions
    )

    assert (
        "Choose your learning method"
        in headers
    )

    assert (
        "Suggested learning sequence"
        in headers
    )

    assert "Graphical method" in subheaders

    assert "Simplex method" in subheaders

    assert "Graphical simplex method" in subheaders



def test_default_problem_loaded(app):

    assert mathematically_equal(
        app.session_state[ACTIVE_PROBLEM_KEY],
        get_default_problem(),
    )


def test_home_does_not_run_simplex_solver(app):

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 0


def test_application_revision_initialised(app):

    assert app.session_state[
        APPLICATION_REVISION_KEY
    ] == 0


# ============================================================
# CENTRAL RESET
# ============================================================

def test_global_reset_button_available(app):

    button = find_widget(
        app.button,
        "Reset complete application",
    )

    assert not button.disabled


def test_global_reset_increments_revision(app):

    find_widget(
        app.button,
        "Reset complete application",
    ).click().run()

    assert_no_exceptions(app)

    assert app.session_state[
        APPLICATION_REVISION_KEY
    ] == 1


def test_global_reset_restores_problem(app):

    original = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    app.session_state[
        ACTIVE_PROBLEM_KEY
    ] = resize_problem(
        original,
        3,
    )

    app.run()

    assert app.session_state[
        ACTIVE_PROBLEM_KEY
    ].n_variables == 3

    find_widget(
        app.button,
        "Reset complete application",
    ).click().run()

    assert_no_exceptions(app)

    assert mathematically_equal(
        app.session_state[ACTIVE_PROBLEM_KEY],
        get_default_problem(),
    )


# ============================================================
# DIMENSIONALITY
# ============================================================


def test_home_multidimensional_problem(app):

    problem = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    resized_problem = resize_problem(
        problem,
        4,
    )

    app.session_state[
        ACTIVE_PROBLEM_KEY
    ] = resized_problem

    app.run()

    assert_no_exceptions(app)

    active_problem = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    # The active problem retains its dimension.
    assert active_problem.n_variables == 4

    # Rendering the home page does not modify
    # the active mathematical problem.
    assert active_problem == resized_problem

    # Both graphical methods display a warning.
    dimension_warnings = [
        warning.value
        for warning in app.warning
        if (
            "cannot be displayed graphically"
            in warning.value
        )
    ]

    assert len(dimension_warnings) == 2

    # Both warnings describe the actual dimension
    # and the dimensional requirement.
    for warning in dimension_warnings:

        assert "4 decision variables" in warning

        assert (
            "exactly two decision variables"
            in warning
        )

    # The home page displays the correct dimension.
    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Decision variables"] == "4"


# ============================================================
# SHARED PAGE INTEGRATION
# ============================================================

INTEGRATION_APP = """
import streamlit as st

from app import (
    run_graphical_method,
    run_simplex_method,
    run_graphical_simplex,
)

from components.application import (
    initialise_application,
    reset_application,
)

st.set_page_config(layout="wide")

initialise_application()

selected = st.selectbox(
    "Test navigation",
    options=[
        "graphical",
        "simplex",
        "graphical_simplex",
    ],
    index=1,
    key="integration__page",
)

st.button(
    "Integration reset",
    key="integration__reset",
    on_click=reset_application,
)

if selected == "graphical":
    run_graphical_method()

elif selected == "simplex":
    run_simplex_method()

elif selected == "graphical_simplex":
    run_graphical_simplex()
"""


@pytest.fixture
def integration_app():

    return AppTest.from_string(
        INTEGRATION_APP,
        default_timeout=30,
    ).run()


def switch_page(app, page_name):

    app.selectbox(
        key="integration__page"
    ).select(page_name).run()

    assert_no_exceptions(app)

    return app


def test_simplex_page_starts(integration_app):

    assert_no_exceptions(
        integration_app
    )


def test_switch_to_graphical_simplex(integration_app):

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    assert any(
        title.value == "Graphical simplex method"
        for title in integration_app.title
    )

    assert len(
        integration_app.get("plotly_chart")
    ) == 1


def test_problem_preserved_between_pages(
    integration_app,
):

    original = integration_app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    current = integration_app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    assert mathematically_equal(
        original,
        current,
    )


def test_edited_problem_preserved_between_pages(
    integration_app,
):

    integration_app.number_input(
        key="simplex_method__input_2d__objective_0"
    ).set_value(7.0).run()

    assert_no_exceptions(integration_app)

    edited = integration_app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    assert edited.objective[0] == 7.0

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    current = integration_app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    assert mathematically_equal(
        edited,
        current,
    )


def test_simplex_progress_preserved_between_pages(
    integration_app,
):

    integration_app.button(
        key="simplex_method__controls__next"
    ).click().run()

    assert_no_exceptions(integration_app)

    assert integration_app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 1

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    assert integration_app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 1


def test_simplex_cache_shared_between_pages(
    integration_app,
):

    cache = integration_app.session_state[
        SIMPLEX_CACHE_KEY
    ]

    assert len(cache) == 1

    original = next(
        iter(cache.values())
    )

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    cache = integration_app.session_state[
        SIMPLEX_CACHE_KEY
    ]

    assert len(cache) == 1

    assert next(
        iter(cache.values())
    ) is original


def test_solver_settings_preserved_between_pages(
    integration_app,
):

    find_widget(
        integration_app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    assert_no_exceptions(integration_app)

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    assert integration_app.session_state[
        SIMPLEX_OPTIONS_KEY
    ].pivot_rule == "bland"

    assert find_widget(
        integration_app.radio,
        "Pivot rule",
    ).value == "bland"


def test_round_trip_preserves_simplex_progress(
    integration_app,
):

    integration_app.button(
        key="simplex_method__controls__next"
    ).click().run()

    assert_no_exceptions(integration_app)

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    switch_page(
        integration_app,
        "simplex",
    )

    assert integration_app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 1


def test_graphical_preferences_preserved(
    integration_app,
):

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    find_widget(
        integration_app.checkbox,
        "Show future path",
    ).check().run()

    assert_no_exceptions(integration_app)

    switch_page(
        integration_app,
        "simplex",
    )

    switch_page(
        integration_app,
        "graphical_simplex",
    )

    assert integration_app.session_state[
        PLOT_PREFERENCES_KEY
    ].show_future_path

    assert find_widget(
        integration_app.checkbox,
        "Show future path",
    ).value


@pytest.mark.parametrize(
    "page_name",
    [
        "graphical",
        "graphical_simplex",
    ],
)
def test_graphical_pages_preserve_3d_problem(
    integration_app,
    page_name,
):

    find_widget(
        integration_app.number_input,
        "Number of decision variables",
    ).set_value(3).run()

    find_widget(
        integration_app.button,
        "Apply dimension",
    ).click().run()

    assert_no_exceptions(integration_app)

    assert integration_app.session_state[
        ACTIVE_PROBLEM_KEY
    ].n_variables == 3

    switch_page(
        integration_app,
        page_name,
    )

    assert integration_app.session_state[
        ACTIVE_PROBLEM_KEY
    ].n_variables == 3

    assert any(
        "exactly two decision variables"
        in warning.value
        for warning in integration_app.warning
    )

    assert len(
        integration_app.get("plotly_chart")
    ) == 0


def test_global_reset_from_simplex_page(
    integration_app,
):

    find_widget(
        integration_app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    integration_app.button(
        key="simplex_method__controls__next"
    ).click().run()

    integration_app.button(
        key="integration__reset"
    ).click().run()

    assert_no_exceptions(integration_app)

    assert integration_app.session_state[
        SIMPLEX_OPTIONS_KEY
    ].pivot_rule == "dantzig"

    assert integration_app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 0

    assert integration_app.session_state[
        APPLICATION_REVISION_KEY
    ] == 1

    assert mathematically_equal(
        integration_app.session_state[
            ACTIVE_PROBLEM_KEY
        ],
        get_default_problem(),
    )

    # The current page immediately computes
    # a new result after the cache is cleared.

    assert len(
        integration_app.session_state[
            SIMPLEX_CACHE_KEY
        ]
    ) == 1


def test_home_navigation_callable_requires_no_arguments():

    from inspect import signature, Parameter

    from app import render_home

    parameters = signature(
        render_home
    ).parameters.values()

    required_parameters = [
        parameter.name
        for parameter in parameters
        if (
            parameter.default is Parameter.empty
            and parameter.kind not in (
                Parameter.VAR_POSITIONAL,
                Parameter.VAR_KEYWORD,
            )
        )
    ]

    assert required_parameters == []
