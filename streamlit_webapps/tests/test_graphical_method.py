
"""
tests/test_graphical_method.py

Unit and integration tests for the
graphical method Streamlit page.
"""

from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

from examples.lp_problems import get_problem

from components.session import (
    ACTIVE_PROBLEM_KEY,
    DISPLAY_PREFERENCES_KEY,
    MATHEMATICAL_REVISION_KEY,
    SOLUTION_CACHE_KEY,
    mathematically_equal
)


# ============================================================
# IMPORT PAGE MODULE
# ============================================================

page = import_module(
    "pages.01_graphical_method"
)

calculate_objective_range = (
    page.calculate_objective_range
)


PAGE_FILE = (
    Path(__file__).resolve().parents[1]

    / "pages"

    / "01_graphical_method.py"
)


# ============================================================
# OBJECTIVE RANGE
# ============================================================

@pytest.mark.parametrize(
    "objective, expected",
    [
        ((3, 5), (0, 80)),

        ((-3, 5), (-30, 50)),

        ((3, -5), (-50, 30)),

        ((-3, -5), (-80, 0)),

        ((0, 5), (0, 50)),

        ((3, 0), (0, 30)),

        ((0, 0), (0, 0)),
    ],
)
def test_objective_range(
    objective,
    expected,
):

    problem = replace(
        get_problem("basic_max"),

        objective=objective,
    )

    result = calculate_objective_range(
        problem,

        bounds=(0, 10, 0, 10),
    )

    assert result == pytest.approx(
        expected
    )


def test_objective_range_negative_bounds():

    problem = get_problem(
        "basic_max"
    )

    result = calculate_objective_range(
        problem,

        bounds=(-2, 4, -3, 6),
    )

    assert result == pytest.approx(
        (-21, 42)
    )


@pytest.mark.parametrize(
    "bounds",
    [
        (10, 0, 0, 10),

        (0, 10, 10, 0),

        (0, 0, 0, 10),

        (0, float("inf"), 0, 10),
    ],
)
def test_invalid_objective_bounds(bounds):

    problem = get_problem(
        "basic_max"
    )

    with pytest.raises(ValueError):

        calculate_objective_range(
            problem,

            bounds,
        )


# ============================================================
# STREAMLIT APP FIXTURE
# ============================================================

@pytest.fixture
def app():

    return AppTest.from_file(
        str(PAGE_FILE),

        default_timeout=20,
    ).run()


# ============================================================
# INITIAL PAGE
# ============================================================

def assert_problems_equivalent(actual, expected):
    """Compare mathematical and effective presentation data."""

    assert mathematically_equal(actual, expected)

    assert actual.variables == expected.variables

    assert actual.name == expected.name

    assert actual.description == expected.description

    assert tuple(
        constraint.name
        for constraint in actual.constraints
    ) == tuple(
        constraint.name
        for constraint in expected.constraints
    )

def test_initial_page(app):

    assert len(app.exception) == 0

    assert_problems_equivalent(
        app.session_state[ACTIVE_PROBLEM_KEY],
        get_problem("basic_max"),
    )

    assert len(
        app.get("plotly_chart")
    ) == 1



def test_initial_optimal_solution(app):

    metrics = {
        metric.label: metric.value

        for metric in app.metric
    }

    assert metrics["Optimal Z"] == "36"

    assert metrics["x₁"] == "2"

    assert metrics["x₂"] == "6"


def test_initial_cache(app):

    cache = app.session_state[
        SOLUTION_CACHE_KEY
    ]

    assert len(cache) == 1


# ============================================================
# PROBLEM INPUT
# ============================================================

def test_change_objective(app):

    app.number_input(
        key="graphical__objective_0"
    ).set_value(7.0).run()

    assert len(app.exception) == 0

    problem = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    assert problem.objective == (7, 5)

    metrics = {
        metric.label: metric.value

        for metric in app.metric
    }

    assert metrics["Optimal Z"] == "44"


def test_select_minimisation(app):

    app.selectbox(
        key="graphical__example"
    ).select("basic_min").run()

    assert len(app.exception) == 0

    problem = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    assert problem.sense == "min"

    metrics = {
        metric.label: metric.value

        for metric in app.metric
    }

    assert metrics["Optimal Z"] == "8"


def test_infeasible_problem(app):

    app.selectbox(
        key="graphical__example"
    ).select("infeasible").run()

    assert len(app.exception) == 0

    status_panels = [
        item.value
        for item in app.markdown
        if 'class="lp-result-panel ' in item.value
    ]

    assert len(status_panels) == 1

    assert "Infeasible problem" in status_panels[0]

    assert "lp-result-error" in status_panels[0]

    labels = [
        metric.label

        for metric in app.metric
    ]

    assert "Optimal Z" not in labels


def test_unbounded_problem(app):

    app.selectbox(
        key="graphical__example"
    ).select("unbounded").run()

    assert len(app.exception) == 0

    
    status_panels = [
        item.value
        for item in app.markdown
        if 'class="lp-result-panel ' in item.value
    ]

    assert len(status_panels) == 1

    assert "Unbounded problem" in status_panels[0]

    assert "lp-result-warning" in status_panels[0]

    labels = [
        metric.label

        for metric in app.metric
    ]

    assert "Optimal Z" not in labels


# ============================================================
# EDUCATIONAL MODE
# ============================================================

def test_hide_solution(app):

    app.checkbox(
        key=(
            "graphical__preference__"
            "reveal_solution"
        )
    ).set_value(False).run()

    assert len(app.exception) == 0

    preferences = app.session_state[
        DISPLAY_PREFERENCES_KEY
    ]

    assert not preferences.reveal_solution

    labels = [
        metric.label

        for metric in app.metric
    ]

    assert "Optimal Z" not in labels

    assert "x₁" not in labels

    assert "x₂" not in labels

    assert len(app.success) == 0

    assert len(app.dataframe) == 1

    df = app.dataframe[0].value

    assert "Z" not in df.columns

    assert "Status" not in df.columns


def test_reveal_solution_again(app):

    key = (
        "graphical__preference__"
        "reveal_solution"
    )

    app.checkbox(
        key=key
    ).set_value(False).run()

    app.checkbox(
        key=key
    ).set_value(True).run()

    assert len(app.exception) == 0

    metrics = {
        metric.label: metric.value

        for metric in app.metric
    }

    assert metrics["Optimal Z"] == "36"


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def test_change_theme(app):

    app.selectbox(
        key="graphical__preference__theme"
    ).select("dark").run()

    assert len(app.exception) == 0

    preferences = app.session_state[
        DISPLAY_PREFERENCES_KEY
    ]

    assert preferences.theme == "dark"

    assert app.session_state[
        MATHEMATICAL_REVISION_KEY
    ] == 0

    assert len(
        app.session_state[SOLUTION_CACHE_KEY]
    ) == 1


def test_fraction_format(app):

    app.selectbox(
        key=(
            "graphical__preference__"
            "number_mode"
        )
    ).select("fraction").run()

    assert len(app.exception) == 0

    preferences = app.session_state[
        DISPLAY_PREFERENCES_KEY
    ]

    assert preferences.number_mode == "fraction"


def test_hide_constraint_analysis(app):

    app.checkbox(
        key=(
            "graphical__preference__"
            "show_constraint_analysis"
        )
    ).set_value(False).run()

    assert len(app.exception) == 0

    assert len(app.dataframe) == 1


# ============================================================
# OBJECTIVE LINE CONTROLS
# ============================================================

def test_explore_objective_line(app):

    revision = app.session_state[
        MATHEMATICAL_REVISION_KEY
    ]

    mode_key = (
        "graphical__objective_mode"
        f"__{revision}__revealed"
    )

    app.radio(
        key=mode_key
    ).set_value("Explore").run()

    assert len(app.exception) == 0

    slider_key = (
        "graphical__objective_position"
        f"__{revision}__revealed"
    )

    app.slider(
        key=slider_key
    ).set_value(750).run()

    assert len(app.exception) == 0

    assert app.slider(
        key=slider_key
    ).value == 750

    assert len(
        app.session_state[SOLUTION_CACHE_KEY]
    ) == 1


def test_hidden_mode_excludes_optimal_line(app):

    app.checkbox(
        key=(
            "graphical__preference__"
            "reveal_solution"
        )
    ).set_value(False).run()

    revision = app.session_state[
        MATHEMATICAL_REVISION_KEY
    ]

    mode_key = (
        "graphical__objective_mode"
        f"__{revision}__hidden"
    )

    assert app.radio(
        key=mode_key
    ).options == ["Explore"]


# ============================================================
# APPLICATION RESET
# ============================================================


def test_reset_application(app):

    app.number_input(
        key="graphical__objective_0"
    ).set_value(7.0).run()

    app.selectbox(
        key="graphical__preference__theme"
    ).select("dark").run()

    app.button(
        key="graphical__reset_application"
    ).click().run()

    assert len(app.exception) == 0

    assert_problems_equivalent(
        app.session_state[ACTIVE_PROBLEM_KEY],
        get_problem("basic_max"),
    )

    preferences = app.session_state[
        DISPLAY_PREFERENCES_KEY
    ]

    assert preferences.theme == "light"

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Optimal Z"] == "36"

