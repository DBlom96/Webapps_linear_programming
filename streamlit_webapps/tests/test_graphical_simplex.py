
"""
tests/test_graphical_simplex.py

Unit and Streamlit integration tests for the
combined graphical simplex page.
"""

from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path

import pytest

from streamlit.testing.v1 import AppTest

from core.simplex import solve_simplex

from components.session import (
    ACTIVE_PROBLEM_KEY,
    SIMPLEX_CACHE_KEY,
    SIMPLEX_PROGRESS_KEY,
)

from components.simplex_settings import (
    SIMPLEX_OPTIONS_KEY,
    resize_problem,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from examples.lp_problems import get_problem


page = import_module(
    "pages.03_graphical_simplex"
)

PAGE_PATH = (
    Path(__file__).resolve().parents[1]
    / "pages"
    / "03_graphical_simplex.py"
)


# ============================================================
# FIXTURES AND HELPERS
# ============================================================

@pytest.fixture
def problem():

    return get_problem("basic_max")


@pytest.fixture
def result(problem):

    return solve_simplex(problem)


@pytest.fixture
def graphical_preferences():

    return page.DEFAULT_GRAPHICAL_PREFERENCES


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
    pivot_revealed=None,
):

    if pivot_revealed is None:

        pivot_revealed = (
            mode == "demonstration"
        )

    return SimplexControlsState(
        step_index=index,
        step=result.steps[index],
        mode=mode,
        pivot_revealed=pivot_revealed,
    )


def find_widget(
    widgets,
    label,
):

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


def get_plotly_charts(app):
    """Return Plotly chart elements from AppTest."""

    return app.get("plotly_chart")


def assert_no_exceptions(app):

    assert not app.exception


# ============================================================
# PROBLEM COMPATIBILITY
# ============================================================

def test_two_variable_problem_supported(
    problem,
):

    assert page.is_graphically_supported(
        problem
    )


@pytest.mark.parametrize(
    "n_variables",
    [3, 4, 5, 10],
)
def test_multidimensional_problem_unsupported(
    problem,
    n_variables,
):

    resized = resize_problem(
        problem,
        n_variables,
    )

    assert not page.is_graphically_supported(
        resized
    )


# ============================================================
# LEARNING MODE
# ============================================================

def test_initial_step_not_final(result):

    state = create_state(result)

    assert not page.is_final_step(
        result,
        state,
    )


def test_last_step_is_final(result):

    state = create_state(
        result,
        index=len(result.steps) - 1,
    )

    assert page.is_final_step(
        result,
        state,
    )


def test_demonstration_allows_future(result):

    state = create_state(
        result,
        mode="demonstration",
    )

    assert page.can_reveal_future(
        state
    )


def test_practice_conceals_future(result):

    state = create_state(
        result,
        mode="practice",
    )

    assert not page.can_reveal_future(
        state
    )


def test_revealed_pivot_does_not_reveal_future(
    result,
):

    state = create_state(
        result,
        mode="practice",
        pivot_revealed=True,
    )

    assert not page.can_reveal_future(
        state
    )


def test_demonstration_reveals_final_results(
    result,
):

    state = create_state(result)

    assert page.can_reveal_final_results(
        result,
        state,
    )


def test_practice_hides_final_results(
    result,
):

    state = create_state(
        result,
        mode="practice",
    )

    assert not page.can_reveal_final_results(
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

    assert page.can_reveal_final_results(
        result,
        state,
    )


def test_global_hide_solution(result):

    state = create_state(result)

    assert not page.can_reveal_final_results(
        result,
        state,
        reveal_solution=False,
    )


# ============================================================
# PLOT OPTIONS
# ============================================================

def test_default_plot_options(
    result,
    graphical_preferences,
):

    state = create_state(result)

    options = page.build_plot_options(
        result,
        state,
        graphical_preferences,
    )

    assert options.show_constraints
    assert options.show_feasible_region
    assert options.show_vertices
    assert options.show_path
    assert options.show_current_point
    assert options.show_previous_point

    assert not options.show_future_path
    assert not options.show_next_point


def test_demonstration_future_path(
    result,
    graphical_preferences,
):

    preferences = replace(
        graphical_preferences,
        show_future_path=True,
        show_next_point=True,
    )

    state = create_state(result)

    options = page.build_plot_options(
        result,
        state,
        preferences,
    )

    assert options.reveal_future

    assert options.show_future_path

    assert options.show_next_point


def test_practice_overrides_future_preferences(
    result,
    graphical_preferences,
):

    preferences = replace(
        graphical_preferences,
        show_future_path=True,
        show_next_point=True,
    )

    state = create_state(
        result,
        mode="practice",
    )

    options = page.build_plot_options(
        result,
        state,
        preferences,
    )

    assert not options.reveal_future

    assert not options.show_future_path

    assert not options.show_next_point


def test_practice_conceals_optimal_solution(
    result,
    graphical_preferences,
):

    state = create_state(
        result,
        mode="practice",
    )

    options = page.build_plot_options(
        result,
        state,
        graphical_preferences,
    )

    assert not options.show_optimal_solution

    assert not options.show_alternative_optima

    assert not options.show_status


def test_practice_final_step_plot(
    result,
    graphical_preferences,
):

    state = create_state(
        result,
        index=len(result.steps) - 1,
        mode="practice",
    )

    options = page.build_plot_options(
        result,
        state,
        graphical_preferences,
    )

    assert options.show_optimal_solution

    assert options.show_alternative_optima

    assert options.show_status

    assert not options.reveal_future


def test_hide_final_plot_information(
    result,
    graphical_preferences,
):

    state = create_state(result)

    options = page.build_plot_options(
        result,
        state,
        graphical_preferences,
        reveal_solution=False,
    )

    assert not options.show_optimal_solution

    assert not options.show_alternative_optima

    assert not options.show_status


@pytest.mark.parametrize(
    "field",
    [
        "show_constraints",
        "show_feasible_region",
        "show_vertices",
        "show_path",
        "show_previous_point",
        "show_path_labels",
        "show_phase_one",
        "show_degeneracy",
        "show_alternative_optima",
    ],
)
def test_graphical_preference_mapping(
    result,
    graphical_preferences,
    field,
):

    preferences = replace(
        graphical_preferences,
        **{field: False},
    )

    options = page.build_plot_options(
        result,
        create_state(result),
        preferences,
    )

    assert not getattr(
        options,
        field,
    )


def test_objective_line_preference(
    result,
    graphical_preferences,
):

    options = page.build_plot_options(
        result,
        create_state(result),
        graphical_preferences,
        show_objective_line=False,
    )

    assert not options.show_objective_line


def test_objective_direction_preference(
    result,
    graphical_preferences,
):

    options = page.build_plot_options(
        result,
        create_state(result),
        graphical_preferences,
        show_objective_direction=True,
    )

    assert options.show_objective_direction


def test_vertex_label_preference(
    result,
    graphical_preferences,
):

    options = page.build_plot_options(
        result,
        create_state(result),
        graphical_preferences,
        show_vertex_labels=True,
    )

    assert options.show_vertex_labels


def test_solver_tolerance_propagated(
    result,
    graphical_preferences,
):

    options = page.build_plot_options(
        result,
        create_state(result),
        graphical_preferences,
        tolerance=1e-7,
    )

    assert options.tolerance == 1e-7


# ============================================================
# GRAPHICAL PREFERENCE STATE
# ============================================================

@pytest.fixture
def isolated_session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        page.st,
        "session_state",
        state,
    )

    return state


def test_default_graphical_preferences(
    isolated_session,
):

    assert (
        page.get_graphical_preferences()
        == page.DEFAULT_GRAPHICAL_PREFERENCES
    )


def test_update_graphical_preferences(
    isolated_session,
):

    preferences = (
        page.update_graphical_preferences(
            show_future_path=True,
            show_path_labels=False,
        )
    )

    assert preferences.show_future_path

    assert not preferences.show_path_labels

    assert (
        page.get_graphical_preferences()
        == preferences
    )


def test_reset_graphical_preferences(
    isolated_session,
):

    page.update_graphical_preferences(
        show_future_path=True,
        show_path=False,
    )

    page.reset_graphical_preferences()

    assert (
        page.get_graphical_preferences()
        == page.DEFAULT_GRAPHICAL_PREFERENCES
    )


# ============================================================
# PAGE INITIALISATION
# ============================================================

def test_page_starts_without_exception(app):

    assert_no_exceptions(app)


def test_page_title(app):

    assert any(
        title.value == "Graphical simplex method"
        for title in app.title
    )


def test_page_sections(app):

    headers = [
        header.value
        for header in app.header
    ]

    assert "1. Problem definition" in headers

    assert (
        "2. Interactive simplex method"
        in headers
    )

    assert "3. Results" in headers


def test_plotly_chart_rendered(app):

    assert len(
        get_plotly_charts(app)
    ) == 1


def test_tableau_rendered(app):

    assert len(app.dataframe) >= 1


def test_initial_cache(app):

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


def test_initial_step(app):

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 0


# ============================================================
# NAVIGATION AND CACHING
# ============================================================

def test_next_iteration(app):

    app.button(
        key=page.CONTROLS_PREFIX + "__next"
    ).click().run()

    assert_no_exceptions(app)

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 1

    assert len(
        get_plotly_charts(app)
    ) == 1


def test_previous_iteration(app):

    app.button(
        key=page.CONTROLS_PREFIX + "__next"
    ).click().run()

    app.button(
        key=page.CONTROLS_PREFIX + "__previous"
    ).click().run()

    assert_no_exceptions(app)

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 0


def test_navigation_reuses_cached_result(app):

    cache = app.session_state[
        SIMPLEX_CACHE_KEY
    ]

    original = next(
        iter(cache.values())
    )

    app.button(
        key=page.CONTROLS_PREFIX + "__next"
    ).click().run()

    assert_no_exceptions(app)

    cache = app.session_state[
        SIMPLEX_CACHE_KEY
    ]

    assert len(cache) == 1

    assert next(
        iter(cache.values())
    ) is original


def test_last_iteration(app):

    result = next(
        iter(
            app.session_state[
                SIMPLEX_CACHE_KEY
            ].values()
        )
    )

    app.button(
        key=page.CONTROLS_PREFIX + "__last"
    ).click().run()

    assert_no_exceptions(app)

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == len(result.steps) - 1


# ============================================================
# SHARED SOLVER SETTINGS
# ============================================================

def test_change_pivot_rule(app):

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    assert_no_exceptions(app)

    assert app.session_state[
        SIMPLEX_OPTIONS_KEY
    ].pivot_rule == "bland"

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 2


def test_pivot_rule_resets_navigation(app):

    app.button(
        key=page.CONTROLS_PREFIX + "__next"
    ).click().run()

    find_widget(
        app.radio,
        "Pivot rule",
    ).set_value("bland").run()

    assert_no_exceptions(app)

    assert app.session_state[
        SIMPLEX_PROGRESS_KEY
    ].step_index == 0


# ============================================================
# DISPLAY SETTINGS
# ============================================================

def test_future_path_setting(app):

    find_widget(
        app.checkbox,
        "Show future path",
    ).check().run()

    assert_no_exceptions(app)

    preferences = app.session_state[
        page.PLOT_PREFERENCES_KEY
    ]

    assert preferences.show_future_path


def test_hide_simplex_path(app):

    find_widget(
        app.checkbox,
        "Show simplex path",
    ).uncheck().run()

    assert_no_exceptions(app)

    preferences = app.session_state[
        page.PLOT_PREFERENCES_KEY
    ]

    assert not preferences.show_path



def test_reset_graphical_settings(app):

    find_widget(
        app.checkbox,
        "Show future path",
    ).check().run()

    # Verify that the preference was changed.

    assert app.session_state[
        page.PLOT_PREFERENCES_KEY
    ].show_future_path

    find_widget(
        app.button,
        "Reset graphical settings",
    ).click().run()

    assert_no_exceptions(app)

    actual = app.session_state[
        page.PLOT_PREFERENCES_KEY
    ]

    expected = page.DEFAULT_GRAPHICAL_PREFERENCES

    assert asdict(actual) == asdict(expected)

    # Verify that the widget reflects the reset.

    assert not find_widget(
        app.checkbox,
        "Show future path",
    ).value


def test_display_change_reuses_cache(app):

    find_widget(
        app.checkbox,
        "Show future path",
    ).check().run()

    assert_no_exceptions(app)

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


def test_change_theme(app):

    find_widget(
        app.selectbox,
        "Visualisation theme",
    ).set_value("dark").run()

    assert_no_exceptions(app)

    assert len(
        get_plotly_charts(app)
    ) == 1


def test_change_number_format(app):

    find_widget(
        app.radio,
        "Number format",
    ).set_value("fraction").run()

    assert_no_exceptions(app)

    assert len(
        app.session_state[SIMPLEX_CACHE_KEY]
    ) == 1


def test_hide_final_solution(app):

    find_widget(
        app.checkbox,
        "Show final solution",
    ).uncheck().run()

    assert_no_exceptions(app)

    assert any(
        "Final results are currently hidden"
        in element.value
        for element in app.info
    )


# ============================================================
# PRACTICE MODE
# ============================================================

def test_practice_mode(app):

    app.radio(
        key=page.CONTROLS_PREFIX + "__mode"
    ).set_value("practice").run()

    assert_no_exceptions(app)

    assert len(
        get_plotly_charts(app)
    ) == 1

    assert any(
        "Final results are currently hidden"
        in element.value
        for element in app.info
    )


def test_practice_final_step(app):

    app.radio(
        key=page.CONTROLS_PREFIX + "__mode"
    ).set_value("practice").run()

    app.button(
        key=page.CONTROLS_PREFIX + "__last"
    ).click().run()

    assert_no_exceptions(app)

    assert not any(
        "Final results are currently hidden"
        in element.value
        for element in app.info
    )


# ============================================================
# UNSUPPORTED DIMENSIONS
# ============================================================

def test_multidimensional_problem_preserved(app):

    original = app.session_state[
        ACTIVE_PROBLEM_KEY
    ]

    resized = resize_problem(
        original,
        3,
    )

    app.session_state[
        ACTIVE_PROBLEM_KEY
    ] = resized

    app.run()

    assert_no_exceptions(app)

    assert app.session_state[
        ACTIVE_PROBLEM_KEY
    ].n_variables == 3

    assert any(
        "exactly two decision variables"
        in element.value
        for element in app.warning
    )

    assert len(
        get_plotly_charts(app)
    ) == 0


# ============================================================
# EXAMPLE PROBLEM INTEGRATION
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

    from visualization.simplex_plot import (
        create_simplex_figure,
    )

    problem = get_problem(
        problem_id
    )

    result = solve_simplex(
        problem
    )

    assert result.steps

    state = create_state(
        result,
        index=len(result.steps) - 1,
    )

    options = page.build_plot_options(
        result,
        state,
        page.DEFAULT_GRAPHICAL_PREFERENCES,
    )

    figure = create_simplex_figure(
        problem,
        result,
        step_index=state.step_index,
        options=options,
    )

    assert figure is not None

    assert len(figure.data) > 0


def test_graphical_representation_uses_selected_step(
    monkeypatch,
    problem,
    result,
):

    from unittest.mock import Mock

    from components.session import (
        DisplayPreferences,
    )

    state = create_state(
        result,
        index=1,
    )

    figure_mock = Mock()

    create_figure_mock = Mock(
        return_value=figure_mock
    )

    monkeypatch.setattr(
        page,
        "create_simplex_figure",
        create_figure_mock,
    )

    monkeypatch.setattr(
        page,
        "get_display_preferences",
        lambda: DisplayPreferences(),
    )

    monkeypatch.setattr(
        page,
        "get_graphical_preferences",
        lambda: page.DEFAULT_GRAPHICAL_PREFERENCES,
    )

    monkeypatch.setattr(
        page.st,
        "subheader",
        Mock(),
    )

    monkeypatch.setattr(
        page.st,
        "plotly_chart",
        Mock(),
    )

    monkeypatch.setattr(
        page.st,
        "caption",
        Mock(),
    )

    page.render_graphical_representation(
        problem,
        result,
        state,
        page.DEFAULT_FORMAT,
        tolerance=1e-9,
    )

    create_figure_mock.assert_called_once()

    call = create_figure_mock.call_args

    assert call.args[0] is problem

    assert call.args[1] is result

    assert call.kwargs["step_index"] == 1

    page.st.plotly_chart.assert_called_once()
