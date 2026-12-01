
"""
tests/test_diagnostics.py

Unit tests and Streamlit integration tests
for reusable application diagnostics.
"""

from dataclasses import (
    FrozenInstanceError,
    replace,
)

from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from components import diagnostics

from components.application import (
    initialise_application,
    get_application_revision,
    reset_application,
)

from components.session import (
    get_active_problem,
    set_active_problem,
    get_problem_revision,
    get_mathematical_revision,
    get_solution_cache_size,
    get_simplex_cache_size,
    get_cached_solution,
    get_cached_simplex_result,
    get_simplex_progress,
    set_simplex_step,
    update_display_preferences,
)

from components.simplex_settings import (
    update_simplex_options,
    resize_problem,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from core.models import (
    SolutionStatus,
)

from core.simplex import (
    solve_simplex,
)

from examples.lp_problems import (
    get_problem,
    get_problem_ids,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        diagnostics.st,
        "session_state",
        state,
    )

    initialise_application()

    return state


@pytest.fixture
def problem():

    return get_problem(
        "basic_max"
    )


@pytest.fixture
def result(problem):

    return solve_simplex(
        problem
    )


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


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_options():

    options = diagnostics.DiagnosticsOptions()

    assert options.title == "Session diagnostics"

    assert not options.expanded

    assert options.show_problem_information

    assert options.show_revisions

    assert options.show_cache_information

    assert options.show_solver_settings

    assert options.show_simplex_progress

    assert options.show_display_preferences

    assert options.show_result_information


def test_options_are_immutable():

    options = diagnostics.DiagnosticsOptions()

    with pytest.raises(FrozenInstanceError):

        options.expanded = True


def test_home_options():

    options = diagnostics.HOME_DIAGNOSTICS_OPTIONS

    assert options.title == "Application status"

    assert options.show_solver_settings

    assert options.show_simplex_progress

    assert not options.show_result_information


def test_graphical_options():

    options = (
        diagnostics.GRAPHICAL_DIAGNOSTICS_OPTIONS
    )

    assert options.show_problem_information

    assert options.show_revisions

    assert options.show_cache_information

    assert options.show_display_preferences

    assert not options.show_solver_settings

    assert not options.show_simplex_progress

    assert not options.show_result_information


def test_simplex_options():

    options = (
        diagnostics.SIMPLEX_DIAGNOSTICS_OPTIONS
    )

    assert options.show_solver_settings

    assert options.show_simplex_progress

    assert options.show_result_information


def test_graphical_simplex_options():

    options = (
        diagnostics
        .GRAPHICAL_SIMPLEX_DIAGNOSTICS_OPTIONS
    )

    assert options.show_solver_settings

    assert options.show_simplex_progress

    assert options.show_result_information


# ============================================================
# PURE HELPERS
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (True, "Yes"),
        (False, "No"),
    ],
)
def test_format_boolean(value, expected):

    assert (
        diagnostics.format_boolean(value)
        == expected
    )


@pytest.mark.parametrize(
    "phase, expected",
    [
        (1, "Phase I"),
        (2, "Phase II"),
        (None, "Not available"),
        (3, "Not available"),
    ],
)
def test_format_phase(phase, expected):

    assert (
        diagnostics.format_phase(phase)
        == expected
    )


@pytest.mark.parametrize(
    "sense, expected",
    [
        ("max", "Maximise"),
        ("min", "Minimise"),
        ("unknown", "unknown"),
    ],
)
def test_format_objective_sense(
    sense,
    expected,
):

    assert (
        diagnostics.format_objective_sense(
            sense
        )
        == expected
    )


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("demonstration", "Demonstration"),
        ("practice", "Practice"),
        (None, "Not available"),
    ],
)
def test_format_learning_mode(
    mode,
    expected,
):

    assert (
        diagnostics.format_learning_mode(mode)
        == expected
    )


# ============================================================
# CONTEXT VALIDATION
# ============================================================

def test_valid_context(result):

    assert diagnostics.is_valid_simplex_context(
        result,
        create_state(result),
    )


def test_missing_result(result):

    assert not diagnostics.is_valid_simplex_context(
        None,
        create_state(result),
    )


def test_missing_state(result):

    assert not diagnostics.is_valid_simplex_context(
        result,
        None,
    )


@pytest.mark.parametrize(
    "index",
    [
        -1,
        10000,
        True,
        0.5,
    ],
)
def test_invalid_context_index(result, index):

    state = replace(
        create_state(result),
        step_index=index,
    )

    assert not diagnostics.is_valid_simplex_context(
        result,
        state,
    )


def test_mismatched_snapshot(result):

    state = replace(
        create_state(result),
        step=result.steps[-1],
    )

    assert not diagnostics.is_valid_simplex_context(
        result,
        state,
    )


# ============================================================
# DIAGNOSTIC SNAPSHOT
# ============================================================

def test_default_snapshot(session):

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.problem_name == (
        get_active_problem().name
    )

    assert snapshot.n_variables == 2

    assert snapshot.n_constraints == 3

    assert snapshot.objective_sense == "max"

    assert snapshot.graphical_supported


def test_snapshot_is_immutable(session):

    snapshot = diagnostics.collect_diagnostics()

    with pytest.raises(FrozenInstanceError):

        snapshot.n_variables = 5


def test_default_revisions(session):

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.problem_revision == 0

    assert snapshot.mathematical_revision == 0

    assert snapshot.application_revision == 0


def test_default_cache_sizes(session):

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.solution_cache_size == 0

    assert snapshot.simplex_cache_size == 0

    assert snapshot.total_cache_size == 0


def test_default_solver_settings(session):

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.pivot_rule == "dantzig"

    assert snapshot.tolerance == 1e-9

    assert snapshot.max_iterations == 1000

    assert snapshot.prevent_cycling


def test_default_display_preferences(session):

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.theme == "light"

    assert snapshot.number_mode == "decimal"

    assert snapshot.reveal_solution

    assert not snapshot.show_vertex_labels


def test_default_progress(session):

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.simplex_step_index == 0

    assert snapshot.current_snapshot_number == 1

    assert snapshot.current_phase is None

    assert snapshot.current_iteration is None

    assert snapshot.learning_mode is None


def test_default_result_information_hidden(session):

    snapshot = diagnostics.collect_diagnostics()

    assert not snapshot.result_information_visible

    assert snapshot.total_snapshots is None

    assert snapshot.total_pivots is None

    assert snapshot.solver_status is None

    assert snapshot.used_phase_one is None


# ============================================================
# ACTIVE PROBLEM
# ============================================================

def test_minimisation_problem(session):

    set_active_problem(
        get_problem("basic_min")
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.objective_sense == "min"

    assert snapshot.n_constraints == 2


def test_three_dimensional_problem(session):

    problem = resize_problem(
        get_active_problem(),
        3,
    )

    set_active_problem(problem)

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.n_variables == 3

    assert not snapshot.graphical_supported


def test_problem_revision_updated(session):

    set_active_problem(
        get_problem("basic_min")
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.problem_revision == 1

    assert snapshot.mathematical_revision == 1


def test_metadata_only_revision(session):

    problem = replace(
        get_active_problem(),
        name="Renamed problem",
    )

    set_active_problem(problem)

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.problem_name == (
        "Renamed problem"
    )

    assert snapshot.problem_revision == 1

    assert snapshot.mathematical_revision == 0


# ============================================================
# CACHE INFORMATION
# ============================================================

def test_numerical_cache_information(session):

    get_cached_solution()

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.solution_cache_size == 1

    assert snapshot.simplex_cache_size == 0


def test_simplex_cache_information(session):

    get_cached_simplex_result()

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.solution_cache_size == 0

    assert snapshot.simplex_cache_size == 1


def test_combined_cache_information(session):

    get_cached_solution()

    get_cached_simplex_result()

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.total_cache_size == 2


# ============================================================
# SOLVER SETTINGS
# ============================================================

def test_updated_pivot_rule(session):

    update_simplex_options(
        pivot_rule="bland",
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.pivot_rule == "bland"


def test_updated_tolerance(session):

    update_simplex_options(
        tolerance=1e-6,
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.tolerance == 1e-6


def test_updated_iteration_limit(session):

    update_simplex_options(
        max_iterations=50,
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.max_iterations == 50


def test_updated_cycling_prevention(session):

    update_simplex_options(
        prevent_cycling=False,
    )

    snapshot = diagnostics.collect_diagnostics()

    assert not snapshot.prevent_cycling


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def test_updated_display_preferences(session):

    update_display_preferences(
        theme="dark",
        number_mode="fraction",
        show_vertex_labels=True,
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.theme == "dark"

    assert snapshot.number_mode == "fraction"

    assert snapshot.show_vertex_labels


def test_scientific_number_mode(session):

    update_display_preferences(
        number_mode="scientific",
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.number_mode == "scientific"


# ============================================================
# SIMPLEX PROGRESS
# ============================================================

def test_shared_simplex_progress(
    session,
    result,
):

    set_simplex_step(
        1,
        len(result.steps),
    )

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.simplex_step_index == 1

    assert snapshot.current_snapshot_number == 2


def test_current_simplex_context(
    session,
    result,
):

    state = create_state(
        result,
        index=1,
    )

    snapshot = diagnostics.collect_diagnostics(
        result,
        state,
    )

    assert snapshot.simplex_step_index == 1

    assert snapshot.current_phase == 2

    assert snapshot.current_iteration == (
        result.steps[1].iteration
    )

    assert snapshot.learning_mode == (
        "demonstration"
    )


def test_phase_one_context(session):

    problem = get_problem("basic_min")

    set_active_problem(problem)

    result = solve_simplex(problem)

    snapshot = diagnostics.collect_diagnostics(
        result,
        create_state(result),
    )

    assert snapshot.current_phase == 1

    assert snapshot.used_phase_one


# ============================================================
# RESULT VISIBILITY
# ============================================================

@pytest.mark.parametrize(
    "mode",
    [
        "demonstration",
        "practice",
    ],
)
@pytest.mark.parametrize(
    "final",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "reveal",
    [
        True,
        False,
    ],
)
def test_result_visibility(
    session,
    result,
    mode,
    final,
    reveal,
):

    update_display_preferences(
        reveal_solution=reveal,
    )

    index = (
        len(result.steps) - 1
        if final
        else 0
    )

    state = create_state(
        result,
        index=index,
        mode=mode,
    )

    snapshot = diagnostics.collect_diagnostics(
        result,
        state,
    )

    expected = (
        reveal
        and (
            mode == "demonstration"
            or final
        )
    )

    assert (
        snapshot.result_information_visible
        == expected
    )

    if expected:

        assert snapshot.total_snapshots == (
            len(result.steps)
        )

        assert snapshot.total_pivots == (
            result.n_iterations
        )

        assert snapshot.solver_status == (
            result.status
        )

        assert snapshot.used_phase_one == (
            result.used_phase_one
        )

    else:

        assert snapshot.total_snapshots is None

        assert snapshot.total_pivots is None

        assert snapshot.solver_status is None

        assert snapshot.used_phase_one is None


def test_invalid_context_hides_result_information(
    session,
    result,
):

    state = replace(
        create_state(result),
        step_index=1000,
    )

    snapshot = diagnostics.collect_diagnostics(
        result,
        state,
    )

    assert not snapshot.result_information_visible

    assert snapshot.total_snapshots is None

    assert snapshot.solver_status is None


@pytest.mark.parametrize(
    "problem_id",
    get_problem_ids(),
)
def test_all_example_statuses(
    session,
    problem_id,
):

    problem = get_problem(problem_id)

    set_active_problem(problem)

    result = solve_simplex(problem)

    snapshot = diagnostics.collect_diagnostics(
        result,
        create_state(result),
    )

    assert snapshot.solver_status == (
        result.status
    )


# ============================================================
# SIDE EFFECTS
# ============================================================

def test_diagnostics_does_not_populate_caches(
    session,
):

    for _ in range(3):

        diagnostics.collect_diagnostics()

    assert get_solution_cache_size() == 0

    assert get_simplex_cache_size() == 0


def test_diagnostics_preserves_revisions(
    session,
):

    before = (
        get_problem_revision(),
        get_mathematical_revision(),
        get_application_revision(),
    )

    diagnostics.collect_diagnostics()

    after = (
        get_problem_revision(),
        get_mathematical_revision(),
        get_application_revision(),
    )

    assert before == after


def test_diagnostics_preserves_active_problem(
    session,
):

    before = get_active_problem()

    diagnostics.collect_diagnostics()

    assert get_active_problem() is before


def test_diagnostics_preserves_progress(
    session,
    result,
):

    set_simplex_step(
        1,
        len(result.steps),
    )

    before = get_simplex_progress()

    diagnostics.collect_diagnostics(
        result,
        create_state(result),
    )

    assert get_simplex_progress() == before


def test_diagnostics_preserves_cached_results(
    session,
):

    cached = get_cached_simplex_result()

    diagnostics.collect_diagnostics()

    assert get_cached_simplex_result() is cached


# ============================================================
# APPLICATION RESET
# ============================================================

def test_snapshot_after_application_reset(session):

    set_active_problem(
        get_problem("basic_min")
    )

    update_simplex_options(
        pivot_rule="bland",
    )

    update_display_preferences(
        theme="dark",
    )

    get_cached_solution()

    get_cached_simplex_result()

    reset_application()

    snapshot = diagnostics.collect_diagnostics()

    assert snapshot.application_revision == 1

    assert snapshot.objective_sense == "max"

    assert snapshot.pivot_rule == "dantzig"

    assert snapshot.theme == "light"

    assert snapshot.total_cache_size == 0

    assert snapshot.simplex_step_index == 0


# ============================================================
# COMPONENT MOCK TESTS
# ============================================================

def test_disabled_sections_are_not_rendered(
    session,
    monkeypatch,
):

    renderer_names = (
        "render_problem_information",
        "render_revision_information",
        "render_cache_information",
        "render_solver_information",
        "render_simplex_progress",
        "render_display_information",
        "render_result_information",
    )

    mocks = {}

    for name in renderer_names:

        mocks[name] = Mock()

        monkeypatch.setattr(
            diagnostics,
            name,
            mocks[name],
        )

    expander = Mock()

    monkeypatch.setattr(
        diagnostics.st,
        "expander",
        expander,
    )

    options = diagnostics.DiagnosticsOptions(
        show_problem_information=False,
        show_revisions=False,
        show_cache_information=False,
        show_solver_settings=False,
        show_simplex_progress=False,
        show_display_preferences=False,
        show_result_information=False,
    )

    snapshot = diagnostics.render_diagnostics(
        options=options,
    )

    assert isinstance(
        snapshot,
        diagnostics.DiagnosticsSnapshot,
    )

    expander.assert_not_called()

    for mock in mocks.values():

        mock.assert_not_called()


def test_hidden_result_renderer(
    session,
    monkeypatch,
):

    snapshot = diagnostics.collect_diagnostics()

    metric = Mock()

    columns = Mock()

    caption = Mock()

    monkeypatch.setattr(
        diagnostics.st,
        "markdown",
        Mock(),
    )

    monkeypatch.setattr(
        diagnostics.st,
        "metric",
        metric,
    )

    monkeypatch.setattr(
        diagnostics.st,
        "columns",
        columns,
    )

    monkeypatch.setattr(
        diagnostics.st,
        "caption",
        caption,
    )

    diagnostics.render_result_information(
        snapshot
    )

    metric.assert_not_called()

    columns.assert_not_called()

    caption.assert_called_once()


# ============================================================
# STREAMLIT COMPONENT INTEGRATION
# ============================================================

TEST_APP = """
import streamlit as st

from components.application import (
    initialise_application,
)

from components.diagnostics import (
    render_diagnostics,
    HOME_DIAGNOSTICS_OPTIONS,
    GRAPHICAL_DIAGNOSTICS_OPTIONS,
    SIMPLEX_DIAGNOSTICS_OPTIONS,
    GRAPHICAL_SIMPLEX_DIAGNOSTICS_OPTIONS,
)

from components.session import (
    set_active_problem,
    update_display_preferences,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from core.simplex import solve_simplex

from examples.lp_problems import (
    get_problem,
    get_problem_ids,
)

initialise_application()

page = st.selectbox(
    "Diagnostic configuration",
    options=[
        "home",
        "graphical",
        "simplex",
        "graphical_simplex",
    ],
    index=2,
    key="page",
)

problem_id = st.selectbox(
    "Example",
    options=get_problem_ids(),
    key="example",
)

problem = get_problem(problem_id)

set_active_problem(problem)

mode = st.radio(
    "Learning mode",
    options=["demonstration", "practice"],
    key="mode",
)

final = st.checkbox(
    "Select final step",
    key="final",
)

reveal = st.checkbox(
    "Reveal results",
    value=True,
    key="reveal",
)

update_display_preferences(
    reveal_solution=reveal,
)

options = {
    "home": HOME_DIAGNOSTICS_OPTIONS,
    "graphical": GRAPHICAL_DIAGNOSTICS_OPTIONS,
    "simplex": SIMPLEX_DIAGNOSTICS_OPTIONS,
    "graphical_simplex":
        GRAPHICAL_SIMPLEX_DIAGNOSTICS_OPTIONS,
}[page]

if page in ("simplex", "graphical_simplex"):

    result = solve_simplex(problem)

    index = (
        len(result.steps) - 1
        if final
        else 0
    )

    state = SimplexControlsState(
        step_index=index,
        step=result.steps[index],
        mode=mode,
        pivot_revealed=(
            mode == "demonstration"
        ),
    )

    render_diagnostics(
        result=result,
        state=state,
        options=options,
    )

else:

    render_diagnostics(
        options=options,
    )
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        TEST_APP,
        default_timeout=30,
    ).run()


def assert_no_exceptions(app):

    assert not app.exception


def get_metric(app, label):

    matches = [
        metric
        for metric in app.metric
        if metric.label == label
    ]

    assert len(matches) == 1

    return matches[0]


def metric_exists(app, label):

    return any(
        metric.label == label
        for metric in app.metric
    )


def markdown_contains(app, text):

    return any(
        text in item.value
        for item in app.markdown
    )


def test_component_starts(app):

    assert_no_exceptions(app)


def test_component_expander(app):

    assert any(
        item.label == "Session diagnostics"
        for item in app.expander
    )


def test_component_problem_information(app):

    assert get_metric(
        app,
        "Decision variables",
    ).value == "2"

    assert get_metric(
        app,
        "Constraints",
    ).value == "3"


def test_component_cache_information(app):

    assert get_metric(
        app,
        "Cached numerical solutions",
    ).value == "0"

    assert get_metric(
        app,
        "Cached simplex results",
    ).value == "0"


def test_component_solver_settings(app):

    assert markdown_contains(
        app,
        "Pivot rule: Dantzig",
    )


def test_component_simplex_progress(app):

    assert get_metric(
        app,
        "Selected simplex step",
    ).value == "1"


def test_component_visible_results(app):

    assert get_metric(
        app,
        "Total simplex snapshots",
    ).value == "3"

    assert get_metric(
        app,
        "Total simplex pivots",
    ).value == "2"


def test_component_practice_hides_results(app):

    app.radio(
        key="mode"
    ).set_value(
        "practice"
    ).run()

    assert_no_exceptions(app)

    assert not metric_exists(
        app,
        "Total simplex snapshots",
    )

    assert not metric_exists(
        app,
        "Total simplex pivots",
    )

    assert not markdown_contains(
        app,
        "Solver status:",
    )


def test_component_practice_final_step(app):

    app.radio(
        key="mode"
    ).set_value(
        "practice"
    ).run()

    app.checkbox(
        key="final"
    ).check().run()

    assert_no_exceptions(app)

    assert metric_exists(
        app,
        "Total simplex snapshots",
    )


def test_component_hidden_final_results(app):

    app.checkbox(
        key="reveal"
    ).uncheck().run()

    assert_no_exceptions(app)

    assert not metric_exists(
        app,
        "Total simplex snapshots",
    )

    assert not markdown_contains(
        app,
        "Solver status:",
    )


def test_component_home_configuration(app):

    app.selectbox(
        key="page"
    ).select(
        "home"
    ).run()

    assert_no_exceptions(app)

    assert any(
        item.label == "Application status"
        for item in app.expander
    )

    assert not metric_exists(
        app,
        "Total simplex snapshots",
    )


def test_component_graphical_configuration(app):

    app.selectbox(
        key="page"
    ).select(
        "graphical"
    ).run()

    assert_no_exceptions(app)

    assert not markdown_contains(
        app,
        "Simplex solver settings",
    )

    assert not metric_exists(
        app,
        "Selected simplex step",
    )

    assert not metric_exists(
        app,
        "Total simplex snapshots",
    )


def test_component_graphical_simplex_configuration(app):

    app.selectbox(
        key="page"
    ).select(
        "graphical_simplex"
    ).run()

    assert_no_exceptions(app)

    assert metric_exists(
        app,
        "Selected simplex step",
    )

    assert metric_exists(
        app,
        "Total simplex snapshots",
    )


def test_component_phase_one(app):

    app.selectbox(
        key="example"
    ).select(
        "basic_min"
    ).run()

    assert_no_exceptions(app)

    assert markdown_contains(
        app,
        "Current phase: Phase I",
    )


@pytest.mark.parametrize(
    "problem_id",
    get_problem_ids(),
)
def test_component_all_examples(
    app,
    problem_id,
):

    app.selectbox(
        key="example"
    ).select(
        problem_id
    ).run()

    assert_no_exceptions(app)

    assert metric_exists(
        app,
        "Total simplex snapshots",
    )
