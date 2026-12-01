
"""
tests/test_simplex_results.py

Unit tests and Streamlit integration tests
for the reusable simplex results component.
"""

from dataclasses import (
    FrozenInstanceError,
    replace,
)

from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from components import simplex_results as results

from components.simplex_controls import (
    SimplexControlsState,
)

from components.session import (
    update_display_preferences,
)

from core.models import (
    AlternativeOptimaStatus,
    LPProblem,
    LPSolution,
    SimplexResult,
    SolutionStatus,
)

from core.simplex import (
    SimplexOptions,
    solve_simplex,
)

from core.simplex_analysis import (
    analyse_alternative_optima,
    verify_simplex_result,
)

from examples.lp_problems import (
    get_problem,
    get_problem_ids,
)


# ============================================================
# FIXTURES
# ============================================================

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


@pytest.fixture
def session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        results.st,
        "session_state",
        state,
    )

    return state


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

    options = (
        results.SimplexResultsOptions()
    )

    assert options.show_heading

    assert options.show_general_results

    assert options.show_statistics

    assert options.show_degeneracy

    assert options.show_alternative_optima

    assert options.show_verification

    assert not options.show_vertex_table


def test_options_are_immutable():

    options = (
        results.SimplexResultsOptions()
    )

    with pytest.raises(FrozenInstanceError):

        options.show_statistics = False


def test_algebraic_options():

    assert not (
        results
        .ALGEBRAIC_SIMPLEX_RESULTS_OPTIONS
        .show_vertex_table
    )


def test_graphical_options():

    assert (
        results
        .GRAPHICAL_SIMPLEX_RESULTS_OPTIONS
        .show_vertex_table
    )


@pytest.mark.parametrize(
    "value",
    [
        -1,
        float("nan"),
        float("inf"),
        -float("inf"),
    ],
)
@pytest.mark.parametrize(
    "field",
    [
        "tolerance",
        "relative_tolerance",
    ],
)
def test_invalid_tolerances(
    field,
    value,
):

    with pytest.raises(ValueError):

        results.SimplexResultsOptions(
            **{
                field: value,
            }
        )


def test_zero_tolerance():

    options = results.SimplexResultsOptions(
        tolerance=0.0,
        relative_tolerance=0.0,
    )

    assert options.tolerance == 0.0


# ============================================================
# RESULT VISIBILITY
# ============================================================

def test_initial_step_is_not_final(result):

    state = create_state(
        result,
        index=0,
    )

    assert not results.is_final_step(
        result,
        state,
    )


def test_final_step(result):

    state = create_state(
        result,
        index=len(result.steps) - 1,
    )

    assert results.is_final_step(
        result,
        state,
    )


def test_missing_state_is_not_final(result):

    assert not results.is_final_step(
        result,
        None,
    )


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
    result,
    mode,
    final,
    reveal,
):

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

    expected = (
        reveal
        and (
            mode == "demonstration"
            or final
        )
    )

    assert results.can_reveal_results(
        result,
        state,
        reveal,
    ) == expected


def test_missing_state_hides_results(result):

    assert not results.can_reveal_results(
        result,
        None,
    )


@pytest.mark.parametrize(
    "index",
    [
        -1,
        10000,
    ],
)
def test_invalid_index_hides_results(
    result,
    index,
):

    state = replace(
        create_state(result),
        step_index=index,
    )

    assert not results.can_reveal_results(
        result,
        state,
    )


def test_unknown_learning_mode(result):

    state = replace(
        create_state(result),
        mode="unknown",
    )

    assert not results.can_reveal_results(
        result,
        state,
    )


def test_empty_result_hides_results(result):

    empty = SimplexResult(
        solution=LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
        ),
        steps=(),
    )

    assert not results.can_reveal_results(
        empty,
        create_state(result),
    )


# ============================================================
# SIMPLEX STATISTICS
# ============================================================

def test_basic_max_statistics(result):

    statistics = (
        results.calculate_simplex_statistics(
            result
        )
    )

    assert statistics.n_iterations == 2

    assert statistics.n_phase_one_iterations == 0

    assert statistics.n_phase_two_iterations == 2

    assert statistics.n_steps == 3

    assert not statistics.used_phase_one

    assert not statistics.has_degeneracy

    assert statistics.status == (
        SolutionStatus.OPTIMAL
    )


def test_bland_statistics(problem):

    result = solve_simplex(
        problem,
        options=SimplexOptions(
            pivot_rule="bland",
        ),
    )

    statistics = (
        results.calculate_simplex_statistics(
            result
        )
    )

    assert statistics.n_iterations == 3

    assert statistics.n_phase_two_iterations == 3


def test_phase_one_statistics():

    result = solve_simplex(
        get_problem("basic_min")
    )

    statistics = (
        results.calculate_simplex_statistics(
            result
        )
    )

    assert statistics.used_phase_one

    assert statistics.n_phase_one_iterations > 0

    assert statistics.n_phase_two_iterations > 0


def test_degenerate_statistics():

    result = solve_simplex(
        get_problem("degenerate")
    )

    statistics = (
        results.calculate_simplex_statistics(
            result
        )
    )

    assert statistics.has_degeneracy

    assert statistics.n_degenerate_steps > 0


def test_empty_statistics():

    result = SimplexResult(
        solution=LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
        ),
        steps=(),
    )

    statistics = (
        results.calculate_simplex_statistics(
            result
        )
    )

    assert statistics.n_steps == 0

    assert statistics.n_iterations == 0

    assert statistics.degeneracy_percentage == 0.0


def test_degeneracy_percentage():

    statistics = results.SimplexStatistics(
        n_steps=5,
        n_iterations=4,
        n_phase_one_iterations=0,
        n_phase_two_iterations=4,
        n_degenerate_steps=2,
        n_degenerate_pivots=1,
        used_phase_one=False,
        status=SolutionStatus.OPTIMAL,
    )

    assert statistics.degeneracy_percentage == 25.0


@pytest.mark.parametrize(
    "problem_id",
    get_problem_ids(),
)
def test_statistics_consistency(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    statistics = (
        results.calculate_simplex_statistics(
            result
        )
    )

    assert statistics.n_iterations == (
        statistics.n_phase_one_iterations
        + statistics.n_phase_two_iterations
    )

    assert statistics.n_degenerate_pivots <= (
        statistics.n_iterations
    )

    assert statistics.n_degenerate_steps <= (
        statistics.n_steps
    )

    assert 0.0 <= (
        statistics.degeneracy_percentage
    ) <= 100.0


# ============================================================
# GENERAL RESULTS OPTIONS
# ============================================================

def test_default_results_options(problem):

    options = results.build_results_options(
        problem
    )

    assert options.show_status

    assert options.show_solution

    assert options.show_objective_value

    assert not options.show_vertex_table


def test_graphical_vertex_table(problem):

    options = results.build_results_options(
        problem,
        results.GRAPHICAL_SIMPLEX_RESULTS_OPTIONS,
    )

    assert options.show_vertex_table


def test_vertex_table_disabled_for_3d():

    problem = LPProblem(
        objective=(1.0, 2.0, 3.0),
        constraints=(),
    )

    options = results.build_results_options(
        problem,
        results.GRAPHICAL_SIMPLEX_RESULTS_OPTIONS,
    )

    assert not options.show_vertex_table


def test_constraint_analysis_disabled(problem):

    options = results.build_results_options(
        problem,
        show_constraint_analysis=False,
    )

    assert not options.show_constraint_analysis


def test_non_negativity_enabled(problem):

    options = results.build_results_options(
        problem,
        show_non_negativity=True,
    )

    assert options.show_non_negativity


def test_tolerance_forwarded(problem):

    configuration = (
        results.SimplexResultsOptions(
            tolerance=1e-6,
        )
    )

    options = results.build_results_options(
        problem,
        configuration,
    )

    assert options.tolerance == 1e-6


# ============================================================
# ANALYSIS INTEGRATION
# ============================================================

def test_unique_optimum(problem, result):

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.status == (
        AlternativeOptimaStatus.UNIQUE
    )


def test_multiple_optima():

    problem = get_problem(
        "multiple_optima"
    )

    result = solve_simplex(
        problem
    )

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.status == (
        AlternativeOptimaStatus.MULTIPLE
    )

    assert report.alternative_solution is not None


@pytest.mark.parametrize(
    "problem_id",
    [
        "infeasible",
        "unbounded",
    ],
)
def test_alternative_optima_not_applicable(
    problem_id,
):

    problem = get_problem(
        problem_id
    )

    result = solve_simplex(
        problem
    )

    report = analyse_alternative_optima(
        problem,
        result,
    )

    assert report.status == (
        AlternativeOptimaStatus.NOT_APPLICABLE
    )


@pytest.mark.parametrize(
    "problem_id",
    get_problem_ids(),
)
def test_independent_verification(problem_id):

    problem = get_problem(
        problem_id
    )

    result = solve_simplex(
        problem
    )

    report = verify_simplex_result(
        problem,
        result,
    )

    assert report.is_verified


# ============================================================
# COMPONENT MOCK TESTS
# ============================================================

def test_invalid_prefix(
    problem,
    result,
    session,
):

    with pytest.raises(ValueError):

        results.render_simplex_results(
            problem,
            result,
            create_state(result),
            prefix="",
        )


def test_hidden_results_do_not_run_analysis(
    problem,
    result,
    session,
    monkeypatch,
):

    update_display_preferences(
        reveal_solution=False,
    )

    general = Mock()

    alternatives = Mock()

    verification = Mock()

    statistics = Mock()

    degeneracy = Mock()

    monkeypatch.setattr(
        results,
        "render_results",
        general,
    )

    monkeypatch.setattr(
        results,
        "render_alternative_optima",
        alternatives,
    )

    monkeypatch.setattr(
        results,
        "render_verification",
        verification,
    )

    monkeypatch.setattr(
        results,
        "render_simplex_statistics",
        statistics,
    )

    monkeypatch.setattr(
        results,
        "render_degeneracy_analysis",
        degeneracy,
    )

    monkeypatch.setattr(
        results.st,
        "header",
        Mock(),
    )

    monkeypatch.setattr(
        results.st,
        "info",
        Mock(),
    )

    visible = results.render_simplex_results(
        problem,
        result,
        create_state(result),
    )

    assert not visible

    general.assert_not_called()

    alternatives.assert_not_called()

    verification.assert_not_called()

    statistics.assert_not_called()

    degeneracy.assert_not_called()


def test_disabled_sections_are_not_rendered(
    problem,
    result,
    session,
    monkeypatch,
):

    functions = (
        "render_results",
        "render_simplex_statistics",
        "render_degeneracy_analysis",
        "render_alternative_optima",
        "render_verification",
    )

    mocks = {}

    for name in functions:

        mocks[name] = Mock()

        monkeypatch.setattr(
            results,
            name,
            mocks[name],
        )

    options = results.SimplexResultsOptions(
        show_heading=False,
        show_general_results=False,
        show_statistics=False,
        show_degeneracy=False,
        show_alternative_optima=False,
        show_verification=False,
    )

    visible = results.render_simplex_results(
        problem,
        result,
        create_state(result),
        options=options,
    )

    assert visible

    for mock in mocks.values():

        mock.assert_not_called()


def test_verification_not_run_without_button(
    problem,
    result,
    monkeypatch,
):

    verify = Mock()

    monkeypatch.setattr(
        results,
        "verify_simplex_result",
        verify,
    )

    monkeypatch.setattr(
        results.st,
        "subheader",
        Mock(),
    )

    monkeypatch.setattr(
        results.st,
        "caption",
        Mock(),
    )

    monkeypatch.setattr(
        results.st,
        "button",
        Mock(return_value=False),
    )

    report = results.render_verification(
        problem,
        result,
    )

    assert report is None

    verify.assert_not_called()


# ============================================================
# STREAMLIT COMPONENT INTEGRATION
# ============================================================

TEST_APP = """
import streamlit as st

from components.simplex_results import (
    render_simplex_results,
    SimplexResultsOptions,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from components.session import (
    update_display_preferences,
)

from core.simplex import solve_simplex

from examples.lp_problems import (
    get_problem,
    get_problem_ids,
)

problem_id = st.selectbox(
    "Example",
    options=get_problem_ids(),
    key="example",
)

problem = get_problem(problem_id)

result = solve_simplex(problem)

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

render_simplex_results(
    problem,
    result,
    state,
    prefix="test_results",
    options=SimplexResultsOptions(
        show_vertex_table=False,
    ),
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


def has_subheader(app, label):

    return any(
        item.value == label
        for item in app.subheader
    )


def test_component_starts(app):

    assert_no_exceptions(app)


def test_component_heading(app):

    assert any(
        item.value == "3. Results"
        for item in app.header
    )


def test_component_statistics(app):

    assert has_subheader(
        app,
        "Simplex statistics",
    )

    assert get_metric(
        app,
        "Total pivots",
    ).value == "2"


def test_component_phase_statistics(app):

    assert get_metric(
        app,
        "Phase I pivots",
    ).value == "0"

    assert get_metric(
        app,
        "Phase II pivots",
    ).value == "2"


def test_component_degeneracy(app):

    assert has_subheader(
        app,
        "Degeneracy analysis",
    )


def test_component_unique_optimum(app):

    assert any(
        "optimal solution is unique"
        in item.value
        for item in app.success
    )


def test_component_multiple_optima(app):

    app.selectbox(
        key="example"
    ).select(
        "multiple_optima"
    ).run()

    assert_no_exceptions(app)

    assert any(
        "Multiple optimal solutions"
        in item.value
        for item in app.warning
    )


def test_component_phase_one(app):

    app.selectbox(
        key="example"
    ).select(
        "basic_min"
    ).run()

    assert_no_exceptions(app)

    assert int(
        get_metric(
            app,
            "Phase I pivots",
        ).value
    ) > 0


def test_component_verification_button(app):

    assert app.button(
        key="test_results__verify"
    ).label == "Verify with SciPy"


def test_component_verification(app):

    app.button(
        key="test_results__verify"
    ).click().run()

    assert_no_exceptions(app)

    assert any(
        "independently verified"
        in item.value
        for item in app.success
    )


def test_component_hidden_results(app):

    app.checkbox(
        key="reveal"
    ).uncheck().run()

    assert_no_exceptions(app)

    assert any(
        "Final results are currently hidden"
        in item.value
        for item in app.info
    )

    assert not has_subheader(
        app,
        "Simplex statistics",
    )

    assert not has_subheader(
        app,
        "Independent verification",
    )


def test_component_practice_hides_results(app):

    app.radio(
        key="mode"
    ).set_value(
        "practice"
    ).run()

    assert_no_exceptions(app)

    assert not has_subheader(
        app,
        "Simplex statistics",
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

    assert has_subheader(
        app,
        "Simplex statistics",
    )


def test_component_final_step_respects_visibility(app):

    app.radio(
        key="mode"
    ).set_value(
        "practice"
    ).run()

    app.checkbox(
        key="final"
    ).check().run()

    app.checkbox(
        key="reveal"
    ).uncheck().run()

    assert_no_exceptions(app)

    assert not has_subheader(
        app,
        "Simplex statistics",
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

    assert has_subheader(
        app,
        "Simplex statistics",
    )


@pytest.mark.parametrize(
    "problem_id",
    [
        "infeasible",
        "unbounded",
    ],
)
def test_component_nonoptimal_verification(
    app,
    problem_id,
):

    app.selectbox(
        key="example"
    ).select(
        problem_id
    ).run()

    app.button(
        key="test_results__verify"
    ).click().run()

    assert_no_exceptions(app)

    assert any(
        "independently verified"
        in item.value
        for item in app.success
    )

def test_algebraic_results_heading():

    assert (
        results.ALGEBRAIC_SIMPLEX_RESULTS_OPTIONS.heading
        == "3. Results and analysis"
    )


def test_graphical_results_heading():

    assert (
        results.GRAPHICAL_SIMPLEX_RESULTS_OPTIONS.heading
        == "3. Results"
    )
