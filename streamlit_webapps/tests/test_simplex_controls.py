
"""
tests/test_simplex_controls.py

Unit and Streamlit integration tests for simplex
navigation and educational pivot exercises.
"""

from dataclasses import replace

import pytest

from streamlit.testing.v1 import AppTest

from core.models import (
    Constraint,
    LPProblem,
    LPSolution,
    SimplexResult,
    SolutionStatus,
)

from core.simplex import solve_simplex

from examples.lp_problems import get_problem

from components.session import (
    SIMPLEX_PROGRESS_KEY,
)

from components.simplex_controls import (
    SimplexControlsOptions,
    get_phase_indices,
    get_navigation_state,
    get_step_label,
    is_practice_step,
    get_practice_candidates,
    evaluate_pivot_choice,
    get_step_signature,
)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def find_exercise_widget(
    widgets,
    field: str,
):
    """Find an exercise widget independently of its key."""

    matches = [
        widget
        for widget in widgets
        if (
            widget.key
            and "__exercise_" in widget.key
            and widget.key.endswith(f"__{field}")
        )
    ]

    assert len(matches) == 1

    return matches[0]


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def result():

    return solve_simplex(
        get_problem("basic_max")
    )


@pytest.fixture
def initial_step(result):

    return result.steps[0]


@pytest.fixture
def two_phase_result():

    return solve_simplex(
        get_problem("basic_min")
    )


@pytest.fixture
def empty_result():

    return SimplexResult(
        solution=LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
        ),
        steps=(),
    )


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_options():

    options = SimplexControlsOptions()

    assert options.show_navigation

    assert options.allow_practice

    assert options.show_tableau


@pytest.mark.parametrize(
    "tolerance",
    [-1, float("nan"), float("inf")],
)
def test_invalid_options_tolerance(tolerance):

    with pytest.raises(ValueError):

        SimplexControlsOptions(
            tolerance=tolerance,
        )


# ============================================================
# PHASE NAVIGATION
# ============================================================

def test_phase_one_absent(result):

    assert get_phase_indices(result, 1) == ()


def test_phase_two_indices(result):

    assert get_phase_indices(
        result,
        2,
    ) == tuple(range(len(result.steps)))


@pytest.mark.parametrize("phase", [0, 3])
def test_invalid_phase(result, phase):

    with pytest.raises(ValueError):

        get_phase_indices(result, phase)


def test_two_phase_indices(two_phase_result):

    first = get_phase_indices(
        two_phase_result,
        1,
    )

    second = get_phase_indices(
        two_phase_result,
        2,
    )

    assert first

    assert second

    assert max(first) < min(second)


# ============================================================
# NAVIGATION STATE
# ============================================================

def test_initial_navigation_state(result):

    state = get_navigation_state(
        result,
        0,
    )

    assert state.step_index == 0

    assert not state.can_go_previous

    assert state.can_go_next


def test_middle_navigation_state(result):

    state = get_navigation_state(
        result,
        1,
    )

    assert state.can_go_previous

    assert state.can_go_next


def test_final_navigation_state(result):

    state = get_navigation_state(
        result,
        len(result.steps) - 1,
    )

    assert state.can_go_previous

    assert not state.can_go_next


def test_negative_step_index(result):

    state = get_navigation_state(
        result,
        -5,
    )

    assert state.step_index == 0


def test_excessive_step_index(result):

    state = get_navigation_state(
        result,
        999,
    )

    assert state.step_index == (
        len(result.steps) - 1
    )


@pytest.mark.parametrize(
    "index",
    [True, 1.5, "1"],
)
def test_invalid_step_index(result, index):

    with pytest.raises(TypeError):

        get_navigation_state(
            result,
            index,
        )


def test_empty_navigation_state(empty_result):

    state = get_navigation_state(
        empty_result,
        0,
    )

    assert state.n_steps == 0

    assert state.step_index == 0

    assert not state.can_go_previous

    assert not state.can_go_next


def test_phase_navigation_targets(
    two_phase_result,
):

    state = get_navigation_state(
        two_phase_result,
        0,
    )

    assert state.phase_one_index == 0

    assert state.phase_two_index is not None

    assert (
        two_phase_result.steps[
            state.phase_two_index
        ].phase == 2
    )


def test_step_label(initial_step):

    assert get_step_label(
        initial_step,
        0,
    ) == (
        "Step 1 | Phase II | Iteration 0"
    )


# ============================================================
# PRACTICE CANDIDATES
# ============================================================

def test_initial_practice_step(initial_step):

    assert is_practice_step(initial_step)


def test_final_not_practice_step(result):

    assert not is_practice_step(
        result.final_step
    )


def test_initial_candidates(initial_step):

    candidates = get_practice_candidates(
        initial_step
    )

    assert candidates.entering_variables == (
        "x1",
        "x2",
    )

    assert candidates.leaving_variables == (
        "s1",
        "s2",
        "s3",
    )


def test_final_candidates(result):

    candidates = get_practice_candidates(
        result.final_step
    )

    assert not candidates.entering_variables

    assert not candidates.leaving_variables


def test_cleanup_not_practice_step():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    result = solve_simplex(problem)

    cleanup_steps = [
        step
        for step in result.steps
        if step.has_pivot
        and step.step_type.value == "cleanup_pivot"
    ]

    assert cleanup_steps

    for step in cleanup_steps:

        assert not is_practice_step(step)


# ============================================================
# PIVOT EVALUATION
# ============================================================

def test_correct_solver_pivot(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "x2",
        "s2",
    )

    assert feedback.is_correct

    assert feedback.entering_correct

    assert feedback.leaving_correct

    assert feedback.matches_solver

    assert feedback.selected_ratio == (
        pytest.approx(6)
    )


def test_correct_alternative_pivot(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "x1",
        "s1",
    )

    assert feedback.is_correct

    assert not feedback.matches_solver

    assert feedback.selected_ratio == (
        pytest.approx(4)
    )


def test_incorrect_ratio(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "x2",
        "s3",
    )

    assert not feedback.is_correct

    assert feedback.entering_correct

    assert not feedback.leaving_correct

    assert feedback.selected_ratio == (
        pytest.approx(9)
    )

    assert feedback.minimum_ratio == (
        pytest.approx(6)
    )


def test_zero_pivot_coefficient(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "x1",
        "s2",
    )

    assert not feedback.is_correct

    assert feedback.entering_correct

    assert feedback.selected_ratio is None


def test_basic_entering_variable(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "s1",
        "s2",
    )

    assert not feedback.is_correct

    assert not feedback.entering_correct


def test_unknown_entering_variable(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "unknown",
        "s2",
    )

    assert not feedback.is_correct


def test_unknown_leaving_variable(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "x2",
        "unknown",
    )

    assert not feedback.is_correct

    assert feedback.entering_correct


def test_non_basic_leaving_variable(initial_step):

    feedback = evaluate_pivot_choice(
        initial_step,
        "x2",
        "x1",
    )

    assert not feedback.is_correct


def test_non_improving_entering_variable(
    initial_step,
):

    objective_row = list(
        initial_step.tableau[-1]
    )

    objective_row[0] = 3.0

    step = replace(
        initial_step,
        tableau=(
            initial_step.tableau[:-1]
            + (tuple(objective_row),)
        ),
    )

    feedback = evaluate_pivot_choice(
        step,
        "x1",
        "s1",
    )

    assert not feedback.is_correct

    assert not feedback.entering_correct


def test_no_eligible_leaving_row(initial_step):

    rows = []

    for row in initial_step.tableau[:-1]:

        values = list(row)

        values[0] = -1.0

        rows.append(tuple(values))

    step = replace(
        initial_step,
        tableau=(
            tuple(rows)
            + (initial_step.tableau[-1],)
        ),
    )

    feedback = evaluate_pivot_choice(
        step,
        "x1",
        "s1",
    )

    assert not feedback.is_correct

    assert feedback.entering_correct

    assert feedback.minimum_ratio is None


def test_terminal_pivot_choice(result):

    feedback = evaluate_pivot_choice(
        result.final_step,
        "x1",
        "s1",
    )

    assert not feedback.is_correct


def test_invalid_evaluation_tolerance(
    initial_step,
):

    with pytest.raises(ValueError):

        evaluate_pivot_choice(
            initial_step,
            "x2",
            "s2",
            tolerance=-1,
        )


def test_degenerate_pivot():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 0),
        ),
    )

    result = solve_simplex(problem)

    feedback = evaluate_pivot_choice(
        result.steps[0],
        "x1",
        "s1",
    )

    assert feedback.is_correct

    assert feedback.minimum_ratio == 0


def test_tied_minimum_ratios():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 2),
            Constraint((2,), "<=", 4),
        ),
    )

    result = solve_simplex(problem)

    step = result.steps[0]

    first = evaluate_pivot_choice(
        step,
        "x1",
        "s1",
    )

    second = evaluate_pivot_choice(
        step,
        "x1",
        "s2",
    )

    assert first.is_correct

    assert second.is_correct

    assert first.minimum_ratio == 2

    assert second.minimum_ratio == 2

    assert first.matches_solver != (
        second.matches_solver
    )


# ============================================================
# STREAMLIT TEST APPLICATION
# ============================================================

APP_SOURCE = """
import streamlit as st

from core.simplex import solve_simplex

from examples.lp_problems import get_problem

from components.session import (
    initialise_session,
    get_active_problem,
    set_active_problem,
)

from components.simplex_controls import (
    render_simplex_controls,
)


initialise_session()


def change_problem():

    set_active_problem(
        get_problem(
            st.session_state["problem"]
        )
    )


st.selectbox(
    "Problem",
    options=[
        "basic_max",
        "basic_min",
        "degenerate",
        "infeasible",
        "unbounded",
    ],
    key="problem",
    on_change=change_problem,
)

result = solve_simplex(
    get_active_problem()
)

state = render_simplex_controls(
    result,
    prefix="test",
)

if state is not None:

    st.metric(
        "Selected index",
        state.step_index,
    )

    st.session_state["selected_index"] = (
        state.step_index
    )

    st.session_state["pivot_revealed"] = (
        state.pivot_revealed
    )
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        APP_SOURCE,
        default_timeout=20,
    ).run()


def assert_no_exceptions(app):

    assert len(app.exception) == 0


def get_selected_index(app):

    return app.session_state[
        "selected_index"
    ]


def select_practice_mode(app):

    app.radio(
        key="test__mode"
    ).set_value(
        "practice"
    ).run()

    assert_no_exceptions(app)


# ============================================================
# STREAMLIT NAVIGATION
# ============================================================

def test_initial_render(app):

    assert_no_exceptions(app)

    assert get_selected_index(app) == 0

    assert len(app.dataframe) == 2


def test_next_button(app):

    app.button(
        key="test__next"
    ).click().run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 1


def test_previous_button(app):

    app.button(
        key="test__next"
    ).click().run()

    app.button(
        key="test__previous"
    ).click().run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 0


def test_last_button(app):

    app.button(
        key="test__last"
    ).click().run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 2


def test_first_button(app):

    app.button(
        key="test__last"
    ).click().run()

    app.button(
        key="test__first"
    ).click().run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 0


def test_slider_navigation(app):

    app.slider(
        key="test__step_slider"
    ).set_value(2).run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 1


def test_slider_button_synchronisation(app):

    app.button(
        key="test__next"
    ).click().run()

    assert app.slider(
        key="test__step_slider"
    ).value == 2

    app.button(
        key="test__last"
    ).click().run()

    assert app.slider(
        key="test__step_slider"
    ).value == 3


def test_initial_button_states(app):

    assert app.button(
        key="test__first"
    ).disabled

    assert app.button(
        key="test__previous"
    ).disabled

    assert not app.button(
        key="test__next"
    ).disabled


def test_final_button_states(app):

    app.button(
        key="test__last"
    ).click().run()

    assert app.button(
        key="test__next"
    ).disabled

    assert app.button(
        key="test__last"
    ).disabled


def test_navigation_persists_in_session(app):

    app.button(
        key="test__next"
    ).click().run()

    progress = app.session_state[
        SIMPLEX_PROGRESS_KEY
    ]

    assert progress.step_index == 1


def test_phase_navigation(app):

    app.selectbox(
        key="problem"
    ).select("basic_min").run()

    assert_no_exceptions(app)

    app.button(
        key="test__phase_two"
    ).click().run()

    assert_no_exceptions(app)

    result = solve_simplex(
        get_problem("basic_min")
    )

    assert result.steps[
        get_selected_index(app)
    ].phase == 2

    app.button(
        key="test__phase_one"
    ).click().run()

    assert get_selected_index(app) == 0


def test_problem_change_resets_navigation(app):

    app.button(
        key="test__last"
    ).click().run()

    app.selectbox(
        key="problem"
    ).select("basic_min").run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 0


# ============================================================
# STREAMLIT PREFERENCES
# ============================================================

@pytest.mark.parametrize(
    "name",
    [
        "show_pivot",
        "show_ratios",
        "show_explanation",
    ],
)
def test_preference_persistence(app, name):

    app.checkbox(
        key=f"test__{name}"
    ).set_value(False).run()

    assert_no_exceptions(app)

    progress = app.session_state[
        SIMPLEX_PROGRESS_KEY
    ]

    assert not getattr(progress, name)


def test_hide_ratios(app):

    app.checkbox(
        key="test__show_ratios"
    ).set_value(False).run()

    assert_no_exceptions(app)

    dataframe = app.dataframe[0].value

    assert "Ratio" not in dataframe.columns


# ============================================================
# STREAMLIT PRACTICE MODE
# ============================================================

def test_practice_mode_hides_pivot(app):

    select_practice_mode(app)

    assert not app.session_state[
        "pivot_revealed"
    ]

    labels = [
        metric.label
        for metric in app.metric
    ]

    assert "Pivot element" not in labels

    assert "Entering variable" not in labels


def test_practice_mode_hides_ratios(app):

    select_practice_mode(app)

    dataframe = app.dataframe[0].value

    assert "Ratio" not in dataframe.columns


def test_practice_mode_hides_history(app):

    select_practice_mode(app)

    assert len(app.dataframe) == 1


def test_practice_correct_answer(app):

    select_practice_mode(app)

    find_exercise_widget(
        app.selectbox,
        "entering",
    ).select("x2").run()

    find_exercise_widget(
        app.selectbox,
        "leaving",
    ).select("s2").run()

    find_exercise_widget(
        app.button,
        "check",
    ).click().run()

    assert_no_exceptions(app)

    assert any(
        "Correct." in message.value
        for message in app.success
    )


def test_practice_incorrect_answer(app):

    select_practice_mode(app)

    find_exercise_widget(
        app.selectbox,
        "entering",
    ).select("x2").run()

    find_exercise_widget(
        app.selectbox,
        "leaving",
    ).select("s3").run()

    find_exercise_widget(
        app.button,
        "check",
    ).click().run()

    assert_no_exceptions(app)

    assert any(
        "minimum ratio test" in message.value
        for message in app.warning
    )


def test_reveal_pivot(app):

    select_practice_mode(app)

    find_exercise_widget(
        app.button,
        "reveal",
    ).click().run()

    assert_no_exceptions(app)

    assert app.session_state[
        "pivot_revealed"
    ]

    assert "Ratio" in (
        app.dataframe[0].value.columns
    )


def test_next_practice_step_conceals_pivot(app):

    select_practice_mode(app)

    find_exercise_widget(
        app.button,
        "reveal",
    ).click().run()

    app.button(
        key="test__next"
    ).click().run()

    assert_no_exceptions(app)

    assert not app.session_state[
        "pivot_revealed"
    ]


def test_return_to_demonstration(app):

    select_practice_mode(app)

    app.radio(
        key="test__mode"
    ).set_value(
        "demonstration"
    ).run()

    assert_no_exceptions(app)

    assert app.session_state[
        "pivot_revealed"
    ]

    assert len(app.dataframe) == 2


def test_practice_final_step(app):

    select_practice_mode(app)

    app.button(
        key="test__last"
    ).click().run()

    assert_no_exceptions(app)

    assert get_selected_index(app) == 2

    assert app.session_state[
        "pivot_revealed"
    ]


# ============================================================
# SPECIAL PROBLEMS
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    [
        "basic_min",
        "degenerate",
        "infeasible",
        "unbounded",
    ],
)
def test_special_problem_rendering(
    app,
    problem_id,
):

    app.selectbox(
        key="problem"
    ).select(problem_id).run()

    assert_no_exceptions(app)

    app.button(
        key="test__last"
    ).click().run()

    assert_no_exceptions(app)

def test_identical_step_signatures():

    problem = get_problem("basic_max")

    step = solve_simplex(problem).steps[0]

    assert get_step_signature(step) == (
        get_step_signature(replace(step))
    )


def test_different_step_signatures():

    problem = get_problem("basic_max")

    result = solve_simplex(problem)

    assert get_step_signature(
        result.steps[0]
    ) != get_step_signature(
        result.steps[1]
    )


def test_changed_pivot_signature():

    problem = get_problem("basic_max")

    step = solve_simplex(problem).steps[0]

    modified = replace(
        step,
        pivot_column=0,
    )

    assert get_step_signature(step) != (
        get_step_signature(modified)
    )


def test_changed_explanation_preserves_signature():

    problem = get_problem("basic_max")

    step = solve_simplex(problem).steps[0]

    modified = replace(
        step,
        explanation="Alternative explanation",
    )

    assert get_step_signature(step) == (
        get_step_signature(modified)
    )


def test_learning_mode_guidance_enabled_by_default():

    from components.simplex_controls import (
        SimplexControlsOptions,
    )

    options = SimplexControlsOptions()

    assert options.show_learning_mode_guidance


def test_learning_mode_guidance_can_be_disabled():

    from components.simplex_controls import (
        SimplexControlsOptions,
    )

    options = SimplexControlsOptions(
        show_learning_mode_guidance=False,
    )

    assert not options.show_learning_mode_guidance
