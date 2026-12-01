
"""
components/simplex_controls.py

Reusable Streamlit controls for navigating, presenting
and practising simplex iterations.

The component does not modify the simplex result or
perform tableau pivot operations.
"""

from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal
from hashlib import sha256

import streamlit as st

from core.models import (
    SimplexResult,
    SimplexStep,
    StepType,
)

from components.session import (
    get_simplex_progress,
    set_simplex_step,
    update_simplex_progress,
    get_display_preferences,
    get_mathematical_revision,
)

from components.ui_style import (
    render_learning_mode_guidance,
)

from visualization.formatting import (
    DEFAULT_FORMAT,
    FormatOptions,
    format_number,
    format_variable,
)

from visualization.math_notation import latex_pivot_operations

from visualization.tableau import (
    TableauOptions,
    create_styled_tableau,
    create_iteration_dataframe,
    get_tableau_style,
    get_pivot_information,
    get_step_summary,
    validate_step,
)


DEFAULT_TOLERANCE = 1e-9

LearningMode = Literal[
    "demonstration",
    "practice",
]


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class SimplexControlsOptions:
    """Configure the reusable simplex interface."""

    show_navigation: bool = True

    show_phase_navigation: bool = True

    show_preferences: bool = True

    show_summary: bool = True

    show_tableau: bool = True

    show_pivot_information: bool = True

    show_history: bool = True

    allow_practice: bool = True

    tolerance: float = DEFAULT_TOLERANCE

    show_learning_mode_guidance: bool = True

    def __post_init__(self):

        if (
            not isfinite(self.tolerance)
            or self.tolerance < 0
        ):

            raise ValueError(
                "Tolerance must be finite "
                "and non-negative."
            )


DEFAULT_CONTROLS_OPTIONS = SimplexControlsOptions()


# ============================================================
# PRESENTATION MODELS
# ============================================================

@dataclass(frozen=True)
class NavigationState:
    """Available navigation operations."""

    step_index: int

    n_steps: int

    can_go_previous: bool

    can_go_next: bool

    phase_one_index: int | None = None

    phase_two_index: int | None = None


@dataclass(frozen=True)
class PracticeCandidates:
    """Variables available for a pivot exercise."""

    entering_variables: tuple[str, ...] = ()

    leaving_variables: tuple[str, ...] = ()


@dataclass(frozen=True)
class PivotFeedback:
    """Result of evaluating a student's pivot choice."""

    is_correct: bool

    message: str

    entering_correct: bool = False

    leaving_correct: bool = False

    matches_solver: bool = False

    selected_ratio: float | None = None

    minimum_ratio: float | None = None


@dataclass(frozen=True)
class SimplexControlsState:
    """Current state returned to the calling page."""

    step_index: int

    step: SimplexStep

    mode: LearningMode

    pivot_revealed: bool


# ============================================================
# NAVIGATION HELPERS
# ============================================================

def get_phase_indices(
    result: SimplexResult,
    phase: int,
) -> tuple[int, ...]:
    """Return snapshot indices belonging to a phase."""

    if phase not in (1, 2):

        raise ValueError(
            "Phase must be 1 or 2."
        )

    return tuple(
        index
        for index, step in enumerate(result.steps)
        if step.phase == phase
    )


def get_navigation_state(
    result: SimplexResult,
    step_index: int,
) -> NavigationState:
    """Determine available navigation operations."""

    if (
        isinstance(step_index, bool)
        or not isinstance(step_index, int)
    ):

        raise TypeError(
            "Step index must be an integer."
        )

    n_steps = len(result.steps)

    index = min(
        max(step_index, 0),
        max(n_steps - 1, 0),
    )

    phase_one = get_phase_indices(result, 1)

    phase_two = get_phase_indices(result, 2)

    return NavigationState(
        step_index=index,
        n_steps=n_steps,
        can_go_previous=index > 0,
        can_go_next=index < n_steps - 1,
        phase_one_index=(
            phase_one[0]
            if phase_one
            else None
        ),
        phase_two_index=(
            phase_two[0]
            if phase_two
            else None
        ),
    )


def get_step_label(
    step: SimplexStep,
    index: int,
) -> str:
    """Return a label identifying a unique snapshot."""

    phase = "I" if step.phase == 1 else "II"

    return (
        f"Step {index + 1} | "
        f"Phase {phase} | "
        f"Iteration {step.iteration}"
    )


def get_step_signature(
    step: SimplexStep,
) -> str:
    """Identify the mathematical content of a snapshot.

    Prevent exercise answers from being reused for
    a different tableau or pivot selection.
    """

    content = (
        step.phase,
        step.iteration,
        step.tableau,
        step.column_names,
        step.basis,
        step.pivot_row,
        step.pivot_column,
        step.step_type.value,
    )

    return sha256(
        repr(content).encode("utf-8")
    ).hexdigest()



# ============================================================
# PRACTICE MODE
# ============================================================

def is_practice_step(
    step: SimplexStep,
) -> bool:
    """Return whether a regular pivot can be practised.

    Cleanup pivots are excluded because they follow
    different rules from ordinary improving pivots.
    """

    return (
        step.step_type == StepType.PIVOT
        and step.has_pivot
    )


def get_practice_candidates(
    step: SimplexStep,
) -> PracticeCandidates:
    """Return selectable entering and leaving variables.

    Incorrect entering candidates are deliberately
    included so that students must inspect the tableau.
    """

    validate_step(step)

    if not is_practice_step(step):

        return PracticeCandidates()

    return PracticeCandidates(
        entering_variables=tuple(
            name
            for index, name in enumerate(
                step.column_names
            )
            if index not in step.basis
        ),
        leaving_variables=tuple(
            step.column_names[index]
            for index in step.basis
        ),
    )


def evaluate_pivot_choice(
    step: SimplexStep,
    entering_variable: str,
    leaving_variable: str,
    tolerance: float = DEFAULT_TOLERANCE,
) -> PivotFeedback:
    """Evaluate an ordinary simplex pivot choice.

    Any improving non-basic variable is accepted,
    provided the leaving variable satisfies the
    minimum non-negative ratio test.

    The solver's own choice is identified separately.
    """

    validate_step(step)

    if (
        not isfinite(tolerance)
        or tolerance < 0
    ):

        raise ValueError(
            "Tolerance must be finite "
            "and non-negative."
        )

    if not is_practice_step(step):

        return PivotFeedback(
            is_correct=False,
            message=(
                "This step does not contain "
                "a regular simplex pivot."
            ),
        )

    candidates = get_practice_candidates(step)

    if (
        entering_variable
        not in candidates.entering_variables
    ):

        return PivotFeedback(
            is_correct=False,
            message=(
                "Select a non-basic variable "
                "as the entering variable."
            ),
        )

    column = step.column_names.index(
        entering_variable
    )

    reduced_cost = step.tableau[-1][column]

    if reduced_cost >= -tolerance:

        return PivotFeedback(
            is_correct=False,
            message=(
                "The selected entering variable "
                "does not have an improving "
                "objective-row coefficient."
            ),
        )

    ratios = {}

    for row_index, row in enumerate(
        step.tableau[:-1]
    ):

        coefficient = row[column]

        rhs = row[-1]

        if (
            coefficient > tolerance
            and rhs >= -tolerance
        ):

            ratios[row_index] = (
                max(rhs, 0.0) / coefficient
            )

    if not ratios:

        return PivotFeedback(
            is_correct=False,
            entering_correct=True,
            message=(
                "The entering column has no "
                "eligible leaving row."
            ),
        )

    minimum_ratio = min(ratios.values())

    if (
        leaving_variable
        not in candidates.leaving_variables
    ):

        return PivotFeedback(
            is_correct=False,
            entering_correct=True,
            minimum_ratio=minimum_ratio,
            message=(
                "Select a basic variable "
                "as the leaving variable."
            ),
        )

    leaving_column = step.column_names.index(
        leaving_variable
    )

    row_index = step.basis.index(
        leaving_column
    )

    selected_ratio = ratios.get(row_index)

    if selected_ratio is None:

        return PivotFeedback(
            is_correct=False,
            entering_correct=True,
            minimum_ratio=minimum_ratio,
            message=(
                "The selected leaving row is "
                "not eligible for the ratio test."
            ),
        )

    if not isclose(
        selected_ratio,
        minimum_ratio,
        rel_tol=tolerance,
        abs_tol=tolerance,
    ):

        return PivotFeedback(
            is_correct=False,
            entering_correct=True,
            selected_ratio=selected_ratio,
            minimum_ratio=minimum_ratio,
            message=(
                "The entering variable is valid, "
                "but the leaving variable does not "
                "satisfy the minimum ratio test."
            ),
        )

    matches_solver = (
        column == step.pivot_column
        and row_index == step.pivot_row
    )

    message = (
        "Correct. Your choice matches "
        "the solver's pivot."
        if matches_solver
        else
        "Correct. This is a valid alternative "
        "pivot. The demonstration will continue "
        "along the solver's selected path."
    )

    return PivotFeedback(
        is_correct=True,
        entering_correct=True,
        leaving_correct=True,
        matches_solver=matches_solver,
        selected_ratio=selected_ratio,
        minimum_ratio=minimum_ratio,
        message=message,
    )


# ============================================================
# SESSION AND WIDGET HELPERS
# ============================================================

def _key(
    prefix: str,
    name: str,
) -> str:

    return f"{prefix}__{name}"


def _navigate(
    step_index: int,
    n_steps: int,
) -> None:

    set_simplex_step(
        step_index,
        n_steps,
    )


def _navigate_from_slider(
    key: str,
    n_steps: int,
) -> None:

    set_simplex_step(
        st.session_state[key] - 1,
        n_steps,
    )


def _save_preference(
    key: str,
    name: str,
) -> None:

    update_simplex_progress(
        **{
            name: st.session_state[key]
        }
    )


def _reveal_pivot(
    key: str,
) -> None:

    st.session_state[key] = True


def _reset_feedback(
    key: str,
) -> None:

    st.session_state[key] = False


# ============================================================
# NAVIGATION WIDGETS
# ============================================================

def render_simplex_navigation(
    result: SimplexResult,
    prefix: str = "simplex",
    show_phase_navigation: bool = True,
) -> int:
    """Render controls and return the selected index."""

    state = get_navigation_state(
        result,
        get_simplex_progress().step_index,
    )

    if state.n_steps == 0:

        set_simplex_step(0, 0)

        st.info("No simplex steps available.")

        return 0

    set_simplex_step(
        state.step_index,
        state.n_steps,
    )

    index = state.step_index

    n_steps = state.n_steps

    columns = st.columns(4)

    buttons = (
        (
            "First",
            "first",
            0,
            not state.can_go_previous,
        ),
        (
            "Previous",
            "previous",
            index - 1,
            not state.can_go_previous,
        ),
        (
            "Next",
            "next",
            index + 1,
            not state.can_go_next,
        ),
        (
            "Last",
            "last",
            n_steps - 1,
            not state.can_go_next,
        ),
    )

    for column, button in zip(
        columns,
        buttons,
    ):

        label, name, target, disabled = button

        column.button(
            label,
            key=_key(prefix, name),
            disabled=disabled,
            on_click=_navigate,
            args=(target, n_steps),
            width="stretch",
        )

    if n_steps > 1:

        slider_key = _key(
            prefix,
            "step_slider",
        )

        # The persistent session state is authoritative.
        # Synchronise before creating the widget.

        st.session_state[slider_key] = index + 1

        st.slider(
            "Tableau step",
            min_value=1,
            max_value=n_steps,
            step=1,
            key=slider_key,
            on_change=_navigate_from_slider,
            args=(slider_key, n_steps),
        )

    st.caption(
        get_step_label(
            result.steps[index],
            index,
        )
        + f" | {n_steps} snapshots"
    )

    if (
        show_phase_navigation
        and state.phase_one_index is not None
        and state.phase_two_index is not None
    ):

        columns = st.columns(2)

        columns[0].button(
            "Go to Phase I",
            key=_key(prefix, "phase_one"),
            disabled=(
                index == state.phase_one_index
            ),
            on_click=_navigate,
            args=(
                state.phase_one_index,
                n_steps,
            ),
            width="stretch",
        )

        columns[1].button(
            "Go to Phase II",
            key=_key(prefix, "phase_two"),
            disabled=(
                index == state.phase_two_index
            ),
            on_click=_navigate,
            args=(
                state.phase_two_index,
                n_steps,
            ),
            width="stretch",
        )

    return index


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def render_simplex_preferences(
    prefix: str = "simplex",
) -> None:
    """Render shared simplex display preferences."""

    progress = get_simplex_progress()

    preferences = (
        ("Highlight pivot", "show_pivot"),
        ("Show ratios", "show_ratios"),
        ("Show explanation", "show_explanation"),
    )

    columns = st.columns(3)

    for column, preference in zip(
        columns,
        preferences,
    ):

        label, name = preference

        key = _key(prefix, name)

        st.session_state[key] = getattr(
            progress,
            name,
        )

        column.checkbox(
            label,
            key=key,
            on_change=_save_preference,
            args=(key, name),
        )


# ============================================================
# STEP SUMMARY
# ============================================================

def render_step_summary(
    step: SimplexStep,
    formatting: FormatOptions = DEFAULT_FORMAT,
    conceal_pivot: bool = False,
) -> None:
    """Render phase, iteration and current solution."""

    summary = get_step_summary(
        step,
        formatting,
    )

    title = (
        "Determine the next pivot"
        if conceal_pivot
        else summary.title
    )

    st.subheader(title)

    columns = st.columns(4)

    columns[0].metric(
        "Phase",
        "I" if step.phase == 1 else "II",
    )

    columns[1].metric(
        "Iteration",
        summary.iteration,
    )

    columns[2].metric(
        "Decision vector",
        summary.solution,
    )

    columns[3].metric(
        summary.objective_label,
        summary.objective_value,
    )

    if step.phase == 1:

        st.caption(
            "Phase I uses an auxiliary objective. "
            "The current decision vector is not "
            "necessarily feasible for the "
            "original problem."
        )


# ============================================================
# PIVOT INFORMATION
# ============================================================

def render_pivot_information(
    step: SimplexStep,
    formatting: FormatOptions = DEFAULT_FORMAT,
    show_ratios: bool = True,
) -> None:
    """Render the solver's selected pivot."""

    pivot = get_pivot_information(step)

    if not pivot.has_pivot:

        if pivot.entering_variable is not None:

            st.info(
                "Entering variable: "
                + format_variable(
                    pivot.entering_variable,
                    formatting,
                )
                + ". No leaving variable selected."
            )

        return

    st.markdown("**Pivot information**")

    columns = st.columns(
        4 if show_ratios else 3
    )

    columns[0].metric(
        "Entering variable",
        format_variable(
            pivot.entering_variable,
            formatting,
        ),
    )

    columns[1].metric(
        "Leaving variable",
        format_variable(
            pivot.leaving_variable,
            formatting,
        ),
    )

    columns[2].metric(
        "Pivot element",
        format_number(
            pivot.pivot_value,
            formatting,
        ),
    )

    if show_ratios:

        columns[3].metric(
            "Selected ratio",
            (
                format_number(
                    pivot.selected_ratio,
                    formatting,
                )
                if pivot.selected_ratio is not None
                else "—"
            ),
        )

    if pivot.is_cleanup:

        st.caption(
            "This cleanup pivot removes an "
            "artificial variable from the basis. "
            "It is not a regular improving pivot."
        )


# ============================================================
# PIVOT EXERCISE
# ============================================================

def render_pivot_exercise(
    step: SimplexStep,
    prefix: str,
    formatting: FormatOptions = DEFAULT_FORMAT,
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    """Allow a student to propose a pivot."""

    candidates = get_practice_candidates(step)

    if not candidates.entering_variables:

        return

    feedback_key = _key(
        prefix,
        "feedback",
    )

    reveal_key = _key(
        prefix,
        "revealed",
    )

    st.markdown(
        "**Determine the entering and "
        "leaving variables.**"
    )

    columns = st.columns(2)

    entering = columns[0].selectbox(
        "Entering variable",
        options=candidates.entering_variables,
        index=None,
        placeholder="Select a variable",
        format_func=lambda name: format_variable(
            name,
            formatting,
        ),
        key=_key(prefix, "entering"),
        on_change=_reset_feedback,
        args=(feedback_key,),
    )

    leaving = columns[1].selectbox(
        "Leaving variable",
        options=candidates.leaving_variables,
        index=None,
        placeholder="Select a variable",
        format_func=lambda name: format_variable(
            name,
            formatting,
        ),
        key=_key(prefix, "leaving"),
        on_change=_reset_feedback,
        args=(feedback_key,),
    )

    columns = st.columns(2)

    if columns[0].button(
        "Check answer",
        key=_key(prefix, "check"),
        disabled=(
            entering is None
            or leaving is None
        ),
        width="stretch",
    ):

        st.session_state[feedback_key] = True

    columns[1].button(
        "Reveal pivot",
        key=_key(prefix, "reveal"),
        on_click=_reveal_pivot,
        args=(reveal_key,),
        width="stretch",
    )

    if (
        st.session_state.get(feedback_key, False)
        and entering is not None
        and leaving is not None
    ):

        feedback = evaluate_pivot_choice(
            step,
            entering,
            leaving,
            tolerance,
        )

        if feedback.is_correct:

            st.success(feedback.message)

        else:

            st.warning(feedback.message)


# ============================================================
# DEGENERACY AND EXPLANATION
# ============================================================

def render_step_explanation(
    step: SimplexStep,
    show_explanation: bool = True,
    conceal_pivot: bool = False,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Render diagnostic and educational information."""

    if step.is_degenerate:

        st.info(
            "Degenerate basic solution: "
            "at least one basic variable is zero."
        )

    if conceal_pivot:

        return

    if step.is_degenerate_pivot:

        st.info(
            "Degenerate pivot: the basis changes "
            "without changing the current "
            "basic solution."
        )

    if show_explanation and step.explanation:

        st.markdown("**Explanation**")

        st.write(step.explanation)

    if show_explanation and step.has_pivot:
        st.markdown("**Row operations**")
        for operation in latex_pivot_operations(step, formatting):
            st.latex(operation)


# ============================================================
# COMPLETE REUSABLE COMPONENT
# ============================================================

def render_simplex_controls(
    result: SimplexResult,
    prefix: str = "simplex",
    options: SimplexControlsOptions = (
        DEFAULT_CONTROLS_OPTIONS
    ),
    formatting: FormatOptions | None = None,
) -> SimplexControlsState | None:
    """Render a complete simplex interface.

    Returns the selected snapshot so that the calling
    page can synchronise other visualisations.
    """

    if not prefix.strip():

        raise ValueError(
            "Component prefix must not be empty."
        )

    if not result.steps:

        st.info("No simplex snapshots available.")

        return None

    display = get_display_preferences()

    if formatting is None:

        formatting = FormatOptions(
            mode=display.number_mode,
        )

    style = get_tableau_style(
        display.theme
    )

    # --------------------------------------------------------
    # Learning mode
    # --------------------------------------------------------

    mode: LearningMode = "demonstration"

    if options.allow_practice:

        mode = st.radio(
            "Learning mode",
            options=[
                "demonstration",
                "practice",
            ],
            format_func=str.capitalize,
            horizontal=True,
            key=_key(prefix, "mode"),
        )

        if options.show_learning_mode_guidance:

            render_learning_mode_guidance(
                mode
            )

    # --------------------------------------------------------
    # Navigation
    # --------------------------------------------------------

    if options.show_navigation:

        index = render_simplex_navigation(
            result,
            prefix=prefix,
            show_phase_navigation=(
                options.show_phase_navigation
            ),
        )

    else:

        state = get_navigation_state(
            result,
            get_simplex_progress().step_index,
        )

        index = state.step_index

        set_simplex_step(
            index,
            state.n_steps,
        )

    step = result.steps[index]

    # --------------------------------------------------------
    # Display preferences
    # --------------------------------------------------------

    if options.show_preferences:

        render_simplex_preferences(prefix)

    progress = get_simplex_progress()

    # --------------------------------------------------------
    # Practice state
    # --------------------------------------------------------

    revision = get_mathematical_revision()

    exercise_prefix = (
        f"{prefix}__exercise_"
        f"{get_mathematical_revision()}_"
        f"{index}_"
        f"{get_step_signature(step)}"
    )


    reveal_key = _key(
        exercise_prefix,
        "revealed",
    )

    practice_active = (
        mode == "practice"
        and is_practice_step(step)
    )

    pivot_revealed = (
        not practice_active
        or st.session_state.get(
            reveal_key,
            False,
        )
    )

    conceal_pivot = not pivot_revealed

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    if options.show_summary:

        render_step_summary(
            step,
            formatting,
            conceal_pivot,
        )

    # --------------------------------------------------------
    # Tableau
    # --------------------------------------------------------

    if options.show_tableau:

        tableau_options = TableauOptions(
            show_ratios=(
                progress.show_ratios
                and not conceal_pivot
            ),
            highlight_pivot=(
                progress.show_pivot
                and not conceal_pivot
            ),
            highlight_reduced_costs=(
                not conceal_pivot
            ),
        )

        styled = create_styled_tableau(
            step,
            options=tableau_options,
            style=style,
            formatting=formatting,
            tolerance=options.tolerance,
        )

        st.caption(
            "Q is the internal maximisation objective. "
            "In Phase I, Q = −W (W is the sum of artificial "
            "variables). In Phase II, Q = Z for maximisation "
            "and Q = −Z for minimisation. "
            "The summary reports the original or auxiliary objective."
        )

        st.dataframe(
            styled,
            hide_index=True,
            width="stretch",
            key=_key(prefix, "tableau"),
        )

    # --------------------------------------------------------
    # Exercise or pivot explanation
    # --------------------------------------------------------

    if conceal_pivot:

        render_pivot_exercise(
            step,
            exercise_prefix,
            formatting,
            options.tolerance,
        )

    elif options.show_pivot_information:

        render_pivot_information(
            step,
            formatting,
            show_ratios=progress.show_ratios,
        )

    render_step_explanation(
        step,
        show_explanation=(
            progress.show_explanation
        ),
        conceal_pivot=conceal_pivot,
        formatting=formatting,
    )

    # --------------------------------------------------------
    # Iteration history
    # --------------------------------------------------------

    # Hide the full history in practice mode to avoid
    # revealing subsequent pivots and final solutions.

    if (
        options.show_history
        and mode == "demonstration"
    ):

        with st.expander("Iteration history"):

            history = create_iteration_dataframe(
                result,
                formatting=formatting,
                show_explanations=(
                    progress.show_explanation
                ),
            )

            st.dataframe(
                history,
                hide_index=True,
                width="stretch",
                key=_key(prefix, "history"),
            )

    return SimplexControlsState(
        step_index=index,
        step=step,
        mode=mode,
        pivot_revealed=pivot_revealed,
    )
