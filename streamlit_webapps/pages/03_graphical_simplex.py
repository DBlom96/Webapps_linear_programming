
"""
pages/03_graphical_simplex.py

Interactive graphical simplex method.

Synchronises algebraic simplex tableaus with
the graphical representation of a two-variable
linear programming problem.
"""

import streamlit as st

from core.models import (
    LPProblem,
    SimplexResult,
)

from core.simplex import SimplexOptions

from components.problem_input import (
    ProblemInputOptions,
    render_problem_input,
)

from components.results import (
    ResultsOptions,
    render_results,
)

from components.session import (
    initialise_session,
    get_active_problem,
    get_display_preferences,
    update_display_preferences,
    synchronise_problem_input,
    commit_problem_input,
    synchronise_simplex_context,
    get_cached_simplex_result,
)

from components.simplex_settings import (
    render_simplex_settings,
)

from components.simplex_controls import (
    SimplexControlsOptions,
    SimplexControlsState,
    render_simplex_controls,
)

from components.graphical_settings import (
    GraphicalSimplexPreferences,
    DEFAULT_GRAPHICAL_PREFERENCES,
    PLOT_PREFERENCES_KEY,
    get_graphical_preferences,
    update_graphical_preferences,
    reset_graphical_preferences,
)

from components.diagnostics import (
    GRAPHICAL_SIMPLEX_DIAGNOSTICS_OPTIONS,
    render_diagnostics,
)

from visualization.formatting import (
    FormatOptions,
    DEFAULT_FORMAT,
    format_number,
    format_point,
)

from visualization.styles import (
    get_style,
    get_plot_config,
)

from visualization.simplex_plot import (
    SimplexPlotOptions,
    DEFAULT_PATH_STYLE,
    DARK_PATH_STYLE,
    create_simplex_figure,
)


PAGE_PREFIX = "graphical_simplex"

INPUT_PREFIX = PAGE_PREFIX + "__input"

CONTROLS_PREFIX = PAGE_PREFIX + "__controls"

MAX_CONSTRAINTS = 10

# ============================================================
# PURE HELPER FUNCTIONS
# ============================================================

def is_graphically_supported(
    problem: LPProblem,
) -> bool:
    """Check whether the problem has two variables."""

    return problem.n_variables == 2


def is_final_step(
    result: SimplexResult,
    state: SimplexControlsState,
) -> bool:
    """Check whether the final snapshot is selected."""

    return (
        bool(result.steps)
        and state.step_index
        == len(result.steps) - 1
    )


def can_reveal_future(
    state: SimplexControlsState,
) -> bool:
    """Allow future path information in demonstration mode."""

    return state.mode == "demonstration"


def can_reveal_final_results(
    result: SimplexResult,
    state: SimplexControlsState,
    reveal_solution: bool = True,
) -> bool:
    """Determine whether final results may be shown."""

    if not reveal_solution:
        return False

    return (
        state.mode == "demonstration"
        or is_final_step(result, state)
    )


def get_formatting() -> FormatOptions:
    """Return shared number formatting preferences."""

    preferences = get_display_preferences()

    return FormatOptions(
        mode=preferences.number_mode,
    )


def build_plot_options(
    result: SimplexResult,
    state: SimplexControlsState,
    graphical_preferences: GraphicalSimplexPreferences,
    *,
    reveal_solution: bool = True,
    show_vertex_labels: bool = False,
    show_objective_line: bool = True,
    show_objective_direction: bool = False,
    tolerance: float = 1e-9,
) -> SimplexPlotOptions:
    """Translate display and learning preferences
    into graphical simplex plot options.

    Future path information is always concealed
    in practice mode.
    """

    reveal_future = can_reveal_future(state)

    reveal_final = can_reveal_final_results(
        result,
        state,
        reveal_solution,
    )

    return SimplexPlotOptions(
        show_constraints=(
            graphical_preferences.show_constraints
        ),
        show_feasible_region=(
            graphical_preferences.show_feasible_region
        ),
        show_vertices=(
            graphical_preferences.show_vertices
        ),
        show_vertex_labels=show_vertex_labels,
        show_path=(
            graphical_preferences.show_path
        ),
        show_future_path=(
            reveal_future
            and graphical_preferences.show_future_path
        ),
        show_current_point=True,
        show_previous_point=(
            graphical_preferences.show_previous_point
        ),
        show_next_point=(
            reveal_future
            and graphical_preferences.show_next_point
        ),
        show_path_labels=(
            graphical_preferences.show_path_labels
        ),
        show_objective_line=show_objective_line,
        show_objective_direction=(
            show_objective_direction
        ),
        show_phase_one=(
            graphical_preferences.show_phase_one
        ),
        show_degeneracy=(
            graphical_preferences.show_degeneracy
        ),
        show_optimal_solution=reveal_final,
        show_alternative_optima=(
            reveal_final
            and graphical_preferences.show_alternative_optima
        ),
        show_status=reveal_final,
        reveal_future=reveal_future,
        tolerance=tolerance,
        title="Graphical simplex method",
    )


# ============================================================
# DISPLAY CALLBACKS
# ============================================================

def _save_display_preference(
    field: str,
    key: str,
) -> None:

    update_display_preferences(
        **{
            field: st.session_state[key]
        }
    )


def _save_graphical_preference(
    field: str,
    key: str,
) -> None:

    update_graphical_preferences(
        **{
            field: st.session_state[key]
        }
    )


# ============================================================
# SHARED DISPLAY SETTINGS
# ============================================================

def render_display_settings() -> None:
    """Render shared application display settings."""

    preferences = get_display_preferences()

    theme_key = PAGE_PREFIX + "__theme"

    st.session_state[theme_key] = (
        preferences.theme
    )

    st.selectbox(
        "Visualisation theme",
        options=["light", "dark"],
        key=theme_key,
        on_change=_save_display_preference,
        args=("theme", theme_key),
    )

    number_key = PAGE_PREFIX + "__number_mode"

    st.session_state[number_key] = (
        preferences.number_mode
    )

    st.radio(
        "Number format",
        options=[
            "decimal",
            "fraction",
            "scientific",
        ],
        key=number_key,
        on_change=_save_display_preference,
        args=("number_mode", number_key),
    )

    fields = (
        (
            "reveal_solution",
            "Show final solution",
        ),
        (
            "show_vertex_labels",
            "Show vertex labels",
        ),
        (
            "show_objective_line",
            "Show objective line",
        ),
        (
            "show_objective_direction",
            "Show objective direction",
        ),
        (
            "show_constraint_analysis",
            "Show constraint analysis",
        ),
        (
            "show_non_negativity",
            "Include non-negativity constraints",
        ),
    )

    for field, label in fields:

        key = f"{PAGE_PREFIX}__{field}"

        st.session_state[key] = getattr(
            preferences,
            field,
        )

        st.checkbox(
            label,
            key=key,
            on_change=_save_display_preference,
            args=(field, key),
        )


# ============================================================
# GRAPHICAL DISPLAY SETTINGS
# ============================================================

def render_graphical_settings() -> None:
    """Render page-specific graphical settings."""

    preferences = get_graphical_preferences()

    fields = (
        (
            "show_constraints",
            "Show constraints",
        ),
        (
            "show_feasible_region",
            "Show feasible region",
        ),
        (
            "show_vertices",
            "Show vertices",
        ),
        (
            "show_path",
            "Show simplex path",
        ),
        (
            "show_future_path",
            "Show future path",
        ),
        (
            "show_previous_point",
            "Show previous point",
        ),
        (
            "show_next_point",
            "Show next point",
        ),
        (
            "show_path_labels",
            "Show path labels",
        ),
        (
            "show_phase_one",
            "Show Phase I",
        ),
        (
            "show_degeneracy",
            "Show degeneracy",
        ),
        (
            "show_alternative_optima",
            "Show alternative optima",
        ),
    )

    with st.expander(
        "Graphical display settings",
        expanded=True,
    ):

        for field, label in fields:

            key = (
                f"{PAGE_PREFIX}__plot__{field}"
            )

            st.session_state[key] = getattr(
                preferences,
                field,
            )

            st.checkbox(
                label,
                key=key,
                on_change=_save_graphical_preference,
                args=(field, key),
            )

        st.caption(
            "Future points and future paths are "
            "only displayed in demonstration mode."
        )

        st.button(
            "Reset graphical settings",
            key=PAGE_PREFIX + "__reset_plot",
            on_click=reset_graphical_preferences,
        )


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> SimplexOptions:
    """Render shared solver and display settings."""

    with st.sidebar:

        st.header("Simplex settings")

        options = render_simplex_settings(
            prefix=PAGE_PREFIX + "__solver",
        )

        st.divider()

        st.header("Display settings")

        render_display_settings()

        st.divider()

        render_graphical_settings()

    return options


# ============================================================
# PROBLEM COMPATIBILITY
# ============================================================

def render_unsupported_problem(
    problem: LPProblem,
) -> None:
    """Explain why a problem cannot be plotted.

    Never modify or truncate the active problem
    automatically.
    """

    st.warning(
        "The graphical simplex method requires "
        "exactly two decision variables."
    )

    st.write(
        "The active problem contains "
        f"{problem.n_variables} decision variables."
    )

    st.info(
        "Return to the Simplex method page to "
        "continue working with this problem, "
        "or explicitly change its dimension."
    )

    st.caption(
        "The active problem has not been modified."
    )


# ============================================================
# PROBLEM DEFINITION
# ============================================================

def render_problem_definition() -> LPProblem | None:
    """Render and synchronise the shared LP problem."""

    st.header("1. Problem definition")

    active_problem = get_active_problem()

    if not is_graphically_supported(
        active_problem
    ):

        render_unsupported_problem(
            active_problem
        )

        return None

    synchronise_problem_input(
        INPUT_PREFIX
    )

    options = ProblemInputOptions(
        n_variables=2,
        min_constraints=0,
        max_constraints=max(
            MAX_CONSTRAINTS,
            active_problem.n_constraints,
        ),
        show_examples=True,
        show_preview=True,
        show_problem_name=True,
    )

    with st.expander(
        "Edit linear programming problem",
        expanded=True,
    ):

        problem = render_problem_input(
            prefix=INPUT_PREFIX,
            options=options,
            initial_problem=active_problem,
        )

    if problem is None:

        st.info(
            "Enter a valid linear programming "
            "problem to continue."
        )

        return None

    commit_problem_input(
        problem,
        INPUT_PREFIX,
    )

    return get_active_problem()


# ============================================================
# SIMPLEX CONTROLS
# ============================================================

def render_algebraic_representation(
    result: SimplexResult,
    formatting: FormatOptions,
    tolerance: float,
) -> SimplexControlsState | None:
    """Render the algebraic simplex representation."""

    st.subheader(
        "Algebraic representation"
    )

    return render_simplex_controls(
        result,
        prefix=CONTROLS_PREFIX,
        options=SimplexControlsOptions(
            show_navigation=True,
            show_phase_navigation=True,
            show_preferences=True,
            show_summary=True,
            show_tableau=True,
            show_pivot_information=True,
            show_history=False,
            allow_practice=True,
            tolerance=tolerance,
        ),
        formatting=formatting,
    )


# ============================================================
# GRAPHICAL REPRESENTATION
# ============================================================

def render_graphical_representation(
    problem: LPProblem,
    result: SimplexResult,
    state: SimplexControlsState,
    formatting: FormatOptions,
    tolerance: float,
) -> None:
    """Render the graph for the selected tableau."""

    st.subheader(
        "Graphical representation"
    )

    preferences = get_display_preferences()

    graphical_preferences = (
        get_graphical_preferences()
    )

    options = build_plot_options(
        result,
        state,
        graphical_preferences,
        reveal_solution=(
            preferences.reveal_solution
        ),
        show_vertex_labels=(
            preferences.show_vertex_labels
        ),
        show_objective_line=(
            preferences.show_objective_line
        ),
        show_objective_direction=(
            preferences.show_objective_direction
        ),
        tolerance=tolerance,
    )

    style = get_style(
        preferences.theme
    )

    path_style = (
        DARK_PATH_STYLE
        if preferences.theme == "dark"
        else DEFAULT_PATH_STYLE
    )

    figure = create_simplex_figure(
        problem,
        result,
        step_index=state.step_index,
        options=options,
        style=style,
        path_style=path_style,
        formatting=formatting,
    )

    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        config=get_plot_config(),
        key=PAGE_PREFIX + "__figure",
    )

    if (
        state.step.phase == 1
        and not graphical_preferences.show_phase_one
    ):

        st.info(
            "Phase I path information is hidden. "
            "Enable Show Phase I to display it."
        )

    if state.mode == "practice":

        st.caption(
            "Future simplex movements are hidden "
            "in practice mode."
        )


# ============================================================
# EDUCATIONAL INTERPRETATION
# ============================================================

def render_step_interpretation(
    problem: LPProblem,
    state: SimplexControlsState,
    formatting: FormatOptions,
) -> None:
    """Explain the relationship between the tableau
    and the graphical representation.
    """

    step = state.step

    st.subheader(
        "Interpretation of the current step"
    )

    current_point = format_point(
        step.solution,
        formatting,
    )

    original_objective = sum(
        coefficient * value
        for coefficient, value in zip(
            problem.objective,
            step.solution,
        )
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Current decision vector",
        current_point,
    )

    col2.metric(
        "Original objective Z",
        format_number(
            original_objective,
            formatting,
        ),
    )

    if step.phase == 1:

        st.info(
            "Phase I establishes feasibility in "
            "standard-form space. The current "
            "decision vector may lie outside "
            "the original feasible region."
        )

        st.caption(
            "The objective line in the graph "
            "represents the original objective Z, "
            "not the auxiliary Phase I objective W."
        )

    else:

        st.caption(
            "During Phase II, the simplex method "
            "moves between basic feasible solutions "
            "while optimising the original objective."
        )

    if step.is_degenerate:

        st.info(
            "The current basis is degenerate: "
            "at least one basic variable is zero."
        )

    # Do not reveal the nature of the outgoing
    # pivot before it is revealed in practice mode.

    if (
        step.is_degenerate_pivot
        and state.pivot_revealed
    ):

        st.warning(
            "The selected pivot changes the basis "
            "without changing the current "
            "decision vector."
        )

    st.caption(
        "The highlighted pivot in the tableau "
        "describes the operation leading to "
        "the next snapshot."
    )


# ============================================================
# COMBINED SIMPLEX VIEW
# ============================================================

def render_combined_simplex(
    problem: LPProblem,
    result: SimplexResult,
    formatting: FormatOptions,
    tolerance: float,
) -> SimplexControlsState | None:
    """Render synchronised algebraic and graphical views."""

    st.header(
        "2. Interactive simplex method"
    )

    algebraic_column, graphical_column = (
        st.columns([1, 1])
    )

    with algebraic_column:

        state = render_algebraic_representation(
            result,
            formatting,
            tolerance,
        )

    if state is None:

        with graphical_column:

            st.info(
                "No simplex snapshots are "
                "available for visualisation."
            )

        return None

    with graphical_column:

        render_graphical_representation(
            problem,
            result,
            state,
            formatting,
            tolerance,
        )

    st.divider()

    render_step_interpretation(
        problem,
        state,
        formatting,
    )

    return state


# ============================================================
# FINAL RESULTS
# ============================================================

def render_final_results(
    problem: LPProblem,
    result: SimplexResult,
    state: SimplexControlsState,
    formatting: FormatOptions,
    tolerance: float,
) -> None:
    """Render final results when permitted."""

    st.header(
        "3. Results"
    )

    preferences = get_display_preferences()

    reveal = can_reveal_final_results(
        result,
        state,
        preferences.reveal_solution,
    )

    if not reveal:

        st.info(
            "Final results are currently hidden."
        )

        return

    render_results(
        problem,
        result.solution,
        options=ResultsOptions(
            show_status=True,
            show_solution=True,
            show_objective_value=True,
            show_vertex_table=True,
            show_constraint_analysis=(
                preferences.show_constraint_analysis
            ),
            show_non_negativity=(
                preferences.show_non_negativity
            ),
            show_solver_message=False,
            reveal_solution=True,
            tolerance=tolerance,
        ),
        formatting=formatting,
    )

    st.subheader(
        "Simplex statistics"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total pivots",
        result.n_iterations,
    )

    col2.metric(
        "Phase I pivots",
        result.n_phase_one_iterations,
    )

    col3.metric(
        "Phase II pivots",
        result.n_phase_two_iterations,
    )

    col4.metric(
        "Degenerate pivots",
        len(result.degenerate_pivots),
    )


# ============================================================
# EDUCATIONAL EXPLANATION
# ============================================================

def render_method_explanation() -> None:
    """Explain the combined simplex representation."""

    with st.expander(
        "About the graphical simplex method"
    ):

        st.markdown(
            """
            The graphical simplex method connects
            algebraic pivot operations with their
            geometric interpretation.

            **Tableau**

            The tableau describes the current basis,
            the basic variable values, the reduced
            costs and the possible pivot operation.

            **Graph**

            The graph displays the original feasible
            region, the current decision vector and
            the path followed by the simplex method.

            **Phase I**

            Intermediate decision vectors are not
            necessarily feasible for the original
            problem.

            **Phase II**

            The simplex method optimises the original
            objective over basic feasible solutions.

            **Degeneracy**

            A pivot can change the basis without
            producing a geometric movement.

            **Practice mode**

            Future path information is concealed
            so that the next pivot can be studied
            before its graphical consequences
            are displayed.
            """
        )


# ============================================================
# SESSION DIAGNOSTICS
# ============================================================

def render_session_diagnostics(
    result: SimplexResult | None = None,
    state: SimplexControlsState | None = None,
) -> None:
    """Render shared graphical simplex diagnostics."""

    render_diagnostics(
        result=result,
        state=state,
        options=GRAPHICAL_SIMPLEX_DIAGNOSTICS_OPTIONS,
    )

# ============================================================
# MAIN PAGE
# ============================================================

def main() -> None:

    initialise_session()

    st.title(
        "Graphical simplex method"
    )

    st.caption(
        "Explore the relationship between "
        "simplex tableaus and geometric "
        "movements in the decision space."
    )

    options = render_sidebar()

    render_method_explanation()

    problem = render_problem_definition()

    if problem is None:
        return

    formatting = get_formatting()

    # Reset navigation only when the mathematical
    # problem or the solver configuration changes.

    synchronise_simplex_context(
        problem,
        options,
    )

    # Both representations use exactly the same
    # cached simplex result.

    result = get_cached_simplex_result(
        problem,
        options,
    )

    st.divider()

    state = render_combined_simplex(
        problem,
        result,
        formatting,
        options.tolerance,
    )

    if state is None:
        return

    st.divider()

    render_final_results(
        problem,
        result,
        state,
        formatting,
        options.tolerance,
    )
    
    render_session_diagnostics(
        result=result,
        state=state,
    )


if __name__ == "__main__":

    st.set_page_config(
        page_title="Graphical simplex method",
        layout="wide",
    )
    
    main()
