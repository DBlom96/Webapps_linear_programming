
"""
pages/01_graphical_method.py

Interactive educational application for solving
two-dimensional linear programming problems
using the graphical method.

All mathematical calculations, problem input,
visualisation and result analysis are delegated
to reusable modules.
"""

from math import isfinite
from dataclasses import replace
import plotly.graph_objects as go
import streamlit as st

from core.models import LPProblem, LPSolution

from core.geometry import (
    calculate_plot_bounds,
    calculate_objective_line,
)

from components.problem_input import (
    ProblemInputOptions,
    render_problem_input,
)

from components.results import (
    ResultsOptions,
    render_results,
)

from components.session import (
    DisplayPreferences,
    initialise_session,
    get_active_problem,
    get_cached_solution,
    get_mathematical_revision,
    get_display_preferences,
    update_display_preferences,
    synchronise_problem_input,
    commit_problem_input,
)

from components.application import (
    reset_application,
)

from components.display_settings import (
    GRAPHICAL_DISPLAY_SETTINGS_OPTIONS,
    render_display_settings as render_shared_display_settings,
    get_formatting as get_shared_formatting,
    get_visualization_style,
)

from components.diagnostics import (
    GRAPHICAL_DIAGNOSTICS_OPTIONS,
    render_diagnostics,
)

from components.page_layout import (
    GRAPHICAL_PAGE_LAYOUT,
    GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    configure_standalone_page,
    initialise_learning_page,
    render_problem_definition as render_shared_problem_definition,
    render_unsupported_problem as render_shared_unsupported_problem,
    is_problem_supported,
)

from visualization.formatting import (
    FormatOptions,
    format_number,
    format_objective,
)

from visualization.lp_plot import (
    PlotOptions,
    create_lp_figure,
)

from visualization.styles import (
    get_style,
    get_plot_config,
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

PAGE_PREFIX = "graphical"

PAGE_TITLE = "Graphical method"

MAX_CONSTRAINTS = 8

OBJECTIVE_LINE_COLOUR = "#dc2626"


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def _preference_key(name: str) -> str:
    """Return a page-specific preference widget key."""

    return f"{PAGE_PREFIX}__preference__{name}"


def _save_preference(name: str) -> None:
    """Save a widget value to shared display preferences."""

    update_display_preferences(
        **{
            name: st.session_state[
                _preference_key(name)
            ]
        }
    )


def _initialise_preference_widgets() -> None:
    """Synchronise widgets before they are rendered."""

    preferences = get_display_preferences()

    names = (
        "theme",
        "number_mode",
        "reveal_solution",
        "show_vertex_labels",
        "show_objective_line",
        "show_objective_direction",
        "show_constraint_analysis",
        "show_non_negativity",
    )

    for name in names:

        st.session_state[
            _preference_key(name)
        ] = getattr(preferences, name)


def _preference_checkbox(
    label: str,
    name: str,
    help_text: str | None = None,
) -> bool:
    """Render a checkbox linked to shared preferences."""

    return st.checkbox(
        label,

        key=_preference_key(name),

        help=help_text,

        on_change=_save_preference,

        args=(name,),
    )


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> DisplayPreferences:
    """Render shared display preferences."""

    _initialise_preference_widgets()

    with st.sidebar:

        st.header("Display settings")

        st.selectbox(
            "Plot theme",

            options=["light", "dark"],

            format_func=str.capitalize,

            key=_preference_key("theme"),

            on_change=_save_preference,

            args=("theme",),
        )

        st.selectbox(
            "Number format",

            options=["decimal", "fraction"],

            format_func=str.capitalize,

            key=_preference_key("number_mode"),

            on_change=_save_preference,

            args=("number_mode",),
        )

        st.divider()

        st.subheader("Educational settings")

        _preference_checkbox(
            "Reveal solution",

            "reveal_solution",

            help_text=(
                "Hide the optimal solution to "
                "practise solving the problem."
            ),
        )

        st.divider()

        st.subheader("Graph settings")

        _preference_checkbox(
            "Show vertex labels",

            "show_vertex_labels",
        )

        _preference_checkbox(
            "Show objective line",

            "show_objective_line",
        )

        _preference_checkbox(
            "Show improvement direction",

            "show_objective_direction",
        )

        st.divider()

        st.subheader("Results settings")

        _preference_checkbox(
            "Show constraint analysis",

            "show_constraint_analysis",
        )

        _preference_checkbox(
            "Include non-negativity constraints",

            "show_non_negativity",
        )

        st.divider()

        st.button(
            "Reset application",

            key=f"{PAGE_PREFIX}__reset_application",

            on_click=reset_application,

            width="stretch",
        )

    return get_display_preferences()


# ============================================================
# PROBLEM DEFINITION
# ============================================================

def render_problem_definition() -> LPProblem | None:
    """Render the shared graphical problem editor."""

    options = replace(
        GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
        show_invalid_problem_message=False,
    )

    return render_shared_problem_definition(
        prefix=PAGE_PREFIX,
        options=options,
    )

# ============================================================
# OBJECTIVE LINE RANGE
# ============================================================

def calculate_objective_range(
    problem: LPProblem,
    bounds: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Calculate the objective range in the plot window.

    The range is based on the four corners of the
    visible plotting rectangle, not on the optimal
    solution or feasible vertices.

    This prevents the slider range from revealing
    the optimal objective value.
    """

    if not problem.is_2d:

        raise ValueError(
            "The graphical method requires "
            "two decision variables."
        )

    x_min, x_max, y_min, y_max = bounds

    if not all(isfinite(value) for value in bounds):

        raise ValueError(
            "Plot bounds must be finite."
        )

    if x_min >= x_max or y_min >= y_max:

        raise ValueError(
            "Invalid plot bounds."
        )

    c1, c2 = problem.objective

    corners = (
        (x_min, y_min),

        (x_max, y_min),

        (x_max, y_max),

        (x_min, y_max),
    )

    values = [
        float(c1 * x + c2 * y)

        for x, y in corners
    ]

    if not all(isfinite(value) for value in values):

        raise ValueError(
            "Objective range is not finite."
        )

    return min(values), max(values)


# ============================================================
# OBJECTIVE LINE CONTROLS
# ============================================================

def render_objective_controls(
    problem: LPProblem,
    solution: LPSolution,
    preferences: DisplayPreferences,
    formatting: FormatOptions,
    bounds: tuple[float, float, float, float],
) -> float | None:
    """Render controls for the objective function line.

    Returns the objective value for the selected
    line, or None when the line is hidden.
    """

    if not preferences.show_objective_line:

        return None

    if all(
        coefficient == 0
        for coefficient in problem.objective
    ):

        st.info(
            "The objective function is constant. "
            "There is no unique objective line."
        )

        return None

    z_min, z_max = calculate_objective_range(
        problem,
        bounds,
    )

    span = z_max - z_min

    if span <= 0 or not isfinite(span):

        st.info(
            "No usable objective line range "
            "could be calculated."
        )

        return None

    modes = ["Explore"]

    if (
        preferences.reveal_solution
        and solution.is_optimal
        and solution.objective_value is not None
    ):

        modes.insert(
            0,
            "Optimal objective line",
        )

    revision = get_mathematical_revision()

    visibility = (
        "revealed"
        if preferences.reveal_solution
        else "hidden"
    )

    mode = st.radio(
        "Objective line mode",

        options=modes,

        horizontal=True,

        key=(
            f"{PAGE_PREFIX}__objective_mode"
            f"__{revision}__{visibility}"
        ),
    )

    if mode == "Optimal objective line":

        st.caption(
            "Optimal objective value: "
            + format_number(
                solution.objective_value,
                formatting,
            )
        )

        return solution.objective_value

    # Use a normalised slider rather than a slider
    # with raw objective values. This works for
    # small, large and negative coefficients.

    position = st.slider(
        "Objective line position",

        min_value=0,

        max_value=1000,

        value=500,

        step=1,

        key=(
            f"{PAGE_PREFIX}__objective_position"
            f"__{revision}__{visibility}"
        ),

        help=(
            "Move the objective line through "
            "the visible plotting area."
        ),
    )

    objective_value = (
        z_min + span * position / 1000
    )

    st.caption(
        "Current objective value: "
        + format_number(
            objective_value,
            formatting,
        )
    )

    return objective_value


# ============================================================
# MANUAL OBJECTIVE LINE
# ============================================================

def add_objective_line(
    fig: go.Figure,
    problem: LPProblem,
    objective_value: float,
    bounds: tuple[float, float, float, float],
    formatting: FormatOptions,
) -> None:
    """Add an independently positioned objective line."""

    segment = calculate_objective_line(
        problem,

        objective_value,

        bounds,
    )

    if segment is None:

        return

    start, end = segment

    label = (
        "Z = "
        + format_number(
            objective_value,
            formatting,
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[start[0], end[0]],

            y=[start[1], end[1]],

            mode="lines",

            name=label,

            line={
                "color": OBJECTIVE_LINE_COLOUR,

                "width": 2.5,

                "dash": "dash",
            },

            hovertemplate=(
                label + "<extra></extra>"
            ),
        )
    )


# ============================================================
# EDUCATIONAL VISIBILITY
# ============================================================

def hide_solution_hover_data(
    fig: go.Figure,
) -> None:
    """Prevent hover labels from revealing results.

    Used when the student is solving the LP
    independently.
    """

    fig.update_traces(
        hoverinfo="skip",

        hovertemplate=None,
    )


# ============================================================
# GRAPHICAL VISUALISATION
# ============================================================

def render_graphical_method(
    problem: LPProblem,
    solution: LPSolution,
    preferences: DisplayPreferences,
    formatting: FormatOptions,
) -> None:
    """Render the graphical LP visualisation."""

    st.subheader("Graphical method")

    st.caption(
        format_objective(
            problem,
            formatting,
        )
    )

    bounds = calculate_plot_bounds(
        problem
    )

    objective_value = render_objective_controls(
        problem,

        solution,

        preferences,

        formatting,

        bounds,
    )

    # The objective line is added separately,
    # so that it can be positioned independently
    # of the optimal solution.

    plot_options = PlotOptions(
        show_optimal_solution=(
            preferences.reveal_solution
        ),

        show_vertex_labels=(
            preferences.show_vertex_labels
            and preferences.reveal_solution
        ),

        show_objective_direction=(
            preferences.show_objective_direction
        ),

        show_objective=False,

        show_status=(
            preferences.reveal_solution
        ),
    )

    fig = create_lp_figure(
        problem,

        options=plot_options,

        style=get_style(
            preferences.theme
        ),

        solution=solution,
    )

    # Ensure that the plot window matches the
    # range used by the objective line controls.

    fig.update_xaxes(
        range=[bounds[0], bounds[1]],
    )

    fig.update_yaxes(
        range=[bounds[2], bounds[3]],
    )

    if objective_value is not None:

        add_objective_line(
            fig,

            problem,

            objective_value,

            bounds,

            formatting,
        )

    if not preferences.reveal_solution:

        hide_solution_hover_data(
            fig
        )

    st.plotly_chart(
        fig,

        width="stretch",

        theme=None,

        config=get_plot_config(),

        key=f"{PAGE_PREFIX}__plot",
    )

    if not preferences.reveal_solution:

        st.caption(
            "The optimal solution is hidden. "
            "Move the objective line to determine "
            "the best feasible solution yourself."
        )


# ============================================================
# EDUCATIONAL EXPLANATION
# ============================================================

def render_method_explanation() -> None:
    """Explain the graphical method."""

    with st.expander(
        "How does the graphical method work?"
    ):

        st.markdown(
            """
            The graphical method is used to solve
            linear programming problems with two
            decision variables.

            **Step 1 — Define the objective function**

            Determine whether the objective is to
            maximise or minimise a linear function.
            """
        )

        st.latex(
            r"Z=c_1x_1+c_2x_2"
        )

        st.markdown(
            """
            **Step 2 — Plot the constraints**

            Represent each constraint as a line
            and identify the corresponding
            feasible half-plane.
            """
        )

        st.latex(
            r"a_{i1}x_1+a_{i2}x_2=b_i"
        )

        st.markdown(
            """
            **Step 3 — Identify the feasible region**

            Find the set of points satisfying
            all constraints, including the
            non-negativity constraints.

            **Step 4 — Identify the feasible vertices**

            Determine the intersection points
            that form the vertices of the
            feasible region.

            **Step 5 — Explore the objective function**

            Move the objective line in the
            direction of improvement.

            For maximisation, look for increasing
            objective values. For minimisation,
            look for decreasing objective values.

            **Step 6 — Determine the optimum**

            If a finite optimum exists, at least
            one feasible vertex is optimal under
            the non-negativity assumptions used
            in this application.

            Multiple optimal solutions may exist.

            A problem may also be infeasible or
            have an unbounded objective function.
            """
        )

def render_unsupported_problem(
    problem: LPProblem,
) -> None:
    """Render shared dimensionality feedback."""

    render_shared_unsupported_problem(
        problem,
        GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    )

# ============================================================
# SESSION DIAGNOSTICS
# ============================================================

def render_session_diagnostics() -> None:
    """Render shared graphical method diagnostics."""

    render_diagnostics(
        options=GRAPHICAL_DIAGNOSTICS_OPTIONS,
    )

# ============================================================
# MAIN PAGE
# ============================================================

def main() -> None:
    """Render the complete graphical method page."""

    initialise_learning_page(
        GRAPHICAL_PAGE_LAYOUT
    )

    preferences = render_sidebar()

    formatting = FormatOptions(
        mode=preferences.number_mode,
    )

    input_col, plot_col = st.columns(
        [1, 1.5],

        gap="large",
    )

    
    # --------------------------------------------------------
    # Check graphical compatibility
    # --------------------------------------------------------

    active_problem = get_active_problem()

    if not is_problem_supported(
        active_problem,
        GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    ):

        render_unsupported_problem(
            active_problem
        )

        return

    # --------------------------------------------------------
    # 1. Problem definition
    # --------------------------------------------------------

    with input_col:

        problem = render_problem_definition()

        if problem is None:

            st.info(
                "Define a valid two-dimensional "
                "LP problem to continue."
            )

            render_session_diagnostics()

            return


    # --------------------------------------------------------
    # 2. Solve the LP
    # --------------------------------------------------------

    solution = get_cached_solution(
        problem,

        method="graphical",
    )

    # --------------------------------------------------------
    # 3. Visualisation
    # --------------------------------------------------------

    with plot_col:

        render_graphical_method(
            problem,

            solution,

            preferences,

            formatting,
        )

    # --------------------------------------------------------
    # 4. Optimisation results
    # --------------------------------------------------------

    st.divider()

    results_options = ResultsOptions(
        reveal_solution=(
            preferences.reveal_solution
        ),

        show_vertex_table=True,

        show_constraint_analysis=(
            preferences.show_constraint_analysis
        ),

        show_non_negativity=(
            preferences.show_non_negativity
        ),
    )

    render_results(
        problem,

        solution,

        options=results_options,

        formatting=formatting,
    )

    # --------------------------------------------------------
    # 5. Educational explanation
    # --------------------------------------------------------

    st.divider()

    render_method_explanation()

    # --------------------------------------------------------
    # 6. Optional diagnostics
    # --------------------------------------------------------

    render_session_diagnostics()


if __name__ == "__main__":

    configure_standalone_page(
        GRAPHICAL_PAGE_LAYOUT
    )
    
    main()
