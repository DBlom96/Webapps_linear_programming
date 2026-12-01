
"""
Temporary Streamlit application for testing
LP input, visualisation and result components.
"""

import streamlit as st

from components.problem_input import (
    ProblemInputOptions,
    render_problem_input,
)

from components.results import (
    ResultsOptions,
    render_results,
)

from core.solver import solve_graphical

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

st.set_page_config(
    page_title="Linear Programming",
    layout="wide",
)

st.title("Linear Programming")

st.caption(
    "Interactive graphical method"
)


# ============================================================
# PAGE LAYOUT
# ============================================================

input_col, plot_col = st.columns(
    [1, 1.5],
    gap="large",
)


# ============================================================
# PROBLEM INPUT
# ============================================================

with input_col:

    problem = render_problem_input(
        prefix="graphical",

        options=ProblemInputOptions(
            n_variables=2,
            max_constraints=8,
        ),
    )


if problem is None:

    st.stop()


# ============================================================
# SOLVE PROBLEM
# ============================================================

solution = solve_graphical(problem)


# ============================================================
# VISUALISATION
# ============================================================

with plot_col:

    st.markdown("### Graphical method")

    settings_col, theme_col = st.columns(2)

    with settings_col:

        show_optimal = st.checkbox(
            "Reveal solution",
            value=True,
        )

        show_labels = st.checkbox(
            "Show vertex labels",
            value=False,
        )

        show_direction = st.checkbox(
            "Show improvement direction",
            value=False,
        )

    with theme_col:

        theme = st.selectbox(
            "Theme",
            options=["light", "dark"],
        )

        show_objective = st.checkbox(
            "Show objective line",
            value=True,
        )

    options = PlotOptions(
        show_optimal_solution=show_optimal,

        show_vertex_labels=show_labels,

        show_objective_direction=show_direction,

        show_objective=(
            show_objective and show_optimal
        ),

        show_status=show_optimal,
    )

    fig = create_lp_figure(
        problem,

        options=options,

        style=get_style(theme),

        solution=solution,
    )

    st.plotly_chart(
        fig,

        width="stretch",

        theme=None,

        config=get_plot_config(),
    )


# ============================================================
# OPTIMISATION RESULTS
# ============================================================

st.divider()

render_results(
    problem,

    solution,

    options=ResultsOptions(
        reveal_solution=show_optimal,

        show_vertex_table=True,

        show_constraint_analysis=True,

        show_non_negativity=False,
    ),
)
