
"""
Temporary Streamlit demonstration of tableau rendering.
"""

import streamlit as st

from core.simplex import solve_simplex

from examples.lp_problems import (
    get_all_problems,
    get_problem,
)

from visualization.formatting import (
    FormatOptions,
    format_number,
    format_variable,
)

from visualization.tableau import (
    TableauOptions,
    create_styled_tableau,
    create_iteration_dataframe,
    get_tableau_style,
    get_pivot_information,
    get_step_summary,
)


st.set_page_config(
    page_title="Simplex Tableau Demo",
    layout="wide",
)

st.title("Simplex tableau demonstration")

st.caption(
    "Temporary demonstration of the reusable "
    "tableau presentation module."
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("Problem")

    examples = get_all_problems()

    problem_id = st.selectbox(
        "Select example",
        options=list(examples),
        format_func=lambda key: examples[key].name,
    )

    st.divider()

    st.header("Display settings")

    theme = st.selectbox(
        "Tableau theme",
        options=["light", "dark"],
    )

    number_mode = st.radio(
        "Number format",
        options=["fraction", "decimal"],
    )

    show_ratios = st.checkbox(
        "Show ratios",
        value=True,
    )

    highlight_pivot = st.checkbox(
        "Highlight pivot",
        value=True,
    )

    highlight_basic = st.checkbox(
        "Highlight basic variables",
        value=True,
    )

    highlight_types = st.checkbox(
        "Highlight variable types",
        value=True,
    )

    highlight_reduced_costs = st.checkbox(
        "Highlight reduced costs",
        value=True,
    )

    highlight_degeneracy = st.checkbox(
        "Highlight degeneracy",
        value=True,
    )

    show_explanation = st.checkbox(
        "Show explanation",
        value=True,
    )

    show_history = st.checkbox(
        "Show iteration history",
        value=True,
    )


# ============================================================
# SOLVE PROBLEM
# ============================================================

problem = get_problem(problem_id)

result = solve_simplex(problem)

if not result.steps:

    st.error("No tableau snapshots are available.")

    st.stop()


# ============================================================
# CONFIGURATION
# ============================================================

formatting = FormatOptions(
    mode=number_mode,
)

style = get_tableau_style(theme)

options = TableauOptions(
    show_ratios=show_ratios,
    highlight_pivot=highlight_pivot,
    highlight_basic_variables=highlight_basic,
    highlight_variable_types=highlight_types,
    highlight_reduced_costs=highlight_reduced_costs,
    highlight_degeneracy=highlight_degeneracy,
)


# ============================================================
# TEMPORARY NAVIGATION
# ============================================================

if len(result.steps) > 1:

    step_index = st.slider(
        "Tableau step",
        min_value=0,
        max_value=len(result.steps) - 1,
        value=0,
        key=f"step_{problem_id}",
    )

else:

    step_index = 0

    st.caption("Only one tableau is available.")


step = result.steps[step_index]

summary = get_step_summary(
    step,
    formatting,
)

pivot = get_pivot_information(step)


# ============================================================
# STEP SUMMARY
# ============================================================

st.subheader(summary.title)

columns = st.columns(4)

columns[0].metric(
    "Phase",
    summary.phase,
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


# ============================================================
# TABLEAU
# ============================================================

styled = create_styled_tableau(
    step,
    options=options,
    style=style,
    formatting=formatting,
)

st.dataframe(
    styled,
    hide_index=True,
    width="stretch",
)

if step.phase == 1:

    st.caption(
        "Phase I uses an auxiliary objective. "
        "The decision vector is not necessarily "
        "feasible for the original problem."
    )


# ============================================================
# PIVOT INFORMATION
# ============================================================

if pivot.has_pivot:

    st.subheader("Pivot information")

    columns = st.columns(4)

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


# ============================================================
# DEGENERACY
# ============================================================

if step.is_degenerate:

    st.warning(
        "Degenerate basic solution: "
        "at least one basic variable is zero."
    )

if step.is_degenerate_pivot:

    st.info(
        "Degenerate pivot: the basis changes "
        "without a change in the current solution."
    )


# ============================================================
# EXPLANATION
# ============================================================

if show_explanation and summary.explanation:

    st.subheader("Explanation")

    st.write(summary.explanation)


# ============================================================
# ITERATION HISTORY
# ============================================================

if show_history:

    st.divider()

    st.subheader("Iteration history")

    history = create_iteration_dataframe(
        result,
        formatting=formatting,
        show_explanations=show_explanation,
    )

    st.dataframe(
        history,
        hide_index=True,
        width="stretch",
    )
