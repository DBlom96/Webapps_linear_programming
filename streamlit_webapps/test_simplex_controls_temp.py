
"""
Temporary demonstration of the reusable
simplex controls component.
"""

import streamlit as st

from core.simplex import solve_simplex

from examples.lp_problems import (
    get_all_problems,
    get_problem,
)

from components.session import (
    initialise_session,
    get_active_problem,
    set_active_problem,
    update_display_preferences,
)

from components.simplex_controls import (
    SimplexControlsOptions,
    render_simplex_controls,
)

from visualization.formatting import (
    format_problem,
)


st.set_page_config(
    page_title="Simplex Controls Demo",
    layout="wide",
)

initialise_session()

st.title("Simplex controls demonstration")

st.caption(
    "Interactive navigation and pivot exercises."
)

examples = get_all_problems()


def change_problem():

    set_active_problem(
        get_problem(
            st.session_state["demo_problem"]
        )
    )


with st.sidebar:

    st.header("Problem")

    st.selectbox(
        "Select example",
        options=list(examples),
        format_func=lambda key: examples[key].name,
        key="demo_problem",
        on_change=change_problem,
    )

    st.divider()

    st.header("Display settings")

    theme = st.selectbox(
        "Theme",
        options=["light", "dark"],
    )

    number_mode = st.radio(
        "Number format",
        options=["decimal", "fraction"],
    )

    update_display_preferences(
        theme=theme,
        number_mode=number_mode,
    )

    show_history = st.checkbox(
        "Enable iteration history",
        value=True,
    )

    allow_practice = st.checkbox(
        "Enable practice mode",
        value=True,
    )


problem = get_active_problem()

st.subheader("Linear programming problem")

st.code(
    format_problem(problem),
    language=None,
)

result = solve_simplex(problem)

st.divider()

state = render_simplex_controls(
    result,
    prefix="demo_simplex",
    options=SimplexControlsOptions(
        show_history=show_history,
        allow_practice=allow_practice,
    ),
)

if state is not None:

    with st.expander("Component diagnostics"):

        st.write(
            "Selected snapshot:",
            state.step_index,
        )

        st.write(
            "Current decision vector:",
            state.step.solution,
        )

        st.write(
            "Learning mode:",
            state.mode,
        )

        st.write(
            "Pivot revealed:",
            state.pivot_revealed,
        )
