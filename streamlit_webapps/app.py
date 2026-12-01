
"""
app.py

Central entry point for the interactive
linear programming learning environment.

Run from the project root:

    python -m streamlit run app.py
"""

from importlib import import_module

import streamlit as st

from core.project_info import get_application_version

from components.application import (
    initialise_application,
    reset_application,
    get_application_summary,
)

from components.session import (
    get_active_problem,
    get_display_preferences,
)

from components.diagnostics import (
    HOME_DIAGNOSTICS_OPTIONS,
    render_diagnostics,
)

from components.ui_style import (
    apply_application_style,
)

from components.home import render_home as render_home_content

from visualization.formatting import (
    FormatOptions,
    format_problem,
)


APP_TITLE = "Linear Programming"

APP_SUBTITLE = (
    "Interactive learning environment"
)

PAGE_MODULES = {
    "graphical": (
        "pages.01_graphical_method"
    ),
    "simplex": (
        "pages.02_simplex_method"
    ),
    "graphical_simplex": (
        "pages.03_graphical_simplex"
    ),
}

NAVIGATION_PAGES = {}

# ============================================================
# PAGE ENTRY POINTS
# ============================================================

def run_graphical_method() -> None:
    """Run the graphical method page."""

    module = import_module(
        PAGE_MODULES["graphical"]
    )

    module.main()


def run_simplex_method() -> None:
    """Run the algebraic simplex page."""

    module = import_module(
        PAGE_MODULES["simplex"]
    )

    module.main()


def run_graphical_simplex() -> None:
    """Run the combined simplex page."""

    module = import_module(
        PAGE_MODULES["graphical_simplex"]
    )

    module.main()


# ============================================================
# HOME PAGE
# ============================================================

def render_active_problem() -> None:
    """Display the currently active LP problem."""

    st.header(
        "Active linear programming problem"
    )

    summary = get_application_summary()

    problem = get_active_problem()

    preferences = get_display_preferences()

    formatting = FormatOptions(
        mode=preferences.number_mode,
    )

    st.subheader(
        summary.problem_name
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Decision variables",
        summary.n_variables,
    )

    col2.metric(
        "Constraints",
        summary.n_constraints,
    )

    objective_label = (
        "Maximise"
        if summary.objective_sense == "max"
        else "Minimise"
    )

    col3.metric(
        "Objective",
        objective_label,
    )

    st.code(
        format_problem(
            problem,
            options=formatting,
            include_constraint_names=True,
            include_non_negativity=True,
        ),
        language=None,
    )

    if problem.description:

        st.caption(
            problem.description
        )

    if not summary.graphical_supported:

        st.warning(
            "The active problem cannot be displayed "
            "graphically because it does not have "
            "exactly two decision variables. "
            "The algebraic Simplex method remains "
            "available."
        )


def render_learning_methods() -> None:
    """Introduce the available learning methods."""

    st.header(
        "Learning methods"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.subheader(
                "Graphical method"
            )

            st.markdown(
                """
                Explore linear programming in
                two-dimensional decision space.

                - Constraint lines
                - Feasible regions
                - Corner points
                - Objective functions
                - Optimal solutions
                """
            )

            st.page_link(
                NAVIGATION_PAGES["graphical"],
                label="Open graphical method",
                icon=":material/show_chart:",
            )

    with col2:

        with st.container(border=True):

            st.subheader(
                "Simplex method"
            )

            st.markdown(
                """
                Explore the algebraic simplex
                algorithm step by step.

                - Simplex tableaus
                - Pivot operations
                - Phase I and Phase II
                - Practice exercises
                - Independent verification
                """
            )

            st.page_link(
                NAVIGATION_PAGES["simplex"],
                label="Open simplex method",
                icon=":material/table_chart:",
            )

    with col3:

        with st.container(border=True):

            st.subheader(
                "Graphical simplex"
            )

            st.markdown(
                """
                Connect algebraic pivot operations
                with their geometric interpretation.

                - Synchronised tableaus
                - Simplex paths
                - Geometric movements
                - Degenerate pivots
                - Alternative optima
                """
            )

            st.page_link(
                NAVIGATION_PAGES["graphical_simplex"],
                label="Open graphical simplex",
                icon=":material/insights:",
            )


def render_learning_sequence() -> None:
    """Suggest an educational learning sequence."""

    st.header(
        "Suggested learning sequence"
    )

    st.markdown(
        """
        **1. Understand the problem geometrically**

        Start with the graphical method to explore
        constraints, feasible regions and objective
        functions.

        **2. Understand the algebraic algorithm**

        Continue with the simplex method to study
        tableaus, entering and leaving variables,
        ratio tests and pivot operations.

        **3. Connect both representations**

        Use the graphical simplex method to observe
        how algebraic operations correspond to
        movements in decision space.

        **4. Practise independently**

        Use practice mode to identify valid pivot
        operations before revealing the solver's
        selected operation.
        """
    )

def render_application_status() -> None:
    """Render shared application diagnostics."""

    render_diagnostics(
        options=HOME_DIAGNOSTICS_OPTIONS,
    )


def render_home() -> None:
    """Render the application home page."""

    render_home_content(
        navigation_pages={
            "graphical": NAVIGATION_PAGES["graphical"],
            "simplex": NAVIGATION_PAGES["simplex"],
            "graphical_simplex": (
                NAVIGATION_PAGES["graphical_simplex"]
            ),
        },
    )

    render_application_status()



# ============================================================
# CENTRAL NAVIGATION
# ============================================================

def create_navigation_pages() -> dict:
    """Define the available application pages."""

    home = st.Page(
        render_home,
        title="Home",
        icon=":material/home:",
        default=True,
    )

    graphical = st.Page(
        run_graphical_method,
        title="Graphical method",
        icon=":material/show_chart:",
        url_path="graphical-method",
    )

    simplex = st.Page(
        run_simplex_method,
        title="Simplex method",
        icon=":material/table_chart:",
        url_path="simplex-method",
    )

    graphical_simplex = st.Page(
        run_graphical_simplex,
        title="Graphical simplex",
        icon=":material/insights:",
        url_path="graphical-simplex",
    )

    NAVIGATION_PAGES.update(
        {
            "home": home,
            "graphical": graphical,
            "simplex": simplex,
            "graphical_simplex": graphical_simplex,
        }
    )

    return {
        "Application": [
            home,
        ],
        "Learning methods": [
            graphical,
            simplex,
            graphical_simplex,
        ],
    }


# ============================================================
# GLOBAL SIDEBAR
# ============================================================

def render_global_sidebar() -> None:
    """Render controls shared by every page."""

    with st.sidebar:

        st.divider()

        st.subheader(
            "Application"
        )

        st.caption(
            "Linear Programming"
        )

        st.caption(f"Version {get_application_version()}")

        st.button(
            "Reset complete application",
            key="app__reset_complete",
            on_click=reset_application,
            width="stretch",
        )

        st.caption(
            "Restores the default problem and "
            "settings, resets simplex progress "
            "and clears all solver caches."
        )

        st.divider()


# ============================================================
# MAIN APPLICATION
# ============================================================

def main() -> None:
    """Initialise and run the complete application."""

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":material/functions:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    apply_application_style()

    initialise_application()

    pages = create_navigation_pages()

    navigation = st.navigation(
        pages,
        position="sidebar",
    )

    render_global_sidebar()

    navigation.run()


if __name__ == "__main__":
    main()
