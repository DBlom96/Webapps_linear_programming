
"""
components/home.py

Presentation components for the application home page.

Navigation objects are supplied by the central
application entry point.
"""

from dataclasses import dataclass
from typing import Mapping, Any

import streamlit as st

from core.models import LPProblem
from core.project_info import get_application_version

from components.session import get_active_problem

from components.ui_style import (
    render_page_banner,
    render_section_header,
)

from visualization.formatting import format_objective


# ============================================================
# LEARNING METHOD INFORMATION
# ============================================================

@dataclass(frozen=True)
class LearningMethodInformation:
    """Educational description of a learning method."""

    page_id: str

    title: str

    stage: str

    description: str

    learning_objectives: tuple[str, ...]

    dimension_description: str

    icon: str

    requires_two_variables: bool = False


LEARNING_METHODS = (

    LearningMethodInformation(
        page_id="graphical",
        title="Graphical method",
        stage="01 / VISUALISE",
        description=(
            "Explore linear programming through "
            "constraints, feasible regions and "
            "objective functions."
        ),
        learning_objectives=(
            "Interpret constraint boundaries.",
            "Identify feasible solutions.",
            "Determine optimal corner points.",
        ),
        dimension_description=(
            "Two decision variables"
        ),
        icon=":material/show_chart:",
        requires_two_variables=True,
    ),

    LearningMethodInformation(
        page_id="simplex",
        title="Simplex method",
        stage="02 / CALCULATE",
        description=(
            "Explore the simplex algorithm through "
            "interactive tableaus and pivot operations."
        ),
        learning_objectives=(
            "Interpret simplex tableaus.",
            "Apply pivot selection rules.",
            "Understand Phase I and Phase II.",
        ),
        dimension_description=(
            "Multiple decision variables"
        ),
        icon=":material/table_chart:",
    ),

    LearningMethodInformation(
        page_id="graphical_simplex",
        title="Graphical simplex method",
        stage="03 / CONNECT",
        description=(
            "Connect algebraic simplex operations "
            "to movements through the feasible region."
        ),
        learning_objectives=(
            "Connect tableaus and graphs.",
            "Interpret the simplex path.",
            "Recognise degeneracy.",
        ),
        dimension_description=(
            "Two decision variables"
        ),
        icon=":material/insights:",
        requires_two_variables=True,
    ),
)


# ============================================================
# HOME PAGE CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class HomePageOptions:
    """Configure the presentation of the home page."""

    show_banner: bool = True

    show_active_problem: bool = True

    show_learning_methods: bool = True

    show_learning_objectives: bool = True

    show_learning_sequence: bool = True

    show_dimension_warnings: bool = True


DEFAULT_HOME_OPTIONS = HomePageOptions()


# ============================================================
# PURE HELPER FUNCTIONS
# ============================================================

def get_learning_method(
    page_id: str,
) -> LearningMethodInformation:
    """Return information for a learning method."""

    for method in LEARNING_METHODS:

        if method.page_id == page_id:

            return method

    raise KeyError(
        f"Unknown learning method: {page_id!r}"
    )


def is_method_available(
    method: LearningMethodInformation,
    problem: LPProblem,
) -> bool:
    """Determine dimensional compatibility."""

    if method.requires_two_variables:

        return problem.n_variables == 2

    return True


def get_available_learning_methods(
    problem: LPProblem,
) -> tuple[LearningMethodInformation, ...]:
    """Return all dimensionally compatible methods."""

    return tuple(
        method
        for method in LEARNING_METHODS
        if is_method_available(
            method,
            problem,
        )
    )


def get_objective_sense_label(
    problem: LPProblem,
) -> str:
    """Return a readable objective sense."""

    if problem.sense == "max":

        return "Maximise"

    if problem.sense == "min":

        return "Minimise"

    raise ValueError(
        f"Unknown objective sense: "
        f"{problem.sense!r}"
    )


# ============================================================
# HOME PAGE BANNER
# ============================================================

def render_home_banner() -> None:
    """Render the branded application introduction."""

    render_page_banner(
        title=(
            "Linear Programming Learning Environment"
        ),
        description=(
            "Understand, explore and apply linear "
            "programming through interactive "
            "mathematical visualisations."
        ),
        eyebrow=(
            "OPERATIONS RESEARCH / "
            "INTERACTIVE EDUCATION"
        ),
    )

    st.caption(f"Version {get_application_version()}")


# ============================================================
# ACTIVE PROBLEM
# ============================================================

def render_active_problem(
    problem: LPProblem,
) -> None:
    """Present the current shared LP problem."""

    with st.container(border=True):

        st.caption(
            "ACTIVE LINEAR PROGRAMMING PROBLEM"
        )

        st.subheader(
            problem.name
            or "Custom LP problem"
        )

        if problem.description:

            st.caption(
                problem.description
            )

        st.write(
            format_objective(problem)
        )

        columns = st.columns(3)

        columns[0].metric(
            "Decision variables",
            problem.n_variables,
        )

        columns[1].metric(
            "Constraints",
            problem.n_constraints,
        )

        columns[2].metric(
            "Objective",
            get_objective_sense_label(
                problem
            ),
        )


# ============================================================
# LEARNING METHOD CARDS
# ============================================================

def render_learning_method_card(
    method: LearningMethodInformation,
    problem: LPProblem,
    navigation_page: Any,
    options: HomePageOptions = DEFAULT_HOME_OPTIONS,
) -> None:
    """Render an educational navigation card."""

    available = is_method_available(
        method,
        problem,
    )

    with st.container(border=True):

        st.caption(method.stage)

        st.subheader(
            method.title
        )

        st.write(
            method.description
        )

        st.caption(
            method.dimension_description
        )

        if options.show_learning_objectives:

            st.markdown(
                "**Learning objectives**"
            )

            for objective in method.learning_objectives:

                st.markdown(
                    f"- {objective}"
                )

        if (
            not available
            and options.show_dimension_warnings
        ):

            st.warning(
                f"The active problem contains "
                f"{problem.n_variables} decision variables "
                "and cannot be displayed graphically. "
                "This method requires exactly two "
                "decision variables."
    )

        st.page_link(
            navigation_page,
            label="Open method",
            icon=method.icon,
            disabled=not available,
        )


def render_learning_methods(
    problem: LPProblem,
    navigation_pages: Mapping[str, Any],
    options: HomePageOptions = DEFAULT_HOME_OPTIONS,
) -> None:
    """Render all learning method cards."""

    missing_pages = [
        method.page_id
        for method in LEARNING_METHODS
        if method.page_id not in navigation_pages
    ]

    if missing_pages:

        raise ValueError(
            "Missing navigation pages: "
            + ", ".join(missing_pages)
        )

    render_section_header(
        "Choose your learning method",
        "Select the representation that supports "
        "your current learning objective.",
    )

    columns = st.columns(
        len(LEARNING_METHODS)
    )

    for column, method in zip(
        columns,
        LEARNING_METHODS,
    ):

        with column:

            render_learning_method_card(
                method=method,
                problem=problem,
                navigation_page=(
                    navigation_pages[method.page_id]
                ),
                options=options,
            )


# ============================================================
# SUGGESTED LEARNING SEQUENCE
# ============================================================

def render_learning_sequence() -> None:
    """Present a suggested educational progression."""

    render_section_header(
        "Suggested learning sequence",
        "Develop understanding before practising "
        "the simplex algorithm independently.",
    )

    stages = (
        (
            "01",
            "Understand",
            "Explore feasible regions and "
            "objective functions.",
        ),
        (
            "02",
            "Calculate",
            "Follow the algebraic simplex "
            "procedure.",
        ),
        (
            "03",
            "Connect",
            "Relate algebraic operations "
            "to graphical movements.",
        ),
        (
            "04",
            "Practise",
            "Select entering and leaving "
            "variables independently.",
        ),
    )

    columns = st.columns(
        len(stages)
    )

    for column, stage in zip(
        columns,
        stages,
    ):

        number, title, description = stage

        with column:

            with st.container(border=True):

                st.caption(number)

                st.markdown(
                    f"**{title}**"
                )

                st.caption(
                    description
                )


# ============================================================
# COMPLETE HOME PAGE
# ============================================================

def render_home(
    navigation_pages: Mapping[str, Any],
    options: HomePageOptions = DEFAULT_HOME_OPTIONS,
) -> None:
    """Render the complete application home page."""

    problem = get_active_problem()

    if options.show_banner:

        render_home_banner()

    if options.show_active_problem:

        render_active_problem(
            problem
        )

    if options.show_learning_methods:

        render_learning_methods(
            problem,
            navigation_pages,
            options,
        )

    if options.show_learning_sequence:

        render_learning_sequence()
