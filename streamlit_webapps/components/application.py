
"""
components/application.py

Application-level initialisation, reset
and shared state summaries.
"""

from dataclasses import dataclass

import streamlit as st

from components.session import (
    initialise_session,
    reset_application_state,
    get_active_problem,
    get_problem_revision,
    get_mathematical_revision,
    get_solution_cache_size,
    get_simplex_cache_size,
    get_simplex_progress,
    get_display_preferences,
)

from components.simplex_settings import (
    get_simplex_options,
    reset_simplex_options,
)

from components.graphical_settings import (
    get_graphical_preferences,
    reset_graphical_preferences,
)


APPLICATION_REVISION_KEY = (
    "lp_app__application_revision"
)


PAGE_PREFIXES = (
    "graphical__",
    "simplex_method__",
    "graphical_simplex__",
)


@dataclass(frozen=True)
class ApplicationSummary:
    """Summary of the current application state."""

    problem_name: str
    n_variables: int
    n_constraints: int
    objective_sense: str
    graphical_supported: bool
    problem_revision: int
    mathematical_revision: int
    application_revision: int
    solution_cache_size: int
    simplex_cache_size: int
    simplex_step_index: int
    pivot_rule: str
    theme: str
    number_mode: str


# ============================================================
# APPLICATION INITIALISATION
# ============================================================

def initialise_application() -> None:
    """Initialise all shared application components."""

    initialise_session()

    get_simplex_options()

    get_graphical_preferences()

    if APPLICATION_REVISION_KEY not in st.session_state:

        st.session_state[
            APPLICATION_REVISION_KEY
        ] = 0


def get_application_revision() -> int:
    """Return the application reset revision."""

    initialise_application()

    return st.session_state[
        APPLICATION_REVISION_KEY
    ]


# ============================================================
# APPLICATION RESET
# ============================================================

def clear_page_widget_state() -> None:
    """Remove page-specific widget and exercise state.

    Shared application state is preserved.

    This function should be called before widgets
    are instantiated, preferably from a callback.
    """

    keys = list(
        st.session_state.keys()
    )

    for key in keys:

        if not isinstance(key, str):
            continue

        if key.startswith(PAGE_PREFIXES):

            del st.session_state[key]


def reset_application() -> None:
    """Reset the complete application.

    Restores the default problem, solver options,
    display preferences, simplex progress and
    graphical settings. Clears all solver caches
    and page-specific widget state.
    """

    initialise_application()

    previous_revision = (
        get_application_revision()
    )

    clear_page_widget_state()

    reset_application_state()

    reset_simplex_options()

    reset_graphical_preferences()

    st.session_state[
        APPLICATION_REVISION_KEY
    ] = previous_revision + 1


# ============================================================
# APPLICATION SUMMARY
# ============================================================

def get_application_summary() -> ApplicationSummary:
    """Return a read-only summary of application state."""

    initialise_application()

    problem = get_active_problem()

    options = get_simplex_options()

    preferences = get_display_preferences()

    progress = get_simplex_progress()

    return ApplicationSummary(
        problem_name=(
            problem.name or "Unnamed LP problem"
        ),
        n_variables=problem.n_variables,
        n_constraints=problem.n_constraints,
        objective_sense=problem.sense,
        graphical_supported=(
            problem.n_variables == 2
        ),
        problem_revision=(
            get_problem_revision()
        ),
        mathematical_revision=(
            get_mathematical_revision()
        ),
        application_revision=(
            get_application_revision()
        ),
        solution_cache_size=(
            get_solution_cache_size()
        ),
        simplex_cache_size=(
            get_simplex_cache_size()
        ),
        simplex_step_index=(
            progress.step_index
        ),
        pivot_rule=options.pivot_rule,
        theme=preferences.theme,
        number_mode=preferences.number_mode,
    )
