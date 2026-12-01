
"""
components/graphical_settings.py

Persistent display preferences for the
graphical simplex method.
"""

from dataclasses import dataclass, replace

import streamlit as st


PLOT_PREFERENCES_KEY = (
    "graphical_simplex__plot_preferences"
)


@dataclass(frozen=True)
class GraphicalSimplexPreferences:
    """Graphical simplex display preferences."""

    show_constraints: bool = True
    show_feasible_region: bool = True
    show_vertices: bool = True
    show_path: bool = True
    show_future_path: bool = False
    show_previous_point: bool = True
    show_next_point: bool = False
    show_path_labels: bool = True
    show_phase_one: bool = True
    show_degeneracy: bool = True
    show_alternative_optima: bool = True


DEFAULT_GRAPHICAL_PREFERENCES = (
    GraphicalSimplexPreferences()
)


def get_graphical_preferences(
) -> GraphicalSimplexPreferences:
    """Return persistent graphical preferences."""

    if PLOT_PREFERENCES_KEY not in st.session_state:

        st.session_state[PLOT_PREFERENCES_KEY] = (
            DEFAULT_GRAPHICAL_PREFERENCES
        )

    return st.session_state[
        PLOT_PREFERENCES_KEY
    ]


def update_graphical_preferences(
    **changes,
) -> GraphicalSimplexPreferences:
    """Update graphical preferences."""

    preferences = replace(
        get_graphical_preferences(),
        **changes,
    )

    st.session_state[
        PLOT_PREFERENCES_KEY
    ] = preferences

    return preferences


def reset_graphical_preferences() -> None:
    """Restore default graphical preferences."""

    st.session_state[
        PLOT_PREFERENCES_KEY
    ] = DEFAULT_GRAPHICAL_PREFERENCES
