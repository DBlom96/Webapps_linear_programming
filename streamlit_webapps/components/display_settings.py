
"""
components/display_settings.py

Reusable Streamlit display settings for the
linear programming learning environment.

This module provides a configurable interface
for shared display preferences, number
formatting and visualisation themes.
"""

from dataclasses import dataclass

import streamlit as st

from components.session import (
    DisplayPreferences,
    get_display_preferences,
    update_display_preferences,
)

from visualization.formatting import (
    FormatOptions,
)

from visualization.styles import (
    VisualizationStyle,
    get_style,
)


# ============================================================
# CONSTANTS
# ============================================================

THEME_OPTIONS = (
    "light",
    "dark",
)

NUMBER_MODE_OPTIONS = (
    "decimal",
    "fraction",
    "scientific",
)


THEME_LABELS = {
    "light": "Light",
    "dark": "Dark",
}


NUMBER_MODE_LABELS = {
    "decimal": "Decimal",
    "fraction": "Fraction",
    "scientific": "Scientific",
}


BOOLEAN_SETTING_LABELS = {
    "reveal_solution": "Show final solution",
    "show_vertex_labels": "Show vertex labels",
    "show_objective_line": "Show objective line",
    "show_objective_direction": "Show objective direction",
    "show_constraint_analysis": "Show constraint analysis",
    "show_non_negativity": "Include non-negativity constraints",
}


# ============================================================
# COMPONENT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class DisplaySettingsOptions:
    """Configure the available display controls."""

    show_theme: bool = True

    show_number_format: bool = True

    show_solution_visibility: bool = True

    show_vertex_labels: bool = True

    show_objective_line: bool = True

    show_objective_direction: bool = True

    show_constraint_analysis: bool = True

    show_non_negativity: bool = True

    show_heading: bool = True

    heading: str = "Display settings"


DEFAULT_DISPLAY_SETTINGS_OPTIONS = (
    DisplaySettingsOptions()
)


GRAPHICAL_DISPLAY_SETTINGS_OPTIONS = (
    DisplaySettingsOptions()
)


SIMPLEX_DISPLAY_SETTINGS_OPTIONS = (
    DisplaySettingsOptions(
        show_vertex_labels=False,
        show_objective_line=False,
        show_objective_direction=False,
    )
)


GRAPHICAL_SIMPLEX_DISPLAY_SETTINGS_OPTIONS = (
    DisplaySettingsOptions()
)


# ============================================================
# PURE HELPER FUNCTIONS
# ============================================================

def get_widget_key(
    prefix: str,
    field: str,
) -> str:
    """Return a namespaced widget key."""

    if not isinstance(prefix, str) or not prefix.strip():

        raise ValueError(
            "The widget prefix must be a non-empty string."
        )

    if not isinstance(field, str) or not field.strip():

        raise ValueError(
            "The widget field must be a non-empty string."
        )

    return f"{prefix}__{field}"


def format_theme_label(
    theme: str,
) -> str:
    """Return a human-readable theme label."""

    return THEME_LABELS.get(
        theme,
        theme,
    )


def format_number_mode_label(
    mode: str,
) -> str:
    """Return a human-readable number format label."""

    return NUMBER_MODE_LABELS.get(
        mode,
        mode,
    )


def get_visible_boolean_settings(
    options: DisplaySettingsOptions = (
        DEFAULT_DISPLAY_SETTINGS_OPTIONS
    ),
) -> tuple[str, ...]:
    """Return the enabled boolean preference fields."""

    visibility = (
        (
            "reveal_solution",
            options.show_solution_visibility,
        ),
        (
            "show_vertex_labels",
            options.show_vertex_labels,
        ),
        (
            "show_objective_line",
            options.show_objective_line,
        ),
        (
            "show_objective_direction",
            options.show_objective_direction,
        ),
        (
            "show_constraint_analysis",
            options.show_constraint_analysis,
        ),
        (
            "show_non_negativity",
            options.show_non_negativity,
        ),
    )

    return tuple(
        field
        for field, visible in visibility
        if visible
    )


# ============================================================
# FORMATTING AND VISUALISATION
# ============================================================

def get_formatting(
    preferences: DisplayPreferences | None = None,
) -> FormatOptions:
    """Create number formatting from display preferences."""

    if preferences is None:

        preferences = get_display_preferences()

    return FormatOptions(
        mode=preferences.number_mode,
    )


def get_visualization_style(
    preferences: DisplayPreferences | None = None,
) -> VisualizationStyle:
    """Return the selected visualisation style."""

    if preferences is None:

        preferences = get_display_preferences()

    return get_style(
        preferences.theme,
    )


# ============================================================
# SESSION STATE CALLBACKS
# ============================================================

def save_display_preference(
    field: str,
    widget_key: str,
) -> None:
    """Save a widget value to shared display preferences."""

    if field not in (
        "theme",
        "number_mode",
        *BOOLEAN_SETTING_LABELS,
    ):

        raise ValueError(
            f"Unknown display preference: {field!r}"
        )

    value = st.session_state[widget_key]

    update_display_preferences(
        **{
            field: value,
        }
    )


def synchronise_display_widget(
    field: str,
    widget_key: str,
    preferences: DisplayPreferences | None = None,
) -> None:
    """Synchronise a widget with shared preferences.

    This function must be called before the
    corresponding widget is instantiated.
    """

    if preferences is None:

        preferences = get_display_preferences()

    value = getattr(
        preferences,
        field,
    )

    st.session_state[widget_key] = value


# ============================================================
# INDIVIDUAL DISPLAY CONTROLS
# ============================================================

def render_theme_setting(
    prefix: str,
) -> None:
    """Render the visualisation theme selector."""

    key = get_widget_key(
        prefix,
        "theme",
    )

    synchronise_display_widget(
        "theme",
        key,
    )

    st.selectbox(
        "Visualisation theme",
        options=THEME_OPTIONS,
        format_func=format_theme_label,
        key=key,
        on_change=save_display_preference,
        args=(
            "theme",
            key,
        ),
    )


def render_number_format_setting(
    prefix: str,
) -> None:
    """Render the number formatting selector."""

    key = get_widget_key(
        prefix,
        "number_mode",
    )

    synchronise_display_widget(
        "number_mode",
        key,
    )

    st.radio(
        "Number format",
        options=NUMBER_MODE_OPTIONS,
        format_func=format_number_mode_label,
        key=key,
        on_change=save_display_preference,
        args=(
            "number_mode",
            key,
        ),
    )


def render_boolean_setting(
    field: str,
    prefix: str,
) -> None:
    """Render a shared boolean display preference."""

    if field not in BOOLEAN_SETTING_LABELS:

        raise ValueError(
            f"Unknown boolean display preference: {field!r}"
        )

    key = get_widget_key(
        prefix,
        field,
    )

    synchronise_display_widget(
        field,
        key,
    )

    st.checkbox(
        BOOLEAN_SETTING_LABELS[field],
        key=key,
        on_change=save_display_preference,
        args=(
            field,
            key,
        ),
    )


# ============================================================
# COMPLETE DISPLAY SETTINGS COMPONENT
# ============================================================

def render_display_settings(
    prefix: str = "display",
    options: DisplaySettingsOptions = (
        DEFAULT_DISPLAY_SETTINGS_OPTIONS
    ),
) -> DisplayPreferences:
    """Render configurable shared display settings.

    Parameters
    ----------
    prefix:
        Unique prefix for the widget keys.

    options:
        Configuration specifying which controls
        are displayed.

    Returns
    -------
    DisplayPreferences
        Current shared display preferences.

    Notes
    -----
    This component does not determine its own
    location. It can be rendered in a sidebar,
    column, container or expander.
    """

    if not isinstance(prefix, str) or not prefix.strip():

        raise ValueError(
            "The widget prefix must be a non-empty string."
        )

    if options.show_heading:

        st.subheader(
            options.heading,
        )

    if options.show_theme:

        render_theme_setting(
            prefix,
        )

    if options.show_number_format:

        render_number_format_setting(
            prefix,
        )

    for field in get_visible_boolean_settings(
        options,
    ):

        render_boolean_setting(
            field,
            prefix,
        )

    return get_display_preferences()
