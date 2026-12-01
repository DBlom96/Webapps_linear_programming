
"""
tests/test_display_settings.py

Unit tests and Streamlit component tests
for reusable display settings.
"""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from components import display_settings as settings

from components.session import (
    DisplayPreferences,
    DISPLAY_PREFERENCES_KEY,
    get_display_preferences,
    update_display_preferences,
)

from visualization.styles import (
    DEFAULT_STYLE,
    DARK_STYLE,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        settings.st,
        "session_state",
        state,
    )

    return state


# ============================================================
# COMPONENT CONFIGURATION
# ============================================================

def test_default_options():

    options = settings.DisplaySettingsOptions()

    assert options.show_theme

    assert options.show_number_format

    assert options.show_solution_visibility

    assert options.show_vertex_labels

    assert options.show_objective_line

    assert options.show_objective_direction

    assert options.show_constraint_analysis

    assert options.show_non_negativity

    assert options.show_heading


def test_default_heading():

    assert (
        settings.DEFAULT_DISPLAY_SETTINGS_OPTIONS.heading
        == "Display settings"
    )


def test_options_are_immutable():

    options = settings.DisplaySettingsOptions()

    with pytest.raises(FrozenInstanceError):

        options.show_theme = False


def test_graphical_options():

    options = (
        settings.GRAPHICAL_DISPLAY_SETTINGS_OPTIONS
    )

    assert options.show_vertex_labels

    assert options.show_objective_line

    assert options.show_objective_direction


def test_simplex_options():

    options = (
        settings.SIMPLEX_DISPLAY_SETTINGS_OPTIONS
    )

    assert options.show_theme

    assert options.show_number_format

    assert options.show_solution_visibility

    assert not options.show_vertex_labels

    assert not options.show_objective_line

    assert not options.show_objective_direction

    assert options.show_constraint_analysis


def test_graphical_simplex_options():

    options = (
        settings.GRAPHICAL_SIMPLEX_DISPLAY_SETTINGS_OPTIONS
    )

    assert options.show_vertex_labels

    assert options.show_objective_line

    assert options.show_objective_direction


# ============================================================
# WIDGET KEYS
# ============================================================

def test_widget_key():

    assert settings.get_widget_key(
        "graphical",
        "theme",
    ) == "graphical__theme"


def test_widget_keys_are_namespaced():

    first = settings.get_widget_key(
        "graphical",
        "theme",
    )

    second = settings.get_widget_key(
        "simplex",
        "theme",
    )

    assert first != second


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_invalid_widget_prefix(prefix):

    with pytest.raises(ValueError):

        settings.get_widget_key(
            prefix,
            "theme",
        )


@pytest.mark.parametrize(
    "field",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_invalid_widget_field(field):

    with pytest.raises(ValueError):

        settings.get_widget_key(
            "display",
            field,
        )


# ============================================================
# DISPLAY LABELS
# ============================================================

@pytest.mark.parametrize(
    "theme, expected",
    [
        ("light", "Light"),
        ("dark", "Dark"),
    ],
)
def test_theme_labels(theme, expected):

    assert (
        settings.format_theme_label(theme)
        == expected
    )


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("decimal", "Decimal"),
        ("fraction", "Fraction"),
        ("scientific", "Scientific"),
    ],
)
def test_number_mode_labels(mode, expected):

    assert (
        settings.format_number_mode_label(mode)
        == expected
    )


def test_unknown_theme_label():

    assert (
        settings.format_theme_label("custom")
        == "custom"
    )


def test_unknown_number_mode_label():

    assert (
        settings.format_number_mode_label("custom")
        == "custom"
    )


# ============================================================
# VISIBLE BOOLEAN SETTINGS
# ============================================================

def test_default_visible_boolean_settings():

    fields = (
        settings.get_visible_boolean_settings()
    )

    assert fields == (
        "reveal_solution",
        "show_vertex_labels",
        "show_objective_line",
        "show_objective_direction",
        "show_constraint_analysis",
        "show_non_negativity",
    )


def test_simplex_visible_boolean_settings():

    fields = settings.get_visible_boolean_settings(
        settings.SIMPLEX_DISPLAY_SETTINGS_OPTIONS
    )

    assert fields == (
        "reveal_solution",
        "show_constraint_analysis",
        "show_non_negativity",
    )


def test_disable_all_boolean_settings():

    options = settings.DisplaySettingsOptions(
        show_solution_visibility=False,
        show_vertex_labels=False,
        show_objective_line=False,
        show_objective_direction=False,
        show_constraint_analysis=False,
        show_non_negativity=False,
    )

    assert (
        settings.get_visible_boolean_settings(
            options
        )
        == ()
    )


def test_disable_individual_boolean_setting():

    options = replace(
        settings.DEFAULT_DISPLAY_SETTINGS_OPTIONS,
        show_constraint_analysis=False,
    )

    fields = (
        settings.get_visible_boolean_settings(
            options
        )
    )

    assert "show_constraint_analysis" not in fields

    assert "reveal_solution" in fields


# ============================================================
# NUMBER FORMATTING
# ============================================================

def test_default_formatting(session):

    formatting = settings.get_formatting()

    assert formatting.mode == "decimal"


@pytest.mark.parametrize(
    "mode",
    [
        "decimal",
        "fraction",
        "scientific",
    ],
)
def test_formatting_from_preferences(mode):

    preferences = DisplayPreferences(
        number_mode=mode,
    )

    formatting = settings.get_formatting(
        preferences
    )

    assert formatting.mode == mode


def test_formatting_from_session(session):

    update_display_preferences(
        number_mode="fraction",
    )

    assert (
        settings.get_formatting().mode
        == "fraction"
    )


# ============================================================
# VISUALISATION STYLE
# ============================================================

def test_default_visualization_style(session):

    assert (
        settings.get_visualization_style()
        == DEFAULT_STYLE
    )


def test_light_visualization_style():

    preferences = DisplayPreferences(
        theme="light",
    )

    assert (
        settings.get_visualization_style(
            preferences
        )
        == DEFAULT_STYLE
    )


def test_dark_visualization_style():

    preferences = DisplayPreferences(
        theme="dark",
    )

    assert (
        settings.get_visualization_style(
            preferences
        )
        == DARK_STYLE
    )


def test_style_from_session(session):

    update_display_preferences(
        theme="dark",
    )

    assert (
        settings.get_visualization_style()
        == DARK_STYLE
    )


# ============================================================
# SESSION SYNCHRONISATION
# ============================================================

def test_synchronise_theme_widget(session):

    update_display_preferences(
        theme="dark",
    )

    settings.synchronise_display_widget(
        "theme",
        "test__theme",
    )

    assert session["test__theme"] == "dark"


def test_synchronise_number_mode_widget(session):

    update_display_preferences(
        number_mode="fraction",
    )

    settings.synchronise_display_widget(
        "number_mode",
        "test__number_mode",
    )

    assert (
        session["test__number_mode"]
        == "fraction"
    )


def test_synchronise_boolean_widget(session):

    update_display_preferences(
        reveal_solution=False,
    )

    settings.synchronise_display_widget(
        "reveal_solution",
        "test__reveal_solution",
    )

    assert not session[
        "test__reveal_solution"
    ]


def test_synchronise_overwrites_stale_value(session):

    session["test__theme"] = "dark"

    update_display_preferences(
        theme="light",
    )

    settings.synchronise_display_widget(
        "theme",
        "test__theme",
    )

    assert session["test__theme"] == "light"


def test_synchronise_explicit_preferences(session):

    preferences = DisplayPreferences(
        theme="dark",
    )

    settings.synchronise_display_widget(
        "theme",
        "test__theme",
        preferences,
    )

    assert session["test__theme"] == "dark"


# ============================================================
# CALLBACKS
# ============================================================

def test_save_theme_preference(session):

    session["test__theme"] = "dark"

    settings.save_display_preference(
        "theme",
        "test__theme",
    )

    assert (
        get_display_preferences().theme
        == "dark"
    )


def test_save_number_mode_preference(session):

    session["test__number_mode"] = "fraction"

    settings.save_display_preference(
        "number_mode",
        "test__number_mode",
    )

    assert (
        get_display_preferences().number_mode
        == "fraction"
    )


@pytest.mark.parametrize(
    "field",
    tuple(settings.BOOLEAN_SETTING_LABELS),
)
def test_save_boolean_preference(
    session,
    field,
):

    original = getattr(
        get_display_preferences(),
        field,
    )

    key = f"test__{field}"

    session[key] = not original

    settings.save_display_preference(
        field,
        key,
    )

    assert getattr(
        get_display_preferences(),
        field,
    ) == (not original)


def test_save_preserves_other_preferences(session):

    update_display_preferences(
        number_mode="fraction",
    )

    session["test__theme"] = "dark"

    settings.save_display_preference(
        "theme",
        "test__theme",
    )

    preferences = get_display_preferences()

    assert preferences.theme == "dark"

    assert preferences.number_mode == "fraction"


def test_save_unknown_preference(session):

    session["test__unknown"] = True

    with pytest.raises(ValueError):

        settings.save_display_preference(
            "unknown",
            "test__unknown",
        )


def test_save_missing_widget_key(session):

    with pytest.raises(KeyError):

        settings.save_display_preference(
            "theme",
            "missing_key",
        )


# ============================================================
# COMPONENT RENDERING WITH MOCKS
# ============================================================

def test_render_invalid_boolean_field(session):

    with pytest.raises(ValueError):

        settings.render_boolean_setting(
            "unknown",
            "test",
        )


def test_render_invalid_prefix(session):

    with pytest.raises(ValueError):

        settings.render_display_settings(
            prefix="",
        )


def test_render_without_heading(
    session,
    monkeypatch,
):

    subheader = Mock()

    monkeypatch.setattr(
        settings.st,
        "subheader",
        subheader,
    )

    options = settings.DisplaySettingsOptions(
        show_heading=False,
        show_theme=False,
        show_number_format=False,
        show_solution_visibility=False,
        show_vertex_labels=False,
        show_objective_line=False,
        show_objective_direction=False,
        show_constraint_analysis=False,
        show_non_negativity=False,
    )

    result = settings.render_display_settings(
        prefix="test",
        options=options,
    )

    subheader.assert_not_called()

    assert isinstance(
        result,
        DisplayPreferences,
    )


# ============================================================
# STREAMLIT COMPONENT INTEGRATION
# ============================================================

TEST_APP = """
from components.display_settings import (
    render_display_settings,
    DEFAULT_DISPLAY_SETTINGS_OPTIONS,
)

render_display_settings(
    prefix="test",
    options=DEFAULT_DISPLAY_SETTINGS_OPTIONS,
)
"""


SIMPLEX_TEST_APP = """
from components.display_settings import (
    render_display_settings,
    SIMPLEX_DISPLAY_SETTINGS_OPTIONS,
)

render_display_settings(
    prefix="simplex",
    options=SIMPLEX_DISPLAY_SETTINGS_OPTIONS,
)
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        TEST_APP,
        default_timeout=15,
    ).run()


@pytest.fixture
def simplex_app():

    return AppTest.from_string(
        SIMPLEX_TEST_APP,
        default_timeout=15,
    ).run()


def assert_no_exceptions(app):

    assert not app.exception


def test_component_starts(app):

    assert_no_exceptions(app)


def test_component_heading(app):

    assert any(
        item.value == "Display settings"
        for item in app.subheader
    )


def test_component_default_theme(app):

    assert (
        app.selectbox(
            key="test__theme"
        ).value
        == "light"
    )


def test_component_default_number_mode(app):

    assert (
        app.radio(
            key="test__number_mode"
        ).value
        == "decimal"
    )


def test_component_checkbox_count(app):

    assert len(app.checkbox) == 6


def test_component_change_theme(app):

    app.selectbox(
        key="test__theme"
    ).select("dark").run()

    assert_no_exceptions(app)

    assert app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].theme == "dark"


@pytest.mark.parametrize(
    "mode",
    [
        "fraction",
        "scientific",
    ],
)
def test_component_change_number_mode(
    app,
    mode,
):

    app.radio(
        key="test__number_mode"
    ).set_value(mode).run()

    assert_no_exceptions(app)

    assert app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].number_mode == mode


def test_component_hide_solution(app):

    app.checkbox(
        key="test__reveal_solution"
    ).uncheck().run()

    assert_no_exceptions(app)

    assert not app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].reveal_solution


def test_component_show_vertex_labels(app):

    app.checkbox(
        key="test__show_vertex_labels"
    ).check().run()

    assert_no_exceptions(app)

    assert app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].show_vertex_labels


def test_component_hide_objective_line(app):

    app.checkbox(
        key="test__show_objective_line"
    ).uncheck().run()

    assert_no_exceptions(app)

    assert not app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].show_objective_line


def test_component_show_objective_direction(app):

    app.checkbox(
        key="test__show_objective_direction"
    ).check().run()

    assert_no_exceptions(app)

    assert app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].show_objective_direction


def test_component_hide_constraint_analysis(app):

    app.checkbox(
        key="test__show_constraint_analysis"
    ).uncheck().run()

    assert_no_exceptions(app)

    assert not app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].show_constraint_analysis


def test_component_include_non_negativity(app):

    app.checkbox(
        key="test__show_non_negativity"
    ).check().run()

    assert_no_exceptions(app)

    assert app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].show_non_negativity


def test_component_preserves_multiple_preferences(app):

    app.selectbox(
        key="test__theme"
    ).select("dark").run()

    app.radio(
        key="test__number_mode"
    ).set_value("fraction").run()

    app.checkbox(
        key="test__reveal_solution"
    ).uncheck().run()

    assert_no_exceptions(app)

    preferences = app.session_state[
        DISPLAY_PREFERENCES_KEY
    ]

    assert preferences.theme == "dark"

    assert preferences.number_mode == "fraction"

    assert not preferences.reveal_solution


def test_component_preserves_preferences_on_rerun(app):

    app.selectbox(
        key="test__theme"
    ).select("dark").run()

    app.run()

    assert_no_exceptions(app)

    assert (
        app.selectbox(
            key="test__theme"
        ).value
        == "dark"
    )


# ============================================================
# SIMPLEX-SPECIFIC COMPONENT
# ============================================================

def test_simplex_component_starts(simplex_app):

    assert_no_exceptions(simplex_app)


def test_simplex_component_checkbox_count(simplex_app):

    assert len(simplex_app.checkbox) == 3


def test_simplex_component_visible_settings(simplex_app):

    labels = [
        item.label
        for item in simplex_app.checkbox
    ]

    assert "Show final solution" in labels

    assert "Show constraint analysis" in labels

    assert (
        "Include non-negativity constraints"
        in labels
    )


def test_simplex_component_hidden_settings(simplex_app):

    labels = [
        item.label
        for item in simplex_app.checkbox
    ]

    assert "Show vertex labels" not in labels

    assert "Show objective line" not in labels

    assert "Show objective direction" not in labels


# ============================================================
# SHARED PREFERENCES BETWEEN COMPONENTS
# ============================================================

SHARED_TEST_APP = """
import streamlit as st

from components.display_settings import (
    render_display_settings,
    GRAPHICAL_DISPLAY_SETTINGS_OPTIONS,
    SIMPLEX_DISPLAY_SETTINGS_OPTIONS,
)

selected = st.selectbox(
    "Page",
    options=["graphical", "simplex"],
    key="selected_page",
)

if selected == "graphical":

    render_display_settings(
        prefix="graphical",
        options=GRAPHICAL_DISPLAY_SETTINGS_OPTIONS,
    )

else:

    render_display_settings(
        prefix="simplex",
        options=SIMPLEX_DISPLAY_SETTINGS_OPTIONS,
    )
"""


@pytest.fixture
def shared_app():

    return AppTest.from_string(
        SHARED_TEST_APP,
        default_timeout=15,
    ).run()


def test_shared_theme_between_components(shared_app):

    shared_app.selectbox(
        key="graphical__theme"
    ).select("dark").run()

    shared_app.selectbox(
        key="selected_page"
    ).select("simplex").run()

    assert_no_exceptions(shared_app)

    assert (
        shared_app.selectbox(
            key="simplex__theme"
        ).value
        == "dark"
    )


def test_shared_number_mode_between_components(shared_app):

    shared_app.radio(
        key="graphical__number_mode"
    ).set_value("fraction").run()

    shared_app.selectbox(
        key="selected_page"
    ).select("simplex").run()

    assert_no_exceptions(shared_app)

    assert (
        shared_app.radio(
            key="simplex__number_mode"
        ).value
        == "fraction"
    )


def test_shared_solution_visibility(shared_app):

    shared_app.checkbox(
        key="graphical__reveal_solution"
    ).uncheck().run()

    shared_app.selectbox(
        key="selected_page"
    ).select("simplex").run()

    assert_no_exceptions(shared_app)

    assert not shared_app.checkbox(
        key="simplex__reveal_solution"
    ).value


def test_hidden_preferences_are_preserved(shared_app):

    shared_app.checkbox(
        key="graphical__show_vertex_labels"
    ).check().run()

    shared_app.selectbox(
        key="selected_page"
    ).select("simplex").run()

    assert shared_app.session_state[
        DISPLAY_PREFERENCES_KEY
    ].show_vertex_labels

    shared_app.selectbox(
        key="selected_page"
    ).select("graphical").run()

    assert_no_exceptions(shared_app)

    assert shared_app.checkbox(
        key="graphical__show_vertex_labels"
    ).value


def test_round_trip_shared_preferences(shared_app):

    shared_app.selectbox(
        key="graphical__theme"
    ).select("dark").run()

    shared_app.selectbox(
        key="selected_page"
    ).select("simplex").run()

    shared_app.selectbox(
        key="simplex__theme"
    ).select("light").run()

    shared_app.selectbox(
        key="selected_page"
    ).select("graphical").run()

    assert_no_exceptions(shared_app)

    assert (
        shared_app.selectbox(
            key="graphical__theme"
        ).value
        == "light"
    )


@pytest.mark.parametrize(
    "mode",
    settings.NUMBER_MODE_OPTIONS,
)
def test_all_number_modes_supported(session, mode):

    preferences = update_display_preferences(
        number_mode=mode,
    )

    formatting = settings.get_formatting(
        preferences,
    )

    assert preferences.number_mode == mode

    assert formatting.mode == mode
