
"""
tests/test_ui_style.py

Unit tests and Streamlit integration tests
for shared user interface styling.
"""

from dataclasses import (
    FrozenInstanceError,
    replace,
)

from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from components import ui_style as ui


# ============================================================
# COLOUR PALETTE
# ============================================================

def test_default_palette():

    palette = ui.UIPalette()

    assert palette.primary == "#2563EB"
    assert palette.background == "#F8FAFC"
    assert palette.text == "#334155"


def test_palette_is_immutable():

    palette = ui.UIPalette()

    with pytest.raises(FrozenInstanceError):

        palette.primary = "#000000"


@pytest.mark.parametrize(
    "colour",
    [
        "",
        "blue",
        "#123",
        "#1234567",
        "#GGGGGG",
        "123456",
        None,
    ],
)
def test_invalid_palette_colour(colour):

    with pytest.raises(ValueError):

        ui.UIPalette(
            primary=colour,
        )


def test_valid_custom_palette():

    palette = ui.UIPalette(
        primary="#ABCDEF",
    )

    assert palette.primary == "#ABCDEF"


def test_light_palette():

    assert (
        ui.get_ui_palette("light")
        is ui.LIGHT_UI_PALETTE
    )


def test_dark_palette():

    assert (
        ui.get_ui_palette("dark")
        is ui.DARK_UI_PALETTE
    )


def test_light_and_dark_palettes_differ():

    light = ui.get_ui_palette("light")

    dark = ui.get_ui_palette("dark")

    assert light.background != dark.background

    assert light.text != dark.text


def test_invalid_theme():

    with pytest.raises(ValueError):

        ui.get_ui_palette("unknown")


# ============================================================
# INTERFACE CONFIGURATION
# ============================================================

def test_default_style_options():

    options = ui.UIStyleOptions()

    assert options.max_content_width == 1600

    assert options.desktop_padding == 2.0

    assert options.mobile_padding == 1.0

    assert options.mobile_breakpoint == 768

    assert options.apply_custom_css

    assert options.responsive_layout

    assert options.show_learning_mode_guidance


def test_style_options_are_immutable():

    options = ui.UIStyleOptions()

    with pytest.raises(FrozenInstanceError):

        options.max_content_width = 1000


@pytest.mark.parametrize(
    "width",
    [
        -1,
        0,
        319,
        800.5,
        True,
    ],
)
def test_invalid_content_width(width):

    with pytest.raises(ValueError):

        ui.UIStyleOptions(
            max_content_width=width,
        )


@pytest.mark.parametrize(
    "breakpoint",
    [
        -1,
        0,
        319,
        768.5,
        False,
    ],
)
def test_invalid_mobile_breakpoint(breakpoint):

    with pytest.raises(ValueError):

        ui.UIStyleOptions(
            mobile_breakpoint=breakpoint,
        )


@pytest.mark.parametrize(
    "spacing",
    [
        -1,
        float("nan"),
        float("inf"),
        True,
        "2rem",
    ],
)
def test_invalid_spacing(spacing):

    with pytest.raises(ValueError):

        ui.UIStyleOptions(
            desktop_padding=spacing,
        )


def test_zero_spacing_is_valid():

    options = ui.UIStyleOptions(
        desktop_padding=0,
        mobile_padding=0,
        section_spacing=0,
    )

    assert options.desktop_padding == 0


# ============================================================
# MESSAGE COLOURS
# ============================================================

@pytest.mark.parametrize(
    "message_type, attribute",
    [
        ("information", "information"),
        ("success", "success"),
        ("warning", "warning"),
        ("error", "error"),
    ],
)
def test_message_colour(
    message_type,
    attribute,
):

    palette = ui.LIGHT_UI_PALETTE

    assert ui.get_message_colour(
        message_type,
        palette,
    ) == getattr(
        palette,
        attribute,
    )


def test_dark_message_colour():

    assert ui.get_message_colour(
        "success",
        ui.DARK_UI_PALETTE,
    ) == ui.DARK_UI_PALETTE.success


def test_invalid_message_colour():

    with pytest.raises(ValueError):

        ui.get_message_colour("unknown")


# ============================================================
# LEARNING MODE INFORMATION
# ============================================================

def test_demonstration_mode_information():

    information = (
        ui.get_learning_mode_information(
            "demonstration"
        )
    )

    assert information.title == (
        "Demonstration mode"
    )

    assert information.description

    assert information.instruction

    assert information.icon


def test_practice_mode_information():

    information = (
        ui.get_learning_mode_information(
            "practice"
        )
    )

    assert information.title == (
        "Practice mode"
    )

    assert "entering" in information.instruction

    assert "leaving" in information.instruction


def test_learning_mode_information_is_immutable():

    information = (
        ui.DEMONSTRATION_MODE_INFORMATION
    )

    with pytest.raises(FrozenInstanceError):

        information.title = "Other mode"


def test_invalid_learning_mode():

    with pytest.raises(ValueError):

        ui.get_learning_mode_information(
            "unknown"
        )


# ============================================================
# CSS GENERATION
# ============================================================

def test_default_css():

    css = ui.build_application_css()

    assert css.startswith("<style>")

    assert css.endswith("</style>")

    assert "max-width: 1600px" in css

    assert "padding-left: 2.0rem" in css

    assert "padding-right: 2.0rem" in css


def test_responsive_css():

    css = ui.build_application_css()

    assert "@media" in css

    assert "max-width: 768px" in css

    assert "1.0rem" in css


def test_custom_content_width():

    options = ui.UIStyleOptions(
        max_content_width=1200,
    )

    css = ui.build_application_css(options)

    assert "max-width: 1200px" in css


def test_custom_mobile_breakpoint():

    options = ui.UIStyleOptions(
        mobile_breakpoint=600,
    )

    css = ui.build_application_css(options)

    assert "max-width: 600px" in css


def test_custom_section_spacing():

    options = ui.UIStyleOptions(
        section_spacing=2.5,
    )

    css = ui.build_application_css(options)

    assert "margin-top: 2.5rem" in css


def test_disabled_css():

    options = ui.UIStyleOptions(
        apply_custom_css=False,
    )

    assert ui.build_application_css(options) == ""


def test_disabled_responsive_css():

    options = ui.UIStyleOptions(
        responsive_layout=False,
    )

    css = ui.build_application_css(options)

    assert "@media" not in css



def test_css_does_not_override_native_widget_colours():

    css = ui.build_application_css()

    for selector in (
        "stButton",
        "stNumberInput",
        "stSelectbox",
        "stRadio",
        "stCheckbox",
    ):

        assert selector not in css

    assert "font-family:" not in css



def test_css_does_not_hide_elements():

    css = ui.build_application_css()

    assert "display: none" not in css

    assert "visibility: hidden" not in css


def test_css_does_not_target_widgets():

    css = ui.build_application_css()

    for selector in (
        "stButton",
        "stNumberInput",
        "stSelectbox",
        "stRadio",
        "stCheckbox",
    ):

        assert selector not in css


# ============================================================
# STYLE APPLICATION
# ============================================================

def test_apply_application_style(monkeypatch):

    markdown = Mock()

    monkeypatch.setattr(
        ui.st,
        "markdown",
        markdown,
    )

    ui.apply_application_style()

    markdown.assert_called_once_with(
        ui.build_application_css(),
        unsafe_allow_html=True,
    )


def test_apply_disabled_style(monkeypatch):

    markdown = Mock()

    monkeypatch.setattr(
        ui.st,
        "markdown",
        markdown,
    )

    ui.apply_application_style(
        ui.UIStyleOptions(
            apply_custom_css=False,
        )
    )

    markdown.assert_not_called()


# ============================================================
# SECTION HEADERS
# ============================================================

def test_render_section_header(monkeypatch):

    header = Mock()

    caption = Mock()

    monkeypatch.setattr(
        ui.st,
        "header",
        header,
    )

    monkeypatch.setattr(
        ui.st,
        "caption",
        caption,
    )

    ui.render_section_header(
        "1. Problem definition",
        "Define the objective and constraints.",
    )

    header.assert_called_once_with(
        "1. Problem definition"
    )

    caption.assert_called_once_with(
        "Define the objective and constraints."
    )


def test_render_subheader(monkeypatch):

    subheader = Mock()

    monkeypatch.setattr(
        ui.st,
        "subheader",
        subheader,
    )

    ui.render_section_header(
        "Algebraic representation",
        level=3,
    )

    subheader.assert_called_once_with(
        "Algebraic representation"
    )


def test_hidden_section_description(monkeypatch):

    header = Mock()

    caption = Mock()

    monkeypatch.setattr(
        ui.st,
        "header",
        header,
    )

    monkeypatch.setattr(
        ui.st,
        "caption",
        caption,
    )

    ui.render_section_header(
        "Test heading",
        "Test description",
        options=ui.UIStyleOptions(
            show_section_descriptions=False,
        ),
    )

    header.assert_called_once()

    caption.assert_not_called()


@pytest.mark.parametrize(
    "title",
    ["", " ", None],
)
def test_invalid_section_title(title):

    with pytest.raises(ValueError):

        ui.render_section_header(title)


def test_invalid_heading_level():

    with pytest.raises(ValueError):

        ui.render_section_header(
            "Test",
            level=4,
        )


# ============================================================
# STATUS MESSAGES
# ============================================================

@pytest.mark.parametrize(
    "message_type, renderer_name",
    [
        ("information", "info"),
        ("success", "success"),
        ("warning", "warning"),
        ("error", "error"),
    ],
)
def test_render_message(
    monkeypatch,
    message_type,
    renderer_name,
):

    renderer = Mock()

    monkeypatch.setattr(
        ui.st,
        renderer_name,
        renderer,
    )

    ui.render_message(
        "Test message",
        message_type,
    )

    renderer.assert_called_once_with(
        "Test message"
    )


def test_render_message_with_icon(monkeypatch):

    renderer = Mock()

    monkeypatch.setattr(
        ui.st,
        "info",
        renderer,
    )

    ui.render_message(
        "Test message",
        icon=":material/info:",
    )

    renderer.assert_called_once_with(
        "Test message",
        icon=":material/info:",
    )


def test_invalid_message_type():

    with pytest.raises(ValueError):

        ui.render_message(
            "Test message",
            "unknown",
        )


def test_render_instruction_panel(monkeypatch):

    renderer = Mock()

    monkeypatch.setattr(
        ui,
        "render_message",
        renderer,
    )

    ui.render_instruction_panel(
        "Pivot selection",
        "Select an entering variable.",
    )

    renderer.assert_called_once_with(
        "**Pivot selection**\n\n"
        "Select an entering variable.",
        message_type="information",
        icon=":material/lightbulb:",
    )


# ============================================================
# LEARNING MODE RENDERING
# ============================================================


@pytest.mark.parametrize(
    "mode, title, css_class",
    [
        (
            "demonstration",
            "Demonstration mode",
            "lp-demonstration",
        ),
        (
            "practice",
            "Practice mode",
            "lp-practice",
        ),
    ],
)
def test_render_learning_mode(
    monkeypatch,
    mode,
    title,
    css_class,
):

    markdown = Mock()

    monkeypatch.setattr(
        ui.st,
        "markdown",
        markdown,
    )

    ui.render_learning_mode_guidance(mode)

    markdown.assert_called_once()

    content = markdown.call_args.args[0]
    assert content.startswith('<div class="lp-learning-mode ')


    assert title in content

    assert css_class in content

    assert (
        markdown.call_args.kwargs[
            "unsafe_allow_html"
        ]
        is True
    )



def test_disabled_learning_mode_guidance(
    monkeypatch,
):

    markdown = Mock()

    monkeypatch.setattr(
        ui.st,
        "markdown",
        markdown,
    )

    options = ui.UIStyleOptions(
        show_learning_mode_guidance=False,
    )

    ui.render_learning_mode_guidance(
        "practice",
        options,
    )

    markdown.assert_not_called()



def test_ui_helpers_preserve_session_state(
    monkeypatch,
):

    state = {
        "active_problem": "test",
        "simplex_step": 2,
        "theme": "dark",
    }

    before = state.copy()

    monkeypatch.setattr(
        ui.st,
        "session_state",
        state,
    )

    monkeypatch.setattr(
        ui.st,
        "markdown",
        Mock(),
    )

    monkeypatch.setattr(
        ui.st,
        "info",
        Mock(),
    )

    ui.apply_application_style()

    ui.render_learning_mode_guidance(
        "practice"
    )

    assert state == before


# ============================================================
# STREAMLIT INTEGRATION
# ============================================================

TEST_APP = """
import streamlit as st

from components.ui_style import (
    UIStyleOptions,
    apply_application_style,
    render_section_header,
    render_learning_mode_guidance,
    render_instruction_panel,
)

apply_application_style()

st.title("UI styling test")

mode = st.radio(
    "Learning mode",
    options=["demonstration", "practice"],
    key="mode",
)

show_guidance = st.checkbox(
    "Show guidance",
    value=True,
    key="guidance",
)

options = UIStyleOptions(
    show_learning_mode_guidance=show_guidance,
)

render_learning_mode_guidance(
    mode,
    options,
)

render_section_header(
    "1. Problem definition",
    "Define the objective and constraints.",
)

st.number_input(
    "Objective coefficient",
    value=3.0,
    key="objective",
)

render_instruction_panel(
    "Pivot selection",
    "Select an entering variable.",
)
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        TEST_APP,
        default_timeout=30,
    ).run()


def test_component_starts(app):

    assert not app.exception



def test_component_demonstration_mode(app):

    assert any(
        "Demonstration mode" in item.value
        for item in app.markdown
    )


def test_component_practice_mode(app):

    app.radio(
        key="mode"
    ).set_value(
        "practice"
    ).run()

    assert not app.exception

    assert any(
        "Practice mode" in item.value
        for item in app.markdown
    )


def test_component_hidden_guidance(app):

    app.checkbox(
        key="guidance"
    ).uncheck().run()

    assert not app.exception

    assert not any(
        "Demonstration mode" in item.value
        for item in app.markdown
    )


def test_component_section_header(app):

    assert any(
        item.value == "1. Problem definition"
        for item in app.header
    )


def test_component_instruction_panel(app):

    assert any(
        "Pivot selection" in item.value
        for item in app.info
    )


def test_component_widget_key_is_preserved(app):

    assert app.number_input(
        key="objective"
    ).value == 3.0


def test_component_widget_remains_interactive(app):

    app.number_input(
        key="objective"
    ).set_value(
        7.0
    ).run()

    assert not app.exception

    assert app.number_input(
        key="objective"
    ).value == 7.0


def test_component_mode_change_preserves_input(app):

    app.number_input(
        key="objective"
    ).set_value(
        7.0
    ).run()

    app.radio(
        key="mode"
    ).set_value(
        "practice"
    ).run()

    assert not app.exception

    assert app.number_input(
        key="objective"
    ).value == 7.0


def test_render_page_banner(monkeypatch):

    markdown = Mock()

    monkeypatch.setattr(
        ui.st,
        "markdown",
        markdown,
    )

    ui.render_page_banner(
        title="Simplex method",
        description="Explore the algorithm.",
    )

    markdown.assert_called_once()

    content = markdown.call_args.args[0]

    assert "lp-page-banner" in content

    assert "Simplex method" in content

    assert "Explore the algorithm." in content


def test_page_banner_escapes_html(monkeypatch):

    markdown = Mock()

    monkeypatch.setattr(
        ui.st,
        "markdown",
        markdown,
    )

    ui.render_page_banner(
        title="<script>alert(1)</script>",
    )

    content = markdown.call_args.args[0]

    assert "<script>" not in content

    assert "&lt;script&gt;" in content


def test_responsive_banner_css():

    css = ui.build_application_css(
        ui.UIStyleOptions(
            responsive_layout=True,
        )
    )

    assert css.count("@media") == 1

    responsive_css = css.split("@media", 1)[1]

    assert ".lp-page-banner" in responsive_css

    assert ".lp-page-description" in responsive_css


def test_responsive_banner_uses_custom_breakpoint():

    options = ui.UIStyleOptions(
        responsive_layout=True,
        mobile_breakpoint=600,
    )

    css = ui.build_application_css(options)

    assert "max-width: 600px" in css

    assert "max-width: 768px" not in css


def test_page_banner_has_no_markdown_indentation(
    monkeypatch,
):
    """Prevent HTML banners becoming Markdown code blocks."""

    from unittest.mock import Mock
    from components import ui_style

    markdown_mock = Mock()

    monkeypatch.setattr(
        ui_style.st,
        "markdown",
        markdown_mock,
    )

    ui_style.render_page_banner(
        title="Graphical method",
        description="Explore linear programming.",
    )

    markdown_mock.assert_called_once()

    html = markdown_mock.call_args.args[0]

    assert html.startswith(
        '<div class="lp-page-banner">'
    )

    assert html.endswith("</div>")

    assert not html.startswith(" ")

    assert not html.startswith("\n")

    assert (
        markdown_mock.call_args.kwargs[
            "unsafe_allow_html"
        ]
        is True
    )


def test_learning_mode_html_has_no_line_breaks(
    monkeypatch,
):
    """Prevent HTML from being parsed as Markdown code."""

    from unittest.mock import Mock
    from components import ui_style

    markdown_mock = Mock()

    monkeypatch.setattr(
        ui_style.st,
        "markdown",
        markdown_mock,
    )

    for mode in ("demonstration", "practice"):

        markdown_mock.reset_mock()

        ui_style.render_learning_mode_guidance(mode)

        markdown_mock.assert_called_once()

        html = markdown_mock.call_args.args[0]

        assert "\n" not in html
        assert "\r" not in html

        assert html.startswith(
            '<div class="lp-learning-mode '
        )

        assert html.endswith("</div>")

        assert markdown_mock.call_args.kwargs[
            "unsafe_allow_html"
        ] is True
