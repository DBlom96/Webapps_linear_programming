
"""
components/ui_style.py

Shared user interface styling for the linear
programming learning environment.

This module provides application-level presentation
helpers without changing mathematical computations,
solver state or widget behaviour.
"""

from dataclasses import dataclass, fields
from typing import Literal
import re
import streamlit as st
from html import escape
from textwrap import dedent

# ============================================================
# TYPE DEFINITIONS
# ============================================================

UITheme = Literal["light", "dark"]

MessageType = Literal[
    "information",
    "success",
    "warning",
    "error",
]

LearningMode = Literal[
    "demonstration",
    "practice",
]


# ============================================================
# COLOUR PALETTE
# ============================================================


@dataclass(frozen=True)
class UIPalette:
    """Semantic colours for interface elements."""

    primary: str = "#2563EB"
    text: str = "#334155"
    background: str = "#F8FAFC"
    secondary_background: str = "#E8EFF8"

    success: str = "#15803D"
    warning: str = "#D97706"
    error: str = "#B91C1C"

    information: str = "#0369A1"
    practice: str = "#7C3AED"

    border: str = "#CBD5E1"
    muted: str = "#475569"

    def __post_init__(self) -> None:

        for field in fields(self):

            value = getattr(self, field.name)

            if (
                not isinstance(value, str)
                or re.fullmatch(
                    r"#[0-9A-Fa-f]{6}",
                    value,
                ) is None
            ):

                raise ValueError(
                    f"Invalid colour for {field.name}: "
                    f"{value!r}"
                )



LIGHT_UI_PALETTE = UIPalette()


DARK_UI_PALETTE = UIPalette(
    primary="#60A5FA",
    text="#E2E8F0",
    background="#0F172A",
    secondary_background="#1E293B",
    success="#4ADE80",
    warning="#FBBF24",
    error="#F87171",
    information="#38BDF8",
    practice="#C4B5FD",
    border="#475569",
    muted="#94A3B8",
)


DEFAULT_UI_PALETTE = LIGHT_UI_PALETTE


# ============================================================
# INTERFACE CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class UIStyleOptions:
    """Configure application-level interface styling."""

    max_content_width: int = 1600

    desktop_padding: float = 2.0

    mobile_padding: float = 1.0

    mobile_breakpoint: int = 768

    section_spacing: float = 1.25

    apply_custom_css: bool = True

    responsive_layout: bool = True

    show_learning_mode_guidance: bool = True

    show_section_descriptions: bool = True

    def __post_init__(self) -> None:

        from math import isfinite

        if (
            type(self.max_content_width) is not int
            or self.max_content_width < 320
        ):

            raise ValueError(
                "Maximum content width must be "
                "an integer of at least 320 pixels."
            )

        if (
            type(self.mobile_breakpoint) is not int
            or self.mobile_breakpoint < 320
        ):

            raise ValueError(
                "Mobile breakpoint must be "
                "an integer of at least 320 pixels."
            )

        for value in (
            self.desktop_padding,
            self.mobile_padding,
            self.section_spacing,
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    "Spacing values must be finite "
                    "and non-negative."
                )


DEFAULT_UI_STYLE_OPTIONS = UIStyleOptions()


# ============================================================
# LEARNING MODE INFORMATION
# ============================================================

@dataclass(frozen=True)
class LearningModeInformation:
    """Educational guidance for a learning mode."""

    title: str

    description: str

    instruction: str

    icon: str

    message_type: MessageType = "information"


DEMONSTRATION_MODE_INFORMATION = (
    LearningModeInformation(
        title="Demonstration mode",
        description=(
            "Follow the simplex algorithm "
            "step by step."
        ),
        instruction=(
            "Examine the current tableau, "
            "the selected pivot and the "
            "resulting changes in the solution."
        ),
        icon=":material/school:",
    )
)


PRACTICE_MODE_INFORMATION = (
    LearningModeInformation(
        title="Practice mode",
        description=(
            "Apply the simplex method yourself."
        ),
        instruction=(
            "Identify an appropriate entering "
            "and leaving variable before "
            "revealing the selected pivot."
        ),
        icon=":material/edit_note:",
    )
)


# ============================================================
# PURE HELPER FUNCTIONS
# ============================================================

def get_ui_palette(
    theme: UITheme = "light",
) -> UIPalette:
    """Return the requested semantic colour palette."""

    if theme == "light":

        return LIGHT_UI_PALETTE

    if theme == "dark":

        return DARK_UI_PALETTE

    raise ValueError(
        f"Unknown UI theme: {theme!r}"
    )


def get_message_colour(
    message_type: MessageType,
    palette: UIPalette = DEFAULT_UI_PALETTE,
) -> str:
    """Return the semantic colour of a message."""

    colours = {
        "information": palette.information,
        "success": palette.success,
        "warning": palette.warning,
        "error": palette.error,
    }

    if message_type not in colours:

        raise ValueError(
            f"Unknown message type: "
            f"{message_type!r}"
        )

    return colours[message_type]


def get_learning_mode_information(
    mode: LearningMode,
) -> LearningModeInformation:
    """Return educational information for a mode."""

    if mode == "demonstration":

        return DEMONSTRATION_MODE_INFORMATION

    if mode == "practice":

        return PRACTICE_MODE_INFORMATION

    raise ValueError(
        f"Unknown learning mode: {mode!r}"
    )


# ============================================================
# CENTRAL CSS
# ============================================================

def build_application_css(
    options: UIStyleOptions = DEFAULT_UI_STYLE_OPTIONS,
) -> str:
    """Build minimal application-level CSS.

    Native Streamlit colours and typography remain
    controlled by the active Streamlit theme.

    No widget identifiers or internal widget state
    are modified.
    """

    if not options.apply_custom_css:

        return ""

    rules = [
        f"""
        [data-testid="stMainBlockContainer"] {{
            max-width: {options.max_content_width}px;
            padding-left: {options.desktop_padding}rem;
            padding-right: {options.desktop_padding}rem;
        }}
        """,

        f"""
        [data-testid="stMainBlockContainer"] h2 {{
            margin-top: {options.section_spacing}rem;
        }}
        """,

        """
        [data-testid="stMainBlockContainer"] h1,
        [data-testid="stMainBlockContainer"] h2,
        [data-testid="stMainBlockContainer"] h3 {
            overflow-wrap: anywhere;
        }
        """,
    ]


    rules.append(
        """
        /* ========================================
           BRANDED PAGE HEADER
           ======================================== */

        .lp-page-banner {
            background: linear-gradient(
                115deg,
                #172554 0%,
                #1E3A8A 100%
            );

            color: #FFFFFF;

            padding: 1.75rem 2rem;

            border-radius: 12px;

            margin-bottom: 1.5rem;

            box-shadow:
                0 4px 12px rgba(15, 23, 42, 0.10);
        }

        .lp-page-eyebrow {
            color: #BFDBFE;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            margin-bottom: 0.5rem;
        }

        .lp-page-title {
            color: #FFFFFF;
            font-size: clamp(
                1.6rem,
                3vw,
                2.5rem
            );
            font-weight: 700;
            line-height: 1.2;
            margin-bottom: 0.5rem;
        }

        .lp-page-description {
            color: #DBEAFE;
            font-size: 1rem;
            line-height: 1.6;
        }

        /* ========================================
           LEARNING MODE PANELS
           ======================================== */

        .lp-learning-mode {
            padding: 1rem 1.25rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }

        .lp-demonstration {
            background: #EFF6FF;
            color: #1E40AF;
            border-left: 4px solid #2563EB;
        }

        .lp-practice {
            background: #F5F3FF;
            color: #5B21B6;
            border-left: 4px solid #7C3AED;
        }

        .lp-learning-title {
            font-size: 1rem;
            font-weight: 700;
            margin-bottom: 0.4rem;
        }

        .lp-learning-description {
            font-size: 0.9rem;
            line-height: 1.6;
        }
        """
    )

    rules.append(
        """
        /* ========================================
           SOLUTION STATUS PANELS
           ======================================== */

        .lp-result-panel {
            padding: 1.25rem 1.5rem;
            border-radius: 10px;
            border: 1px solid;
            border-left-width: 5px;
            margin-bottom: 1rem;
        }

        .lp-result-success {
            background: #F0FDF4;
            color: #166534;
            border-color: #86EFAC;
            border-left-color: #15803D;
        }

        .lp-result-warning {
            background: #FFFBEB;
            color: #92400E;
            border-color: #FDE68A;
            border-left-color: #D97706;
        }

        .lp-result-error {
            background: #FEF2F2;
            color: #991B1B;
            border-color: #FECACA;
            border-left-color: #B91C1C;
        }

        .lp-result-title {
            font-size: 1.2rem;
            font-weight: 700;
            line-height: 1.4;
            margin-bottom: 0.5rem;
        }

        .lp-result-description {
            font-size: 0.95rem;
            line-height: 1.6;
        }

        .lp-result-guidance {
            font-size: 0.85rem;
            line-height: 1.6;
            margin-top: 0.75rem;
            padding-top: 0.75rem;
            border-top: 1px solid currentColor;
        }
        """
    )
    
    if options.responsive_layout:

        rules.append(
            f"""
            @media (
                max-width: {options.mobile_breakpoint}px
            ) {{

                [data-testid="stMainBlockContainer"] {{
                    padding-left:
                        {options.mobile_padding}rem;

                    padding-right:
                        {options.mobile_padding}rem;
                }}

                .lp-page-banner {{
                    padding: 1.25rem;
                }}

                .lp-page-description {{
                    font-size: 0.9rem;
                }}

            }}
            """
        )


    return (
        "<style>\n"
        + "\n".join(rules)
        + "\n</style>"
    )


def apply_application_style(
    options: UIStyleOptions = DEFAULT_UI_STYLE_OPTIONS,
) -> None:
    """Apply the shared application styling."""

    css = build_application_css(options)

    if css:

        st.markdown(
            css,
            unsafe_allow_html=True,
        )


# ============================================================
# SECTION HEADERS
# ============================================================

def render_section_header(
    title: str,
    description: str = "",
    *,
    level: Literal[2, 3] = 2,
    options: UIStyleOptions = DEFAULT_UI_STYLE_OPTIONS,
) -> None:
    """Render a consistent section heading."""

    if not isinstance(title, str) or not title.strip():

        raise ValueError(
            "Section title must not be empty."
        )

    if level == 2:

        st.header(title)

    elif level == 3:

        st.subheader(title)

    else:

        raise ValueError(
            "Section heading level must be 2 or 3."
        )

    if (
        description
        and options.show_section_descriptions
    ):

        st.caption(description)


# ============================================================
# STATUS AND INSTRUCTION MESSAGES
# ============================================================

def render_message(
    message: str,
    message_type: MessageType = "information",
    *,
    icon: str | None = None,
) -> None:
    """Render a native Streamlit status message."""

    renderers = {
        "information": st.info,
        "success": st.success,
        "warning": st.warning,
        "error": st.error,
    }

    if message_type not in renderers:

        raise ValueError(
            f"Unknown message type: "
            f"{message_type!r}"
        )

    renderer = renderers[message_type]

    if icon is None:

        renderer(message)

    else:

        renderer(
            message,
            icon=icon,
        )


def render_instruction_panel(
    title: str,
    instruction: str,
    *,
    icon: str = ":material/lightbulb:",
) -> None:
    """Render a consistent educational instruction."""

    message = (
        f"**{title}**\n\n"
        f"{instruction}"
    )

    render_message(
        message,
        message_type="information",
        icon=icon,
    )


# ============================================================
# LEARNING MODE PRESENTATION
# ============================================================



def render_learning_mode_guidance(
    mode: LearningMode,
    options: UIStyleOptions = DEFAULT_UI_STYLE_OPTIONS,
) -> None:
    """Render visually distinct learning mode guidance."""

    information = get_learning_mode_information(mode)

    if not options.show_learning_mode_guidance:
        return

    mode_class = (
        "lp-practice"
        if mode == "practice"
        else "lp-demonstration"
    )

    html = (
        f'<div class="lp-learning-mode {mode_class}">'
        '<div class="lp-learning-title">'
        f'{escape(information.title)}'
        '</div>'
        '<div class="lp-learning-description">'
        f'{escape(information.description)}'
        '</div>'
        '<div class="lp-learning-description">'
        f'{escape(information.instruction)}'
        '</div>'
        '</div>'
    )

    st.markdown(
        html,
        unsafe_allow_html=True,
    )


def render_page_banner(
    title: str,
    description: str = "",
    *,
    eyebrow: str = (
        "OPERATIONS RESEARCH / LINEAR PROGRAMMING"
    ),
) -> None:
    """Render a branded application page banner."""

    html = dedent(
        f"""
        <div class="lp-page-banner">
          <div class="lp-page-eyebrow">
            {escape(eyebrow)}
          </div>
          <div class="lp-page-title">
            {escape(title)}
          </div>
          <div class="lp-page-description">
            {escape(description)}
          </div>
        </div>
        """
    ).strip()

    st.markdown(
        html,
        unsafe_allow_html=True,
    )

