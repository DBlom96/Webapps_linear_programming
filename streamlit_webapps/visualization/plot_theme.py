
"""
visualization/plot_theme.py

Professional Plotly presentation themes for
linear programming visualisations.

This module contains presentation logic only.
It does not calculate or modify LP solutions.
"""

from dataclasses import dataclass
from typing import Literal

import plotly.graph_objects as go


# ============================================================
# TYPES
# ============================================================

PlotThemeName = Literal[
    "light",
    "dark",
]

TraceRole = Literal[
    "constraint",
    "feasible_region",
    "vertex",
    "selected_vertex",
    "objective",
    "optimal",
    "simplex_path",
    "current_point",
    "previous_point",
    "next_point",
    "future_path",
    "phase_one",
    "alternative_optima",
]


# ============================================================
# COLOUR PALETTE
# ============================================================

@dataclass(frozen=True)
class PlotPalette:
    """Semantic colours for mathematical visualisations."""

    paper_background: str
    plot_background: str

    text: str
    muted_text: str

    grid: str
    axis: str
    border: str

    constraints: tuple[str, ...]

    feasible_fill: str
    feasible_boundary: str

    vertex: str
    selected_vertex: str

    objective: str
    optimal: str

    simplex_path: str
    current_point: str
    previous_point: str
    future_path: str

    phase_one: str
    alternative_optima: str

    warning: str
    error: str


LIGHT_PLOT_PALETTE = PlotPalette(
    paper_background="#FFFFFF",
    plot_background="#F8FAFC",

    text="#334155",
    muted_text="#64748B",

    grid="#E2E8F0",
    axis="#64748B",
    border="#CBD5E1",

    constraints=(
        "#2563EB",
        "#0891B2",
        "#7C3AED",
        "#DB2777",
        "#475569",
        "#0F766E",
        "#9333EA",
        "#1D4ED8",
    ),

    feasible_fill="rgba(34, 197, 94, 0.15)",
    feasible_boundary="#15803D",

    vertex="#64748B",
    selected_vertex="#2563EB",

    objective="#D97706",
    optimal="#15803D",

    simplex_path="#7C3AED",
    current_point="#2563EB",
    previous_point="#94A3B8",
    future_path="#A78BFA",

    phase_one="#EA580C",
    alternative_optima="#059669",

    warning="#B45309",
    error="#B91C1C",
)


DARK_PLOT_PALETTE = PlotPalette(
    paper_background="#0F172A",
    plot_background="#111C30",

    text="#E2E8F0",
    muted_text="#94A3B8",

    grid="#263449",
    axis="#94A3B8",
    border="#475569",

    constraints=(
        "#60A5FA",
        "#22D3EE",
        "#C4B5FD",
        "#F472B6",
        "#CBD5E1",
        "#2DD4BF",
        "#D8B4FE",
        "#93C5FD",
    ),

    feasible_fill="rgba(74, 222, 128, 0.16)",
    feasible_boundary="#4ADE80",

    vertex="#94A3B8",
    selected_vertex="#60A5FA",

    objective="#FBBF24",
    optimal="#4ADE80",

    simplex_path="#C4B5FD",
    current_point="#60A5FA",
    previous_point="#94A3B8",
    future_path="#A78BFA",

    phase_one="#FB923C",
    alternative_optima="#34D399",

    warning="#FBBF24",
    error="#F87171",
)


# ============================================================
# THEME CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class PlotThemeOptions:
    """Presentation options shared by Plotly figures."""

    font_family: str = (
        "Arial, Helvetica, sans-serif"
    )

    font_size: int = 13

    title_size: int = 18

    axis_title_size: int = 14

    legend_font_size: int = 12

    hover_font_size: int = 12

    constraint_width: float = 2.0

    objective_width: float = 2.5

    simplex_path_width: float = 3.0

    vertex_size: int = 7

    selected_vertex_size: int = 11

    optimal_vertex_size: int = 13

    current_point_size: int = 12

    show_grid: bool = True

    horizontal_legend: bool = True

    def __post_init__(self) -> None:

        positive_fields = (
            "font_size",
            "title_size",
            "axis_title_size",
            "legend_font_size",
            "hover_font_size",
            "constraint_width",
            "objective_width",
            "simplex_path_width",
            "vertex_size",
            "selected_vertex_size",
            "optimal_vertex_size",
            "current_point_size",
        )

        from math import isfinite
        from numbers import Real

        for field_name in positive_fields:

            value = getattr(
                self,
                field_name,
            )

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= 0
            ):

                raise ValueError(
                    f"{field_name} must be "
                    "a positive finite number."
                )

        if (
            not isinstance(
                self.font_family,
                str,
            )
            or not self.font_family.strip()
        ):

            raise ValueError(
                "font_family must not be empty."
            )


DEFAULT_PLOT_THEME_OPTIONS = PlotThemeOptions()


# ============================================================
# THEME SELECTION
# ============================================================

def get_plot_palette(
    theme: PlotThemeName = "light",
) -> PlotPalette:
    """Return the requested plot colour palette."""

    if theme == "light":

        return LIGHT_PLOT_PALETTE

    if theme == "dark":

        return DARK_PLOT_PALETTE

    raise ValueError(
        f"Unknown plot theme: {theme!r}"
    )


# ============================================================
# CONSTRAINT STYLES
# ============================================================

CONSTRAINT_DASH_STYLES = (
    "solid",
    "dash",
    "dashdot",
    "dot",
    "longdash",
    "longdashdot",
)


def get_constraint_colour(
    index: int,
    palette: PlotPalette = LIGHT_PLOT_PALETTE,
) -> str:
    """Return a cyclic constraint colour."""

    if (
        type(index) is not int
        or index < 0
    ):

        raise ValueError(
            "Constraint index must be "
            "a non-negative integer."
        )

    return palette.constraints[
        index % len(palette.constraints)
    ]


def get_constraint_dash(
    index: int,
) -> str:
    """Return a cyclic constraint line pattern."""

    if (
        type(index) is not int
        or index < 0
    ):

        raise ValueError(
            "Constraint index must be "
            "a non-negative integer."
        )

    return CONSTRAINT_DASH_STYLES[
        index % len(CONSTRAINT_DASH_STYLES)
    ]


def build_constraint_style(
    index: int,
    palette: PlotPalette = LIGHT_PLOT_PALETTE,
    options: PlotThemeOptions = (
        DEFAULT_PLOT_THEME_OPTIONS
    ),
) -> dict:
    """Build Plotly line properties."""

    return {
        "color": get_constraint_colour(
            index,
            palette,
        ),
        "width": options.constraint_width,
        "dash": get_constraint_dash(index),
    }


# ============================================================
# MARKER STYLES
# ============================================================

def build_marker_style(
    colour: str,
    size: int,
    palette: PlotPalette,
    symbol: str = "circle",
) -> dict:
    """Build a high-contrast marker style."""

    return {
        "color": colour,
        "size": size,
        "symbol": symbol,
        "line": {
            "color": palette.paper_background,
            "width": 1.5,
        },
    }


# ============================================================
# SEMANTIC TRACE STYLING
# ============================================================

def style_trace(
    trace: go.Scatter,
    role: TraceRole,
    palette: PlotPalette = LIGHT_PLOT_PALETTE,
    options: PlotThemeOptions = (
        DEFAULT_PLOT_THEME_OPTIONS
    ),
    *,
    constraint_index: int = 0,
) -> go.Scatter:
    """
    Apply presentation properties to a trace.

    Coordinates, hover data, visibility, labels,
    legend groups and mathematical values
    remain unchanged.
    """

    if role == "constraint":

        trace.update(
            line=build_constraint_style(
                constraint_index,
                palette,
                options,
            )
        )

    elif role == "feasible_region":

        trace.update(
            fillcolor=palette.feasible_fill,
            line={
                "color": (
                    palette.feasible_boundary
                ),
                "width": 1.5,
            },
        )

    elif role == "vertex":

        trace.update(
            marker=build_marker_style(
                palette.vertex,
                options.vertex_size,
                palette,
            )
        )

    elif role == "selected_vertex":

        trace.update(
            marker=build_marker_style(
                palette.selected_vertex,
                options.selected_vertex_size,
                palette,
                symbol="diamond",
            )
        )

    elif role == "objective":

        trace.update(
            line={
                "color": palette.objective,
                "width": options.objective_width,
                "dash": "dash",
            }
        )

    elif role == "optimal":

        trace.update(
            marker=build_marker_style(
                palette.optimal,
                options.optimal_vertex_size,
                palette,
                symbol="star",
            )
        )

    elif role == "simplex_path":

        trace.update(
            line={
                "color": palette.simplex_path,
                "width": options.simplex_path_width,
                "dash": "solid",
            },
            marker=build_marker_style(
                palette.simplex_path,
                options.vertex_size,
                palette,
            ),
        )

    elif role == "current_point":

        trace.update(
            marker=build_marker_style(
                palette.current_point,
                options.current_point_size,
                palette,
                symbol="diamond",
            )
        )

    elif role == "previous_point":

        trace.update(
            marker=build_marker_style(
                palette.previous_point,
                options.vertex_size,
                palette,
                symbol="circle-open",
            )
        )

    elif role == "next_point":

        trace.update(
            marker=build_marker_style(
                palette.future_path,
                options.selected_vertex_size,
                palette,
                symbol="diamond-open",
            )
        )

    elif role == "future_path":

        trace.update(
            line={
                "color": palette.future_path,
                "width": 2.0,
                "dash": "dot",
            },
            marker=build_marker_style(
                palette.future_path,
                options.vertex_size,
                palette,
                symbol="circle-open",
            ),
        )

    elif role == "phase_one":

        trace.update(
            line={
                "color": palette.phase_one,
                "width": 2.5,
                "dash": "dashdot",
            },
            marker=build_marker_style(
                palette.phase_one,
                options.vertex_size,
                palette,
                symbol="square",
            ),
        )

    elif role == "alternative_optima":

        trace.update(
            line={
                "color": palette.alternative_optima,
                "width": 4.0,
                "dash": "dot",
            },
            marker=build_marker_style(
                palette.alternative_optima,
                options.selected_vertex_size,
                palette,
                symbol="diamond",
            ),
        )

    else:

        raise ValueError(
            f"Unknown trace role: {role!r}"
        )

    return trace


# ============================================================
# FIGURE LAYOUT
# ============================================================

def apply_plot_theme(
    figure: go.Figure,
    theme: PlotThemeName = "light",
    options: PlotThemeOptions = (
        DEFAULT_PLOT_THEME_OPTIONS
    ),
) -> go.Figure:
    """
    Apply a professional layout to a Plotly figure.

    Existing mathematical traces, axis ranges,
    aspect ratios, annotations and interaction
    settings are preserved.
    """

    palette = get_plot_palette(
        theme
    )

    figure.update_layout(
        paper_bgcolor=(
            palette.paper_background
        ),

        plot_bgcolor=(
            palette.plot_background
        ),

        font={
            "family": options.font_family,
            "size": options.font_size,
            "color": palette.text,
        },

        title={
            "font": {
                "size": options.title_size,
                "color": palette.text,
            },
            "x": 0.02,
            "xanchor": "left",
        },

        hoverlabel={
            "bgcolor": (
                palette.paper_background
            ),
            "bordercolor": palette.border,
            "font": {
                "family": options.font_family,
                "size": options.hover_font_size,
                "color": palette.text,
            },
        },
    )

    if options.horizontal_legend:

        figure.update_layout(
            legend={
                "orientation": "h",
                "x": 0,
                "xanchor": "left",
                "y": -0.18,
                "yanchor": "top",
                "font": {
                    "size": (
                        options.legend_font_size
                    ),
                    "color": palette.text,
                },
                "bgcolor": "rgba(0,0,0,0)",
            },

            margin={
                "b": max(
                    figure.layout.margin.b or 0,
                    110,
                ),
            },
        )

    else:

        figure.update_layout(
            legend={
                "orientation": "v",
                "x": 1.02,
                "xanchor": "left",
                "y": 1,
                "yanchor": "top",
                "font": {
                    "size": (
                        options.legend_font_size
                    ),
                    "color": palette.text,
                },
            }
        )

    axis_style = {
        "showgrid": options.show_grid,
        "gridcolor": palette.grid,
        "gridwidth": 1,

        "showline": True,
        "linecolor": palette.axis,
        "linewidth": 1,

        "zerolinecolor": palette.axis,

        "tickfont": {
            "color": palette.muted_text,
        },

        "title_font": {
            "size": options.axis_title_size,
            "color": palette.text,
        },

        "automargin": True,
    }

    figure.update_xaxes(
        **axis_style
    )

    figure.update_yaxes(
        **axis_style
    )

    return figure
