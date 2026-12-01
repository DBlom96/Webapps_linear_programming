
"""
visualization/styles.py

Central visual styling for linear programming
visualisations and simplex tableaus.

Provides reusable colour palettes, plot settings,
marker styles and Plotly-compatible configurations.

This module is independent of Streamlit and Plotly.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal


# ============================================================
# TYPE DEFINITIONS
# ============================================================

Theme = Literal["light", "dark"]


# ============================================================
# COLOUR PALETTE
# ============================================================

@dataclass(frozen=True)
class ColorPalette:
    """Theme-specific colours for LP visualisations."""

    # General appearance

    background: str
    foreground: str
    grid: str
    axis: str
    muted: str

    # Constraint lines

    constraints: tuple[str, ...]

    # Feasible region

    feasible_region: str
    feasible_boundary: str

    # Vertices and solutions

    vertex: str
    selected_vertex: str
    optimal_vertex: str

    # Objective function

    objective: str

    # Simplex visualisation

    simplex_path: str
    simplex_current: str
    simplex_visited: str

    # Tableau highlighting

    tableau_header: str
    tableau_alternate: str
    tableau_border: str

    pivot_row: str
    pivot_column: str
    pivot_element: str
    pivot_text: str

    # Status colours

    success: str
    warning: str
    error: str


# ============================================================
# LIGHT THEME
# ============================================================

LIGHT_PALETTE = ColorPalette(

    background="#FFFFFF",
    foreground="#1F2937",
    grid="#E5E7EB",
    axis="#374151",
    muted="#6B7280",

    constraints=(
        "#2563EB",  # Blue
        "#9333EA",  # Purple
        "#0D9488",  # Teal
        "#DB2777",  # Pink
        "#4F46E5",  # Indigo
        "#92400E",  # Brown
        "#0891B2",  # Cyan
        "#475569",  # Slate
    ),

    feasible_region="#16A34A",
    feasible_boundary="#15803D",

    vertex="#64748B",
    selected_vertex="#2563EB",
    optimal_vertex="#DC2626",

    objective="#DC2626",

    simplex_path="#D97706",
    simplex_current="#D97706",
    simplex_visited="#94A3B8",

    tableau_header="#E2E8F0",
    tableau_alternate="#F8FAFC",
    tableau_border="#CBD5E1",

    pivot_row="#DBEAFE",
    pivot_column="#FEF3C7",
    pivot_element="#F59E0B",
    pivot_text="#111827",

    success="#15803D",
    warning="#B45309",
    error="#DC2626",
)


# ============================================================
# DARK THEME
# ============================================================

DARK_PALETTE = ColorPalette(

    background="#111827",
    foreground="#E5E7EB",
    grid="#374151",
    axis="#9CA3AF",
    muted="#9CA3AF",

    constraints=(
        "#60A5FA",  # Blue
        "#C084FC",  # Purple
        "#2DD4BF",  # Teal
        "#F472B6",  # Pink
        "#818CF8",  # Indigo
        "#FDBA74",  # Orange-brown
        "#22D3EE",  # Cyan
        "#CBD5E1",  # Slate
    ),

    feasible_region="#4ADE80",
    feasible_boundary="#22C55E",

    vertex="#94A3B8",
    selected_vertex="#60A5FA",
    optimal_vertex="#F87171",

    objective="#F87171",

    simplex_path="#FBBF24",
    simplex_current="#FBBF24",
    simplex_visited="#64748B",

    tableau_header="#334155",
    tableau_alternate="#1E293B",
    tableau_border="#475569",

    pivot_row="#1E3A5F",
    pivot_column="#713F12",
    pivot_element="#F59E0B",
    pivot_text="#111827",

    success="#4ADE80",
    warning="#FBBF24",
    error="#F87171",
)


# ============================================================
# GENERAL PLOT SETTINGS
# ============================================================

@dataclass(frozen=True)
class PlotStyle:
    """Theme-independent graphical settings."""

    # Figure dimensions

    height: int = 600

    margin_left: int = 60
    margin_right: int = 30
    margin_top: int = 60
    margin_bottom: int = 100

    # Typography

    font_family: str = "Arial, sans-serif"

    font_size: int = 13
    title_size: int = 20
    axis_title_size: int = 15
    tick_size: int = 12
    legend_size: int = 12

    # Grid and axes

    grid_width: float = 0.7
    axis_width: float = 1.3

    show_grid: bool = True
    equal_aspect_ratio: bool = True

    # Constraints

    constraint_width: float = 2.0

    constraint_dashes: tuple[str, ...] = (
        "solid",
        "dash",
        "dot",
        "dashdot",
    )

    # Feasible region

    feasible_opacity: float = 0.15
    feasible_boundary_width: float = 1.5

    # Feasible vertices

    vertex_size: int = 8
    vertex_symbol: str = "circle"

    selected_vertex_size: int = 12
    selected_vertex_symbol: str = "circle"

    # Optimal solution

    optimal_vertex_size: int = 14
    optimal_vertex_symbol: str = "star"

    # Objective function

    objective_width: float = 2.5
    objective_dash: str = "dash"

    # Simplex path

    simplex_path_width: float = 3.0
    simplex_path_dash: str = "solid"

    simplex_current_size: int = 13
    simplex_current_symbol: str = "diamond"

    simplex_visited_size: int = 8

    # Marker outlines

    marker_outline_width: float = 1.5

    # Tableau settings

    tableau_font_size: int = 14
    tableau_cell_padding: int = 10

    def __post_init__(self):

        if (
            not isfinite(self.feasible_opacity)
            or not 0 <= self.feasible_opacity <= 1
        ):
            raise ValueError(
                "Feasible region opacity must be "
                "between zero and one."
            )

        positive_values = (
            self.height,
            self.font_size,
            self.title_size,
            self.axis_title_size,
            self.tick_size,
            self.legend_size,
            self.grid_width,
            self.axis_width,
            self.constraint_width,
            self.feasible_boundary_width,
            self.vertex_size,
            self.selected_vertex_size,
            self.optimal_vertex_size,
            self.objective_width,
            self.simplex_path_width,
            self.simplex_current_size,
            self.simplex_visited_size,
            self.tableau_font_size,
        )

        if any(
            not isfinite(value) or value <= 0
            for value in positive_values
        ):
            raise ValueError(
                "Plot dimensions, widths and sizes "
                "must be finite and positive."
            )

        non_negative_values = (
            self.margin_left,
            self.margin_right,
            self.margin_top,
            self.margin_bottom,
            self.marker_outline_width,
            self.tableau_cell_padding,
        )

        if any(
            not isfinite(value) or value < 0
            for value in non_negative_values
        ):
            raise ValueError(
                "Margins, padding and marker outlines "
                "must be finite and non-negative."
            )

        if not self.constraint_dashes:
            raise ValueError(
                "At least one constraint line style "
                "is required."
            )

        valid_dashes = {
            "solid",
            "dot",
            "dash",
            "longdash",
            "dashdot",
            "longdashdot",
        }

        dash_styles = (
            *self.constraint_dashes,
            self.objective_dash,
            self.simplex_path_dash,
        )

        if any(
            dash not in valid_dashes
            for dash in dash_styles
        ):
            raise ValueError(
                "Unknown line dash style."
            )


# ============================================================
# COMBINED VISUALISATION STYLE
# ============================================================

@dataclass(frozen=True)
class VisualizationStyle:
    """Complete visual configuration."""

    theme: Theme
    colors: ColorPalette
    plot: PlotStyle = PlotStyle()


LIGHT_STYLE = VisualizationStyle(
    theme="light",
    colors=LIGHT_PALETTE,
)

DARK_STYLE = VisualizationStyle(
    theme="dark",
    colors=DARK_PALETTE,
)

DEFAULT_STYLE = LIGHT_STYLE


def get_style(
    theme: Theme = "light",
) -> VisualizationStyle:
    """Return the visual configuration for a theme."""

    if theme == "light":
        return LIGHT_STYLE

    if theme == "dark":
        return DARK_STYLE

    raise ValueError(f"Unknown theme: {theme}")


# ============================================================
# COLOUR UTILITIES
# ============================================================

def hex_to_rgb(
    color: str,
) -> tuple[int, int, int]:
    """Convert a six-digit hexadecimal colour to RGB."""

    color = color.removeprefix("#")

    if len(color) != 6:
        raise ValueError(
            "Expected a six-digit hexadecimal colour."
        )

    try:

        return (
            int(color[0:2], 16),
            int(color[2:4], 16),
            int(color[4:6], 16),
        )

    except ValueError as error:

        raise ValueError(
            "Invalid hexadecimal colour."
        ) from error


def hex_to_rgba(
    color: str,
    opacity: float = 1.0,
) -> str:
    """Convert a hexadecimal colour to a CSS RGBA string."""

    if not isfinite(opacity) or not 0 <= opacity <= 1:

        raise ValueError(
            "Opacity must be between zero and one."
        )

    red, green, blue = hex_to_rgb(color)

    return f"rgba({red}, {green}, {blue}, {opacity})"


# ============================================================
# CONSTRAINT STYLING
# ============================================================

def get_constraint_color(
    index: int,
    style: VisualizationStyle = DEFAULT_STYLE,
) -> str:
    """Return a constraint colour using a cyclic palette."""

    if index < 0:
        raise ValueError(
            "Constraint index must be non-negative."
        )

    colors = style.colors.constraints

    return colors[index % len(colors)]


def get_constraint_dash(
    index: int,
    style: VisualizationStyle = DEFAULT_STYLE,
) -> str:
    """Return a constraint line style.

    Use solid lines for the first colour cycle.
    Change line styles when colours are reused.
    """

    if index < 0:
        raise ValueError(
            "Constraint index must be non-negative."
        )

    n_colors = len(style.colors.constraints)

    dashes = style.plot.constraint_dashes

    cycle = index // n_colors

    return dashes[cycle % len(dashes)]


def get_constraint_line_style(
    index: int,
    style: VisualizationStyle = DEFAULT_STYLE,
) -> dict:
    """Return Plotly-compatible constraint line settings."""

    return {
        "color": get_constraint_color(index, style),
        "width": style.plot.constraint_width,
        "dash": get_constraint_dash(index, style),
    }


# ============================================================
# FEASIBLE REGION STYLING
# ============================================================

def get_feasible_region_style(
    style: VisualizationStyle = DEFAULT_STYLE,
) -> dict:
    """Return Plotly-compatible feasible region settings."""

    return {
        "fill": "toself",

        "fillcolor": hex_to_rgba(
            style.colors.feasible_region,
            style.plot.feasible_opacity,
        ),

        "line": {
            "color": style.colors.feasible_boundary,
            "width": style.plot.feasible_boundary_width,
        },
    }


# ============================================================
# VERTEX STYLING
# ============================================================

def get_vertex_marker_style(
    style: VisualizationStyle = DEFAULT_STYLE,
    selected: bool = False,
    optimal: bool = False,
) -> dict:
    """Return marker settings for a feasible vertex.

    Optimal styling takes precedence over selection.
    """

    if optimal:

        color = style.colors.optimal_vertex
        size = style.plot.optimal_vertex_size
        symbol = style.plot.optimal_vertex_symbol

    elif selected:

        color = style.colors.selected_vertex
        size = style.plot.selected_vertex_size
        symbol = style.plot.selected_vertex_symbol

    else:

        color = style.colors.vertex
        size = style.plot.vertex_size
        symbol = style.plot.vertex_symbol

    return {
        "color": color,
        "size": size,
        "symbol": symbol,

        "line": {
            "color": style.colors.background,
            "width": style.plot.marker_outline_width,
        },
    }


# ============================================================
# OBJECTIVE FUNCTION STYLING
# ============================================================

def get_objective_line_style(
    style: VisualizationStyle = DEFAULT_STYLE,
) -> dict:
    """Return Plotly-compatible objective line settings."""

    return {
        "color": style.colors.objective,
        "width": style.plot.objective_width,
        "dash": style.plot.objective_dash,
    }


# ============================================================
# SIMPLEX PATH STYLING
# ============================================================

def get_simplex_path_style(
    style: VisualizationStyle = DEFAULT_STYLE,
) -> dict:
    """Return Plotly-compatible simplex path settings."""

    return {
        "color": style.colors.simplex_path,
        "width": style.plot.simplex_path_width,
        "dash": style.plot.simplex_path_dash,
    }


def get_simplex_marker_style(
    style: VisualizationStyle = DEFAULT_STYLE,
    current: bool = False,
    optimal: bool = False,
) -> dict:
    """Return marker settings for a simplex iteration."""

    if optimal:

        return get_vertex_marker_style(
            style,
            optimal=True,
        )

    if current:

        color = style.colors.simplex_current
        size = style.plot.simplex_current_size
        symbol = style.plot.simplex_current_symbol

    else:

        color = style.colors.simplex_visited
        size = style.plot.simplex_visited_size
        symbol = style.plot.vertex_symbol

    return {
        "color": color,
        "size": size,
        "symbol": symbol,

        "line": {
            "color": style.colors.background,
            "width": style.plot.marker_outline_width,
        },
    }


# ============================================================
# TABLEAU CELL STYLING
# ============================================================

def get_tableau_cell_style(
    row: int,
    column: int,
    pivot_row: int | None = None,
    pivot_column: int | None = None,
    style: VisualizationStyle = DEFAULT_STYLE,
    header: bool = False,
) -> dict[str, str]:
    """Return CSS-compatible styles for a tableau cell.

    Row and column indices are zero-based.

    Highlighting priority:
        1. Pivot element
        2. Pivot row
        3. Pivot column
        4. Header
        5. Alternating row background
    """

    if row < 0 or column < 0:
        raise ValueError(
            "Tableau indices must be non-negative."
        )

    if (
        pivot_row is not None
        and pivot_row < 0
    ):
        raise ValueError(
            "Pivot row must be non-negative."
        )

    if (
        pivot_column is not None
        and pivot_column < 0
    ):
        raise ValueError(
            "Pivot column must be non-negative."
        )

    colors = style.colors

    background = (
        colors.tableau_alternate
        if row % 2
        else colors.background
    )

    foreground = colors.foreground

    weight = "normal"

    if header:

        background = colors.tableau_header
        weight = "bold"

    elif row == pivot_row and column == pivot_column:

        background = colors.pivot_element
        foreground = colors.pivot_text
        weight = "bold"

    elif row == pivot_row:

        background = colors.pivot_row

    elif column == pivot_column:

        background = colors.pivot_column

    return {
        "background-color": background,
        "color": foreground,
        "font-weight": weight,
        "font-family": style.plot.font_family,
        "font-size": f"{style.plot.tableau_font_size}px",
        "text-align": "center",
        "padding": f"{style.plot.tableau_cell_padding}px",
        "border": f"1px solid {colors.tableau_border}",
    }


# ============================================================
# PLOTLY AXIS CONFIGURATION
# ============================================================

def get_axis_style(
    title: str,
    style: VisualizationStyle = DEFAULT_STYLE,
) -> dict:
    """Return Plotly-compatible axis settings."""

    return {
        "title": {
            "text": title,

            "font": {
                "size": style.plot.axis_title_size,
                "color": style.colors.foreground,
            },
        },

        "tickfont": {
            "size": style.plot.tick_size,
            "color": style.colors.foreground,
        },

        "showgrid": style.plot.show_grid,
        "gridcolor": style.colors.grid,
        "gridwidth": style.plot.grid_width,

        "showline": True,
        "linecolor": style.colors.axis,
        "linewidth": style.plot.axis_width,

        "zeroline": True,
        "zerolinecolor": style.colors.axis,
        "zerolinewidth": style.plot.axis_width,

        "ticks": "outside",
        "tickcolor": style.colors.axis,

        "automargin": True,
    }


# ============================================================
# PLOTLY LAYOUT CONFIGURATION
# ============================================================

def get_plot_layout(
    title: str = "",
    x_title: str = "x₁",
    y_title: str = "x₂",
    style: VisualizationStyle = DEFAULT_STYLE,
) -> dict:
    """Return a complete Plotly-compatible layout."""

    xaxis = get_axis_style(
        x_title,
        style,
    )

    yaxis = get_axis_style(
        y_title,
        style,
    )

    # Preserve geometrical proportions.

    if style.plot.equal_aspect_ratio:

        xaxis["constrain"] = "domain"

        yaxis["scaleanchor"] = "x"
        yaxis["scaleratio"] = 1
        yaxis["constrain"] = "domain"

    return {
        "template": (
            "plotly_dark"
            if style.theme == "dark"
            else "plotly_white"
        ),

        "height": style.plot.height,

        "autosize": True,

        "paper_bgcolor": style.colors.background,
        "plot_bgcolor": style.colors.background,

        "title": {
            "text": title,
            "x": 0.5,
            "xanchor": "center",

            "font": {
                "size": style.plot.title_size,
                "color": style.colors.foreground,
            },
        },

        "font": {
            "family": style.plot.font_family,
            "size": style.plot.font_size,
            "color": style.colors.foreground,
        },

        "margin": {
            "l": style.plot.margin_left,
            "r": style.plot.margin_right,
            "t": style.plot.margin_top,
            "b": style.plot.margin_bottom,
        },

        "xaxis": xaxis,
        "yaxis": yaxis,

        "showlegend": True,

        "legend": {
            "orientation": "h",

            "x": 0,
            "xanchor": "left",

            "y": -0.15,
            "yanchor": "top",

            "font": {
                "size": style.plot.legend_size,
                "color": style.colors.foreground,
            },

            "bgcolor": hex_to_rgba(
                style.colors.background,
                0.8,
            ),
        },

        "hovermode": "closest",

        "hoverlabel": {
            "bgcolor": style.colors.background,
            "bordercolor": style.colors.axis,

            "font": {
                "family": style.plot.font_family,
                "size": style.plot.font_size,
                "color": style.colors.foreground,
            },
        },

        "dragmode": "pan",
    }


# ============================================================
# PLOTLY INTERACTION CONFIGURATION
# ============================================================

def get_plot_config(
    interactive: bool = True,
) -> dict:
    """Return Plotly interaction and export settings."""

    return {
        "responsive": True,

        "displaylogo": False,

        "displayModeBar": interactive,

        "scrollZoom": interactive,

        "staticPlot": not interactive,

        "modeBarButtonsToRemove": [
            "lasso2d",
            "select2d",
        ],

        "toImageButtonOptions": {
            "format": "png",
            "filename": "linear_programming",
            "scale": 2,
        },
    }
