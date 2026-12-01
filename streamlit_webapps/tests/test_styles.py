
"""
tests/test_styles.py

Unit tests for reusable visualisation styles.
"""

from dataclasses import replace

import pytest

from visualization.styles import (
    LIGHT_STYLE,
    DARK_STYLE,
    DEFAULT_STYLE,
    PlotStyle,
    get_style,
    hex_to_rgb,
    hex_to_rgba,
    get_constraint_color,
    get_constraint_dash,
    get_constraint_line_style,
    get_feasible_region_style,
    get_vertex_marker_style,
    get_objective_line_style,
    get_simplex_path_style,
    get_simplex_marker_style,
    get_tableau_cell_style,
    get_axis_style,
    get_plot_layout,
    get_plot_config,
)


# ============================================================
# THEMES
# ============================================================

@pytest.mark.parametrize(
    "theme, expected",
    [
        ("light", LIGHT_STYLE),
        ("dark", DARK_STYLE),
    ],
)
def test_get_style(theme, expected):

    assert get_style(theme) == expected


def test_default_style():

    assert DEFAULT_STYLE == LIGHT_STYLE


def test_invalid_theme():

    with pytest.raises(ValueError):

        get_style("invalid")


# ============================================================
# COLOUR UTILITIES
# ============================================================

@pytest.mark.parametrize(
    "color, expected",
    [
        ("#FFFFFF", (255, 255, 255)),
        ("#000000", (0, 0, 0)),
        ("#2563EB", (37, 99, 235)),
        ("16A34A", (22, 163, 74)),
    ],
)
def test_hex_to_rgb(color, expected):

    assert hex_to_rgb(color) == expected


@pytest.mark.parametrize(
    "color",
    [
        "#FFF",
        "#GGGGGG",
        "#1234567",
        "",
    ],
)
def test_invalid_hex_color(color):

    with pytest.raises(ValueError):

        hex_to_rgb(color)


def test_hex_to_rgba():

    assert hex_to_rgba(
        "#16A34A",
        0.15,
    ) == "rgba(22, 163, 74, 0.15)"


@pytest.mark.parametrize(
    "opacity",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_opacity(opacity):

    with pytest.raises(ValueError):

        hex_to_rgba("#FFFFFF", opacity)


# ============================================================
# CONSTRAINT STYLES
# ============================================================

@pytest.mark.parametrize(
    "index, expected",
    [
        (0, "#2563EB"),
        (1, "#9333EA"),
        (2, "#0D9488"),
        (8, "#2563EB"),
        (9, "#9333EA"),
    ],
)
def test_constraint_color(index, expected):

    assert get_constraint_color(index) == expected


@pytest.mark.parametrize(
    "index, expected",
    [
        (0, "solid"),
        (7, "solid"),
        (8, "dash"),
        (16, "dot"),
        (24, "dashdot"),
        (32, "solid"),
    ],
)
def test_constraint_dash(index, expected):

    assert get_constraint_dash(index) == expected


@pytest.mark.parametrize(
    "function",
    [
        get_constraint_color,
        get_constraint_dash,
    ],
)
def test_negative_constraint_index(function):

    with pytest.raises(ValueError):

        function(-1)


def test_constraint_line_style():

    line = get_constraint_line_style(0)

    assert line == {
        "color": "#2563EB",
        "width": 2.0,
        "dash": "solid",
    }


# ============================================================
# FEASIBLE REGION
# ============================================================

def test_feasible_region_style():

    region = get_feasible_region_style()

    assert region["fill"] == "toself"

    assert region["fillcolor"] == (
        "rgba(22, 163, 74, 0.15)"
    )

    assert region["line"]["color"] == "#15803D"


# ============================================================
# VERTEX MARKERS
# ============================================================

def test_regular_vertex():

    marker = get_vertex_marker_style()

    assert marker["symbol"] == "circle"
    assert marker["size"] == 8
    assert marker["color"] == "#64748B"


def test_selected_vertex():

    marker = get_vertex_marker_style(
        selected=True,
    )

    assert marker["size"] == 12
    assert marker["color"] == "#2563EB"


def test_optimal_vertex():

    marker = get_vertex_marker_style(
        optimal=True,
    )

    assert marker["symbol"] == "star"
    assert marker["size"] == 14
    assert marker["color"] == "#DC2626"


def test_optimal_vertex_priority():

    marker = get_vertex_marker_style(
        selected=True,
        optimal=True,
    )

    assert marker == get_vertex_marker_style(
        optimal=True,
    )


# ============================================================
# OBJECTIVE FUNCTION
# ============================================================

def test_objective_line():

    line = get_objective_line_style()

    assert line["color"] == "#DC2626"
    assert line["width"] == 2.5
    assert line["dash"] == "dash"


# ============================================================
# SIMPLEX STYLES
# ============================================================

def test_simplex_path():

    line = get_simplex_path_style()

    assert line["color"] == "#D97706"
    assert line["width"] == 3.0


def test_current_simplex_marker():

    marker = get_simplex_marker_style(
        current=True,
    )

    assert marker["symbol"] == "diamond"
    assert marker["size"] == 13


def test_visited_simplex_marker():

    marker = get_simplex_marker_style()

    assert marker["color"] == "#94A3B8"


def test_optimal_simplex_marker():

    marker = get_simplex_marker_style(
        current=True,
        optimal=True,
    )

    assert marker["symbol"] == "star"


# ============================================================
# TABLEAU STYLES
# ============================================================

@pytest.mark.parametrize(
    "row, column, expected",
    [
        (0, 0, "#FFFFFF"),
        (3, 0, "#F8FAFC"),
        (1, 0, "#DBEAFE"),
        (0, 2, "#FEF3C7"),
        (1, 2, "#F59E0B"),
    ],
)
def test_tableau_cell(row, column, expected):

    cell = get_tableau_cell_style(
        row=row,
        column=column,
        pivot_row=1,
        pivot_column=2,
    )

    assert cell["background-color"] == expected


def test_pivot_element_bold():

    cell = get_tableau_cell_style(
        row=1,
        column=2,
        pivot_row=1,
        pivot_column=2,
    )

    assert cell["font-weight"] == "bold"


def test_tableau_header():

    cell = get_tableau_cell_style(
        row=0,
        column=0,
        header=True,
    )

    assert cell["background-color"] == "#E2E8F0"
    assert cell["font-weight"] == "bold"


def test_dark_tableau():

    cell = get_tableau_cell_style(
        row=1,
        column=2,
        pivot_row=1,
        pivot_column=2,
        style=DARK_STYLE,
    )

    assert cell["background-color"] == "#F59E0B"
    assert cell["color"] == "#111827"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"row": -1, "column": 0},
        {"row": 0, "column": -1},
        {"row": 0, "column": 0, "pivot_row": -1},
        {"row": 0, "column": 0, "pivot_column": -1},
    ],
)
def test_invalid_tableau_indices(kwargs):

    with pytest.raises(ValueError):

        get_tableau_cell_style(**kwargs)


# ============================================================
# AXIS STYLING
# ============================================================

def test_axis_style():

    axis = get_axis_style("x1")

    assert axis["title"]["text"] == "x1"
    assert axis["showgrid"]
    assert axis["showline"]


# ============================================================
# PLOT LAYOUT
# ============================================================

@pytest.mark.parametrize(
    "style, template",
    [
        (LIGHT_STYLE, "plotly_white"),
        (DARK_STYLE, "plotly_dark"),
    ],
)
def test_plot_layout_theme(style, template):

    layout = get_plot_layout(style=style)

    assert layout["template"] == template

    assert layout["plot_bgcolor"] == (
        style.colors.background
    )


def test_plot_layout_title():

    layout = get_plot_layout(
        title="Graphical method",
    )

    assert layout["title"]["text"] == (
        "Graphical method"
    )


def test_equal_aspect_ratio():

    layout = get_plot_layout()

    assert layout["yaxis"]["scaleanchor"] == "x"
    assert layout["yaxis"]["scaleratio"] == 1


def test_disable_equal_aspect_ratio():

    style = replace(
        LIGHT_STYLE,
        plot=replace(
            LIGHT_STYLE.plot,
            equal_aspect_ratio=False,
        ),
    )

    layout = get_plot_layout(style=style)

    assert "scaleanchor" not in layout["yaxis"]


def test_layout_independence():

    first = get_plot_layout()
    second = get_plot_layout()

    first["xaxis"]["showgrid"] = False

    assert second["xaxis"]["showgrid"] is True


# ============================================================
# PLOT INTERACTION
# ============================================================

@pytest.mark.parametrize(
    "interactive",
    [True, False],
)
def test_plot_config(interactive):

    config = get_plot_config(
        interactive=interactive,
    )

    assert config["staticPlot"] == (not interactive)

    assert config["scrollZoom"] == interactive

    assert config["displayModeBar"] == interactive

    assert config["displaylogo"] is False


# ============================================================
# CUSTOM STYLES
# ============================================================

def test_custom_style():

    custom = replace(
        LIGHT_STYLE,
        plot=replace(
            LIGHT_STYLE.plot,
            height=800,
            vertex_size=10,
        ),
    )

    assert custom.plot.height == 800
    assert custom.plot.vertex_size == 10

    assert LIGHT_STYLE.plot.height == 600
    assert LIGHT_STYLE.plot.vertex_size == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"height": 0},
        {"height": -100},
        {"font_size": 0},
        {"constraint_width": -1},
        {"feasible_opacity": -0.1},
        {"feasible_opacity": 1.1},
        {"feasible_opacity": float("nan")},
        {"constraint_dashes": ()},
        {"constraint_dashes": ("invalid",)},
        {"margin_left": -1},
    ],
)
def test_invalid_plot_style(kwargs):

    with pytest.raises(ValueError):

        PlotStyle(**kwargs)
