
"""
tests/test_plot_theme.py

Tests for professional Plotly themes.
"""

from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest
import plotly.graph_objects as go

from visualization import plot_theme as pt


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def figure():

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[0, 2, 4],
            y=[0, 6, 3],
            mode="lines+markers",
            name="Example trace",
            customdata=[0, 36, 27],
            hovertemplate=(
                "Objective: %{customdata}"
            ),
        )
    )

    fig.update_layout(
        title="Linear programming",
        xaxis={
            "range": [0, 8],
            "title": "x1",
        },
        yaxis={
            "range": [0, 10],
            "title": "x2",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
    )

    return fig


# ============================================================
# PALETTES
# ============================================================

def test_light_palette():

    palette = pt.get_plot_palette(
        "light"
    )

    assert (
        palette
        == pt.LIGHT_PLOT_PALETTE
    )


def test_dark_palette():

    palette = pt.get_plot_palette(
        "dark"
    )

    assert (
        palette
        == pt.DARK_PLOT_PALETTE
    )


def test_unknown_theme():

    with pytest.raises(ValueError):

        pt.get_plot_palette(
            "unknown"
        )


def test_palette_is_immutable():

    with pytest.raises(
        FrozenInstanceError
    ):

        pt.LIGHT_PLOT_PALETTE.text = (
            "#FFFFFF"
        )


@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
def test_constraint_colours_are_unique(theme):

    palette = pt.get_plot_palette(
        theme
    )

    assert len(
        palette.constraints
    ) == len(
        set(palette.constraints)
    )


def test_theme_backgrounds_differ():

    assert (
        pt.LIGHT_PLOT_PALETTE.plot_background
        !=
        pt.DARK_PLOT_PALETTE.plot_background
    )


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_options():

    options = pt.PlotThemeOptions()

    assert options.show_grid

    assert options.horizontal_legend

    assert options.font_size > 0


@pytest.mark.parametrize(
    "field",
    [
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
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        True,
    ],
)
def test_invalid_positive_option(
    field,
    value,
):

    with pytest.raises(ValueError):

        pt.PlotThemeOptions(
            **{field: value}
        )


def test_empty_font_family():

    with pytest.raises(ValueError):

        pt.PlotThemeOptions(
            font_family=""
        )


# ============================================================
# CONSTRAINT STYLING
# ============================================================

@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
@pytest.mark.parametrize(
    "index",
    range(20),
)
def test_constraint_colour_cycle(
    theme,
    index,
):

    palette = pt.get_plot_palette(
        theme
    )

    colour = pt.get_constraint_colour(
        index,
        palette,
    )

    assert colour in palette.constraints

    assert colour == palette.constraints[
        index % len(palette.constraints)
    ]


@pytest.mark.parametrize(
    "index",
    [-1, 1.5, True, "1"],
)
def test_invalid_constraint_index(index):

    with pytest.raises(ValueError):

        pt.get_constraint_colour(
            index
        )

    with pytest.raises(ValueError):

        pt.get_constraint_dash(
            index
        )


def test_constraint_dash_cycle():

    assert (
        pt.get_constraint_dash(0)
        == "solid"
    )

    assert (
        pt.get_constraint_dash(1)
        == "dash"
    )

    assert (
        pt.get_constraint_dash(
            len(pt.CONSTRAINT_DASH_STYLES)
        )
        == "solid"
    )


def test_custom_constraint_width():

    options = pt.PlotThemeOptions(
        constraint_width=4.0
    )

    style = pt.build_constraint_style(
        0,
        options=options,
    )

    assert style["width"] == 4.0


# ============================================================
# TRACE STYLING
# ============================================================

TRACE_ROLES = (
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
)


@pytest.mark.parametrize(
    "role",
    TRACE_ROLES,
)
@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
def test_trace_styling_preserves_data(
    role,
    theme,
):

    trace = go.Scatter(
        x=[0, 2],
        y=[0, 6],
        name="Original name",
        mode="lines+markers",
        text=["Start", "End"],
        customdata=[0, 36],
        hovertemplate="%{customdata}",
        visible="legendonly",
        showlegend=False,
    )

    before = deepcopy(
        trace.to_plotly_json()
    )

    pt.style_trace(
        trace,
        role,
        pt.get_plot_palette(theme),
    )

    after = trace.to_plotly_json()

    preserved_fields = (
        "x",
        "y",
        "name",
        "mode",
        "text",
        "customdata",
        "hovertemplate",
        "visible",
        "showlegend",
    )

    for field in preserved_fields:

        assert after[field] == before[field]


def test_optimal_marker():

    trace = go.Scatter()

    pt.style_trace(
        trace,
        "optimal",
    )

    assert (
        trace.marker.color
        == pt.LIGHT_PLOT_PALETTE.optimal
    )

    assert trace.marker.symbol == "star"


def test_objective_line():

    trace = go.Scatter()

    pt.style_trace(
        trace,
        "objective",
    )

    assert (
        trace.line.color
        == pt.LIGHT_PLOT_PALETTE.objective
    )

    assert trace.line.dash == "dash"


def test_feasible_region():

    trace = go.Scatter(
        fill="toself"
    )

    pt.style_trace(
        trace,
        "feasible_region",
    )

    assert (
        trace.fillcolor
        == pt.LIGHT_PLOT_PALETTE.feasible_fill
    )

    assert trace.fill == "toself"


def test_simplex_path():

    trace = go.Scatter()

    pt.style_trace(
        trace,
        "simplex_path",
    )

    assert (
        trace.line.color
        == pt.LIGHT_PLOT_PALETTE.simplex_path
    )


def test_unknown_trace_role():

    with pytest.raises(ValueError):

        pt.style_trace(
            go.Scatter(),
            "unknown",
        )


# ============================================================
# FIGURE LAYOUT
# ============================================================

@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
def test_apply_plot_theme(
    figure,
    theme,
):

    palette = pt.get_plot_palette(
        theme
    )

    result = pt.apply_plot_theme(
        figure,
        theme,
    )

    assert result is figure

    assert (
        figure.layout.paper_bgcolor
        == palette.paper_background
    )

    assert (
        figure.layout.plot_bgcolor
        == palette.plot_background
    )

    assert (
        figure.layout.font.color
        == palette.text
    )


@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
def test_theme_preserves_mathematical_traces(
    figure,
    theme,
):

    before = deepcopy(
        [
            trace.to_plotly_json()
            for trace in figure.data
        ]
    )

    pt.apply_plot_theme(
        figure,
        theme,
    )

    after = [
        trace.to_plotly_json()
        for trace in figure.data
    ]

    assert after == before


def test_theme_preserves_axis_ranges(figure):

    pt.apply_plot_theme(
        figure
    )

    assert figure.layout.xaxis.range == (
        0, 8
    )

    assert figure.layout.yaxis.range == (
        0, 10
    )


def test_theme_preserves_aspect_ratio(figure):

    pt.apply_plot_theme(
        figure
    )

    assert (
        figure.layout.yaxis.scaleanchor
        == "x"
    )

    assert (
        figure.layout.yaxis.scaleratio
        == 1
    )


def test_theme_preserves_titles(figure):

    pt.apply_plot_theme(
        figure
    )

    assert (
        figure.layout.title.text
        == "Linear programming"
    )

    assert (
        figure.layout.xaxis.title.text
        == "x1"
    )

    assert (
        figure.layout.yaxis.title.text
        == "x2"
    )


def test_horizontal_legend(figure):

    pt.apply_plot_theme(
        figure
    )

    assert (
        figure.layout.legend.orientation
        == "h"
    )


def test_vertical_legend(figure):

    options = pt.PlotThemeOptions(
        horizontal_legend=False
    )

    pt.apply_plot_theme(
        figure,
        options=options,
    )

    assert (
        figure.layout.legend.orientation
        == "v"
    )


def test_hidden_grid(figure):

    options = pt.PlotThemeOptions(
        show_grid=False
    )

    pt.apply_plot_theme(
        figure,
        options=options,
    )

    assert not figure.layout.xaxis.showgrid

    assert not figure.layout.yaxis.showgrid


def test_custom_font_size(figure):

    options = pt.PlotThemeOptions(
        font_size=16
    )

    pt.apply_plot_theme(
        figure,
        options=options,
    )

    assert figure.layout.font.size == 16


def test_theme_switching(figure):

    pt.apply_plot_theme(
        figure,
        "light",
    )

    pt.apply_plot_theme(
        figure,
        "dark",
    )

    assert (
        figure.layout.paper_bgcolor
        == pt.DARK_PLOT_PALETTE.paper_background
    )

    pt.apply_plot_theme(
        figure,
        "light",
    )

    assert (
        figure.layout.paper_bgcolor
        == pt.LIGHT_PLOT_PALETTE.paper_background
    )
