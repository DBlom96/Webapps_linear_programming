
"""
tests/test_lp_plot.py

Unit tests for reusable LP Plotly visualisations.
"""

from dataclasses import replace

import plotly.graph_objects as go
import pytest

from core.models import (
    LPProblem,
    SolutionStatus,
)

from core.solver import solve_graphical

from examples.lp_problems import (
    get_problem,
    get_problem_ids,
)

from visualization.formatting import FRACTION_FORMAT

from visualization.styles import DARK_STYLE

from visualization.lp_plot import (
    PlotOptions,
    DEFAULT_PLOT_OPTIONS,
    validate_plot_bounds,
    add_feasible_region,
    add_objective_line,
    add_objective_direction,
    create_lp_figure,
)

from visualization.plot_theme import DARK_PLOT_PALETTE


# ============================================================
# TEST HELPERS
# ============================================================

def get_trace(fig, name):

    return next(
        (
            trace
            for trace in fig.data
            if trace.name == name
        ),
        None,
    )


def get_objective_trace(fig):

    return next(
        (
            trace
            for trace in fig.data
            if trace.name.startswith("Objective:")
        ),
        None,
    )


# ============================================================
# BASIC FIGURE CREATION
# ============================================================

def test_create_figure():

    problem = get_problem("basic_max")

    fig = create_lp_figure(problem)

    assert isinstance(fig, go.Figure)


def test_figure_title():

    problem = get_problem("basic_max")

    fig = create_lp_figure(problem)

    assert fig.layout.title.text == problem.name


def test_custom_title():

    problem = get_problem("basic_max")

    fig = create_lp_figure(
        problem,
        options=PlotOptions(
            title="Custom title",
        ),
    )

    assert fig.layout.title.text == "Custom title"


def test_axis_titles():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    assert fig.layout.xaxis.title.text == "x₁"
    assert fig.layout.yaxis.title.text == "x₂"


def test_custom_variable_names():

    problem = replace(
        get_problem("basic_max"),
        variable_names=("a", "b"),
    )

    fig = create_lp_figure(problem)

    assert fig.layout.xaxis.title.text == "a"
    assert fig.layout.yaxis.title.text == "b"


# ============================================================
# EXAMPLE PROBLEMS
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    get_problem_ids(),
)
def test_all_example_problems(problem_id):

    problem = get_problem(problem_id)

    fig = create_lp_figure(problem)

    assert isinstance(fig, go.Figure)


# ============================================================
# CONSTRAINT TRACES
# ============================================================

def test_constraint_traces():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    assert get_trace(
        fig,
        "C1: x₁ ≤ 4",
    ) is not None

    assert get_trace(
        fig,
        "C2: 2x₂ ≤ 12",
    ) is not None

    assert get_trace(
        fig,
        "C3: 3x₁ + 2x₂ ≤ 18",
    ) is not None


def test_vertical_constraint():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_trace(
        fig,
        "C1: x₁ ≤ 4",
    )

    assert all(
        x == pytest.approx(4)
        for x in trace.x
    )


def test_horizontal_constraint():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_trace(
        fig,
        "C2: 2x₂ ≤ 12",
    )

    assert all(
        y == pytest.approx(6)
        for y in trace.y
    )


# ============================================================
# FEASIBLE REGION
# ============================================================

def test_feasible_region():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_trace(
        fig,
        "Feasible region",
    )

    assert trace is not None
    assert trace.fill == "toself"

    # The polygon must be closed.

    assert trace.x[0] == trace.x[-1]
    assert trace.y[0] == trace.y[-1]


@pytest.mark.parametrize(
    "region, expected_mode",
    [
        ([(1, 2)], "markers"),
        ([(1, 2), (3, 4)], "lines"),
        ([(0, 0), (2, 0), (0, 2)], "lines"),
    ],
)
def test_region_dimensions(
    region,
    expected_mode,
):

    fig = go.Figure()

    add_feasible_region(
        fig,
        region,
    )

    assert len(fig.data) == 1
    assert fig.data[0].mode == expected_mode


def test_empty_region():

    fig = go.Figure()

    add_feasible_region(fig, [])

    assert len(fig.data) == 0


# ============================================================
# FEASIBLE VERTICES
# ============================================================

def test_feasible_vertices():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_trace(
        fig,
        "Feasible vertices",
    )

    points = {
        (round(x, 8), round(y, 8))
        for x, y in zip(trace.x, trace.y)
    }

    assert points == {
        (0, 0),
        (4, 0),
        (4, 3),
        (2, 6),
        (0, 6),
    }


def test_vertex_labels():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            show_vertex_labels=True,
        ),
    )

    trace = get_trace(
        fig,
        "Feasible vertices",
    )

    assert trace.mode == "markers+text"
    assert "(2, 6)" in trace.text


def test_vertex_hover_text():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_trace(
        fig,
        "Feasible vertices",
    )

    assert any(
        "Point: (4, 3)<br>Z = 27" == text
        for text in trace.customdata
    )


# ============================================================
# OBJECTIVE LINE
# ============================================================

def test_optimal_objective_line():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_objective_trace(fig)

    assert trace is not None

    for x, y in zip(trace.x, trace.y):

        assert 3 * x + 5 * y == pytest.approx(36)


def test_custom_objective_value():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            objective_value=24,
        ),
    )

    trace = get_objective_trace(fig)

    assert trace.name == "Objective: Z = 24"

    for x, y in zip(trace.x, trace.y):

        assert 3 * x + 5 * y == pytest.approx(24)


def test_zero_objective_value():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            objective_value=0,

            bounds=(-1, 8, -1, 8),
        ),
    )

    trace = get_objective_trace(fig)

    assert trace is not None
    assert trace.name == "Objective: Z = 0"


def test_constant_objective():

    problem = replace(
        get_problem("basic_max"),
        objective=(0, 0),
    )

    fig = go.Figure()

    add_objective_line(
        fig,
        problem,
        objective_value=0,
        bounds=(0, 8, 0, 8),
    )

    assert len(fig.data) == 0


# ============================================================
# OPTIMAL SOLUTION
# ============================================================

def test_optimal_solution():

    fig = create_lp_figure(
        get_problem("basic_max")
    )

    trace = get_trace(
        fig,
        "Optimal solution",
    )

    assert trace is not None

    assert trace.x[0] == pytest.approx(2)
    assert trace.y[0] == pytest.approx(6)

    assert trace.marker.symbol == "star"

    assert "Z = 36" in trace.text[0]


def test_precomputed_solution(monkeypatch):

    problem = get_problem("basic_max")

    solution = solve_graphical(problem)

    def unexpected_solver_call(*args, **kwargs):

        pytest.fail(
            "Solver should not be called again."
        )

    monkeypatch.setattr(
        "visualization.lp_plot.solve_graphical",
        unexpected_solver_call,
    )

    fig = create_lp_figure(
        problem,
        solution=solution,
    )

    assert get_trace(
        fig,
        "Optimal solution",
    ) is not None


# ============================================================
# SELECTED VERTEX
# ============================================================

def test_selected_vertex():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            selected_vertex=(4, 3),
        ),
    )

    trace = get_trace(
        fig,
        "Selected vertex",
    )

    assert trace is not None

    assert trace.x[0] == pytest.approx(4)
    assert trace.y[0] == pytest.approx(3)


def test_invalid_selected_vertex():

    with pytest.raises(ValueError):

        create_lp_figure(
            get_problem("basic_max"),

            options=PlotOptions(
                selected_vertex=(1, 1),
            ),
        )


# ============================================================
# VISIBILITY OPTIONS
# ============================================================

@pytest.mark.parametrize(
    "option, trace_name",
    [
        (
            "show_constraints",
            "C1: x₁ ≤ 4",
        ),
        (
            "show_feasible_region",
            "Feasible region",
        ),
        (
            "show_vertices",
            "Feasible vertices",
        ),
        (
            "show_optimal_solution",
            "Optimal solution",
        ),
    ],
)
def test_hide_trace(option, trace_name):

    options = replace(
        DEFAULT_PLOT_OPTIONS,
        **{option: False},
    )

    fig = create_lp_figure(
        get_problem("basic_max"),
        options=options,
    )

    assert get_trace(
        fig,
        trace_name,
    ) is None


def test_hide_objective():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            show_objective=False,
        ),
    )

    assert get_objective_trace(fig) is None


def test_hide_all_traces():

    options = PlotOptions(
        show_constraints=False,
        show_feasible_region=False,
        show_vertices=False,
        show_objective=False,
        show_optimal_solution=False,
    )

    fig = create_lp_figure(
        get_problem("basic_max"),
        options=options,
    )

    assert len(fig.data) == 0


# ============================================================
# OBJECTIVE DIRECTION
# ============================================================

@pytest.mark.parametrize(
    "sense, sign",
    [
        ("max", 1),
        ("min", -1),
    ],
)
def test_objective_direction(sense, sign):

    problem = replace(
        get_problem("basic_max"),
        sense=sense,
    )

    fig = go.Figure()

    add_objective_direction(
        fig,
        problem,
        bounds=(0, 8, 0, 8),
    )

    arrow = next(
        annotation
        for annotation in fig.layout.annotations
        if annotation.showarrow
    )

    dx = arrow.x - arrow.ax
    dy = arrow.y - arrow.ay

    assert dx * sign > 0
    assert dy * sign > 0

    assert dy / dx == pytest.approx(5 / 3)


def test_show_objective_direction():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            show_objective_direction=True,
        ),
    )

    assert any(
        annotation.showarrow
        for annotation in fig.layout.annotations
    )


def test_zero_gradient():

    problem = replace(
        get_problem("basic_max"),
        objective=(0, 0),
    )

    fig = go.Figure()

    add_objective_direction(
        fig,
        problem,
        bounds=(0, 8, 0, 8),
    )

    assert len(fig.layout.annotations) == 0


# ============================================================
# SPECIAL SOLUTION STATUSES
# ============================================================

def test_infeasible_problem():

    problem = get_problem("infeasible")

    fig = create_lp_figure(problem)

    assert get_trace(
        fig,
        "Feasible region",
    ) is None

    assert get_trace(
        fig,
        "Optimal solution",
    ) is None

    assert any(
        "No feasible solution exists" in annotation.text
        for annotation in fig.layout.annotations
    )


def test_unbounded_problem():

    problem = get_problem("unbounded")

    fig = create_lp_figure(problem)

    assert get_trace(
        fig,
        "Optimal solution",
    ) is None

    assert any(
        "unbounded" in annotation.text.lower()
        for annotation in fig.layout.annotations
    )


def test_hide_status():

    fig = create_lp_figure(
        get_problem("infeasible"),

        options=PlotOptions(
            show_status=False,
        ),
    )

    assert len(fig.layout.annotations) == 0


def test_multiple_optima():

    problem = get_problem("multiple_optima")

    solution = solve_graphical(problem)

    assert solution.status == SolutionStatus.OPTIMAL

    fig = create_lp_figure(
        problem,
        solution=solution,
    )

    trace = get_objective_trace(fig)

    for x, y in zip(trace.x, trace.y):

        assert 2 * x + 2 * y == pytest.approx(12)


# ============================================================
# THEMES AND FORMATTING
# ============================================================

def test_dark_theme():

    fig = create_lp_figure(
        get_problem("basic_max"),
        style=DARK_STYLE,
    )

    assert fig.layout.plot_bgcolor == (
        DARK_PLOT_PALETTE.plot_background
    )


def test_fraction_formatting():

    problem = LPProblem(
        objective=(1, 1),

        constraints=(),
    )

    fig = create_lp_figure(
        problem,

        options=PlotOptions(
            objective_value=1 / 3,
            bounds=(0, 2, 0, 2),
            show_status=False,
        ),

        formatting=FRACTION_FORMAT,
    )

    trace = get_objective_trace(fig)

    assert trace.name == "Objective: Z = 1/3"


# ============================================================
# PLOT BOUNDS
# ============================================================

def test_custom_bounds():

    fig = create_lp_figure(
        get_problem("basic_max"),

        options=PlotOptions(
            bounds=(-1, 10, -1, 10),
        ),
    )

    assert tuple(fig.layout.xaxis.range) == (-1, 10)
    assert tuple(fig.layout.yaxis.range) == (-1, 10)


@pytest.mark.parametrize(
    "bounds",
    [
        (0, 0, 0, 8),
        (8, 0, 0, 8),
        (0, 8, 8, 0),
        (0, 8, 0, 0),
        (0, float("inf"), 0, 8),
        (float("nan"), 8, 0, 8),
        (0, 8, 0),
    ],
)
def test_invalid_bounds(bounds):

    with pytest.raises(ValueError):

        validate_plot_bounds(bounds)


# ============================================================
# INVALID PLOT OPTIONS
# ============================================================

@pytest.mark.parametrize(
    "kwargs",
    [
        {"objective_value": float("inf")},
        {"objective_value": float("nan")},
        {"selected_vertex": (1,)},
        {"selected_vertex": (1, float("inf"))},
        {"bounds": (0, 0, 0, 8)},
    ],
)
def test_invalid_options(kwargs):

    with pytest.raises(ValueError):

        PlotOptions(**kwargs)


def test_non_2d_problem():

    problem = LPProblem(
        objective=(1, 2, 3),
        constraints=(),
    )

    with pytest.raises(ValueError):

        create_lp_figure(problem)


@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
def test_lp_figure_uses_professional_theme(theme):

    from examples.lp_problems import (
        get_default_problem,
    )

    from visualization.lp_plot import (
        create_lp_figure,
    )

    from visualization.styles import (
        get_style,
    )

    from visualization.plot_theme import (
        get_plot_palette,
    )

    figure = create_lp_figure(
        get_default_problem(),
        style=get_style(theme),
    )

    palette = get_plot_palette(
        theme
    )

    assert (
        figure.layout.paper_bgcolor
        == palette.paper_background
    )

    assert (
        figure.layout.plot_bgcolor
        == palette.plot_background
    )

    assert (
        figure.layout.legend.orientation
        == "h"
    )


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_semantic_lp_trace_styles(theme):
    from visualization.styles import get_style
    from visualization.plot_theme import get_plot_palette, build_constraint_style

    palette = get_plot_palette(theme)
    fig = create_lp_figure(get_problem("basic_max"), style=get_style(theme))
    assert get_trace(fig, "Feasible region").fillcolor == palette.feasible_fill
    assert get_trace(fig, "Feasible vertices").marker.color == palette.vertex
    assert get_trace(fig, "Optimal solution").marker.color == palette.optimal
    assert get_objective_trace(fig).line.color == palette.objective
    from visualization.lp_plot import add_constraint_traces
    constraints = go.Figure()
    add_constraint_traces(constraints, get_problem("basic_max"), (0, 10, 0, 10), get_style(theme))
    assert len(constraints.data) == 3
    for index, trace in enumerate(constraints.data):
        expected = build_constraint_style(index, palette)
        assert trace.line.color == expected["color"]
        assert trace.line.dash == expected["dash"]
        assert trace.marker.color == expected["color"]


@pytest.mark.parametrize("region", [[(1, 2)], [(1, 2), (3, 4)]])
def test_semantic_lower_dimensional_region(region):
    fig = go.Figure()
    add_feasible_region(fig, region)
    trace = fig.data[0]
    from visualization.plot_theme import LIGHT_PLOT_PALETTE
    if len(region) == 1:
        assert trace.marker.color == LIGHT_PLOT_PALETTE.feasible_boundary
    else:
        assert trace.line.color == LIGHT_PLOT_PALETTE.feasible_boundary
        assert trace.line.width == 5
