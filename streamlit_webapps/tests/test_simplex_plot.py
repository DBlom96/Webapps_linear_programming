
"""
tests/test_simplex_plot.py

Unit and integration tests for graphical simplex
visualisation.
"""

from dataclasses import replace

import plotly.graph_objects as go
import pytest

from core.models import (
    Constraint,
    LPProblem,
    LPSolution,
    SimplexResult,
    SolutionStatus,
)

from core.simplex import solve_simplex

from core.geometry import calculate_plot_bounds

from examples.lp_problems import get_problem

from visualization.formatting import (
    FRACTION_FORMAT,
)

from visualization.styles import get_style

from visualization.simplex_plot import (
    SimplexPlotOptions,
    SimplexPathPoint,
    DEFAULT_PATH_STYLE,
    DARK_PATH_STYLE,
    validate_simplex_plot,
    points_equal,
    extract_simplex_path,
    get_path_point,
    get_visible_path,
    get_plot_bounds,
    create_point_hover,
    add_simplex_path,
    add_current_point,
    add_neighbour_points,
    add_degenerate_pivot,
    add_alternative_optima,
    create_simplex_figure,
)


EXAMPLE_IDS = [
    "basic_max",
    "basic_min",
    "redundant",
    "multiple_optima",
    "infeasible",
    "unbounded",
    "degenerate",
    "mixed_constraints",
]


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def problem():
    return get_problem("basic_max")


@pytest.fixture
def result(problem):
    return solve_simplex(problem)


@pytest.fixture
def path(problem, result):
    return extract_simplex_path(
        problem,
        result,
    )


def trace_names(fig):
    return [
        trace.name
        for trace in fig.data
    ]


def find_trace(fig, name):
    return next(
        trace
        for trace in fig.data
        if trace.name == name
    )


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_options():

    options = SimplexPlotOptions()

    assert options.show_path
    assert options.show_current_point

    assert not options.reveal_future
    assert not options.show_future_path
    assert not options.show_next_point


@pytest.mark.parametrize(
    "tolerance",
    [-1, float("nan"), float("inf")],
)
def test_invalid_tolerance(tolerance):

    with pytest.raises(ValueError):
        SimplexPlotOptions(
            tolerance=tolerance,
        )


def test_invalid_bounds():

    with pytest.raises(ValueError):
        SimplexPlotOptions(
            bounds=(5, 0, 0, 10),
        )


# ============================================================
# VALIDATION
# ============================================================

def test_valid_input(problem, result):

    validate_simplex_plot(
        problem,
        result,
        0,
    )


def test_empty_result(problem):

    result = SimplexResult(
        solution=LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
        ),
        steps=(),
    )

    with pytest.raises(ValueError):
        validate_simplex_plot(
            problem,
            result,
            0,
        )


@pytest.mark.parametrize(
    "index",
    [-1, 999],
)
def test_invalid_step_index(
    problem,
    result,
    index,
):

    with pytest.raises(IndexError):
        validate_simplex_plot(
            problem,
            result,
            index,
        )


@pytest.mark.parametrize(
    "index",
    [True, 1.5, "1"],
)
def test_invalid_step_index_type(
    problem,
    result,
    index,
):

    with pytest.raises(TypeError):
        validate_simplex_plot(
            problem,
            result,
            index,
        )


def test_three_dimensional_problem():

    problem = LPProblem(
        objective=(1, 2, 3),
        constraints=(
            Constraint((1, 1, 1), "<=", 5),
        ),
    )

    result = solve_simplex(problem)

    with pytest.raises(ValueError):
        create_simplex_figure(
            problem,
            result,
        )


def test_invalid_snapshot_dimension(
    problem,
    result,
):

    step = replace(
        result.steps[0],
        solution=(0,),
    )

    modified = replace(
        result,
        steps=(step,) + result.steps[1:],
    )

    with pytest.raises(ValueError):
        validate_simplex_plot(
            problem,
            modified,
            0,
        )


# ============================================================
# POINT COMPARISON
# ============================================================

def test_equal_points():

    assert points_equal(
        (2, 6),
        (2, 6),
    )


def test_nearly_equal_points():

    assert points_equal(
        (2, 6),
        (2 + 1e-10, 6),
    )


def test_different_points():

    assert not points_equal(
        (2, 6),
        (3, 6),
    )


# ============================================================
# PATH EXTRACTION
# ============================================================


def test_basic_path(path):

    expected = [
        (0, 0),
        (0, 6),
        (2, 6),
    ]

    assert len(path) == len(expected)

    for point, expected_point in zip(path, expected):
        assert point.point == pytest.approx(expected_point)



def test_basic_objective_values(path):

    assert [
        point.objective_value
        for point in path
    ] == pytest.approx([
        0,
        30,
        36,
    ])


def test_path_indices(path):

    assert [
        point.step_index
        for point in path
    ] == [0, 1, 2]


def test_path_feasibility(path):

    assert all(
        point.is_feasible
        for point in path
    )


def test_path_phase(path):

    assert all(
        point.phase == 2
        for point in path
    )


def test_two_phase_path():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    path = extract_simplex_path(
        problem,
        result,
    )

    assert {
        point.phase
        for point in path
    } == {1, 2}


def test_phase_one_infeasible_point():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    path = extract_simplex_path(
        problem,
        result,
    )

    assert any(
        not point.is_feasible
        for point in path
        if point.phase == 1
    )


def test_original_minimisation_objective():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    path = extract_simplex_path(
        problem,
        result,
    )

    assert path[-1].objective_value == (
        pytest.approx(8)
    )


def test_repeated_points_are_retained():

    problem = LPProblem(
        objective=(1, 0),
        constraints=(
            Constraint((1, 0), "<=", 0),
            Constraint((0, 1), "<=", 2),
        ),
    )

    result = solve_simplex(problem)

    path = extract_simplex_path(
        problem,
        result,
    )

    assert len(path) >= 2

    assert points_equal(
        path[0].point,
        path[1].point,
    )

    assert path[0].is_degenerate_pivot


def test_non_finite_snapshot_omitted(
    problem,
    result,
):

    modified_step = replace(
        result.steps[1],
        solution=(float("nan"), 6),
    )

    modified = replace(
        result,
        steps=(
            result.steps[0],
            modified_step,
            result.steps[2],
        ),
    )

    path = extract_simplex_path(
        problem,
        modified,
    )

    assert [
        point.step_index
        for point in path
    ] == [0, 2]


def test_get_path_point(path):

    assert get_path_point(
        path,
        1,
    ).point == pytest.approx((0, 6))


def test_missing_path_point(path):

    assert get_path_point(
        path,
        999,
    ) is None


def test_invalid_extraction_tolerance(
    problem,
    result,
):

    with pytest.raises(ValueError):
        extract_simplex_path(
            problem,
            result,
            tolerance=-1,
        )


# ============================================================
# VISIBLE PATH
# ============================================================

def test_initial_visible_path(path):

    visible = get_visible_path(
        path,
        0,
    )

    assert len(visible) == 1


def test_middle_visible_path(path):

    visible = get_visible_path(
        path,
        1,
    )

    assert len(visible) == 2


def test_future_visible_path(path):

    visible = get_visible_path(
        path,
        0,
        show_future=True,
    )

    assert len(visible) == 3


def test_hide_phase_one():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    path = extract_simplex_path(
        problem,
        result,
    )

    visible = get_visible_path(
        path,
        len(result.steps) - 1,
        show_phase_one=False,
    )

    assert visible

    assert all(
        point.phase == 2
        for point in visible
    )


# ============================================================
# PLOT BOUNDS
# ============================================================

def test_default_bounds(problem):

    assert get_plot_bounds(
        problem
    ) == calculate_plot_bounds(problem)


def test_path_inside_existing_bounds(
    problem,
    path,
):

    assert get_plot_bounds(
        problem,
        path,
    ) == calculate_plot_bounds(problem)


def test_extended_bounds(problem, path):

    distant_point = replace(
        path[0],
        point=(100, 200),
    )

    bounds = get_plot_bounds(
        problem,
        (distant_point,),
    )

    assert bounds[1] > 100
    assert bounds[3] > 200


def test_negative_path_bounds(problem, path):

    negative_point = replace(
        path[0],
        point=(-2, -3),
    )

    bounds = get_plot_bounds(
        problem,
        (negative_point,),
    )

    assert bounds[0] < -2
    assert bounds[2] < -3


def test_invalid_padding(problem):

    with pytest.raises(ValueError):
        get_plot_bounds(
            problem,
            padding=-1,
        )


# ============================================================
# HOVER INFORMATION
# ============================================================

def test_hover_information(path):

    hover = create_point_hover(path[1])

    assert "Step: 2" in hover
    assert "Iteration: 1" in hover
    assert "Phase: II" in hover
    assert "Original Z: 30" in hover


def test_phase_one_hover():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    path = extract_simplex_path(
        problem,
        result,
    )

    hover = create_point_hover(path[0])

    assert "Phase I objective:" in hover
    assert "Not feasible" in hover


# ============================================================
# PATH TRACES
# ============================================================

def test_initial_path_trace(path):

    fig = go.Figure()

    add_simplex_path(
        fig,
        path,
        0,
    )

    assert "Phase II path" not in trace_names(fig)

    assert (
        "Visited points — Phase 2"
        in trace_names(fig)
    )


def test_completed_path_trace(path):

    fig = go.Figure()

    add_simplex_path(
        fig,
        path,
        1,
    )

    trace = find_trace(
        fig,
        "Phase II path",
    )

    assert list(trace.x) == [0, 0]
    assert list(trace.y) == [0, 6]


def test_future_path_hidden(path):

    fig = go.Figure()

    add_simplex_path(
        fig,
        path,
        0,
        options=SimplexPlotOptions(
            show_future_path=True,
            reveal_future=False,
        ),
    )

    assert (
        "Future simplex path"
        not in trace_names(fig)
    )


def test_future_path_visible(path):

    fig = go.Figure()

    add_simplex_path(
        fig,
        path,
        0,
        options=SimplexPlotOptions(
            show_future_path=True,
            reveal_future=True,
        ),
    )

    assert (
        "Future simplex path"
        in trace_names(fig)
    )


def test_hide_path_labels(path):

    fig = go.Figure()

    add_simplex_path(
        fig,
        path,
        1,
        options=SimplexPlotOptions(
            show_path_labels=False,
        ),
    )

    trace = find_trace(
        fig,
        "Visited points — Phase 2",
    )

    assert trace.mode == "markers"


def test_no_fictitious_segment(path):

    fig = go.Figure()

    add_simplex_path(
        fig,
        (path[0], path[2]),
        2,
    )

    assert (
        "Phase II path"
        not in trace_names(fig)
    )


def test_no_zero_length_segment(path):

    repeated = replace(
        path[1],
        point=path[0].point,
    )

    fig = go.Figure()

    add_simplex_path(
        fig,
        (path[0], repeated),
        1,
    )

    assert (
        "Phase II path"
        not in trace_names(fig)
    )

    trace = find_trace(
        fig,
        "Visited points — Phase 2",
    )

    assert len(trace.x) == 1

    assert trace.text[0] == "Steps 1, 2"


# ============================================================
# POINT MARKERS
# ============================================================

def test_current_point(path):

    fig = go.Figure()

    add_current_point(
        fig,
        path[1],
    )

    trace = find_trace(
        fig,
        "Current solution",
    )

    assert list(trace.x) == [0]
    assert list(trace.y) == [6]

    assert trace.marker.symbol == "diamond"


def test_infeasible_current_point(path):

    point = replace(
        path[0],
        is_feasible=False,
    )

    fig = go.Figure()

    add_current_point(
        fig,
        point,
    )

    trace = find_trace(
        fig,
        "Current solution",
    )

    assert (
        trace.marker.symbol
        == "diamond-open"
    )


def test_previous_point(path):

    fig = go.Figure()

    add_neighbour_points(
        fig,
        path,
        1,
    )

    assert (
        "Previous solution"
        in trace_names(fig)
    )


def test_next_point_hidden(path):

    fig = go.Figure()

    add_neighbour_points(
        fig,
        path,
        1,
        options=SimplexPlotOptions(
            show_next_point=True,
        ),
    )

    assert (
        "Next solution"
        not in trace_names(fig)
    )


def test_next_point_visible(path):

    fig = go.Figure()

    add_neighbour_points(
        fig,
        path,
        1,
        options=SimplexPlotOptions(
            show_next_point=True,
            reveal_future=True,
        ),
    )

    trace = find_trace(
        fig,
        "Next solution",
    )

    assert list(trace.x) == [2]
    assert list(trace.y) == [6]


def test_dark_current_marker(path):

    fig = go.Figure()

    add_current_point(
        fig,
        path[1],
        path_style=DARK_PATH_STYLE,
    )

    trace = find_trace(
        fig,
        "Current solution",
    )

    assert (
        trace.marker.color
        == DARK_PATH_STYLE.current
    )


# ============================================================
# DEGENERACY
# ============================================================

def test_regular_pivot_has_no_marker(path):

    fig = go.Figure()

    add_degenerate_pivot(
        fig,
        path[0],
    )

    assert not fig.data


def test_degenerate_pivot_marker(path):

    point = replace(
        path[0],
        is_degenerate_pivot=True,
    )

    fig = go.Figure()

    add_degenerate_pivot(
        fig,
        point,
    )

    assert (
        "Degenerate pivot"
        in trace_names(fig)
    )


# ============================================================
# ALTERNATIVE OPTIMA
# ============================================================

def test_unique_optimum(
    problem,
    result,
):

    fig = go.Figure()

    add_alternative_optima(
        fig,
        problem,
        result,
    )

    assert not fig.data


def test_multiple_optima():

    problem = get_problem(
        "multiple_optima"
    )

    result = solve_simplex(problem)

    fig = go.Figure()

    add_alternative_optima(
        fig,
        problem,
        result,
    )

    assert "Optimal segment" in trace_names(fig)
    assert "Optimal vertices" in trace_names(fig)

    trace = find_trace(
        fig,
        "Optimal segment",
    )

    endpoints = set(
        zip(trace.x, trace.y)
    )

    assert endpoints == {
        (2, 4),
        (4, 2),
    }


def test_infeasible_no_optima():

    problem = get_problem("infeasible")
    result = solve_simplex(problem)

    fig = go.Figure()

    add_alternative_optima(
        fig,
        problem,
        result,
    )

    assert not fig.data


def test_zero_objective_no_optimal_segment():

    problem = LPProblem(
        objective=(0, 0),
        constraints=(
            Constraint((1, 0), "<=", 2),
            Constraint((0, 1), "<=", 3),
        ),
    )

    result = solve_simplex(problem)

    fig = go.Figure()

    add_alternative_optima(
        fig,
        problem,
        result,
    )

    assert (
        "Optimal segment"
        not in trace_names(fig)
    )

    assert (
        "Optimal vertices"
        in trace_names(fig)
    )


# ============================================================
# COMPLETE FIGURES
# ============================================================

def test_figure_type(problem, result):

    fig = create_simplex_figure(
        problem,
        result,
    )

    assert isinstance(fig, go.Figure)


def test_current_point_synchronisation(
    problem,
    result,
):

    for index, step in enumerate(result.steps):

        fig = create_simplex_figure(
            problem,
            result,
            step_index=index,
        )

        trace = find_trace(
            fig,
            "Current solution",
        )

        assert trace.x[0] == pytest.approx(
            step.solution[0]
        )

        assert trace.y[0] == pytest.approx(
            step.solution[1]
        )


def test_hide_current_point(
    problem,
    result,
):

    fig = create_simplex_figure(
        problem,
        result,
        options=SimplexPlotOptions(
            show_current_point=False,
        ),
    )

    assert (
        "Current solution"
        not in trace_names(fig)
    )


def test_hide_path(problem, result):

    fig = create_simplex_figure(
        problem,
        result,
        step_index=1,
        options=SimplexPlotOptions(
            show_path=False,
        ),
    )

    assert (
        "Phase II path"
        not in trace_names(fig)
    )


def test_custom_bounds(problem, result):

    fig = create_simplex_figure(
        problem,
        result,
        options=SimplexPlotOptions(
            bounds=(0, 10, 0, 10),
        ),
    )

    assert tuple(
        fig.layout.xaxis.range
    ) == (0, 10)

    assert tuple(
        fig.layout.yaxis.range
    ) == (0, 10)


def test_custom_title(problem, result):

    fig = create_simplex_figure(
        problem,
        result,
        options=SimplexPlotOptions(
            title="Simplex demonstration",
        ),
    )

    assert (
        fig.layout.title.text
        == "Simplex demonstration"
    )


def test_alternative_optima_concealed():

    problem = get_problem(
        "multiple_optima"
    )

    result = solve_simplex(problem)

    fig = create_simplex_figure(
        problem,
        result,
        step_index=0,
        options=SimplexPlotOptions(
            show_alternative_optima=True,
            reveal_future=False,
        ),
    )

    assert (
        "Optimal segment"
        not in trace_names(fig)
    )


def test_alternative_optima_at_final_step():

    problem = get_problem(
        "multiple_optima"
    )

    result = solve_simplex(problem)

    fig = create_simplex_figure(
        problem,
        result,
        step_index=len(result.steps) - 1,
        options=SimplexPlotOptions(
            show_alternative_optima=True,
        ),
    )

    assert (
        "Optimal segment"
        in trace_names(fig)
    )


def test_dark_theme(problem, result):

    fig = create_simplex_figure(
        problem,
        result,
        style=get_style("dark"),
        path_style=DARK_PATH_STYLE,
    )

    trace = find_trace(
        fig,
        "Current solution",
    )

    assert (
        trace.marker.color
        == DARK_PATH_STYLE.current
    )


def test_fraction_format(problem, result):

    fig = create_simplex_figure(
        problem,
        result,
        formatting=FRACTION_FORMAT,
    )

    assert isinstance(fig, go.Figure)


def test_phase_one_annotation():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    fig = create_simplex_figure(
        problem,
        result,
        step_index=0,
    )

    assert any(
        "Phase I:" in annotation.text
        for annotation in fig.layout.annotations
    )


def test_hidden_phase_one_current_point():

    problem = get_problem("basic_min")
    result = solve_simplex(problem)

    fig = create_simplex_figure(
        problem,
        result,
        step_index=0,
        options=SimplexPlotOptions(
            show_phase_one=False,
        ),
    )

    assert (
        "Current solution"
        not in trace_names(fig)
    )


def test_figure_does_not_modify_result(
    problem,
    result,
):

    original_steps = result.steps

    create_simplex_figure(
        problem,
        result,
        step_index=1,
    )

    assert result.steps == original_steps


@pytest.mark.parametrize(
    "problem_id",
    EXAMPLE_IDS,
)
def test_all_example_snapshots(problem_id):

    problem = get_problem(problem_id)
    result = solve_simplex(problem)

    for index in range(len(result.steps)):

        fig = create_simplex_figure(
            problem,
            result,
            step_index=index,
        )

        assert isinstance(fig, go.Figure)

        # Verify Plotly serialisation.

        assert fig.to_json()


@pytest.mark.parametrize(
    "problem_id",
    EXAMPLE_IDS,
)
def test_all_examples_revealed(problem_id):

    problem = get_problem(problem_id)
    result = solve_simplex(problem)

    fig = create_simplex_figure(
        problem,
        result,
        step_index=0,
        options=SimplexPlotOptions(
            reveal_future=True,
            show_future_path=True,
            show_next_point=True,
            show_optimal_solution=True,
            show_alternative_optima=True,
        ),
    )

    assert fig.to_json()


@pytest.mark.parametrize(
    "theme",
    ["light", "dark"],
)
def test_simplex_figure_uses_professional_theme(
    theme,
):

    from examples.lp_problems import (
        get_default_problem,
    )

    from core.simplex import (
        solve_simplex,
    )

    from visualization.simplex_plot import (
        create_simplex_figure,
    )

    from visualization.styles import (
        get_style,
    )

    from visualization.plot_theme import (
        get_plot_palette,
    )

    problem = get_default_problem()

    result = solve_simplex(
        problem
    )

    figure = create_simplex_figure(
        problem,
        result,
        step_index=0,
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


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_semantic_simplex_current_point(theme):
    from visualization.plot_theme import get_plot_palette
    problem = get_problem("basic_max")
    result = solve_simplex(problem)
    fig = create_simplex_figure(problem, result, style=get_style(theme))
    trace = next(t for t in fig.data if t.name == "Current solution")
    assert trace.marker.color == get_plot_palette(theme).current_point
    assert trace.marker.symbol == "diamond"
    assert tuple(trace.x) == (result.steps[0].solution[0],)
    assert tuple(trace.y) == (result.steps[0].solution[1],)


def test_semantic_path_palette_mapping():
    from visualization.plot_theme import get_plot_palette
    for theme, style in [("light", DEFAULT_PATH_STYLE), ("dark", DARK_PATH_STYLE)]:
        palette = get_plot_palette(theme)
        assert style.phase_one == palette.phase_one
        assert style.phase_two == palette.simplex_path
        assert style.future == palette.future_path
        assert style.alternative == palette.alternative_optima
