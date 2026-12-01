
"""
visualization/simplex_plot.py

Graphical visualisation of simplex iterations for
two-dimensional linear programming problems.

Reuses the existing graphical LP visualisation.
Independent of Streamlit and the simplex algorithm.
"""

from dataclasses import dataclass
from math import hypot, isfinite

import plotly.graph_objects as go

from core.models import (
    LPProblem,
    SimplexResult,
    SimplexStep,
    StepType,
)

from core.geometry import (
    Point,
    calculate_plot_bounds,
    evaluate_objective,
    is_feasible,
)

from core.solver import find_optimal_vertices

from core.validation import require_valid_problem

from visualization.plot_theme import (
    apply_plot_theme,
    get_plot_palette,
    DEFAULT_PLOT_THEME_OPTIONS,
)


from visualization.formatting import (
    DEFAULT_FORMAT,
    FormatOptions,
    format_number,
    format_point,
)

from visualization.styles import (
    DEFAULT_STYLE,
    VisualizationStyle,
)

from visualization.lp_plot import (
    PlotOptions,
    create_lp_figure,
    validate_plot_bounds,
)


DEFAULT_TOLERANCE = 1e-9

PlotBounds = tuple[float, float, float, float]


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class SimplexPlotOptions:
    """Control the graphical simplex presentation."""

    show_constraints: bool = True
    show_feasible_region: bool = True
    show_vertices: bool = True
    show_vertex_labels: bool = False

    show_path: bool = True
    show_future_path: bool = False

    show_current_point: bool = True
    show_previous_point: bool = True
    show_next_point: bool = False

    show_path_labels: bool = True
    show_objective_line: bool = True
    show_objective_direction: bool = False

    show_phase_one: bool = True
    show_degeneracy: bool = True

    show_optimal_solution: bool = False
    show_alternative_optima: bool = False
    show_status: bool = True

    reveal_future: bool = False

    bounds: PlotBounds | None = None

    title: str = "Graphical simplex method"

    tolerance: float = DEFAULT_TOLERANCE

    def __post_init__(self):

        if (
            not isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError(
                "Tolerance must be finite "
                "and non-negative."
            )

        if self.bounds is not None:
            validate_plot_bounds(self.bounds)


DEFAULT_SIMPLEX_PLOT_OPTIONS = SimplexPlotOptions()


@dataclass(frozen=True)
class SimplexPathStyle:
    """Colours and sizes for simplex-specific traces."""

    phase_one: str = get_plot_palette("light").phase_one
    phase_two: str = get_plot_palette("light").simplex_path
    future: str = get_plot_palette("light").future_path

    current: str = get_plot_palette("light").current_point
    previous: str = get_plot_palette("light").previous_point
    next_point: str = get_plot_palette("light").future_path

    degenerate: str = get_plot_palette("light").error
    alternative: str = get_plot_palette("light").alternative_optima

    marker_outline: str = get_plot_palette("light").paper_background

    path_width: float = 3.0
    current_size: int = 12
    neighbour_size: int = 11
    path_marker_size: int = 7


def _standard_path_style(theme: str) -> SimplexPathStyle:
    palette = get_plot_palette(theme)
    options = DEFAULT_PLOT_THEME_OPTIONS
    return SimplexPathStyle(
        phase_one=palette.phase_one,
        phase_two=palette.simplex_path,
        future=palette.future_path,
        current=palette.current_point,
        previous=palette.previous_point,
        next_point=palette.future_path,
        degenerate=palette.error,
        alternative=palette.alternative_optima,
        marker_outline=palette.paper_background,
        path_width=options.simplex_path_width,
        current_size=options.current_point_size,
        neighbour_size=options.selected_vertex_size,
        path_marker_size=options.vertex_size,
    )


DEFAULT_PATH_STYLE = _standard_path_style("light")
DARK_PATH_STYLE = _standard_path_style("dark")


# ============================================================
# PRESENTATION MODELS
# ============================================================

@dataclass(frozen=True)
class SimplexPathPoint:
    """Graphical representation of a simplex snapshot."""

    step_index: int
    iteration: int
    phase: int

    point: Point

    objective_value: float
    tableau_objective_value: float

    is_feasible: bool
    is_degenerate: bool
    is_degenerate_pivot: bool

    step_type: StepType


# ============================================================
# VALIDATION
# ============================================================

def validate_simplex_plot(
    problem: LPProblem,
    result: SimplexResult,
    step_index: int,
) -> None:
    """Validate the graphical simplex input."""

    require_valid_problem(
        problem,
        graphical=True,
    )

    if not result.steps:
        raise ValueError(
            "No simplex snapshots available."
        )

    if (
        isinstance(step_index, bool)
        or not isinstance(step_index, int)
    ):
        raise TypeError(
            "Step index must be an integer."
        )

    if not 0 <= step_index < len(result.steps):
        raise IndexError(
            "Simplex step index out of range."
        )

    for step in result.steps:

        if len(step.solution) != 2:
            raise ValueError(
                "Every simplex snapshot must "
                "contain two decision variables."
            )

        if step.phase not in (1, 2):
            raise ValueError(
                "Invalid simplex phase."
            )


def points_equal(
    first: Point,
    second: Point,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Compare two graphical points."""

    return hypot(
        first[0] - second[0],
        first[1] - second[1],
    ) <= tolerance


# ============================================================
# PATH EXTRACTION
# ============================================================

def extract_simplex_path(
    problem: LPProblem,
    result: SimplexResult,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[SimplexPathPoint, ...]:
    """Convert simplex snapshots to graphical points.

    Repeated points are retained because different
    bases may correspond to the same decision vector.

    Non-finite diagnostic snapshots are omitted.
    Their original step indices remain unchanged.
    """

    require_valid_problem(
        problem,
        graphical=True,
    )

    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError(
            "Invalid tolerance."
        )

    path = []

    for index, step in enumerate(result.steps):

        if len(step.solution) != 2:
            raise ValueError(
                "Expected two decision variables."
            )

        if not all(
            isfinite(value)
            for value in step.solution
        ):
            continue

        point = (
            float(step.solution[0]),
            float(step.solution[1]),
        )

        path.append(
            SimplexPathPoint(
                step_index=index,
                iteration=step.iteration,
                phase=step.phase,
                point=point,
                objective_value=evaluate_objective(
                    point,
                    problem,
                ),
                tableau_objective_value=(
                    step.objective_value
                ),
                is_feasible=is_feasible(
                    point,
                    problem,
                    tolerance,
                ),
                is_degenerate=step.is_degenerate,
                is_degenerate_pivot=(
                    step.is_degenerate_pivot
                ),
                step_type=step.step_type,
            )
        )

    return tuple(path)


def get_path_point(
    path: tuple[SimplexPathPoint, ...],
    step_index: int,
) -> SimplexPathPoint | None:
    """Find a point using its original snapshot index."""

    return next(
        (
            point
            for point in path
            if point.step_index == step_index
        ),
        None,
    )


def get_visible_path(
    path: tuple[SimplexPathPoint, ...],
    step_index: int,
    show_phase_one: bool = True,
    show_future: bool = False,
) -> tuple[SimplexPathPoint, ...]:
    """Select the visible snapshots."""

    return tuple(
        point
        for point in path
        if (
            show_phase_one
            or point.phase == 2
        )
        and (
            show_future
            or point.step_index <= step_index
        )
    )


# ============================================================
# PLOT BOUNDS
# ============================================================

def get_plot_bounds(
    problem: LPProblem,
    path: tuple[SimplexPathPoint, ...] = (),
    padding: float = 0.15,
) -> PlotBounds:
    """Extend the existing LP bounds if necessary.

    Only the supplied path points influence the
    additional plot extent.
    """

    if not isfinite(padding) or padding < 0:
        raise ValueError(
            "Padding must be finite and non-negative."
        )

    x_min, x_max, y_min, y_max = (
        calculate_plot_bounds(problem)
    )

    if not path:
        return x_min, x_max, y_min, y_max

    xs = [point.point[0] for point in path]
    ys = [point.point[1] for point in path]

    if min(xs) < x_min:
        x_min = min(xs) - padding * max(
            abs(min(xs)), 1.0
        )

    if max(xs) > x_max:
        x_max = max(xs) + padding * max(
            abs(max(xs)), 1.0
        )

    if min(ys) < y_min:
        y_min = min(ys) - padding * max(
            abs(min(ys)), 1.0
        )

    if max(ys) > y_max:
        y_max = max(ys) + padding * max(
            abs(max(ys)), 1.0
        )

    bounds = (
        x_min,
        x_max,
        y_min,
        y_max,
    )

    validate_plot_bounds(bounds)

    return bounds


# ============================================================
# HOVER TEXT
# ============================================================

def create_point_hover(
    point: SimplexPathPoint,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> str:
    """Create educational hover information."""

    phase = "I" if point.phase == 1 else "II"

    feasibility = (
        "Feasible"
        if point.is_feasible
        else "Not feasible"
    )

    lines = [
        f"Step: {point.step_index + 1}",
        f"Iteration: {point.iteration}",
        f"Phase: {phase}",
        "Point: " + format_point(
            point.point,
            formatting,
        ),
        "Original Z: " + format_number(
            point.objective_value,
            formatting,
        ),
        feasibility,
    ]

    if (
        point.phase == 1
        and isfinite(
            point.tableau_objective_value
        )
    ):
        lines.append(
            "Phase I objective: "
            + format_number(
                point.tableau_objective_value,
                formatting,
            )
        )

    if point.is_degenerate:
        lines.append("Degenerate basis")

    return "<br>".join(lines)


# ============================================================
# PATH TRACES
# ============================================================

def _add_path_segment(
    fig: go.Figure,
    first: SimplexPathPoint,
    second: SimplexPathPoint,
    future: bool,
    path_style: SimplexPathStyle,
    tolerance: float,
    show_legend: bool,
) -> bool:
    """Draw one non-zero simplex displacement."""

    if points_equal(
        first.point,
        second.point,
        tolerance,
    ):
        return False

    # A missing diagnostic snapshot must not create
    # a fictitious direct connection.

    if second.step_index != first.step_index + 1:
        return False

    # Phase transitions are not simplex movements.

    if first.phase != second.phase:
        return False

    if future:

        colour = path_style.future
        name = "Future simplex path"
        dash = "dot"
        group = "future_path"

    elif first.phase == 1:

        colour = path_style.phase_one
        name = "Phase I path"
        dash = "dashdot"
        group = "phase_one_path"

    else:

        colour = path_style.phase_two
        name = "Phase II path"
        dash = "solid"
        group = "phase_two_path"

    fig.add_trace(
        go.Scatter(
            x=[
                first.point[0],
                second.point[0],
            ],
            y=[
                first.point[1],
                second.point[1],
            ],
            mode="lines",
            name=name,
            legendgroup=group,
            showlegend=show_legend,
            line={
                "color": colour,
                "width": path_style.path_width,
                "dash": dash,
            },
            hoverinfo="skip",
        )
    )

    return True


def add_simplex_path(
    fig: go.Figure,
    path: tuple[SimplexPathPoint, ...],
    step_index: int,
    options: SimplexPlotOptions = (
        DEFAULT_SIMPLEX_PLOT_OPTIONS
    ),
    path_style: SimplexPathStyle = DEFAULT_PATH_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Draw completed and optionally future movements."""

    visible = get_visible_path(
        path,
        step_index,
        show_phase_one=options.show_phase_one,
        show_future=(
            options.reveal_future
            and options.show_future_path
        ),
    )

    legend_groups = set()

    for first, second in zip(
        visible,
        visible[1:],
    ):

        future = second.step_index > step_index

        group = (
            "future"
            if future
            else f"phase_{first.phase}"
        )

        drawn = _add_path_segment(
            fig,
            first,
            second,
            future,
            path_style,
            options.tolerance,
            show_legend=group not in legend_groups,
        )

        if drawn:
            legend_groups.add(group)

    # Mark visited points. Repeated coordinates are
    # grouped to avoid overlapping step labels.

    visited = [
        point
        for point in visible
        if point.step_index <= step_index
    ]

    groups = []

    for point in visited:

        existing = next(
            (
                group
                for group in groups
                if points_equal(
                    group[0].point,
                    point.point,
                    options.tolerance,
                )
            ),
            None,
        )

        if existing is None:
            groups.append([point])
        else:
            existing.append(point)

    for phase in (1, 2):

        phase_groups = [
            group
            for group in groups
            if group[-1].phase == phase
        ]

        if not phase_groups:
            continue

        colour = (
            path_style.phase_one
            if phase == 1
            else path_style.phase_two
        )

        labels = []

        for group in phase_groups:

            indices = ", ".join(
                str(point.step_index + 1)
                for point in group
            )

            labels.append(
                "Step " + indices
                if len(group) == 1
                else "Steps " + indices
            )

        fig.add_trace(
            go.Scatter(
                x=[
                    group[-1].point[0]
                    for group in phase_groups
                ],
                y=[
                    group[-1].point[1]
                    for group in phase_groups
                ],
                mode=(
                    "markers+text"
                    if options.show_path_labels
                    else "markers"
                ),
                name=f"Visited points — Phase {phase}",
                text=labels,
                textposition="bottom right",
                marker={
                    "color": colour,
                    "size": path_style.path_marker_size,
                    "symbol": "square" if phase == 1 else "circle",
                },
                hovertext=[
                    "<br><br>".join(
                        create_point_hover(
                            point,
                            formatting,
                        )
                        for point in group
                    )
                    for group in phase_groups
                ],
                hovertemplate=(
                    "%{hovertext}<extra></extra>"
                ),
            )
        )


# ============================================================
# POINT MARKERS
# ============================================================

def _add_point_marker(
    fig: go.Figure,
    point: SimplexPathPoint,
    name: str,
    colour: str,
    size: int,
    symbol: str,
    path_style: SimplexPathStyle,
    formatting: FormatOptions,
) -> None:
    """Draw an individual simplex point."""

    fig.add_trace(
        go.Scatter(
            x=[point.point[0]],
            y=[point.point[1]],
            mode="markers",
            name=name,
            marker={
                "color": colour,
                "size": size,
                "symbol": symbol,
                "line": {
                    "color": (
                        path_style.marker_outline
                    ),
                    "width": 1.5,
                },
            },
            hovertext=[
                create_point_hover(
                    point,
                    formatting,
                )
            ],
            hovertemplate=(
                "%{hovertext}<extra></extra>"
            ),
        )
    )


def add_current_point(
    fig: go.Figure,
    point: SimplexPathPoint,
    path_style: SimplexPathStyle = DEFAULT_PATH_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Highlight the selected simplex snapshot."""

    _add_point_marker(
        fig,
        point,
        name="Current solution",
        colour=path_style.current,
        size=path_style.current_size,
        symbol=(
            "diamond"
            if point.is_feasible
            else "diamond-open"
        ),
        path_style=path_style,
        formatting=formatting,
    )


def add_neighbour_points(
    fig: go.Figure,
    path: tuple[SimplexPathPoint, ...],
    step_index: int,
    options: SimplexPlotOptions = (
        DEFAULT_SIMPLEX_PLOT_OPTIONS
    ),
    path_style: SimplexPathStyle = DEFAULT_PATH_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Mark the previous and permitted next snapshot."""

    current = get_path_point(
        path,
        step_index,
    )

    if current is None:
        return

    neighbours = (
        (
            step_index - 1,
            options.show_previous_point,
            "Previous solution",
            path_style.previous,
        ),
        (
            step_index + 1,
            options.show_next_point
            and options.reveal_future,
            "Next solution",
            path_style.next_point,
        ),
    )

    for index, enabled, name, colour in neighbours:

        if not enabled:
            continue

        point = get_path_point(
            path,
            index,
        )

        if point is None:
            continue

        if (
            point.phase == 1
            and not options.show_phase_one
        ):
            continue

        if points_equal(
            current.point,
            point.point,
            options.tolerance,
        ):
            continue

        _add_point_marker(
            fig,
            point,
            name=name,
            colour=colour,
            size=path_style.neighbour_size,
            symbol="diamond-open" if index > step_index else "circle-open",
            path_style=path_style,
            formatting=formatting,
        )


# ============================================================
# DEGENERACY
# ============================================================

def add_degenerate_pivot(
    fig: go.Figure,
    point: SimplexPathPoint,
    path_style: SimplexPathStyle = DEFAULT_PATH_STYLE,
) -> None:
    """Mark a degenerate outgoing pivot.

    The marker indicates a basis change without
    displacement. It does not invent a movement.
    """

    if not point.is_degenerate_pivot:
        return

    fig.add_trace(
        go.Scatter(
            x=[point.point[0]],
            y=[point.point[1]],
            mode="markers",
            name="Degenerate pivot",
            marker={
                "symbol": "circle-open",
                "size": path_style.current_size + 10,
                "color": path_style.degenerate,
                "line": {"width": 2},
            },
            hovertemplate=(
                "Degenerate pivot: "
                "basis changes without displacement"
                "<extra></extra>"
            ),
        )
    )


# ============================================================
# ALTERNATIVE OPTIMA
# ============================================================

def add_alternative_optima(
    fig: go.Figure,
    problem: LPProblem,
    result: SimplexResult,
    path_style: SimplexPathStyle = DEFAULT_PATH_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    """Display multiple optimal vertices.

    For a non-zero two-dimensional objective,
    multiple optimal vertices lie on one optimal
    objective line.

    An optimal ray is not represented by this function.
    """

    if not result.solution.is_optimal:
        return

    vertices = find_optimal_vertices(
        problem,
        solution=result.solution,
        tolerance=tolerance,
    )

    if len(vertices) < 2:
        return

    zero_objective = all(
        coefficient == 0
        for coefficient in problem.objective
    )

    if not zero_objective:

        # Select the two most distant optimal vertices.

        first, second = max(
            (
                (a, b)
                for i, a in enumerate(vertices)
                for b in vertices[i + 1:]
            ),
            key=lambda pair: hypot(
                pair[0][0] - pair[1][0],
                pair[0][1] - pair[1][1],
            ),
        )

        fig.add_trace(
            go.Scatter(
                x=[first[0], second[0]],
                y=[first[1], second[1]],
                mode="lines",
                name="Optimal segment",
                line={
                    "color": path_style.alternative,
                    "width": 4,
                    "dash": "dot",
                },
                opacity=0.65,
                hovertemplate=(
                    "Optimal solutions"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[point[0] for point in vertices],
            y=[point[1] for point in vertices],
            mode="markers",
            name="Optimal vertices",
            marker={
                "color": path_style.alternative,
                "size": 11,
                "symbol": "diamond",
            },
            hovertext=[
                format_point(point, formatting)
                for point in vertices
            ],
            hovertemplate=(
                "Optimal vertex: %{hovertext}"
                "<extra></extra>"
            ),
        )
    )


# ============================================================
# GRAPHICAL ANNOTATIONS
# ============================================================

def add_step_annotation(
    fig: go.Figure,
    step: SimplexStep,
    point: SimplexPathPoint | None,
    step_index: int,
    formatting: FormatOptions = DEFAULT_FORMAT,
    reveal_future: bool = False,
) -> None:
    """Add contextual information above the plot."""

    phase = "I" if step.phase == 1 else "II"

    text = (
        f"Step {step_index + 1}"
        f" | Phase {phase}"
        f" | Iteration {step.iteration}"
    )

    if point is not None:

        text += (
            " | Z = "
            + format_number(
                point.objective_value,
                formatting,
            )
        )

        if not point.is_feasible:
            text += " | Not feasible"

    else:

        text += " | No finite graphical point"

    if (
        reveal_future
        and step.is_degenerate_pivot
    ):
        text += " | Degenerate pivot"

    fig.add_annotation(
        x=0,
        y=1.04,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        text=text,
        showarrow=False,
        font={"size": 12},
    )


# ============================================================
# COMPLETE FIGURE
# ============================================================

def create_simplex_figure(
    problem: LPProblem,
    result: SimplexResult,
    step_index: int = 0,
    options: SimplexPlotOptions = (
        DEFAULT_SIMPLEX_PLOT_OPTIONS
    ),
    style: VisualizationStyle = DEFAULT_STYLE,
    path_style: SimplexPathStyle = DEFAULT_PATH_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> go.Figure:
    """Create a graphical simplex visualisation.

    The selected snapshot is the single source of
    truth for the current graphical solution.
    """

    if path_style is DEFAULT_PATH_STYLE and style.theme == "dark":
        path_style = DARK_PATH_STYLE

    validate_simplex_plot(
        problem,
        result,
        step_index,
    )

    step = result.steps[step_index]

    path = extract_simplex_path(
        problem,
        result,
        options.tolerance,
    )

    current = get_path_point(
        path,
        step_index,
    )

    current_visible = (
        current is not None
        and (
            options.show_phase_one
            or current.phase == 2
        )
    )

    visible_path = get_visible_path(
        path,
        step_index,
        show_phase_one=options.show_phase_one,
        show_future=(
            options.reveal_future
            and (
                options.show_future_path
                or options.show_next_point
            )
        ),
    )

    bounds = (
        options.bounds
        if options.bounds is not None
        else get_plot_bounds(
            problem,
            visible_path,
        )
    )

    # Do not expose the final solution before the
    # terminal snapshot unless explicitly permitted.

    terminal = step_index == len(result.steps) - 1

    final_information_visible = (
        terminal or options.reveal_future
    )

    show_optimum = (
        options.show_optimal_solution
        and final_information_visible
        and result.solution.is_optimal
    )

    # The graphical objective is always the original
    # LP objective, never the Phase I auxiliary
    # objective or an internally negated objective.

    objective_value = (
        current.objective_value
        if current_visible
        else None
    )

    show_objective = (
        options.show_objective_line
        and objective_value is not None
        and isfinite(objective_value)
        and any(
            coefficient != 0
            for coefficient in problem.objective
        )
    )

    # Reuse the complete existing LP visualisation.

    plot_options = PlotOptions(
        show_constraints=options.show_constraints,
        show_feasible_region=(
            options.show_feasible_region
        ),
        show_vertices=options.show_vertices,
        show_vertex_labels=(
            options.show_vertex_labels
        ),
        show_objective=show_objective,
        show_optimal_solution=show_optimum,
        show_objective_direction=(
            options.show_objective_direction
        ),
        show_status=(
            options.show_status
            and final_information_visible
        ),
        objective_value=objective_value,
        bounds=bounds,
        title=options.title,
    )

    fig = create_lp_figure(
        problem,
        options=plot_options,
        style=style,
        formatting=formatting,
        solution=result.solution,
    )

    # Suppress the base plot's hover information
    # while future solution information is concealed.

    if not final_information_visible:
        fig.update_traces(
            hoverinfo="skip",
            hovertemplate=None,
        )

    if (
        options.show_alternative_optima
        and final_information_visible
    ):
        add_alternative_optima(
            fig,
            problem,
            result,
            path_style,
            formatting,
            options.tolerance,
        )

    if options.show_path:
        add_simplex_path(
            fig,
            path,
            step_index,
            options,
            path_style,
            formatting,
        )

    if current_visible:

        add_neighbour_points(
            fig,
            path,
            step_index,
            options,
            path_style,
            formatting,
        )

        if options.show_current_point:
            add_current_point(
                fig,
                current,
                path_style,
                formatting,
            )

        # Degeneracy of the outgoing pivot is future
        # information until that pivot is revealed.

        if (
            options.show_degeneracy
            and options.reveal_future
        ):
            add_degenerate_pivot(
                fig,
                current,
                path_style,
            )

    add_step_annotation(
        fig,
        step,
        current if current_visible else None,
        step_index,
        formatting,
        reveal_future=options.reveal_future,
    )

    if step.phase == 1:

        fig.add_annotation(
            x=0.5,
            y=-0.08,
            xref="paper",
            yref="paper",
            text=(
                "Phase I: the decision vector may "
                "lie outside the original feasible region. "
                "The objective line represents original Z."
            ),
            showarrow=False,
            font={"size": 11},
        )

    fig.update_layout(
        margin={"t": 100, "b": 110},
    )


    theme = style.theme

    apply_plot_theme(
        fig,
        theme=theme,
    )

    return fig
