
"""
visualization/lp_plot.py

Reusable Plotly visualisations for two-dimensional
linear programming problems.

Combines geometric calculations, optimisation results,
numerical formatting and central visual styling.

This module is independent of Streamlit.
"""

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Sequence

import plotly.graph_objects as go

from core.models import (
    LPProblem,
    LPSolution,
    SolutionStatus,
)

from core.validation import require_valid_problem

from core.geometry import (
    calculate_vertices,
    calculate_plot_bounds,
    calculate_feasible_region,
    calculate_constraint_line,
    calculate_objective_line,
)

from core.solver import solve_graphical

from visualization.plot_theme import (
    apply_plot_theme,
    get_plot_palette,
    style_trace,
    build_marker_style,
    get_constraint_colour,
)


from visualization.formatting import (
    DEFAULT_FORMAT,
    FormatOptions,
    format_constraint,
    format_number,
    format_point,
    format_variable,
    format_solution_status,
)

from visualization.styles import (
    DEFAULT_STYLE,
    VisualizationStyle,
    get_constraint_line_style,
    get_feasible_region_style,
    get_vertex_marker_style,
    get_objective_line_style,
    get_plot_layout,
    get_style,
)


# ============================================================
# TYPE DEFINITIONS
# ============================================================

Point = tuple[float, float]

PlotBounds = tuple[float, float, float, float]


# ============================================================
# PLOT OPTIONS
# ============================================================

@dataclass(frozen=True)
class PlotOptions:
    """Control the visible elements of an LP figure."""

    show_constraints: bool = True

    show_feasible_region: bool = True

    show_vertices: bool = True

    show_vertex_labels: bool = False

    show_objective: bool = True

    show_optimal_solution: bool = True

    show_objective_direction: bool = False

    show_status: bool = True

    # If None, use the optimal objective value
    # whenever an optimal solution exists.

    objective_value: float | None = None

    selected_vertex: Point | None = None

    # Bounds: x_min, x_max, y_min, y_max

    bounds: PlotBounds | None = None

    title: str | None = None

    def __post_init__(self):

        if self.objective_value is not None:

            if not isfinite(self.objective_value):

                raise ValueError(
                    "Objective value must be finite."
                )

        if self.selected_vertex is not None:

            if (
                len(self.selected_vertex) != 2
                or not all(
                    isfinite(value)
                    for value in self.selected_vertex
                )
            ):

                raise ValueError(
                    "Selected vertex must contain "
                    "two finite coordinates."
                )

        if self.bounds is not None:

            validate_plot_bounds(self.bounds)


# ============================================================
# PLOT BOUNDS
# ============================================================

def validate_plot_bounds(
    bounds: PlotBounds,
) -> None:
    """Validate the visible plotting area."""

    if len(bounds) != 4:

        raise ValueError(
            "Plot bounds must contain four values."
        )

    if not all(isfinite(value) for value in bounds):

        raise ValueError(
            "Plot bounds must be finite."
        )

    x_min, x_max, y_min, y_max = bounds

    if x_min >= x_max:

        raise ValueError(
            "x_min must be smaller than x_max."
        )

    if y_min >= y_max:

        raise ValueError(
            "y_min must be smaller than y_max."
        )


DEFAULT_PLOT_OPTIONS = PlotOptions()


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _get_coordinates(
    points: Sequence[Point],
) -> tuple[list[float], list[float]]:
    """Separate points into x and y coordinates."""

    return (
        [float(point[0]) for point in points],
        [float(point[1]) for point in points],
    )


def _evaluate_objective(
    problem: LPProblem,
    point: Point,
) -> float:
    """Evaluate the objective function at a point."""

    return sum(
        coefficient * value
        for coefficient, value in zip(
            problem.objective,
            point,
        )
    )


def _point_hover_text(
    problem: LPProblem,
    point: Point,
    formatting: FormatOptions,
) -> str:
    """Create formatted hover text for a point."""

    coordinates = format_point(
        point,
        formatting,
    )

    value = format_number(
        _evaluate_objective(problem, point),
        formatting,
    )

    return (
        f"Point: {coordinates}"
        f"<br>Z = {value}"
    )


# ============================================================
# FEASIBLE REGION
# ============================================================

def _style_lp_trace(trace, role, style, *, constraint_index=0):
    """Apply the standard theme without overriding custom trace styles."""
    if style != DEFAULT_STYLE and style != get_style("dark"):
        return trace
    palette = get_plot_palette(style.theme)
    if role == "feasible_point":
        trace.update(marker=build_marker_style(
            palette.feasible_boundary, style.plot.selected_vertex_size, palette
        ))
    elif role == "feasible_segment":
        trace.update(line={"color": palette.feasible_boundary})
    else:
        style_trace(trace, role, palette, constraint_index=constraint_index)
        if role == "constraint":
            trace.marker.color = get_constraint_colour(constraint_index, palette)
        elif role == "objective":
            trace.marker.color = palette.objective
        elif role == "optimal":
            trace.textfont.color = palette.optimal
    return trace


def add_feasible_region(
    fig: go.Figure,
    region: Sequence[Point],
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Add a feasible region to an existing figure.

    Supports polygonal regions, line segments
    and single-point feasible regions.
    """

    if len(region) == 0:
        return

    x, y = _get_coordinates(region)

    region_style = get_feasible_region_style(
        style
    )

    # A single feasible point.

    if len(region) == 1:

        fig.add_trace(
            _style_lp_trace(go.Scatter(
                x=x,
                y=y,

                mode="markers",

                name="Feasible region",

                marker={
                    "color": style.colors.feasible_boundary,
                    "size": style.plot.selected_vertex_size,
                },

                text=[
                    format_point(region[0], formatting)
                ],

                hovertemplate=(
                    "Feasible point: %{text}"
                    "<extra></extra>"
                ),
            ), "feasible_point", style)
        )

        return

    # A one-dimensional feasible region.

    if len(region) == 2:

        fig.add_trace(
            _style_lp_trace(go.Scatter(
                x=x,
                y=y,

                mode="lines",

                name="Feasible region",

                line={
                    "color": style.colors.feasible_boundary,
                    "width": 5,
                },

                hoverinfo="skip",
            ), "feasible_segment", style)
        )

        return

    # Close the polygon explicitly.

    x.append(x[0])
    y.append(y[0])

    fig.add_trace(
        _style_lp_trace(go.Scatter(
            x=x,
            y=y,

            mode="lines",

            name="Feasible region",

            hoverinfo="skip",

            **region_style,
        ), "feasible_region", style)
    )


# ============================================================
# CONSTRAINT LINES
# ============================================================

def add_constraint_traces(
    fig: go.Figure,
    problem: LPProblem,
    bounds: PlotBounds,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Add all visible constraint boundaries."""

    for index, constraint in enumerate(
        problem.constraints
    ):

        segment = calculate_constraint_line(
            constraint,
            bounds,
        )

        if segment is None or len(segment) == 0:
            continue

        x, y = _get_coordinates(segment)

        label = format_constraint(
            constraint,
            variable_names=problem.variables,
            options=formatting,
            include_name=True,
        )

        fig.add_trace(
            _style_lp_trace(go.Scatter(
                x=x,
                y=y,

                mode=(
                    "markers"
                    if len(segment) == 1
                    else "lines"
                ),

                name=label,

                line=get_constraint_line_style(
                    index,
                    style,
                ),

                marker={
                    "color": style.colors.constraints[
                        index % len(style.colors.constraints)
                    ],
                },

                text=[label] * len(x),

                hovertemplate=(
                    "%{text}<extra></extra>"
                ),
            ), "constraint", style, constraint_index=index)
        )


# ============================================================
# FEASIBLE VERTICES
# ============================================================

def add_vertex_traces(
    fig: go.Figure,
    problem: LPProblem,
    vertices: Sequence[Point],
    show_labels: bool = False,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Add feasible vertices and their objective values."""

    if len(vertices) == 0:
        return

    x, y = _get_coordinates(vertices)

    labels = [
        format_point(point, formatting)
        for point in vertices
    ]

    hover_text = [
        _point_hover_text(
            problem,
            point,
            formatting,
        )
        for point in vertices
    ]

    fig.add_trace(
        _style_lp_trace(go.Scatter(
            x=x,
            y=y,

            mode=(
                "markers+text"
                if show_labels
                else "markers"
            ),

            name="Feasible vertices",

            marker=get_vertex_marker_style(
                style
            ),

            text=labels,

            textposition="top right",

            customdata=hover_text,

            hovertemplate=(
                "%{customdata}<extra></extra>"
            ),
        ), "vertex", style)
    )


# ============================================================
# OBJECTIVE FUNCTION LINE
# ============================================================

def add_objective_line(
    fig: go.Figure,
    problem: LPProblem,
    objective_value: float,
    bounds: PlotBounds,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Add an objective contour for a given value of Z."""

    if not isfinite(objective_value):

        raise ValueError(
            "Objective value must be finite."
        )

    # A constant objective has no unique contour line.

    if all(
        coefficient == 0
        for coefficient in problem.objective
    ):
        return

    segment = calculate_objective_line(
        problem,
        objective_value,
        bounds,
    )

    if segment is None or len(segment) == 0:
        return

    x, y = _get_coordinates(segment)

    label = (
        "Z = "
        + format_number(
            objective_value,
            formatting,
        )
    )

    fig.add_trace(
        _style_lp_trace(go.Scatter(
            x=x,
            y=y,

            mode=(
                "markers"
                if len(segment) == 1
                else "lines"
            ),

            name=f"Objective: {label}",

            line=get_objective_line_style(
                style
            ),

            marker={
                "color": style.colors.objective,
            },

            text=[label] * len(x),

            hovertemplate=(
                "%{text}<extra></extra>"
            ),
        ), "objective", style)
    )


# ============================================================
# OPTIMAL SOLUTION
# ============================================================

def add_optimal_solution(
    fig: go.Figure,
    problem: LPProblem,
    solution: LPSolution,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Highlight an optimal solution, if available."""

    if not solution.is_optimal:
        return

    if (
        solution.values is None
        or solution.objective_value is None
    ):
        return

    point = (
        solution.values[0],
        solution.values[1],
    )

    label = (
        f"{format_point(point, formatting)}"
        f"<br>Z = "
        f"{format_number(solution.objective_value, formatting)}"
    )

    fig.add_trace(
        _style_lp_trace(go.Scatter(
            x=[point[0]],
            y=[point[1]],

            mode="markers+text",

            name="Optimal solution",

            marker=get_vertex_marker_style(
                style,
                optimal=True,
            ),

            text=[label],

            textposition="top right",

            textfont={
                "color": style.colors.optimal_vertex,
            },

            hovertemplate=(
                "%{text}<extra></extra>"
            ),
        ), "optimal", style)
    )


# ============================================================
# SELECTED VERTEX
# ============================================================

def add_selected_vertex(
    fig: go.Figure,
    problem: LPProblem,
    point: Point,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Highlight a user-selected feasible vertex."""

    hover_text = _point_hover_text(
        problem,
        point,
        formatting,
    )

    fig.add_trace(
        _style_lp_trace(go.Scatter(
            x=[point[0]],
            y=[point[1]],

            mode="markers",

            name="Selected vertex",

            marker=get_vertex_marker_style(
                style,
                selected=True,
            ),

            text=[hover_text],

            hovertemplate=(
                "%{text}<extra></extra>"
            ),
        ), "selected_vertex", style)
    )


# ============================================================
# OBJECTIVE IMPROVEMENT DIRECTION
# ============================================================

def add_objective_direction(
    fig: go.Figure,
    problem: LPProblem,
    bounds: PlotBounds,
    style: VisualizationStyle = DEFAULT_STYLE,
) -> None:
    """Show the direction of objective improvement.

    For maximisation, use the objective gradient.
    For minimisation, use the negative gradient.
    """

    c1, c2 = problem.objective

    # Scale first to avoid unnecessary overflow.

    scale = max(abs(c1), abs(c2))

    if scale == 0:
        return

    c1 /= scale
    c2 /= scale

    norm = hypot(c1, c2)

    direction = (
        1 if problem.sense == "max" else -1
    )

    dx = direction * c1 / norm
    dy = direction * c2 / norm

    x_min, x_max, y_min, y_max = bounds

    width = x_max - x_min
    height = y_max - y_min

    # Place the arrow inside the visible area.

    start_x = x_min + 0.75 * width
    start_y = y_min + 0.75 * height

    length = 0.15 * min(width, height)

    end_x = start_x + length * dx
    end_y = start_y + length * dy

    fig.add_annotation(
        x=end_x,
        y=end_y,

        ax=start_x,
        ay=start_y,

        xref="x",
        yref="y",

        axref="x",
        ayref="y",

        text="",

        showarrow=True,

        arrowhead=3,
        arrowsize=1.5,
        arrowwidth=2.5,

        arrowcolor=(get_plot_palette(style.theme).objective if style == get_style(style.theme) else style.colors.objective),
    )

    fig.add_annotation(
        x=end_x,
        y=end_y,

        xref="x",
        yref="y",

        text=(
            "Increasing Z"
            if problem.sense == "max"
            else "Decreasing Z"
        ),

        showarrow=False,

        yshift=15,

        font={
            "size": style.plot.font_size,
            "color": (get_plot_palette(style.theme).objective if style == get_style(style.theme) else style.colors.objective),
        },
    )


# ============================================================
# SOLUTION STATUS
# ============================================================

def add_solution_status(
    fig: go.Figure,
    solution: LPSolution,
    style: VisualizationStyle = DEFAULT_STYLE,
) -> None:
    """Display non-optimal solution statuses."""

    if solution.status == SolutionStatus.OPTIMAL:
        return

    if solution.status == SolutionStatus.INFEASIBLE:

        color = style.colors.error

    else:

        color = style.colors.warning

    message = format_solution_status(
        solution.status
    )

    fig.add_annotation(
        x=0.5,
        y=0.98,

        xref="paper",
        yref="paper",

        xanchor="center",
        yanchor="top",

        text=message,

        showarrow=False,

        bgcolor=style.colors.background,

        bordercolor=color,
        borderwidth=1,
        borderpad=6,

        font={
            "color": color,
            "size": style.plot.font_size,
        },
    )


# ============================================================
# PLOT LAYOUT
# ============================================================

def apply_plot_layout(
    fig: go.Figure,
    problem: LPProblem,
    bounds: PlotBounds,
    title: str | None = None,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Apply the central LP layout and axis ranges."""

    validate_plot_bounds(bounds)

    if title is None:

        title = (
            problem.name
            or "Linear programming problem"
        )

    fig.update_layout(
        **get_plot_layout(
            title=title,

            x_title=format_variable(
                problem.variables[0],
                formatting,
            ),

            y_title=format_variable(
                problem.variables[1],
                formatting,
            ),

            style=style,
        )
    )

    x_min, x_max, y_min, y_max = bounds

    fig.update_xaxes(
        range=[x_min, x_max],
        autorange=False,
    )

    fig.update_yaxes(
        range=[y_min, y_max],
        autorange=False,
    )


# ============================================================
# MAIN FIGURE FACTORY
# ============================================================

def create_lp_figure(
    problem: LPProblem,
    options: PlotOptions = DEFAULT_PLOT_OPTIONS,
    style: VisualizationStyle = DEFAULT_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
    solution: LPSolution | None = None,
) -> go.Figure:
    """Create a complete two-dimensional LP figure.

    Parameters
    ----------
    problem:
        The linear programming problem.

    options:
        Controls which graphical elements are shown.

    style:
        Central visual configuration.

    formatting:
        Numerical presentation settings.

    solution:
        Optional precomputed solution for this problem.
        If omitted, solve the problem automatically.

    Returns
    -------
    go.Figure
        A complete Plotly figure.
    """

    require_valid_problem(
        problem,
        graphical=True,
    )

    if solution is None:

        solution = solve_graphical(problem)

    bounds = (
        options.bounds
        if options.bounds is not None
        else calculate_plot_bounds(problem)
    )

    validate_plot_bounds(bounds)

    fig = go.Figure()

    # Calculate vertices only when needed.

    vertices = ()

    if (
        options.show_vertices
        or options.selected_vertex is not None
    ):

        vertices = calculate_vertices(problem)

    # --------------------------------------------------------
    # 1. Feasible region
    # --------------------------------------------------------

    if (
        options.show_feasible_region
        and solution.status != SolutionStatus.INFEASIBLE
    ):

        region = calculate_feasible_region(
            problem,
            bounds,
        )

        add_feasible_region(
            fig,
            region,
            style=style,
            formatting=formatting,
        )

    # --------------------------------------------------------
    # 2. Constraint boundaries
    # --------------------------------------------------------

    if options.show_constraints:

        add_constraint_traces(
            fig,
            problem,
            bounds,
            style=style,
            formatting=formatting,
        )

    # --------------------------------------------------------
    # 3. Objective contour
    # --------------------------------------------------------

    if options.show_objective:

        objective_value = options.objective_value

        if (
            objective_value is None
            and solution.is_optimal
        ):

            objective_value = solution.objective_value

        if objective_value is not None:

            add_objective_line(
                fig,
                problem,
                objective_value,
                bounds,
                style=style,
                formatting=formatting,
            )

    # --------------------------------------------------------
    # 4. Feasible vertices
    # --------------------------------------------------------

    if options.show_vertices:

        add_vertex_traces(
            fig,
            problem,
            vertices,
            show_labels=options.show_vertex_labels,
            style=style,
            formatting=formatting,
        )

    # --------------------------------------------------------
    # 5. Selected vertex
    # --------------------------------------------------------

    if options.selected_vertex is not None:

        # Match against actual feasible vertices,
        # allowing for small floating-point differences.

        selected = next(
            (
                point
                for point in vertices
                if all(
                    abs(a - b) <= 1e-8
                    for a, b in zip(
                        point,
                        options.selected_vertex,
                    )
                )
            ),
            None,
        )

        if selected is None:

            raise ValueError(
                "Selected point is not a feasible vertex."
            )

        add_selected_vertex(
            fig,
            problem,
            selected,
            style=style,
            formatting=formatting,
        )

    # --------------------------------------------------------
    # 6. Optimal solution
    # --------------------------------------------------------

    if options.show_optimal_solution:

        add_optimal_solution(
            fig,
            problem,
            solution,
            style=style,
            formatting=formatting,
        )

    # --------------------------------------------------------
    # 7. Objective improvement direction
    # --------------------------------------------------------

    if options.show_objective_direction:

        add_objective_direction(
            fig,
            problem,
            bounds,
            style=style,
        )

    # --------------------------------------------------------
    # 8. Solution status
    # --------------------------------------------------------

    if options.show_status:

        add_solution_status(
            fig,
            solution,
            style=style,
        )

    # --------------------------------------------------------
    # 9. Apply central layout
    # --------------------------------------------------------

    apply_plot_layout(
        fig,
        problem,
        bounds,
        title=options.title,
        style=style,
        formatting=formatting,
    )


    theme = style.theme

    apply_plot_theme(
        fig,
        theme=theme,
    )

    return fig