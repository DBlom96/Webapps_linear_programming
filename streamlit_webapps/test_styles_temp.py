
import plotly.graph_objects as go

from examples.lp_problems import get_problem

from core.geometry import (
    calculate_vertices,
    calculate_plot_bounds,
    calculate_feasible_region,
    calculate_constraint_line,
    calculate_objective_line,
)

from core.solver import solve_graphical

from visualization.formatting import (
    format_constraint,
    format_point,
    format_number,
    format_variable,
)

from visualization.styles import (
    get_style,
    get_plot_layout,
    get_plot_config,
    get_constraint_line_style,
    get_feasible_region_style,
    get_vertex_marker_style,
    get_objective_line_style,
)


# ============================================================
# PROBLEM AND STYLE
# ============================================================

problem = get_problem("basic_max")

style = get_style("light")

solution = solve_graphical(problem)

bounds = calculate_plot_bounds(problem)

vertices = calculate_vertices(problem)

region = calculate_feasible_region(
    problem,
    bounds,
)


# ============================================================
# CREATE FIGURE
# ============================================================

fig = go.Figure()


# ============================================================
# FEASIBLE REGION
# ============================================================

if len(region) >= 3:

    fig.add_trace(
        go.Scatter(
            x=[point[0] for point in region],
            y=[point[1] for point in region],

            mode="lines",

            name="Feasible region",

            **get_feasible_region_style(style),
        )
    )


# ============================================================
# CONSTRAINT LINES
# ============================================================

for index, constraint in enumerate(
    problem.constraints
):

    segment = calculate_constraint_line(
        constraint,
        bounds,
    )

    if segment is None:
        continue

    fig.add_trace(
        go.Scatter(
            x=[point[0] for point in segment],
            y=[point[1] for point in segment],

            mode="lines",

            name=format_constraint(
                constraint,
                variable_names=problem.variables,
            ),

            line=get_constraint_line_style(
                index,
                style,
            ),
        )
    )


# ============================================================
# FEASIBLE VERTICES
# ============================================================

if vertices:

    fig.add_trace(
        go.Scatter(
            x=[point[0] for point in vertices],
            y=[point[1] for point in vertices],

            mode="markers",

            name="Feasible vertices",

            marker=get_vertex_marker_style(style),

            text=[
                format_point(point)
                for point in vertices
            ],

            hovertemplate=(
                "%{text}<extra></extra>"
            ),
        )
    )


# ============================================================
# OPTIMAL SOLUTION
# ============================================================

if (
    solution.is_optimal
    and solution.values is not None
    and solution.objective_value is not None
):

    x, y = solution.values

    objective_line = calculate_objective_line(
        problem,
        solution.objective_value,
        bounds,
    )

    if objective_line is not None:

        fig.add_trace(
            go.Scatter(
                x=[
                    point[0]
                    for point in objective_line
                ],

                y=[
                    point[1]
                    for point in objective_line
                ],

                mode="lines",

                name="Optimal objective line",

                line=get_objective_line_style(style),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[x],
            y=[y],

            mode="markers+text",

            name="Optimal solution",

            marker=get_vertex_marker_style(
                style,
                optimal=True,
            ),

            text=[
                f"Z = "
                f"{format_number(solution.objective_value)}"
            ],

            textposition="top right",
        )
    )


# ============================================================
# APPLY CENTRAL LAYOUT
# ============================================================

fig.update_layout(
    **get_plot_layout(
        title=problem.name,

        x_title=format_variable(
            problem.variables[0]
        ),

        y_title=format_variable(
            problem.variables[1]
        ),

        style=style,
    )
)

x_min, x_max, y_min, y_max = bounds

fig.update_xaxes(
    range=[x_min, x_max],
)

fig.update_yaxes(
    range=[y_min, y_max],
)


# ============================================================
# DISPLAY FIGURE
# ============================================================

fig.show(
    config=get_plot_config(),
)
