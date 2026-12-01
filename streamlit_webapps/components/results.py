
"""
components/results.py

Reusable analysis and presentation of linear
programming results in Streamlit.

Supports graphical and simplex solutions,
vertex evaluation, constraint analysis,
slack and surplus values, and educational
visibility settings.

This module does not solve LP problems.
"""

from dataclasses import dataclass
from math import fsum, hypot, isfinite
from typing import Sequence

import pandas as pd
import streamlit as st

from core.models import (
    Constraint,
    LPProblem,
    LPSolution,
    SolutionStatus,
)

from core.validation import require_valid_problem

from core.geometry import (
    calculate_vertices,
    evaluate_objective,
)

from components.result_panels import (
    ResultPanelOptions,
    render_solution_status_panel,
)

from visualization.formatting import (
    DEFAULT_FORMAT,
    FormatOptions,
    format_constraint,
    format_number,
    format_variable,
    format_solution_status,
)


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_TOLERANCE = 1e-9


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ResultsOptions:
    """Control the presentation of LP results."""

    show_status: bool = True

    show_solution: bool = True

    show_objective_value: bool = True

    show_vertex_table: bool = True

    show_constraint_analysis: bool = True

    show_non_negativity: bool = False

    show_solver_message: bool = False

    reveal_solution: bool = True

    tolerance: float = DEFAULT_TOLERANCE

    def __post_init__(self):

        if (
            not isfinite(self.tolerance)
            or self.tolerance <= 0
        ):

            raise ValueError(
                "Tolerance must be finite and positive."
            )


DEFAULT_RESULTS_OPTIONS = ResultsOptions()


# ============================================================
# ANALYSIS DATA MODELS
# ============================================================

@dataclass(frozen=True)
class ConstraintAnalysis:
    """Evaluation of one constraint at a solution."""

    constraint: Constraint

    lhs: float

    rhs: float

    slack: float | None

    surplus: float | None

    residual: float

    is_binding: bool

    is_satisfied: bool


@dataclass(frozen=True)
class VertexAnalysis:
    """Objective evaluation of a feasible vertex."""

    index: int

    point: tuple[float, float]

    objective_value: float

    is_optimal: bool


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _validate_tolerance(
    tolerance: float,
) -> None:

    if not isfinite(tolerance) or tolerance <= 0:

        raise ValueError(
            "Tolerance must be finite and positive."
        )


def _validate_values(
    values: Sequence[float],
    n_variables: int,
) -> None:

    if len(values) != n_variables:

        raise ValueError(
            "Number of solution values does not "
            "match the number of decision variables."
        )

    if not all(isfinite(value) for value in values):

        raise ValueError(
            "Solution values must be finite."
        )


def _clean_zero(
    value: float,
    tolerance: float,
) -> float:
    """Remove negligible residuals near zero."""

    return (
        0.0
        if abs(value) <= tolerance
        else float(value)
    )


# ============================================================
# CONSTRAINT ANALYSIS
# ============================================================

def analyse_constraint(
    constraint: Constraint,
    values: Sequence[float],
    tolerance: float = DEFAULT_TOLERANCE,
) -> ConstraintAnalysis:
    """Evaluate a constraint at a given solution.

    Slack:
        RHS - LHS for <= constraints.

    Surplus:
        LHS - RHS for >= constraints.

    Residual:
        LHS - RHS for all constraint types.

    Binding and feasibility checks use a
    coefficient-scaled numerical tolerance.
    """

    _validate_tolerance(tolerance)

    _validate_values(
        values,
        len(constraint.coefficients),
    )

    if constraint.sense not in ("<=", ">=", "="):

        raise ValueError(
            "Unknown constraint sense."
        )

    if not all(
        isfinite(coefficient)
        for coefficient in constraint.coefficients
    ) or not isfinite(constraint.rhs):

        raise ValueError(
            "Constraint coefficients and RHS "
            "must be finite."
        )

    lhs = fsum(
        coefficient * value

        for coefficient, value in zip(
            constraint.coefficients,
            values,
        )
    )

    rhs = float(constraint.rhs)

    residual = lhs - rhs

    coefficient_norm = hypot(
        *constraint.coefficients
    )

    # A zero-coefficient constraint is evaluated
    # exactly, because its residual is constant.

    effective_tolerance = (
        tolerance * coefficient_norm
    )

    is_binding = (
        abs(residual) <= effective_tolerance
    )

    slack = None
    surplus = None

    if constraint.sense == "<=":

        slack = _clean_zero(
            -residual,
            effective_tolerance,
        )

        is_satisfied = (
            residual <= effective_tolerance
        )

    elif constraint.sense == ">=":

        surplus = _clean_zero(
            residual,
            effective_tolerance,
        )

        is_satisfied = (
            residual >= -effective_tolerance
        )

    else:

        is_satisfied = is_binding

    return ConstraintAnalysis(
        constraint=constraint,

        lhs=lhs,

        rhs=rhs,

        slack=slack,

        surplus=surplus,

        residual=_clean_zero(
            residual,
            effective_tolerance,
        ),

        is_binding=is_binding,

        is_satisfied=is_satisfied,
    )


def analyse_constraints(
    problem: LPProblem,
    values: Sequence[float],
    include_non_negativity: bool = False,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[ConstraintAnalysis, ...]:
    """Analyse all constraints at a given solution."""

    require_valid_problem(problem)

    _validate_tolerance(tolerance)

    _validate_values(
        values,
        problem.n_variables,
    )

    constraints = list(
        problem.constraints
    )

    if include_non_negativity:

        for index, variable in enumerate(
            problem.variables
        ):

            coefficients = tuple(
                1.0 if j == index else 0.0

                for j in range(
                    problem.n_variables
                )
            )

            constraints.append(
                Constraint(
                    coefficients=coefficients,

                    sense=">=",

                    rhs=0.0,

                    name=f"Non-negativity {variable}",
                )
            )

    return tuple(
        analyse_constraint(
            constraint,
            values,
            tolerance,
        )

        for constraint in constraints
    )


def get_binding_constraints(
    analyses: Sequence[ConstraintAnalysis],
) -> tuple[ConstraintAnalysis, ...]:
    """Return all binding constraints."""

    return tuple(
        analysis

        for analysis in analyses

        if analysis.is_binding
    )


# ============================================================
# VERTEX ANALYSIS
# ============================================================

def analyse_vertices(
    problem: LPProblem,
    solution: LPSolution | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[VertexAnalysis, ...]:
    """Evaluate all feasible vertices of a 2D LP.

    Optimal vertices are identified only when
    a confirmed optimal solution is supplied.

    Multiple optimal vertices are supported.
    """

    require_valid_problem(
        problem,
        graphical=True,
    )

    _validate_tolerance(tolerance)

    vertices = calculate_vertices(
        problem,
        tolerance,
    )

    optimal_value = None

    if (
        solution is not None
        and solution.is_optimal
        and solution.objective_value is not None
    ):

        optimal_value = solution.objective_value

        if not isfinite(optimal_value):

            raise ValueError(
                "Optimal objective value must be finite."
            )

    analyses = []

    for index, point in enumerate(
        vertices,
        start=1,
    ):

        value = evaluate_objective(
            point,
            problem,
        )

        is_optimal = False

        if optimal_value is not None:

            # Scale the comparison by the size of
            # the objective function terms.

            objective_scale = max(
                abs(optimal_value),

                fsum(
                    abs(c * x)

                    for c, x in zip(
                        problem.objective,
                        point,
                    )
                ),
            )

            is_optimal = (
                abs(value - optimal_value)
                <= tolerance * objective_scale
            )

        analyses.append(
            VertexAnalysis(
                index=index,

                point=point,

                objective_value=value,

                is_optimal=is_optimal,
            )
        )

    return tuple(analyses)


# ============================================================
# DATAFRAME CONSTRUCTION
# ============================================================

def create_vertex_dataframe(
    problem: LPProblem,
    analyses: Sequence[VertexAnalysis],
    formatting: FormatOptions = DEFAULT_FORMAT,
    show_objective_values: bool = True,
    show_optimal: bool = True,
) -> pd.DataFrame:
    """Create a presentation-ready vertex table."""

    require_valid_problem(
        problem,
        graphical=True,
    )

    # Prefix variable labels to avoid collisions
    # with reserved column names.

    variable_labels = [
        f"Variable: {format_variable(name, formatting)}"

        for name in problem.variables
    ]

    columns = [
        "Vertex",
        *variable_labels,
    ]

    if show_objective_values:

        columns.append("Z")

    if show_optimal:

        columns.append("Status")

    rows = []

    for analysis in analyses:

        row = [
            f"V{analysis.index}",

            *[
                format_number(
                    value,
                    formatting,
                )

                for value in analysis.point
            ],
        ]

        if show_objective_values:

            row.append(
                format_number(
                    analysis.objective_value,
                    formatting,
                )
            )

        if show_optimal:

            row.append(
                "Optimal"
                if analysis.is_optimal
                else "Feasible"
            )

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=columns,
    )


def create_constraint_dataframe(
    problem: LPProblem,
    analyses: Sequence[ConstraintAnalysis],
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> pd.DataFrame:
    """Create a presentation-ready constraint table."""

    columns = [
        "Constraint",
        "LHS",
        "RHS",
        "Slack",
        "Surplus",
        "Residual",
        "Binding",
        "Satisfied",
    ]

    rows = []

    for analysis in analyses:

        rows.append(
            {
                "Constraint": format_constraint(
                    analysis.constraint,

                    variable_names=problem.variables,

                    options=formatting,

                    include_name=True,
                ),

                "LHS": format_number(
                    analysis.lhs,
                    formatting,
                ),

                "RHS": format_number(
                    analysis.rhs,
                    formatting,
                ),

                "Slack": (
                    format_number(
                        analysis.slack,
                        formatting,
                    )

                    if analysis.slack is not None
                    else "—"
                ),

                "Surplus": (
                    format_number(
                        analysis.surplus,
                        formatting,
                    )

                    if analysis.surplus is not None
                    else "—"
                ),

                "Residual": format_number(
                    analysis.residual,
                    formatting,
                ),

                "Binding": (
                    "Yes"
                    if analysis.is_binding
                    else "No"
                ),

                "Satisfied": (
                    "Yes"
                    if analysis.is_satisfied
                    else "No"
                ),
            }
        )

    return pd.DataFrame(
        rows,
        columns=columns,
    )


# ============================================================
# SOLUTION STATUS
# ============================================================

def render_solution_status(
    solution: LPSolution,
    show_solver_message: bool = False,
) -> None:
    """Render the shared solution status panel."""

    render_solution_status_panel(
        solution,
        options=ResultPanelOptions(
            show_guidance=True,
            show_solver_message=show_solver_message,
        ),
    )

# ============================================================
# SOLUTION SUMMARY
# ============================================================

def render_solution_summary(
    problem: LPProblem,
    solution: LPSolution,
    show_variables: bool = True,
    show_objective_value: bool = True,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Display optimal decision variables and Z."""

    if not solution.is_optimal:

        return

    if solution.values is None:

        return

    _validate_values(
        solution.values,
        problem.n_variables,
    )

    metrics = []

    if show_variables:

        for name, value in zip(
            problem.variables,
            solution.values,
        ):

            metrics.append(
                (
                    format_variable(
                        name,
                        formatting,
                    ),

                    format_number(
                        value,
                        formatting,
                    ),
                )
            )

    if (
        show_objective_value
        and solution.objective_value is not None
    ):

        metrics.append(
            (
                "Optimal Z",

                format_number(
                    solution.objective_value,
                    formatting,
                ),
            )
        )

    if not metrics:

        return

    st.markdown("#### Optimal solution")

    # Limit the number of metrics per row.

    for start in range(
        0,
        len(metrics),
        4,
    ):

        batch = metrics[start:start + 4]

        columns = st.columns(
            len(batch)
        )

        for column, (label, value) in zip(
            columns,
            batch,
        ):

            column.metric(
                label=label,
                value=value,
            )


# ============================================================
# VERTEX TABLE
# ============================================================

def render_vertex_table(
    problem: LPProblem,
    solution: LPSolution | None = None,
    formatting: FormatOptions = DEFAULT_FORMAT,
    show_objective_values: bool = True,
    show_optimal: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    """Display feasible vertices and objective values."""

    if not problem.is_2d:

        return

    st.markdown("#### Feasible vertices")

    analyses = analyse_vertices(
        problem,

        solution=solution,

        tolerance=tolerance,
    )

    if not analyses:

        st.info(
            "No feasible vertices found."
        )

        return

    df = create_vertex_dataframe(
        problem,

        analyses,

        formatting=formatting,

        show_objective_values=show_objective_values,

        show_optimal=show_optimal,
    )

    if show_optimal:

        def highlight_optimal(row):

            if row["Status"] == "Optimal":

                return [
                    "background-color: rgba(22, 163, 74, 0.15); "
                    "font-weight: bold"
                ] * len(row)

            return [""] * len(row)

        display_data = df.style.apply(
            highlight_optimal,
            axis=1,
        )

    else:

        display_data = df

    st.dataframe(
        display_data,

        hide_index=True,

        width="stretch",
    )

    st.caption(
        f"{len(analyses)} feasible vertices."
    )

    if show_optimal:

        optimal_count = sum(
            analysis.is_optimal

            for analysis in analyses
        )

        if optimal_count > 1:

            st.info(
                f"{optimal_count} optimal vertices found. "
                "Convex combinations of these vertices "
                "are also optimal."
            )


# ============================================================
# CONSTRAINT ANALYSIS PRESENTATION
# ============================================================

def render_constraint_analysis(
    problem: LPProblem,
    values: Sequence[float],
    formatting: FormatOptions = DEFAULT_FORMAT,
    include_non_negativity: bool = False,
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    """Display constraint activity at a given solution."""

    st.markdown("#### Constraint analysis")

    analyses = analyse_constraints(
        problem,

        values,

        include_non_negativity=include_non_negativity,

        tolerance=tolerance,
    )

    if not analyses:

        st.info(
            "No explicit constraints to analyse."
        )

        return

    df = create_constraint_dataframe(
        problem,

        analyses,

        formatting=formatting,
    )

    # Hide columns that are not applicable.

    if all(
        analysis.slack is None

        for analysis in analyses
    ):

        df = df.drop(columns=["Slack"])

    if all(
        analysis.surplus is None

        for analysis in analyses
    ):

        df = df.drop(columns=["Surplus"])

    if not any(
        analysis.constraint.sense == "="

        for analysis in analyses
    ):

        df = df.drop(columns=["Residual"])

    def highlight_constraints(row):

        if row["Satisfied"] == "No":

            style = (
                "background-color: "
                "rgba(220, 38, 38, 0.15)"
            )

        elif row["Binding"] == "Yes":

            style = (
                "background-color: "
                "rgba(22, 163, 74, 0.15)"
            )

        else:

            style = ""

        return [style] * len(row)

    st.dataframe(
        df.style.apply(
            highlight_constraints,
            axis=1,
        ),

        hide_index=True,

        width="stretch",
    )

    binding = get_binding_constraints(
        analyses
    )

    st.caption(
        f"{len(binding)} of {len(analyses)} "
        "constraints are binding."
    )

    if any(
        not analysis.is_satisfied

        for analysis in analyses
    ):

        st.warning(
            "One or more constraints are violated "
            "at the supplied point."
        )

    with st.expander(
        "Understanding slack and surplus"
    ):

        st.markdown(
            """
            **Slack:** unused capacity in a
            less-than-or-equal constraint.

            **Surplus:** the amount by which a
            greater-than-or-equal constraint
            exceeds its minimum requirement.

            **Residual:** the difference between
            the left-hand and right-hand sides.

            **Binding constraint:** a constraint
            whose left-hand and right-hand sides
            are equal within numerical tolerance.
            """
        )

        st.latex(
            r"\text{Slack}=b_i-a_i^Tx"
        )

        st.latex(
            r"\text{Surplus}=a_i^Tx-b_i"
        )


# ============================================================
# MAIN RESULTS COMPONENT
# ============================================================

def render_results(
    problem: LPProblem,
    solution: LPSolution,
    options: ResultsOptions = DEFAULT_RESULTS_OPTIONS,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Render a complete LP results component.

    Works with solutions from either the graphical
    method or the simplex method.

    Vertex enumeration is available only for
    two-dimensional problems.
    """

    require_valid_problem(problem)

    st.markdown("### Optimisation results")

    # Educational mode: do not disclose the
    # solution status or optimal objective value.

    if not options.reveal_solution:

        st.info(
            "The solution is hidden. "
            "Try to solve the problem yourself."
        )

        if (
            options.show_vertex_table
            and problem.is_2d
        ):

            render_vertex_table(
                problem,

                solution=None,

                formatting=formatting,

                show_objective_values=False,

                show_optimal=False,

                tolerance=options.tolerance,
            )

        return

    # --------------------------------------------------------
    # 1. Solution status
    # --------------------------------------------------------

    if options.show_status:

        render_solution_status(
            solution,

            show_solver_message=(
                options.show_solver_message
            ),
        )

    # --------------------------------------------------------
    # 2. Optimal solution summary
    # --------------------------------------------------------

    if (
        solution.is_optimal
        and (
            options.show_solution
            or options.show_objective_value
        )
    ):

        render_solution_summary(
            problem,

            solution,

            show_variables=options.show_solution,

            show_objective_value=(
                options.show_objective_value
            ),

            formatting=formatting,
        )

    # --------------------------------------------------------
    # 3. Feasible vertices
    # --------------------------------------------------------

    if (
        options.show_vertex_table

        and problem.is_2d

        and solution.status in (
            SolutionStatus.OPTIMAL,
            SolutionStatus.UNBOUNDED,
        )
    ):

        st.divider()

        render_vertex_table(
            problem,

            solution=solution,

            formatting=formatting,

            show_objective_values=(
                options.show_objective_value
            ),

            show_optimal=options.show_solution,

            tolerance=options.tolerance,
        )

    # --------------------------------------------------------
    # 4. Constraint analysis
    # --------------------------------------------------------

    if (
        options.show_constraint_analysis

        and options.show_solution

        and solution.is_optimal

        and solution.values is not None
    ):

        st.divider()

        render_constraint_analysis(
            problem,

            solution.values,

            formatting=formatting,

            include_non_negativity=(
                options.show_non_negativity
            ),

            tolerance=options.tolerance,
        )
