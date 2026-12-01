
"""
components/result_panels.py

Reusable presentation components for LP
solution statuses.

No mathematical calculations or solver calls
are performed in this module.
"""

from dataclasses import dataclass
from html import escape

import streamlit as st

from core.models import (
    LPSolution,
    SolutionStatus,
)

from components.ui_style import (
    MessageType,
    render_message,
)


# ============================================================
# STATUS PRESENTATION
# ============================================================

@dataclass(frozen=True)
class SolutionStatusInformation:
    """Educational presentation of a solver status."""

    title: str

    description: str

    guidance: str

    message_type: MessageType

    css_class: str

    icon: str


STATUS_INFORMATION = {

    SolutionStatus.OPTIMAL:
        SolutionStatusInformation(
            title="Optimal solution found",
            description=(
                "A feasible solution with the best "
                "attainable objective value has "
                "been identified."
            ),
            guidance=(
                "Examine the decision variables "
                "and the binding constraints."
            ),
            message_type="success",
            css_class="lp-result-success",
            icon=":material/check_circle:",
        ),

    SolutionStatus.INFEASIBLE:
        SolutionStatusInformation(
            title="Infeasible problem",
            description=(
                "No decision vector satisfies "
                "all constraints simultaneously."
            ),
            guidance=(
                "Investigate whether some "
                "constraints are incompatible."
            ),
            message_type="error",
            css_class="lp-result-error",
            icon=":material/cancel:",
        ),

    SolutionStatus.UNBOUNDED:
        SolutionStatusInformation(
            title="Unbounded problem",
            description=(
                "The objective function can "
                "improve indefinitely without "
                "violating the constraints."
            ),
            guidance=(
                "Investigate whether the constraints "
                "restrict the improving direction."
            ),
            message_type="warning",
            css_class="lp-result-warning",
            icon=":material/warning:",
        ),

    SolutionStatus.ITERATION_LIMIT:
        SolutionStatusInformation(
            title="Iteration limit reached",
            description=(
                "The solver stopped before "
                "establishing a final solution status."
            ),
            guidance=(
                "Review the iteration limit "
                "and solver settings."
            ),
            message_type="warning",
            css_class="lp-result-warning",
            icon=":material/timer:",
        ),

    SolutionStatus.NUMERICAL_ERROR:
        SolutionStatusInformation(
            title="Numerical error",
            description=(
                "The solver could not reliably "
                "complete the calculation."
            ),
            guidance=(
                "Review coefficient scaling "
                "and numerical tolerance."
            ),
            message_type="error",
            css_class="lp-result-error",
            icon=":material/error:",
        ),
}


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ResultPanelOptions:
    """Configure solution status presentation."""

    show_guidance: bool = True

    show_solver_message: bool = False

    use_custom_style: bool = True


DEFAULT_RESULT_PANEL_OPTIONS = ResultPanelOptions()


# ============================================================
# PURE HELPERS
# ============================================================

def get_solution_status_information(
    status: SolutionStatus,
) -> SolutionStatusInformation:
    """Return the presentation for a solution status."""

    try:

        return STATUS_INFORMATION[status]

    except KeyError:

        raise ValueError(
            f"Unknown solution status: {status!r}"
        ) from None


def build_solution_status_html(
    status: SolutionStatus,
    options: ResultPanelOptions = (
        DEFAULT_RESULT_PANEL_OPTIONS
    ),
) -> str:
    """Build escaped HTML for a solution status panel."""

    information = (
        get_solution_status_information(
            status
        )
    )

    guidance = ""

    if options.show_guidance:

        guidance = (
            '<div class="lp-result-guidance">'
            f"{escape(information.guidance)}"
            "</div>"
        )

    return (
        '<div class="lp-result-panel '
        f'{information.css_class}" role="status">'
        '<div class="lp-result-title">'
        f"{escape(information.title)}"
        "</div>"
        '<div class="lp-result-description">'
        f"{escape(information.description)}"
        "</div>"
        f"{guidance}"
        "</div>"
    )


# ============================================================
# STREAMLIT PRESENTATION
# ============================================================

def render_solution_status_panel(
    solution: LPSolution,
    options: ResultPanelOptions = (
        DEFAULT_RESULT_PANEL_OPTIONS
    ),
) -> None:
    """Render a solution status without solving the LP."""

    information = (
        get_solution_status_information(
            solution.status
        )
    )

    if options.use_custom_style:

        st.markdown(
            build_solution_status_html(
                solution.status,
                options,
            ),
            unsafe_allow_html=True,
        )

    else:

        message = (
            f"**{information.title}**\n\n"
            f"{information.description}"
        )

        if options.show_guidance:

            message += (
                f"\n\n{information.guidance}"
            )

        render_message(
            message,
            message_type=information.message_type,
            icon=information.icon,
        )

    if (
        options.show_solver_message
        and solution.message
    ):

        st.caption(
            solution.message
        )
