
"""
components/simplex_results.py

Reusable presentation and analysis of simplex results.

This module combines general LP result presentation,
simplex statistics, alternative optima analysis and
independent numerical verification.
"""

from dataclasses import dataclass
from math import isfinite

import streamlit as st

from core.models import (
    AlternativeOptimaStatus,
    LPProblem,
    SimplexResult,
    SolutionStatus,
)

from core.simplex_analysis import (
    AlternativeOptimaReport,
    VerificationReport,
    analyse_alternative_optima,
    verify_simplex_result,
)

from components.results import (
    ResultsOptions,
    render_results,
)

from components.session import (
    get_display_preferences,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from components.display_settings import (
    get_formatting,
)

from visualization.formatting import (
    DEFAULT_FORMAT,
    FormatOptions,
    format_number,
    format_point,
    format_solution_status,
)


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_TOLERANCE = 1e-9

DEFAULT_RELATIVE_TOLERANCE = 1e-9


# ============================================================
# COMPONENT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class SimplexResultsOptions:
    """Configure the simplex results component."""

    show_heading: bool = True

    heading: str = "3. Results"

    show_general_results: bool = True

    show_vertex_table: bool = False

    show_statistics: bool = True

    show_degeneracy: bool = True

    show_alternative_optima: bool = True

    show_verification: bool = True

    show_solver_message: bool = False

    tolerance: float = DEFAULT_TOLERANCE

    relative_tolerance: float = (
        DEFAULT_RELATIVE_TOLERANCE
    )

    def __post_init__(self) -> None:

        for name, value in (
            ("tolerance", self.tolerance),
            (
                "relative_tolerance",
                self.relative_tolerance,
            ),
        ):

            if not isfinite(value) or value < 0:

                raise ValueError(
                    f"{name} must be finite "
                    "and non-negative."
                )


DEFAULT_SIMPLEX_RESULTS_OPTIONS = (
    SimplexResultsOptions()
)


ALGEBRAIC_SIMPLEX_RESULTS_OPTIONS = (
    SimplexResultsOptions(
        heading="3. Results and analysis",
        show_vertex_table=False,
    )
)


GRAPHICAL_SIMPLEX_RESULTS_OPTIONS = (
    SimplexResultsOptions(
        show_vertex_table=True,
    )
)


# ============================================================
# STATISTICS MODEL
# ============================================================

@dataclass(frozen=True)
class SimplexStatistics:
    """Summary of a completed simplex computation."""

    n_steps: int

    n_iterations: int

    n_phase_one_iterations: int

    n_phase_two_iterations: int

    n_degenerate_steps: int

    n_degenerate_pivots: int

    used_phase_one: bool

    status: SolutionStatus

    @property
    def has_degeneracy(self) -> bool:
        """Return whether degeneracy was encountered."""

        return (
            self.n_degenerate_steps > 0
            or self.n_degenerate_pivots > 0
        )

    @property
    def degeneracy_percentage(self) -> float:
        """Percentage of pivots that were degenerate."""

        if self.n_iterations == 0:

            return 0.0

        return (
            100.0
            * self.n_degenerate_pivots
            / self.n_iterations
        )


# ============================================================
# PURE HELPER FUNCTIONS
# ============================================================

def is_final_step(
    result: SimplexResult,
    state: SimplexControlsState | None,
) -> bool:
    """Return whether the final snapshot is selected."""

    if state is None or not result.steps:

        return False

    return (
        state.step_index
        == len(result.steps) - 1
    )


def can_reveal_results(
    result: SimplexResult,
    state: SimplexControlsState | None,
    reveal_solution: bool = True,
) -> bool:
    """Determine whether final results may be displayed."""

    if not reveal_solution:

        return False

    if state is None:

        return False

    if not result.steps:

        return False

    if not (
        0 <= state.step_index < len(result.steps)
    ):

        return False

    if state.mode == "demonstration":

        return True

    if state.mode == "practice":

        return is_final_step(
            result,
            state,
        )

    return False


def calculate_simplex_statistics(
    result: SimplexResult,
) -> SimplexStatistics:
    """Extract statistics from an existing simplex result."""

    return SimplexStatistics(
        n_steps=len(result.steps),

        n_iterations=result.n_iterations,

        n_phase_one_iterations=(
            result.n_phase_one_iterations
        ),

        n_phase_two_iterations=(
            result.n_phase_two_iterations
        ),

        n_degenerate_steps=len(
            result.degenerate_steps
        ),

        n_degenerate_pivots=len(
            result.degenerate_pivots
        ),

        used_phase_one=result.used_phase_one,

        status=result.status,
    )


# ============================================================
# GENERAL RESULTS CONFIGURATION
# ============================================================

def build_results_options(
    problem: LPProblem,
    options: SimplexResultsOptions = (
        DEFAULT_SIMPLEX_RESULTS_OPTIONS
    ),
    *,
    show_constraint_analysis: bool = True,
    show_non_negativity: bool = False,
) -> ResultsOptions:
    """Configure the general LP results component."""

    return ResultsOptions(
        show_status=True,

        show_solution=True,

        show_objective_value=True,

        show_vertex_table=(
            options.show_vertex_table
            and problem.is_2d
        ),

        show_constraint_analysis=(
            show_constraint_analysis
        ),

        show_non_negativity=(
            show_non_negativity
        ),

        show_solver_message=(
            options.show_solver_message
        ),

        reveal_solution=True,

        tolerance=options.tolerance,
    )


# ============================================================
# SIMPLEX STATISTICS
# ============================================================

def render_simplex_statistics(
    result: SimplexResult,
) -> SimplexStatistics:
    """Render the main simplex statistics."""

    statistics = calculate_simplex_statistics(
        result
    )

    st.subheader(
        "Simplex statistics"
    )

    columns = st.columns(4)

    columns[0].metric(
        "Total pivots",
        statistics.n_iterations,
    )

    columns[1].metric(
        "Phase I pivots",
        statistics.n_phase_one_iterations,
    )

    columns[2].metric(
        "Phase II pivots",
        statistics.n_phase_two_iterations,
    )

    columns[3].metric(
        "Degenerate pivots",
        statistics.n_degenerate_pivots,
    )

    st.caption(
        f"Tableau snapshots: {statistics.n_steps}"
    )

    if statistics.used_phase_one:

        st.caption(
            "Phase I was required to establish "
            "an initial feasible basis."
        )

    else:

        st.caption(
            "An initial feasible basis was "
            "available without Phase I."
        )

    return statistics


# ============================================================
# DEGENERACY ANALYSIS
# ============================================================

def render_degeneracy_analysis(
    statistics: SimplexStatistics,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Explain degeneracy in the simplex computation."""

    st.subheader(
        "Degeneracy analysis"
    )

    if not statistics.has_degeneracy:

        st.success(
            "No degenerate bases or pivots "
            "were encountered."
        )

        return

    columns = st.columns(3)

    columns[0].metric(
        "Degenerate snapshots",
        statistics.n_degenerate_steps,
    )

    columns[1].metric(
        "Degenerate pivots",
        statistics.n_degenerate_pivots,
    )

    columns[2].metric(
        "Degenerate pivot rate",
        (
            format_number(
                statistics.degeneracy_percentage,
                formatting,
            )
            + "%"
        ),
    )

    st.info(
        "A basis is degenerate when at least "
        "one basic variable has value zero "
        "within the numerical tolerance."
    )

    if statistics.n_degenerate_pivots > 0:

        st.caption(
            "A degenerate pivot changes the basis "
            "without changing the current full "
            "basic solution."
        )


# ============================================================
# ALTERNATIVE OPTIMA
# ============================================================

def render_alternative_optima_report(
    report: AlternativeOptimaReport,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Present an existing alternative optima report."""

    if (
        report.status
        == AlternativeOptimaStatus.NOT_APPLICABLE
    ):

        st.info(
            "Alternative optima analysis is "
            "not applicable."
        )

    elif (
        report.status
        == AlternativeOptimaStatus.UNIQUE
    ):

        st.success(
            "The optimal solution is unique "
            "within the numerical tolerance."
        )

    elif (
        report.status
        == AlternativeOptimaStatus.MULTIPLE
    ):

        st.warning(
            "Multiple optimal solutions exist."
        )

    elif (
        report.status
        == AlternativeOptimaStatus.INCONCLUSIVE
    ):

        st.warning(
            "The uniqueness of the optimal "
            "solution could not be established."
        )

    if report.candidate_variables:

        st.write(
            "Non-basic variables with zero "
            "reduced cost:"
        )

        st.write(
            ", ".join(
                report.candidate_variables
            )
        )

    if report.alternative_solution is not None:

        st.metric(
            "Alternative optimal solution",
            format_point(
                report.alternative_solution,
                formatting,
            ),
        )

    if report.direction is not None:

        st.write(
            "Alternative solution direction: "
            + format_point(
                report.direction,
                formatting,
            )
        )

    if report.message:

        st.caption(
            report.message
        )


def render_alternative_optima(
    problem: LPProblem,
    result: SimplexResult,
    formatting: FormatOptions = DEFAULT_FORMAT,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    relative_tolerance: float = (
        DEFAULT_RELATIVE_TOLERANCE
    ),
) -> AlternativeOptimaReport:
    """Analyse and present alternative optimal solutions."""

    st.subheader(
        "Alternative optimal solutions"
    )

    report = analyse_alternative_optima(
        problem,
        result,
        tolerance=tolerance,
        relative_tolerance=relative_tolerance,
    )

    render_alternative_optima_report(
        report,
        formatting,
    )

    return report


# ============================================================
# INDEPENDENT NUMERICAL VERIFICATION
# ============================================================

def render_verification_report(
    report: VerificationReport,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> None:
    """Present the independent numerical verification."""

    if report.is_verified:

        st.success(
            "The simplex result has been "
            "independently verified by SciPy."
        )

    elif not report.status_matches:

        st.error(
            "The simplex solver and SciPy "
            "returned different solution statuses."
        )

    elif report.simplex_status == SolutionStatus.OPTIMAL:

        st.error(
            "The optimal simplex result could "
            "not be independently verified."
        )

    else:

        st.warning(
            "Independent verification "
            "was inconclusive."
        )

    columns = st.columns(2)

    columns[0].metric(
        "Simplex status",
        format_solution_status(
            report.simplex_status
        ),
    )

    columns[1].metric(
        "SciPy status",
        format_solution_status(
            report.reference_status
        ),
    )

    if report.objective_matches is not None:

        st.write(
            "Objective values match: "
            + (
                "Yes"
                if report.objective_matches
                else "No"
            )
        )

    if report.objective_error is not None:

        st.metric(
            "Absolute objective error",
            format_number(
                report.objective_error,
                formatting,
            ),
        )

    if report.feasibility is not None:

        feasibility = report.feasibility

        st.write(
            "Simplex solution is feasible: "
            + (
                "Yes"
                if feasibility.is_feasible
                else "No"
            )
        )

        columns = st.columns(2)

        columns[0].metric(
            "Maximum constraint violation",
            format_number(
                feasibility.max_constraint_violation,
                formatting,
            ),
        )

        columns[1].metric(
            "Maximum non-negativity violation",
            format_number(
                feasibility.max_non_negativity_violation,
                formatting,
            ),
        )

        if feasibility.violated_constraints:

            st.warning(
                "Violated constraints: "
                + ", ".join(
                    str(item)
                    for item
                    in feasibility.violated_constraints
                )
            )

    if report.message:

        st.caption(
            report.message
        )


def render_verification(
    problem: LPProblem,
    result: SimplexResult,
    prefix: str = "simplex_results",
    formatting: FormatOptions = DEFAULT_FORMAT,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    relative_tolerance: float = (
        DEFAULT_RELATIVE_TOLERANCE
    ),
) -> VerificationReport | None:
    """Offer optional independent SciPy verification."""

    st.subheader(
        "Independent verification"
    )

    st.caption(
        "Compare the simplex result with "
        "scipy.optimize.linprog."
    )

    if not st.button(
        "Verify with SciPy",
        key=f"{prefix}__verify",
    ):

        return None

    with st.spinner(
        "Verifying simplex result..."
    ):

        report = verify_simplex_result(
            problem,
            result,
            tolerance=tolerance,
            relative_tolerance=relative_tolerance,
        )

    render_verification_report(
        report,
        formatting,
    )

    return report


# ============================================================
# COMPLETE RESULTS COMPONENT
# ============================================================

def render_simplex_results(
    problem: LPProblem,
    result: SimplexResult,
    state: SimplexControlsState | None,
    prefix: str = "simplex_results",
    options: SimplexResultsOptions = (
        DEFAULT_SIMPLEX_RESULTS_OPTIONS
    ),
    formatting: FormatOptions | None = None,
) -> bool:
    """Render configurable simplex results.

    Returns True when results are visible and
    False when final results are concealed.
    """

    if (
        not isinstance(prefix, str)
        or not prefix.strip()
    ):

        raise ValueError(
            "The widget prefix must be "
            "a non-empty string."
        )

    preferences = get_display_preferences()

    if formatting is None:

        formatting = get_formatting(
            preferences
        )

    if options.show_heading:

        st.header(
            options.heading
        )

    if not can_reveal_results(
        result,
        state,
        preferences.reveal_solution,
    ):

        st.info(
            "Final results are currently hidden."
        )

        return False

    if options.show_general_results:

        general_options = build_results_options(
            problem,
            options,
            show_constraint_analysis=(
                preferences.show_constraint_analysis
            ),
            show_non_negativity=(
                preferences.show_non_negativity
            ),
        )

        render_results(
            problem,
            result.solution,
            options=general_options,
            formatting=formatting,
        )

    if options.show_statistics:

        statistics = render_simplex_statistics(
            result
        )

    else:

        statistics = calculate_simplex_statistics(
            result
        )

    if options.show_degeneracy:

        render_degeneracy_analysis(
            statistics,
            formatting,
        )

    if options.show_alternative_optima:

        render_alternative_optima(
            problem,
            result,
            formatting,
            tolerance=options.tolerance,
            relative_tolerance=(
                options.relative_tolerance
            ),
        )

    if options.show_verification:

        render_verification(
            problem,
            result,
            prefix=prefix,
            formatting=formatting,
            tolerance=options.tolerance,
            relative_tolerance=(
                options.relative_tolerance
            ),
        )

    return True
