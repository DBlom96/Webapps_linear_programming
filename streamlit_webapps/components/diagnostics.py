
"""
components/diagnostics.py

Reusable diagnostics for the linear programming
learning environment.

This module collects and presents application,
session, solver and visualisation information.

No LP or simplex computations are performed.
"""

from dataclasses import dataclass
from platform import python_version

from core.project_info import get_project_info

import streamlit as st

from components.application import (
    get_application_summary,
)

from components.session import (
    get_active_problem,
    get_display_preferences,
    get_simplex_progress,
)

from components.simplex_settings import (
    get_simplex_options,
)

from components.simplex_controls import (
    SimplexControlsState,
)

from components.simplex_results import (
    can_reveal_results,
)

from core.models import (
    SimplexResult,
    SolutionStatus,
)

from visualization.formatting import (
    format_solution_status,
)


# ============================================================
# COMPONENT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class DiagnosticsOptions:
    """Configure the available diagnostic sections."""

    title: str = "Session diagnostics"

    expanded: bool = False

    show_problem_information: bool = True

    show_revisions: bool = True

    show_cache_information: bool = True

    show_solver_settings: bool = True

    show_simplex_progress: bool = True

    show_display_preferences: bool = True

    show_result_information: bool = True

    show_project_information: bool = False


DEFAULT_DIAGNOSTICS_OPTIONS = (
    DiagnosticsOptions()
)


HOME_DIAGNOSTICS_OPTIONS = (
    DiagnosticsOptions(
        title="Application status",
        show_project_information=True,
        show_result_information=False,
    )
)


GRAPHICAL_DIAGNOSTICS_OPTIONS = (
    DiagnosticsOptions(
        show_solver_settings=False,
        show_simplex_progress=False,
        show_result_information=False,
    )
)


SIMPLEX_DIAGNOSTICS_OPTIONS = (
    DiagnosticsOptions()
)


GRAPHICAL_SIMPLEX_DIAGNOSTICS_OPTIONS = (
    DiagnosticsOptions()
)


# ============================================================
# DIAGNOSTIC DATA MODEL
# ============================================================

@dataclass(frozen=True)
class DiagnosticsSnapshot:
    """Snapshot of the current application state."""

    # Problem information

    problem_name: str

    n_variables: int

    n_constraints: int

    objective_sense: str

    graphical_supported: bool

    # Revision information

    problem_revision: int

    mathematical_revision: int

    application_revision: int

    # Cache information

    solution_cache_size: int

    simplex_cache_size: int

    # Solver settings

    pivot_rule: str

    tolerance: float

    max_iterations: int

    prevent_cycling: bool

    # Display preferences

    theme: str

    number_mode: str

    reveal_solution: bool

    show_vertex_labels: bool

    show_objective_line: bool

    show_objective_direction: bool

    show_constraint_analysis: bool

    show_non_negativity: bool

    # Simplex progress

    simplex_step_index: int

    current_phase: int | None = None

    current_iteration: int | None = None

    learning_mode: str | None = None

    pivot_revealed: bool | None = None

    # Protected result information

    result_information_visible: bool = False

    total_snapshots: int | None = None

    total_pivots: int | None = None

    solver_status: SolutionStatus | None = None

    used_phase_one: bool | None = None

    @property
    def current_snapshot_number(self) -> int:
        """Return the one-based snapshot number."""

        return self.simplex_step_index + 1

    @property
    def total_cache_size(self) -> int:
        """Return the combined number of cache entries."""

        return (
            self.solution_cache_size
            + self.simplex_cache_size
        )


# ============================================================
# PURE HELPER FUNCTIONS
# ============================================================

def format_boolean(value: bool) -> str:
    """Return a readable boolean label."""

    return "Yes" if value else "No"


def format_phase(phase: int | None) -> str:
    """Return a readable simplex phase label."""

    if phase == 1:

        return "Phase I"

    if phase == 2:

        return "Phase II"

    return "Not available"


def format_objective_sense(sense: str) -> str:
    """Return a readable objective sense."""

    labels = {
        "max": "Maximise",
        "min": "Minimise",
    }

    return labels.get(
        sense,
        sense,
    )


def format_learning_mode(
    mode: str | None,
) -> str:
    """Return a readable learning mode."""

    if mode is None:

        return "Not available"

    return mode.capitalize()


def is_valid_simplex_context(
    result: SimplexResult | None,
    state: SimplexControlsState | None,
) -> bool:
    """Check whether the selected state belongs to the result."""

    if result is None or state is None:

        return False

    if not result.steps:

        return False

    index = state.step_index

    if (
        isinstance(index, bool)
        or not isinstance(index, int)
    ):

        return False

    if not 0 <= index < len(result.steps):

        return False

    return state.step == result.steps[index]


# ============================================================
# COLLECT DIAGNOSTIC INFORMATION
# ============================================================

def collect_diagnostics(
    result: SimplexResult | None = None,
    state: SimplexControlsState | None = None,
) -> DiagnosticsSnapshot:
    """Collect a snapshot of the current application state.

    The function does not solve the active problem,
    advance the simplex method or populate solver caches.

    Result-dependent information is included only when
    the supplied state is valid and visibility rules allow it.
    """

    summary = get_application_summary()

    problem = get_active_problem()

    preferences = get_display_preferences()

    solver_options = get_simplex_options()

    progress = get_simplex_progress()

    valid_context = is_valid_simplex_context(
        result,
        state,
    )

    # Default progress information

    step_index = progress.step_index

    current_phase = None

    current_iteration = None

    learning_mode = None

    pivot_revealed = None

    # Protected result information

    result_information_visible = False

    total_snapshots = None

    total_pivots = None

    solver_status = None

    used_phase_one = None

    if (
        valid_context
        and result is not None
        and state is not None
    ):

        step_index = state.step_index

        current_phase = state.step.phase

        current_iteration = state.step.iteration

        learning_mode = state.mode

        pivot_revealed = state.pivot_revealed

        result_information_visible = (
            can_reveal_results(
                result,
                state,
                preferences.reveal_solution,
            )
        )

        if result_information_visible:

            total_snapshots = len(
                result.steps
            )

            total_pivots = result.n_iterations

            solver_status = result.status

            used_phase_one = result.used_phase_one

    return DiagnosticsSnapshot(

        # Problem information

        problem_name=summary.problem_name,

        n_variables=problem.n_variables,

        n_constraints=problem.n_constraints,

        objective_sense=problem.sense,

        graphical_supported=problem.is_2d,

        # Revisions

        problem_revision=(
            summary.problem_revision
        ),

        mathematical_revision=(
            summary.mathematical_revision
        ),

        application_revision=(
            summary.application_revision
        ),

        # Cache information

        solution_cache_size=(
            summary.solution_cache_size
        ),

        simplex_cache_size=(
            summary.simplex_cache_size
        ),

        # Solver settings

        pivot_rule=solver_options.pivot_rule,

        tolerance=solver_options.tolerance,

        max_iterations=(
            solver_options.max_iterations
        ),

        prevent_cycling=(
            solver_options.prevent_cycling
        ),

        # Display preferences

        theme=preferences.theme,

        number_mode=preferences.number_mode,

        reveal_solution=(
            preferences.reveal_solution
        ),

        show_vertex_labels=(
            preferences.show_vertex_labels
        ),

        show_objective_line=(
            preferences.show_objective_line
        ),

        show_objective_direction=(
            preferences.show_objective_direction
        ),

        show_constraint_analysis=(
            preferences.show_constraint_analysis
        ),

        show_non_negativity=(
            preferences.show_non_negativity
        ),

        # Simplex progress

        simplex_step_index=step_index,

        current_phase=current_phase,

        current_iteration=current_iteration,

        learning_mode=learning_mode,

        pivot_revealed=pivot_revealed,

        # Protected result information

        result_information_visible=(
            result_information_visible
        ),

        total_snapshots=total_snapshots,

        total_pivots=total_pivots,

        solver_status=solver_status,

        used_phase_one=used_phase_one,
    )


# ============================================================
# PROBLEM INFORMATION
# ============================================================

def render_problem_information(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render diagnostic information about the active LP."""

    st.markdown(
        "**Problem information**"
    )

    st.write(
        f"Problem: {snapshot.problem_name}"
    )

    columns = st.columns(2)

    columns[0].metric(
        "Decision variables",
        snapshot.n_variables,
    )

    columns[1].metric(
        "Constraints",
        snapshot.n_constraints,
    )

    st.write(
        "Objective: "
        + format_objective_sense(
            snapshot.objective_sense
        )
    )

    st.write(
        "Graphical representation supported: "
        + format_boolean(
            snapshot.graphical_supported
        )
    )


# ============================================================
# REVISION INFORMATION
# ============================================================

def render_revision_information(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render application and problem revision counters."""

    st.markdown(
        "**Revision information**"
    )

    columns = st.columns(3)

    columns[0].metric(
        "Problem revision",
        snapshot.problem_revision,
    )

    columns[1].metric(
        "Mathematical revision",
        snapshot.mathematical_revision,
    )

    columns[2].metric(
        "Application revision",
        snapshot.application_revision,
    )

    st.caption(
        "The mathematical revision changes only "
        "when the mathematical LP formulation changes."
    )


# ============================================================
# CACHE INFORMATION
# ============================================================

def render_cache_information(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render the current solver cache sizes."""

    st.markdown(
        "**Cache information**"
    )

    columns = st.columns(2)

    columns[0].metric(
        "Cached numerical solutions",
        snapshot.solution_cache_size,
    )

    columns[1].metric(
        "Cached simplex results",
        snapshot.simplex_cache_size,
    )

    st.caption(
        f"Total cache entries: "
        f"{snapshot.total_cache_size}"
    )


# ============================================================
# SOLVER SETTINGS
# ============================================================

def render_solver_information(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render the current simplex solver configuration."""

    st.markdown(
        "**Simplex solver settings**"
    )

    st.write(
        f"Pivot rule: "
        f"{snapshot.pivot_rule.capitalize()}"
    )

    st.write(
        f"Numerical tolerance: "
        f"{snapshot.tolerance:.1e}"
    )

    st.write(
        f"Maximum iterations: "
        f"{snapshot.max_iterations}"
    )

    st.write(
        "Cycling prevention: "
        + format_boolean(
            snapshot.prevent_cycling
        )
    )


# ============================================================
# SIMPLEX PROGRESS
# ============================================================

def render_simplex_progress(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render the currently selected simplex snapshot."""

    st.markdown(
        "**Simplex progress**"
    )

    st.metric(
        "Selected simplex step",
        snapshot.current_snapshot_number,
    )

    if snapshot.current_phase is not None:

        st.write(
            "Current phase: "
            + format_phase(
                snapshot.current_phase
            )
        )

    if snapshot.current_iteration is not None:

        st.write(
            f"Current iteration: "
            f"{snapshot.current_iteration}"
        )

    if snapshot.learning_mode is not None:

        st.write(
            "Learning mode: "
            + format_learning_mode(
                snapshot.learning_mode
            )
        )

    if snapshot.pivot_revealed is not None:

        st.write(
            "Pivot revealed: "
            + format_boolean(
                snapshot.pivot_revealed
            )
        )


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def render_display_information(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render the current shared display preferences."""

    st.markdown(
        "**Display preferences**"
    )

    st.write(
        f"Theme: {snapshot.theme.capitalize()}"
    )

    st.write(
        f"Number format: "
        f"{snapshot.number_mode.capitalize()}"
    )

    settings = (
        (
            "Show final solution",
            snapshot.reveal_solution,
        ),
        (
            "Show vertex labels",
            snapshot.show_vertex_labels,
        ),
        (
            "Show objective line",
            snapshot.show_objective_line,
        ),
        (
            "Show objective direction",
            snapshot.show_objective_direction,
        ),
        (
            "Show constraint analysis",
            snapshot.show_constraint_analysis,
        ),
        (
            "Include non-negativity constraints",
            snapshot.show_non_negativity,
        ),
    )

    for label, value in settings:

        st.write(
            f"{label}: {format_boolean(value)}"
        )


# ============================================================
# PROTECTED RESULT INFORMATION
# ============================================================

def render_result_information(
    snapshot: DiagnosticsSnapshot,
) -> None:
    """Render result information when visibility permits."""

    st.markdown(
        "**Simplex result information**"
    )

    if not snapshot.result_information_visible:

        st.caption(
            "Final result information is unavailable "
            "or currently hidden."
        )

        return

    columns = st.columns(2)

    columns[0].metric(
        "Total simplex snapshots",
        snapshot.total_snapshots,
    )

    columns[1].metric(
        "Total simplex pivots",
        snapshot.total_pivots,
    )

    if snapshot.solver_status is not None:

        st.write(
            "Solver status: "
            + format_solution_status(
                snapshot.solver_status
            )
        )

    if snapshot.used_phase_one is not None:

        st.write(
            "Phase I required: "
            + format_boolean(
                snapshot.used_phase_one
            )
        )


# ============================================================
# COMPLETE DIAGNOSTICS COMPONENT
# ============================================================

def render_project_information(snapshot: DiagnosticsSnapshot) -> None:
    """Display project and runtime metadata without solver computations."""
    info = get_project_info()
    st.markdown("#### Project information")
    st.write(f"Application version: {info.version}")
    st.write(f"Python version: {python_version()}")
    st.caption(f"Declared Python requirement: {info.requires_python}")


def render_diagnostics(
    result: SimplexResult | None = None,
    state: SimplexControlsState | None = None,
    options: DiagnosticsOptions = (
        DEFAULT_DIAGNOSTICS_OPTIONS
    ),
) -> DiagnosticsSnapshot:
    """Render configurable application diagnostics.

    Returns the collected diagnostic snapshot for
    optional further inspection.
    """

    snapshot = collect_diagnostics(
        result=result,
        state=state,
    )

    sections = (
        (options.show_project_information, render_project_information),
        (
            options.show_problem_information,
            render_problem_information,
        ),
        (
            options.show_revisions,
            render_revision_information,
        ),
        (
            options.show_cache_information,
            render_cache_information,
        ),
        (
            options.show_solver_settings,
            render_solver_information,
        ),
        (
            options.show_simplex_progress,
            render_simplex_progress,
        ),
        (
            options.show_display_preferences,
            render_display_information,
        ),
        (
            options.show_result_information,
            render_result_information,
        ),
    )

    enabled_sections = [
        renderer
        for enabled, renderer in sections
        if enabled
    ]

    if not enabled_sections:

        return snapshot

    with st.expander(
        options.title,
        expanded=options.expanded,
    ):

        for index, renderer in enumerate(
            enabled_sections
        ):

            if index > 0:

                st.divider()

            renderer(snapshot)

    return snapshot
