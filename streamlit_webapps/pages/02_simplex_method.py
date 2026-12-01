
"""
pages/02_simplex_method.py

Interactive algebraic simplex method.

Integrates reusable LP input, solver settings,
session caching, simplex controls and result analysis.
"""

from dataclasses import replace

import streamlit as st

from core.models import (
    LPProblem,
    SimplexResult,
)

from core.simplex import SimplexOptions

from core.simplex_analysis import (
    analyse_alternative_optima,
    verify_simplex_result,
)

from components.problem_input import (
    ProblemInputOptions,
    render_problem_input,
)

from components.results import (
    ResultsOptions,
    render_results,
)

from components.session import (
    initialise_session,
    get_active_problem,
    set_active_problem,
    synchronise_problem_input,
    commit_problem_input,
    get_cached_simplex_result,
    synchronise_simplex_context,
    get_display_preferences,
    update_display_preferences,
)

from components.simplex_settings import (
    MIN_VARIABLES,
    MAX_VARIABLES,
    render_simplex_settings,
    resize_problem,
)

from components.simplex_controls import (
    SimplexControlsOptions,
    SimplexControlsState,
    render_simplex_controls,
)

from components.simplex_results import (
    ALGEBRAIC_SIMPLEX_RESULTS_OPTIONS,
    render_simplex_results,
    can_reveal_results as can_reveal_shared_results,
)

from components.application import (
    reset_application,
)

from components.diagnostics import (
    SIMPLEX_DIAGNOSTICS_OPTIONS,
    render_diagnostics,
)

from visualization.formatting import (
    FormatOptions,
    DEFAULT_FORMAT,
    format_number,
    format_variable,
)

PAGE_PREFIX = "simplex_method"

MAX_CONSTRAINTS = 10

# ============================================================
# FORMATTING HELPERS
# ============================================================

def format_solution_vector(
    values: tuple[float, ...],
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> str:
    """Format a decision vector of arbitrary dimension."""

    return "(" + ", ".join(
        format_number(value, formatting)
        for value in values
    ) + ")"


def get_formatting() -> FormatOptions:
    """Return the current number formatting options."""

    preferences = get_display_preferences()

    return FormatOptions(
        mode=preferences.number_mode,
    )


def can_reveal_results(
    result: SimplexResult,
    state: SimplexControlsState | None,
    reveal_solution: bool = True,
) -> bool:
    """Determine whether final results may be shown."""

    return can_reveal_shared_results(
        result,
        state,
        reveal_solution,
    )


# ============================================================
# DISPLAY SETTINGS
# ============================================================

def _save_display_preference(
    field: str,
    key: str,
) -> None:

    update_display_preferences(
        **{
            field: st.session_state[key]
        }
    )


def render_display_settings() -> None:
    """Render shared display preferences."""

    preferences = get_display_preferences()

    theme_key = (
        PAGE_PREFIX + "__theme"
    )

    st.session_state[theme_key] = (
        preferences.theme
    )

    st.selectbox(
        "Visualisation theme",
        options=["light", "dark"],
        key=theme_key,
        on_change=_save_display_preference,
        args=("theme", theme_key),
    )

    number_key = (
        PAGE_PREFIX + "__number_mode"
    )

    st.session_state[number_key] = (
        preferences.number_mode
    )

    st.radio(
        "Number format",
        options=[
            "decimal",
            "fraction",
            "scientific",
        ],
        key=number_key,
        on_change=_save_display_preference,
        args=("number_mode", number_key),
    )

    for field, label in (
        (
            "reveal_solution",
            "Show final solution",
        ),
        (
            "show_constraint_analysis",
            "Show constraint analysis",
        ),
        (
            "show_non_negativity",
            "Include non-negativity constraints",
        ),
    ):

        key = f"{PAGE_PREFIX}__{field}"

        st.session_state[key] = getattr(
            preferences,
            field,
        )

        st.checkbox(
            label,
            key=key,
            on_change=_save_display_preference,
            args=(field, key),
        )


# ============================================================
# PROBLEM DIMENSION CONTROLS
# ============================================================


def _apply_dimension(dimension_key: str) -> None:
    """Apply a dimension change before the page reruns."""

    problem = get_active_problem()

    requested_count = int(
        st.session_state[dimension_key]
    )

    if requested_count == problem.n_variables:
        return

    resized = resize_problem(
        problem,
        requested_count,
    )

    set_active_problem(resized)



def render_dimension_settings() -> None:
    """Allow explicit changes to problem dimensions."""

    problem = get_active_problem()

    current_count = problem.n_variables

    dimension_key = (
        f"{PAGE_PREFIX}__dimension"
    )

    previous_count_key = (
        f"{PAGE_PREFIX}__previous_dimension"
    )

    # Initialise the widget or synchronise it when
    # the actual problem dimension has changed.

    if (
        dimension_key not in st.session_state
        or st.session_state.get(
            previous_count_key
        ) != current_count
    ):

        st.session_state[dimension_key] = (
            current_count
        )

    st.session_state[previous_count_key] = (
        current_count
    )

    with st.expander("Problem dimensions"):

        st.caption(
            f"Current decision variables: "
            f"{current_count}"
        )

        requested_count = st.number_input(
            "Number of decision variables",
            min_value=MIN_VARIABLES,
            max_value=max(
                MAX_VARIABLES,
                current_count,
            ),
            step=1,
            key=dimension_key,
        )

        requested_count = int(
            requested_count
        )

        if requested_count < current_count:

            st.warning(
                "Reducing the dimension removes "
                "trailing variables and their "
                "coefficients."
            )

        elif requested_count > current_count:

            st.caption(
                "New variables are introduced "
                "with zero coefficients."
            )

        st.button(
            "Apply dimension",
            key=PAGE_PREFIX + "__apply_dimension",
            disabled=(
                requested_count == current_count
                or requested_count > MAX_VARIABLES
            ),
            on_click=_apply_dimension,
            args=(dimension_key,),
        )


# ============================================================
# APPLICATION RESET
# ============================================================

def reset_simplex_application() -> None:
    """Reset the complete application."""

    reset_application()


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar() -> SimplexOptions:
    """Render page settings."""

    with st.sidebar:

        st.header("Simplex settings")

        options = render_simplex_settings(
            prefix=PAGE_PREFIX + "__solver",
        )

        st.divider()

        render_dimension_settings()

        st.divider()

        st.header("Display settings")

        render_display_settings()

        st.divider()

        st.button(
            "Reset application",
            key=PAGE_PREFIX + "__reset_application",
            on_click=reset_simplex_application,
        )

    return options


# ============================================================
# PROBLEM DEFINITION
# ============================================================

def render_problem_definition() -> LPProblem | None:
    """Render and synchronise the shared LP problem."""

    st.header("1. Problem definition")

    active_problem = get_active_problem()

    # A dimension-specific prefix prevents old widgets
    # from conflicting with newly introduced variables.

    input_prefix = (
        f"{PAGE_PREFIX}__input_"
        f"{active_problem.n_variables}d"
    )

    synchronise_problem_input(
        input_prefix
    )

    options = ProblemInputOptions(
        n_variables=active_problem.n_variables,
        min_constraints=0,
        max_constraints=max(
            MAX_CONSTRAINTS,
            active_problem.n_constraints,
        ),
        show_examples=True,
        show_preview=True,
        show_problem_name=True,
    )

    problem = render_problem_input(
        prefix=input_prefix,
        options=options,
        initial_problem=active_problem,
    )

    if problem is None:

        st.info(
            "Enter a valid linear programming "
            "problem to continue."
        )

        return None

    commit_problem_input(
        problem,
        input_prefix,
    )

    return get_active_problem()


# ============================================================
# SIMPLEX ITERATIONS
# ============================================================

def render_simplex_iterations(
    result: SimplexResult,
    formatting: FormatOptions,
    tolerance: float = 1e-9,
) -> SimplexControlsState | None:
    """Render the interactive simplex iteration history."""

    st.header("2. Simplex iterations")

    return render_simplex_controls(
        result,
        prefix=PAGE_PREFIX + "__controls",
        options=SimplexControlsOptions(
            show_navigation=True,
            show_phase_navigation=True,
            show_preferences=True,
            show_summary=True,
            show_tableau=True,
            show_pivot_information=True,
            show_history=True,
            allow_practice=True,
            tolerance=tolerance
        ),
        formatting=formatting,
    )


# # ============================================================
# # SIMPLEX STATISTICS
# # ============================================================

# def render_simplex_statistics(
#     result: SimplexResult,
# ) -> None:
#     """Render statistics for the complete simplex run."""

#     st.subheader("Iteration statistics")

#     col1, col2, col3, col4 = st.columns(4)

#     col1.metric(
#         "Total pivots",
#         result.n_iterations,
#     )

#     col2.metric(
#         "Phase I pivots",
#         result.n_phase_one_iterations,
#     )

#     col3.metric(
#         "Phase II pivots",
#         result.n_phase_two_iterations,
#     )

#     col4.metric(
#         "Degenerate pivots",
#         len(result.degenerate_pivots),
#     )

#     if result.used_phase_one:

#         st.caption(
#             "The two-phase simplex method was used "
#             "to establish an initial feasible basis."
#         )

#     else:

#         st.caption(
#             "An initial feasible slack basis "
#             "was available."
#         )

#     if result.degenerate_pivots:

#         st.warning(
#             "One or more pivots changed the basis "
#             "without improving the objective value."
#         )


# # ============================================================
# # ALTERNATIVE OPTIMA
# # ============================================================

# def render_alternative_optima(
#     problem: LPProblem,
#     result: SimplexResult,
#     formatting: FormatOptions,
#     tolerance: float,
# ) -> None:
#     """Render the alternative-optima analysis."""

#     st.subheader("Alternative optimal solutions")

#     report = analyse_alternative_optima(
#         problem,
#         result,
#         tolerance=tolerance,
#     )

#     status = report.status.value

#     if status == "not_applicable":

#         st.info(
#             "Alternative-optima analysis requires "
#             "an optimal solution."
#         )

#         return

#     if status == "multiple":

#         st.success(
#             "Multiple optimal solutions detected."
#         )

#     elif status == "unique":

#         st.info(
#             "The optimal decision vector is unique "
#             "within the numerical tolerance."
#         )

#     else:

#         st.warning(
#             "The analysis is inconclusive."
#         )

#     if report.message:
#         st.caption(report.message)

#     if report.candidate_variables:

#         names = ", ".join(
#             format_variable(
#                 name,
#                 formatting,
#             )
#             for name in report.candidate_variables
#         )

#         st.write(
#             "Non-basic zero reduced-cost variables:",
#             names,
#         )

#     if report.alternative_solution is not None:

#         st.write(
#             "Alternative optimal decision vector:",
#             format_solution_vector(
#                 report.alternative_solution,
#                 formatting,
#             ),
#         )

#     if report.direction is not None:

#         st.write(
#             "Alternative solution direction:",
#             format_solution_vector(
#                 report.direction,
#                 formatting,
#             ),
#         )


# # ============================================================
# # INDEPENDENT VERIFICATION
# # ============================================================

# def render_verification(
#     problem: LPProblem,
#     result: SimplexResult,
#     formatting: FormatOptions,
#     tolerance: float,
# ) -> None:
#     """Verify the educational simplex result with SciPy.

#     Verification is explicitly requested to avoid
#     running the reference solver on every rerun.
#     """

#     st.subheader("Independent verification")

#     st.caption(
#         "Compare the simplex result with the "
#         "SciPy HiGHS linear programming solver."
#     )

#     if not st.button(
#         "Verify with SciPy",
#         key=PAGE_PREFIX + "__verify",
#     ):

#         return

#     report = verify_simplex_result(
#         problem,
#         result,
#         tolerance=tolerance,
#     )

#     if report.is_verified:

#         st.success(
#             "Simplex result independently verified."
#         )

#     else:

#         st.warning(
#             "Independent verification was "
#             "not successful."
#         )

#     st.write(
#         "Simplex status:",
#         report.simplex_status.value,
#     )

#     st.write(
#         "Reference status:",
#         report.reference_status.value,
#     )

#     if report.objective_matches is not None:

#         st.write(
#             "Objective values match:",
#             report.objective_matches,
#         )

#     if report.objective_error is not None:

#         st.write(
#             "Absolute objective error:",
#             format_number(
#                 report.objective_error,
#                 formatting,
#             ),
#         )

#     if report.feasibility is not None:

#         st.write(
#             "Solution is feasible:",
#             report.feasibility.is_feasible,
#         )

#         st.write(
#             "Maximum constraint violation:",
#             format_number(
#                 report.feasibility
#                 .max_constraint_violation,
#                 formatting,
#             ),
#         )

#         st.write(
#             "Maximum non-negativity violation:",
#             format_number(
#                 report.feasibility
#                 .max_non_negativity_violation,
#                 formatting,
#             ),
#         )

#     if report.message:

#         st.caption(report.message)


# ============================================================
# FINAL RESULTS
# ============================================================

def render_final_results(
    problem: LPProblem,
    result: SimplexResult,
    state: SimplexControlsState,
    formatting: FormatOptions,
    tolerance: float = 1e-9,
) -> None:
    """Render final algebraic simplex results."""

    options = replace(
        ALGEBRAIC_SIMPLEX_RESULTS_OPTIONS,
        tolerance=tolerance,
    )

    render_simplex_results(
        problem,
        result,
        state,
        prefix=PAGE_PREFIX,
        options=options,
        formatting=formatting,
    )



# ============================================================
# EDUCATIONAL EXPLANATION
# ============================================================

def render_method_explanation() -> None:
    """Explain the simplex method."""

    with st.expander("About the simplex method"):

        st.markdown(
            """
            The simplex method solves linear programming
            problems by moving between basic feasible
            solutions in standard-form space.

            **A simplex iteration consists of:**

            1. Selecting an entering variable.
            2. Applying the minimum ratio test.
            3. Selecting a leaving variable.
            4. Performing a pivot operation.
            5. Checking the optimality condition.

            **Phase I** establishes feasibility when
            an initial feasible basis is not directly
            available.

            **Phase II** optimises the original
            objective function.

            **Dantzig's rule** selects an eligible
            entering variable with the largest
            improving reduced cost.

            **Bland's rule** selects the eligible
            entering variable with the smallest
            column index, and uses the smallest basic
            variable index to resolve ratio-test ties.
            """
        )


# ============================================================
# SESSION DIAGNOSTICS
# ============================================================


def render_session_diagnostics(
    result: SimplexResult | None = None,
    state: SimplexControlsState | None = None,
) -> None:
    """Render shared algebraic simplex diagnostics."""

    render_diagnostics(
        result=result,
        state=state,
        options=SIMPLEX_DIAGNOSTICS_OPTIONS,
    )



# ============================================================
# MAIN PAGE
# ============================================================

def main() -> None:

    initialise_session()

    st.title("Simplex method")

    st.caption(
        "Explore linear programming through "
        "interactive simplex tableaus."
    )

    options = render_sidebar()

    render_method_explanation()

    problem = render_problem_definition()

    if problem is None:
        return

    formatting = get_formatting()

    synchronise_simplex_context(
        problem,
        options,
    )

    result = get_cached_simplex_result(
        problem,
        options,
    )

    st.divider()

    state = render_simplex_iterations(
        result,
        formatting,
        options.tolerance
    )

    st.divider()

    render_final_results(
        problem,
        result,
        state,
        formatting,
        tolerance=options.tolerance,
    )

    reveal = can_reveal_results(
        result,
        state,
        get_display_preferences().reveal_solution,
    )

    render_session_diagnostics(
        result=result,
        state=state,
    )


if __name__ == "__main__":

    st.set_page_config(
        page_title="Simplex method",
        layout="wide",
    )
    
    main()
