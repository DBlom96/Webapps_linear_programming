
"""
components/simplex_settings.py

Reusable Streamlit controls for simplex solver
settings and problem dimensions.
"""

from dataclasses import replace

import streamlit as st

from core.models import LPProblem

from core.simplex import (
    DEFAULT_SIMPLEX_OPTIONS,
    SimplexOptions,
)

from core.validation import require_valid_problem

from components.session import SESSION_PREFIX


SIMPLEX_OPTIONS_KEY = (
    SESSION_PREFIX + "simplex_options"
)

MIN_VARIABLES = 2
MAX_VARIABLES = 10

TOLERANCE_OPTIONS = (
    1e-6,
    1e-7,
    1e-8,
    1e-9,
    1e-10,
    1e-11,
    1e-12,
)


# ============================================================
# SOLVER SETTINGS STATE
# ============================================================

def get_simplex_options() -> SimplexOptions:
    """Return the shared simplex solver settings."""

    if SIMPLEX_OPTIONS_KEY not in st.session_state:

        st.session_state[SIMPLEX_OPTIONS_KEY] = (
            DEFAULT_SIMPLEX_OPTIONS
        )

    return st.session_state[SIMPLEX_OPTIONS_KEY]


def set_simplex_options(
    options: SimplexOptions,
) -> SimplexOptions:
    """Store shared simplex solver settings."""

    if not isinstance(options, SimplexOptions):
        raise TypeError(
            "Expected a SimplexOptions instance."
        )

    st.session_state[SIMPLEX_OPTIONS_KEY] = options

    return options


def update_simplex_options(
    **changes,
) -> SimplexOptions:
    """Update individual solver settings."""

    options = replace(
        get_simplex_options(),
        **changes,
    )

    return set_simplex_options(options)


def reset_simplex_options() -> SimplexOptions:
    """Restore the default solver settings."""

    return set_simplex_options(
        DEFAULT_SIMPLEX_OPTIONS
    )


# ============================================================
# PROBLEM DIMENSIONS
# ============================================================

def validate_variable_count(
    n_variables: int,
    minimum: int = MIN_VARIABLES,
    maximum: int = MAX_VARIABLES,
) -> None:
    """Validate the number of decision variables."""

    if (
        isinstance(n_variables, bool)
        or not isinstance(n_variables, int)
    ):
        raise TypeError(
            "Variable count must be an integer."
        )

    if not minimum <= n_variables <= maximum:
        raise ValueError(
            f"Variable count must be between "
            f"{minimum} and {maximum}."
        )


def resize_coefficients(
    coefficients: tuple[float, ...],
    n_variables: int,
) -> tuple[float, ...]:
    """Truncate or extend a coefficient vector.

    Newly introduced coefficients are zero.
    """

    if (
        isinstance(n_variables, bool)
        or not isinstance(n_variables, int)
        or n_variables < 1
    ):
        raise ValueError(
            "Expected a positive variable count."
        )

    coefficients = tuple(coefficients)

    if len(coefficients) >= n_variables:
        return coefficients[:n_variables]

    return coefficients + (
        (0.0,) * (
            n_variables - len(coefficients)
        )
    )


def resize_variable_names(
    variable_names: tuple[str, ...],
    n_variables: int,
) -> tuple[str, ...]:
    """Preserve existing names and add unique names."""

    if (
        isinstance(n_variables, bool)
        or not isinstance(n_variables, int)
        or n_variables < 1
    ):
        raise ValueError(
            "Expected a positive variable count."
        )

    names = list(
        variable_names[:n_variables]
    )

    used_names = set(names)

    candidate_index = 1

    while len(names) < n_variables:

        candidate = f"x{candidate_index}"

        if candidate not in used_names:

            names.append(candidate)
            used_names.add(candidate)

        candidate_index += 1

    return tuple(names)


def resize_problem(
    problem: LPProblem,
    n_variables: int,
) -> LPProblem:
    """Resize a problem while preserving its definition.

    Increasing the dimension adds zero coefficients.

    Decreasing the dimension removes trailing
    decision variables and their coefficients.
    """

    require_valid_problem(problem)

    validate_variable_count(n_variables)

    if problem.n_variables == n_variables:
        return problem

    objective = resize_coefficients(
        problem.objective,
        n_variables,
    )

    constraints = tuple(
        replace(
            constraint,
            coefficients=resize_coefficients(
                constraint.coefficients,
                n_variables,
            ),
        )
        for constraint in problem.constraints
    )

    variable_names = resize_variable_names(
        problem.variables,
        n_variables,
    )

    resized = replace(
        problem,
        objective=objective,
        constraints=constraints,
        variable_names=variable_names,
    )

    require_valid_problem(resized)

    return resized


# ============================================================
# WIDGET CALLBACKS
# ============================================================

def _key(
    prefix: str,
    name: str,
) -> str:

    return f"{prefix}__{name}"


def _save_option(
    prefix: str,
    field: str,
) -> None:

    value = st.session_state[
        _key(prefix, field)
    ]

    update_simplex_options(
        **{field: value}
    )


# ============================================================
# STREAMLIT CONTROLS
# ============================================================

def render_simplex_settings(
    prefix: str = "simplex_settings",
    show_advanced: bool = True,
) -> SimplexOptions:
    """Render reusable simplex solver settings.

    Shared settings are authoritative. Widget values
    are synchronised before widget creation.
    """

    if not prefix:
        raise ValueError(
            "Widget prefix must not be empty."
        )

    options = get_simplex_options()

    pivot_key = _key(
        prefix,
        "pivot_rule",
    )

    st.session_state[pivot_key] = (
        options.pivot_rule
    )

    st.radio(
        "Pivot rule",
        options=["dantzig", "bland"],
        format_func=lambda value: (
            "Dantzig's rule"
            if value == "dantzig"
            else "Bland's rule"
        ),
        key=pivot_key,
        on_change=_save_option,
        args=(prefix, "pivot_rule"),
    )

    if show_advanced:

        with st.expander("Advanced solver settings"):

            tolerance_key = _key(
                prefix,
                "tolerance",
            )

            available_tolerances = sorted(
                set(TOLERANCE_OPTIONS)
                | {options.tolerance},
                reverse=True,
            )

            st.session_state[tolerance_key] = (
                options.tolerance
            )

            st.selectbox(
                "Numerical tolerance",
                options=available_tolerances,
                format_func=lambda value: (
                    f"{value:.0e}"
                ),
                key=tolerance_key,
                on_change=_save_option,
                args=(prefix, "tolerance"),
            )

            iterations_key = _key(
                prefix,
                "max_iterations",
            )

            st.session_state[iterations_key] = (
                options.max_iterations
            )

            st.number_input(
                "Maximum iterations",
                min_value=0,
                step=1,
                key=iterations_key,
                on_change=_save_option,
                args=(
                    prefix,
                    "max_iterations",
                ),
            )

            cycling_key = _key(
                prefix,
                "prevent_cycling",
            )

            st.session_state[cycling_key] = (
                options.prevent_cycling
            )

            st.checkbox(
                "Prevent cycling",
                key=cycling_key,
                on_change=_save_option,
                args=(
                    prefix,
                    "prevent_cycling",
                ),
            )

    st.button(
        "Reset solver settings",
        key=_key(prefix, "reset"),
        on_click=reset_simplex_options,
    )

    return get_simplex_options()
