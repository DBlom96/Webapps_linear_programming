
"""
components/session.py

Central session state management for the
Linear Programming Streamlit application.

Responsibilities:
- Store the active LP problem.
- Detect mathematical and presentation changes.
- Synchronise input components across pages.
- Cache optimisation results.
- Maintain simplex iteration progress.
- Store shared display preferences.

Mathematical modules remain independent of Streamlit.
"""

from collections import OrderedDict

from dataclasses import dataclass, replace
from typing import Literal

import streamlit as st

from core.simplex import (
    DEFAULT_SIMPLEX_OPTIONS,
    SimplexOptions,
    solve_simplex,
)

from core.models import (
    LPProblem,
    LPSolution,
    SimplexResult
)

from core.validation import require_valid_problem

from core.solver import (
    solve_lp,
    solve_graphical,
)

from examples.lp_problems import get_default_problem


# ============================================================
# TYPE DEFINITIONS
# ============================================================

SolverMethod = Literal["numerical", "graphical"]

Theme = Literal["light", "dark"]

NumberMode = Literal["decimal", "fraction", "scientific"]

ConstraintSignature = tuple[
    tuple[float, ...],
    str,
    float,
]

ProblemSignature = tuple[
    str,
    tuple[float, ...],
    tuple[ConstraintSignature, ...],
]

SolutionCacheKey = tuple[
    SolverMethod,
    ProblemSignature,
]


# ============================================================
# SESSION STATE KEYS
# ============================================================

SESSION_PREFIX = "lp_app__"

ACTIVE_PROBLEM_KEY = SESSION_PREFIX + "active_problem"

PROBLEM_REVISION_KEY = SESSION_PREFIX + "problem_revision"

MATHEMATICAL_REVISION_KEY = (
    SESSION_PREFIX + "mathematical_revision"
)

SOLUTION_CACHE_KEY = SESSION_PREFIX + "solution_cache"

SIMPLEX_PROGRESS_KEY = SESSION_PREFIX + "simplex_progress"

DISPLAY_PREFERENCES_KEY = (
    SESSION_PREFIX + "display_preferences"
)

MAX_CACHE_SIZE = 32


SIMPLEX_CACHE_KEY = (
    SESSION_PREFIX + "simplex_cache"
)

SIMPLEX_CONTEXT_KEY = (
    SESSION_PREFIX + "simplex_context"
)

MAX_SIMPLEX_CACHE_SIZE = 16



# ============================================================
# SESSION DATA MODELS
# ============================================================

@dataclass(frozen=True)
class DisplayPreferences:
    """Shared presentation settings."""

    theme: Theme = "light"

    number_mode: NumberMode = "decimal"

    reveal_solution: bool = True

    show_vertex_labels: bool = False

    show_objective_line: bool = True

    show_objective_direction: bool = False

    show_constraint_analysis: bool = True

    show_non_negativity: bool = False

    def __post_init__(self):

        if self.theme not in ("light", "dark"):

            raise ValueError(
                "Unknown display theme."
            )

        if self.number_mode not in (
            "decimal",
            "fraction",
            "scientific"
        ):

            raise ValueError(
                "Unknown number display mode."
            )


@dataclass(frozen=True)
class SimplexProgress:
    """Shared progress through simplex tableaus.

    step_index refers to the position in the
    sequence of SimplexStep objects.
    """

    step_index: int = 0

    show_pivot: bool = True

    show_ratios: bool = True

    show_explanation: bool = True

    def __post_init__(self):

        if (
            type(self.step_index) is not int
            or self.step_index < 0
        ):

            raise ValueError(
                "Step index must be a non-negative integer."
            )


@dataclass(frozen=True)
class ProblemUpdate:
    """Describe the outcome of an active problem update."""

    changed: bool

    mathematical_changed: bool

    revision: int

    mathematical_revision: int


DEFAULT_DISPLAY_PREFERENCES = DisplayPreferences()

DEFAULT_SIMPLEX_PROGRESS = SimplexProgress()


# ============================================================
# PROBLEM SIGNATURE
# ============================================================

def get_problem_signature(
    problem: LPProblem,
) -> ProblemSignature:
    """Return the mathematical identity of an LP problem.

    Names and descriptions are deliberately excluded.

    Constraint order is preserved because it matters
    for the construction of simplex tableaus.
    """

    require_valid_problem(problem)

    return (
        problem.sense,

        tuple(
            float(value)
            for value in problem.objective
        ),

        tuple(
            (
                tuple(
                    float(value)

                    for value
                    in constraint.coefficients
                ),

                constraint.sense,

                float(constraint.rhs),
            )

            for constraint in problem.constraints
        ),
    )


def mathematically_equal(
    problem1: LPProblem,
    problem2: LPProblem,
) -> bool:
    """Check whether two LP problems have identical
    mathematical input data.
    """

    return (
        get_problem_signature(problem1)
        == get_problem_signature(problem2)
    )


# ============================================================
# SESSION INITIALISATION
# ============================================================

def initialise_session(
    initial_problem: LPProblem | None = None,
) -> None:
    """Initialise shared application state.

    Existing state is preserved during Streamlit reruns.
    """

    if ACTIVE_PROBLEM_KEY not in st.session_state:

        if initial_problem is None:

            initial_problem = get_default_problem()

        require_valid_problem(initial_problem)

        st.session_state[
            ACTIVE_PROBLEM_KEY
        ] = initial_problem

    defaults = {
        PROBLEM_REVISION_KEY: 0,

        MATHEMATICAL_REVISION_KEY: 0,

        SIMPLEX_PROGRESS_KEY: (
            DEFAULT_SIMPLEX_PROGRESS
        ),

        DISPLAY_PREFERENCES_KEY: (
            DEFAULT_DISPLAY_PREFERENCES
        ),
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value

    if SOLUTION_CACHE_KEY not in st.session_state:

        st.session_state[
            SOLUTION_CACHE_KEY
        ] = {}

    
    if SIMPLEX_CACHE_KEY not in st.session_state:
        st.session_state[SIMPLEX_CACHE_KEY] = (
            OrderedDict()
        )

    if SIMPLEX_CONTEXT_KEY not in st.session_state:
        st.session_state[SIMPLEX_CONTEXT_KEY] = None



# ============================================================
# ACTIVE PROBLEM
# ============================================================

def get_active_problem() -> LPProblem:
    """Return the current shared LP problem."""

    initialise_session()

    return st.session_state[
        ACTIVE_PROBLEM_KEY
    ]


def get_problem_revision() -> int:
    """Return the revision of the complete LPProblem."""

    initialise_session()

    return st.session_state[
        PROBLEM_REVISION_KEY
    ]


def get_mathematical_revision() -> int:
    """Return the revision of the mathematical input."""

    initialise_session()

    return st.session_state[
        MATHEMATICAL_REVISION_KEY
    ]


def set_active_problem(
    problem: LPProblem,
) -> ProblemUpdate:
    """Update the shared LP problem.

    Any mathematical change resets simplex progress.

    Presentation-only changes do not invalidate
    cached numerical solutions.
    """

    require_valid_problem(problem)

    initialise_session()

    previous_problem = get_active_problem()

    changed = problem != previous_problem

    mathematical_changed = not mathematically_equal(
        previous_problem,
        problem,
    )

    if changed:

        st.session_state[
            ACTIVE_PROBLEM_KEY
        ] = problem

        st.session_state[
            PROBLEM_REVISION_KEY
        ] += 1

    if mathematical_changed:

        st.session_state[
            MATHEMATICAL_REVISION_KEY
        ] += 1

        reset_simplex_progress()

    return ProblemUpdate(
        changed=changed,

        mathematical_changed=mathematical_changed,

        revision=get_problem_revision(),

        mathematical_revision=(
            get_mathematical_revision()
        ),
    )


def reset_active_problem() -> ProblemUpdate:
    """Restore the default example problem."""

    update = set_active_problem(
        get_default_problem()
    )

    reset_simplex_progress()

    # Force input components to reload even if
    # the active problem was already the default.

    if not update.changed:

        st.session_state[
            PROBLEM_REVISION_KEY
        ] += 1

        update = replace(
            update,
            revision=get_problem_revision(),
        )

    return update


# ============================================================
# SOLUTION CACHE
# ============================================================

def _get_solution_cache() -> dict[
    SolutionCacheKey,
    LPSolution,
]:
    """Return the current session's solution cache."""

    initialise_session()

    return st.session_state[
        SOLUTION_CACHE_KEY
    ]


def get_cached_solution(
    problem: LPProblem | None = None,
    method: SolverMethod = "numerical",
) -> LPSolution:
    """Return a cached solution or solve the LP.

    Numerical and graphical solutions are cached
    separately.

    The cache is local to the user's session.
    """

    if method not in ("numerical", "graphical"):

        raise ValueError(
            f"Unknown solver method: {method}"
        )

    if problem is None:

        problem = get_active_problem()

    require_valid_problem(
        problem,
        graphical=(method == "graphical"),
    )

    signature = get_problem_signature(
        problem
    )

    cache_key = (
        method,
        signature,
    )

    cache = _get_solution_cache()

    # Cache hit: move the entry to the end.
    # This implements least-recently-used eviction.

    if cache_key in cache:

        solution = cache.pop(cache_key)

        cache[cache_key] = solution

        return solution

    # Cache miss: solve the problem.

    if method == "numerical":

        solution = solve_lp(problem)

    else:

        solution = solve_graphical(problem)

    cache[cache_key] = solution

    # Remove the least recently used entries
    # when the maximum cache size is exceeded.

    while len(cache) > MAX_CACHE_SIZE:

        oldest_key = next(iter(cache))

        del cache[oldest_key]

    return solution


def clear_solution_cache() -> None:
    """Remove all cached solutions for this session."""

    initialise_session()

    st.session_state[
        SOLUTION_CACHE_KEY
    ] = {}


def get_solution_cache_size() -> int:
    """Return the number of cached solutions."""

    return len(
        _get_solution_cache()
    )


# ============================================================
# SIMPLEX RESULT CACHE
# ============================================================

def get_simplex_options_signature(
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> tuple:
    """Create a hashable signature for simplex options.

    All algorithm settings that can influence the
    simplex result or iteration history are included.
    """

    return (
        options.pivot_rule,
        float(options.tolerance),
        options.max_iterations,
        options.prevent_cycling,
    )


def get_simplex_cache_key(
    problem: LPProblem,
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> tuple:
    """Create a cache key for a simplex result.

    Unlike a numerical solution, a simplex result
    contains variable names, tableau metadata and
    explanatory text.

    Effective variable names are therefore included.
    """

    return (
        get_problem_signature(problem),
        tuple(problem.variables),
        get_simplex_options_signature(options),
    )


def _get_simplex_cache() -> OrderedDict:
    """Return the session-specific simplex cache."""

    initialise_session()

    return st.session_state[SIMPLEX_CACHE_KEY]


def get_cached_simplex_result(
    problem: LPProblem | None = None,
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> SimplexResult:
    """Return a cached simplex result or solve the LP.

    Cache entries are shared between simplex pages
    within the same Streamlit session.

    The cache follows a least-recently-used policy.
    """

    if problem is None:
        problem = get_active_problem()

    cache_key = get_simplex_cache_key(
        problem,
        options,
    )

    cache = _get_simplex_cache()

    # Cache hit: move the entry to the end,
    # marking it as most recently used.

    if cache_key in cache:

        cache.move_to_end(cache_key)

        return cache[cache_key]

    # Cache miss: solve the problem.

    result = solve_simplex(
        problem,
        options=options,
    )

    cache[cache_key] = result

    # Remove the least recently used entries
    # when the maximum cache size is exceeded.

    while len(cache) > MAX_SIMPLEX_CACHE_SIZE:

        cache.popitem(last=False)

    return result


def clear_simplex_cache() -> None:
    """Remove all cached simplex results."""

    cache = _get_simplex_cache()

    cache.clear()


def get_simplex_cache_size() -> int:
    """Return the number of cached simplex results."""

    return len(_get_simplex_cache())


def is_simplex_result_cached(
    problem: LPProblem | None = None,
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> bool:
    """Check whether a simplex result is cached.

    This operation does not solve the problem or
    modify the LRU ordering.
    """

    if problem is None:
        problem = get_active_problem()

    cache_key = get_simplex_cache_key(
        problem,
        options,
    )

    return cache_key in _get_simplex_cache()


def synchronise_simplex_context(
    problem: LPProblem | None = None,
    options: SimplexOptions = DEFAULT_SIMPLEX_OPTIONS,
) -> bool:
    """Synchronise simplex progress with solver context.

    Reset simplex progress whenever the mathematical
    problem, variable names or solver options change.

    Returns True if the context has changed.

    This function does not solve the problem or
    remove previously cached results.
    """

    initialise_session()

    if problem is None:
        problem = get_active_problem()

    new_context = get_simplex_cache_key(
        problem,
        options,
    )

    previous_context = st.session_state[
        SIMPLEX_CONTEXT_KEY
    ]

    if previous_context == new_context:

        return False

    reset_simplex_progress()

    st.session_state[SIMPLEX_CONTEXT_KEY] = (
        new_context
    )

    return True


def reset_simplex_context() -> None:
    """Reset the current simplex context and progress."""

    initialise_session()

    st.session_state[SIMPLEX_CONTEXT_KEY] = None

    reset_simplex_progress()

# ============================================================
# SIMPLEX PROGRESS
# ============================================================

def get_simplex_progress() -> SimplexProgress:
    """Return the current simplex navigation state."""

    initialise_session()

    return st.session_state[
        SIMPLEX_PROGRESS_KEY
    ]


def update_simplex_progress(
    **changes,
) -> SimplexProgress:
    """Update one or more simplex progress settings."""

    current = get_simplex_progress()

    updated = replace(
        current,
        **changes,
    )

    st.session_state[
        SIMPLEX_PROGRESS_KEY
    ] = updated

    return updated


def _validate_step_count(
    n_steps: int,
) -> None:

    if type(n_steps) is not int or n_steps < 0:

        raise ValueError(
            "Number of steps must be a non-negative integer."
        )


def set_simplex_step(
    step_index: int,
    n_steps: int,
) -> SimplexProgress:
    """Set the current simplex step.

    The requested index is restricted to the
    available range of tableaus.
    """

    _validate_step_count(n_steps)

    if type(step_index) is not int:

        raise ValueError(
            "Step index must be an integer."
        )

    maximum_index = max(
        0,
        n_steps - 1,
    )

    step_index = max(
        0,
        min(
            step_index,
            maximum_index,
        ),
    )

    return update_simplex_progress(
        step_index=step_index,
    )


def next_simplex_step(
    n_steps: int,
) -> SimplexProgress:
    """Move to the next simplex tableau."""

    current = get_simplex_progress()

    return set_simplex_step(
        current.step_index + 1,
        n_steps,
    )


def previous_simplex_step(
    n_steps: int,
) -> SimplexProgress:
    """Move to the previous simplex tableau."""

    current = get_simplex_progress()

    return set_simplex_step(
        current.step_index - 1,
        n_steps,
    )


def first_simplex_step(
    n_steps: int,
) -> SimplexProgress:
    """Move to the initial simplex tableau."""

    return set_simplex_step(
        0,
        n_steps,
    )


def last_simplex_step(
    n_steps: int,
) -> SimplexProgress:
    """Move to the final simplex tableau."""

    _validate_step_count(n_steps)

    return set_simplex_step(
        n_steps - 1,
        n_steps,
    )


def reset_simplex_progress() -> SimplexProgress:
    """Reset navigation while preserving display settings."""

    return update_simplex_progress(
        step_index=0,
    )


# ============================================================
# DISPLAY PREFERENCES
# ============================================================

def get_display_preferences() -> DisplayPreferences:
    """Return shared application display settings."""

    initialise_session()

    return st.session_state[
        DISPLAY_PREFERENCES_KEY
    ]


def update_display_preferences(
    **changes,
) -> DisplayPreferences:
    """Update one or more shared display settings."""

    current = get_display_preferences()

    updated = replace(
        current,
        **changes,
    )

    st.session_state[
        DISPLAY_PREFERENCES_KEY
    ] = updated

    return updated


def reset_display_preferences() -> DisplayPreferences:
    """Restore the default presentation settings."""

    initialise_session()

    st.session_state[
        DISPLAY_PREFERENCES_KEY
    ] = DEFAULT_DISPLAY_PREFERENCES

    return DEFAULT_DISPLAY_PREFERENCES


# ============================================================
# INPUT COMPONENT SYNCHRONISATION
# ============================================================

def _input_revision_key(
    prefix: str,
) -> str:
    """Create a persistent revision key for an input."""

    return (
        SESSION_PREFIX
        + "input_revision__"
        + prefix
    )



def synchronise_problem_input(
    prefix: str,
) -> bool:
    """Synchronise input widgets with the active problem.

    Call before rendering the input component.

    Reload only when the active problem has changed
    externally or essential widget state is missing.
    """

    from components.problem_input import (
        load_problem_state,
    )

    if not prefix.strip():
        raise ValueError(
            "Component prefix must not be empty."
        )

    initialise_session()

    problem = get_active_problem()

    current_revision = get_problem_revision()

    revision_key = _input_revision_key(prefix)

    previous_revision = st.session_state.get(
        revision_key,
        -1,
    )

    # Check only essential widget state.
    # Individual constraint keys may legitimately
    # change during example selection.

    essential_keys = (
        f"{prefix}__sense",
        f"{prefix}__objective_0",
    )

    missing_widget_state = any(
        key not in st.session_state
        for key in essential_keys
    )

    needs_reload = (
        previous_revision != current_revision
        or missing_widget_state
    )

    if needs_reload:

        load_problem_state(
            problem,
            prefix,
        )

        st.session_state[
            f"{prefix}__example"
        ] = ""

        st.session_state[
            revision_key
        ] = current_revision

    return needs_reload


def commit_problem_input(
    problem: LPProblem | None,
    prefix: str,
) -> ProblemUpdate | None:
    """Save the result of a rendered input component.

    Invalid input does not replace the active problem.
    """

    if not prefix.strip():

        raise ValueError(
            "Component prefix must not be empty."
        )

    if problem is None:

        return None

    update = set_active_problem(
        problem
    )

    # The current input component already contains
    # the updated problem and does not need reloading.

    st.session_state[
        _input_revision_key(prefix)
    ] = update.revision

    return update


# ============================================================
# APPLICATION RESET
# ============================================================

def reset_application_state() -> None:
    """Restore the application's default state.

    Revision counters remain monotonic so that
    previously rendered input components can detect
    that their state must be reloaded.
    """

    initialise_session()

    reset_active_problem()

    clear_solution_cache()

    reset_display_preferences()

    st.session_state[
        SIMPLEX_PROGRESS_KEY
    ] = DEFAULT_SIMPLEX_PROGRESS


    clear_simplex_cache()

    reset_simplex_context()

