
"""
components/page_layout.py

Reusable page composition and problem definition
for the linear programming learning environment.

This module centralises page configuration,
problem input, dimensionality checks and
session synchronisation.

It does not perform LP or simplex computations.
"""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import streamlit as st

from core.models import LPProblem

from core.validation import (
    validate_problem,
)

from components.application import (
    initialise_application,
)

from components.problem_input import (
    ProblemInputOptions,
    render_problem_input,
)

from components.session import (
    get_active_problem,
    synchronise_problem_input,
    commit_problem_input,
)

from components.ui_style import (
    apply_application_style,
    render_section_header,
    render_page_banner,
)


# ============================================================
# TYPE DEFINITIONS
# ============================================================

PageWidth = Literal["wide", "centered"]

SidebarState = Literal[
    "auto",
    "expanded",
    "collapsed",
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class PageLayoutOptions:
    """Configure a learning environment page."""

    title: str

    caption: str = ""

    page_icon: str = ":material/functions:"

    layout: PageWidth = "wide"

    initial_sidebar_state: SidebarState = (
        "expanded"
    )

    show_title: bool = True

    show_caption: bool = True

    def __post_init__(self) -> None:

        if not self.title.strip():

            raise ValueError(
                "Page title must not be empty."
            )

        if self.layout not in (
            "wide",
            "centered",
        ):

            raise ValueError(
                "Unknown page layout."
            )

        if self.initial_sidebar_state not in (
            "auto",
            "expanded",
            "collapsed",
        ):

            raise ValueError(
                "Unknown initial sidebar state."
            )


GRAPHICAL_PAGE_LAYOUT = PageLayoutOptions(
    title="Graphical method",
    caption=(
        "Explore linear programming problems "
        "using a two-dimensional graphical "
        "representation."
    ),
    page_icon=":material/show_chart:",
)


SIMPLEX_PAGE_LAYOUT = PageLayoutOptions(
    title="Simplex method",
    caption=(
        "Explore the simplex algorithm "
        "step by step using algebraic tableaus."
    ),
    page_icon=":material/table_chart:",
)


GRAPHICAL_SIMPLEX_PAGE_LAYOUT = PageLayoutOptions(
    title="Graphical simplex method",
    caption=(
        "Explore the relationship between "
        "simplex tableaus and the graphical "
        "representation of a linear programme."
    ),
    page_icon=":material/insights:",
)


# ============================================================
# PROBLEM DEFINITION CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ProblemDefinitionOptions:
    """Configure the shared LP problem editor."""

    required_n_variables: int | None = None

    min_constraints: int = 0

    max_constraints: int = 10

    coefficient_step: float = 1.0

    show_examples: bool = True

    show_preview: bool = True

    show_problem_name: bool = True

    show_heading: bool = True

    heading: str = "1. Problem definition"

    use_expander: bool = True

    expander_title: str = (
        "Edit linear programming problem"
    )

    expander_expanded: bool = True

    dimension_specific_prefix: bool = False

    preserve_existing_constraints: bool = True

    show_invalid_problem_message: bool = True

    invalid_problem_message: str = (
        "Define a valid linear programming "
        "problem to continue."
    )

    unsupported_problem_message: str = (
        "This method does not support the "
        "current number of decision variables."
    )

    def __post_init__(self) -> None:

        if self.required_n_variables is not None:

            if (
                type(self.required_n_variables)
                is not int
                or self.required_n_variables < 1
            ):

                raise ValueError(
                    "The required number of variables "
                    "must be a positive integer."
                )

        if (
            type(self.min_constraints) is not int
            or type(self.max_constraints) is not int
        ):

            raise ValueError(
                "Constraint limits must be integers."
            )

        if self.min_constraints < 0:

            raise ValueError(
                "Minimum constraints must "
                "be non-negative."
            )

        if (
            self.max_constraints
            < self.min_constraints
        ):

            raise ValueError(
                "Maximum constraints must not "
                "be smaller than minimum constraints."
            )

        from math import isfinite

        if (
            not isfinite(self.coefficient_step)
            or self.coefficient_step <= 0
        ):

            raise ValueError(
                "Coefficient step must be "
                "finite and positive."
            )


DEFAULT_PROBLEM_DEFINITION_OPTIONS = (
    ProblemDefinitionOptions()
)


GRAPHICAL_PROBLEM_DEFINITION_OPTIONS = (
    ProblemDefinitionOptions(
        required_n_variables=2,

        max_constraints=8,

        use_expander=False,

        invalid_problem_message=(
            "Define a valid two-dimensional "
            "LP problem to continue."
        ),

        unsupported_problem_message=(
            "The graphical method requires "
            "exactly two decision variables."
        ),
    )
)


SIMPLEX_PROBLEM_DEFINITION_OPTIONS = (
    ProblemDefinitionOptions(
        required_n_variables=None,

        max_constraints=10,

        dimension_specific_prefix=True,
    )
)


GRAPHICAL_SIMPLEX_PROBLEM_DEFINITION_OPTIONS = (
    ProblemDefinitionOptions(
        required_n_variables=2,

        max_constraints=10,

        unsupported_problem_message=(
            "The graphical simplex method requires "
            "exactly two decision variables."
        ),
    )
)


# ============================================================
# PAGE INITIALISATION
# ============================================================

def configure_standalone_page(
    options: PageLayoutOptions,
) -> None:
    """Configure a directly executed Streamlit page.

    Do not call this function from a page that is
    already managed by the central app.py entry point.
    """

    st.set_page_config(
        page_title=options.title,
        page_icon=options.page_icon,
        layout=options.layout,
        initial_sidebar_state=(
            options.initial_sidebar_state
        ),
    )

    apply_application_style()



def render_page_header(
    options: PageLayoutOptions,
) -> None:
    """Render a configurable branded page header."""

    if options.show_title:

        render_page_banner(
            title=options.title,
            description=(
                options.caption
                if options.show_caption
                else ""
            ),
        )

    elif options.show_caption and options.caption:

        st.caption(
            options.caption
        )


def initialise_learning_page(
    options: PageLayoutOptions,
    *,
    standalone: bool = False,
) -> None:
    """Initialise the application and render its header."""

    if standalone:

        configure_standalone_page(
            options
        )

    initialise_application()

    render_page_header(
        options
    )


# ============================================================
# DIMENSIONALITY
# ============================================================

def is_problem_supported(
    problem: LPProblem,
    options: ProblemDefinitionOptions = (
        DEFAULT_PROBLEM_DEFINITION_OPTIONS
    ),
) -> bool:
    """Check whether a problem has a supported dimension."""

    required = options.required_n_variables

    if required is None:

        return True

    return problem.n_variables == required


def render_unsupported_problem(
    problem: LPProblem,
    options: ProblemDefinitionOptions,
) -> None:
    """Explain why a problem cannot be displayed."""

    st.warning(
        options.unsupported_problem_message
    )

    st.write(
        f"The active problem contains "
        f"{problem.n_variables} decision variables."
    )

    st.info(
        "Use the Simplex method page or explicitly "
        "change the number of decision variables."
    )

    st.caption(
        "The active problem has not been modified."
    )


def require_supported_dimension(
    problem: LPProblem,
    options: ProblemDefinitionOptions,
) -> bool:
    """Render feedback when dimensionality is unsupported."""

    if is_problem_supported(
        problem,
        options,
    ):

        return True

    render_unsupported_problem(
        problem,
        options,
    )

    return False


# ============================================================
# INPUT CONFIGURATION
# ============================================================

def get_problem_input_prefix(
    prefix: str,
    problem: LPProblem,
    options: ProblemDefinitionOptions = (
        DEFAULT_PROBLEM_DEFINITION_OPTIONS
    ),
) -> str:
    """Return a stable, optionally dimension-specific key."""

    if (
        not isinstance(prefix, str)
        or not prefix.strip()
    ):

        raise ValueError(
            "The input prefix must be "
            "a non-empty string."
        )

    if options.dimension_specific_prefix:

        return (
            f"{prefix}_{problem.n_variables}d"
        )

    return prefix


def build_problem_input_options(
    problem: LPProblem,
    options: ProblemDefinitionOptions = (
        DEFAULT_PROBLEM_DEFINITION_OPTIONS
    ),
) -> ProblemInputOptions:
    """Build the configuration for the LP input component."""

    if not is_problem_supported(
        problem,
        options,
    ):

        raise ValueError(
            "The problem has an unsupported dimension."
        )

    max_constraints = options.max_constraints

    if options.preserve_existing_constraints:

        max_constraints = max(
            max_constraints,
            problem.n_constraints,
        )

    return ProblemInputOptions(
        n_variables=problem.n_variables,

        min_constraints=options.min_constraints,

        max_constraints=max_constraints,

        coefficient_step=options.coefficient_step,

        show_examples=options.show_examples,

        show_preview=options.show_preview,

        show_problem_name=options.show_problem_name,
    )


# ============================================================
# PROBLEM VALIDATION
# ============================================================

def is_valid_problem_definition(
    problem: LPProblem | None,
    options: ProblemDefinitionOptions = (
        DEFAULT_PROBLEM_DEFINITION_OPTIONS
    ),
) -> bool:
    """Check whether an edited problem can be committed."""

    if problem is None:

        return False

    if not is_problem_supported(
        problem,
        options,
    ):

        return False

    return validate_problem(
        problem
    ).is_valid


def render_invalid_problem_message(
    options: ProblemDefinitionOptions,
) -> None:
    """Render a configurable invalid problem message."""

    if options.show_invalid_problem_message:

        st.info(
            options.invalid_problem_message
        )


# ============================================================
# SHARED PROBLEM DEFINITION
# ============================================================

def render_problem_definition(
    prefix: str,
    options: ProblemDefinitionOptions = (
        DEFAULT_PROBLEM_DEFINITION_OPTIONS
    ),
) -> LPProblem | None:
    """Render and synchronise the shared LP problem editor.

    A valid edited problem is committed to the
    central session state.

    Invalid input or unsupported dimensionality
    does not replace the previously active problem.
    """

    active_problem = get_active_problem()

    input_prefix = get_problem_input_prefix(
        prefix,
        active_problem,
        options,
    )

    if options.show_heading:

        render_section_header(
            options.heading
        )

    if not require_supported_dimension(
        active_problem,
        options,
    ):

        return None

    input_options = build_problem_input_options(
        active_problem,
        options,
    )

    synchronise_problem_input(
        input_prefix
    )

    container = (
        st.expander(
            options.expander_title,
            expanded=options.expander_expanded,
        )
        if options.use_expander
        else nullcontext()
    )

    with container:

        problem = render_problem_input(
            prefix=input_prefix,
            options=input_options,
        )

    if not is_valid_problem_definition(
        problem,
        options,
    ):

        render_invalid_problem_message(
            options
        )

        return None

    commit_problem_input(
        problem,
        input_prefix,
    )

    return get_active_problem()
