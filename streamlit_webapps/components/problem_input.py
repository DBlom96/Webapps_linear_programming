
"""
components/problem_input.py

Reusable Streamlit input component for defining
linear programming problems.

Supports example selection, custom objective functions,
dynamic constraints, validation and problem previews.

The component does not solve or visualise LP problems.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import streamlit as st

from core.models import (
    Constraint,
    LPProblem,
    ConstraintSense,
    ObjectiveSense,
)

from core.validation import validate_problem

from examples.lp_problems import (
    get_all_problems,
    DEFAULT_PROBLEM_ID,
)

from visualization.math_notation import latex_problem

from visualization.formatting import (
    format_variable,
    format_number,
)


# ============================================================
# TYPE DEFINITIONS
# ============================================================

CONSTRAINT_SENSES = ("<=", ">=", "=")

SENSE_LABELS = {
    "<=": "≤",
    ">=": "≥",
    "=": "=",
}


# ============================================================
# INPUT CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class ProblemInputOptions:
    """Configuration of the LP input component."""

    n_variables: int = 2

    min_constraints: int = 0
    max_constraints: int = 10

    coefficient_step: float = 1.0

    show_examples: bool = True
    show_preview: bool = True
    show_problem_name: bool = False

    allowed_constraint_senses: tuple[
        ConstraintSense, ...
    ] = ("<=", ">=", "=")

    allowed_objective_senses: tuple[
        ObjectiveSense, ...
    ] = ("max", "min")

    default_problem_id: str = DEFAULT_PROBLEM_ID

    def __post_init__(self):

        if self.n_variables < 1:

            raise ValueError(
                "At least one decision variable is required."
            )

        if self.min_constraints < 0:

            raise ValueError(
                "Minimum constraints must be non-negative."
            )

        if self.max_constraints < self.min_constraints:

            raise ValueError(
                "Maximum constraints must be at least "
                "the minimum number of constraints."
            )

        if (
            not isfinite(self.coefficient_step)
            or self.coefficient_step <= 0
        ):

            raise ValueError(
                "Coefficient step must be finite and positive."
            )

        if not self.allowed_constraint_senses:

            raise ValueError(
                "At least one constraint sense is required."
            )

        if any(
            sense not in CONSTRAINT_SENSES
            for sense in self.allowed_constraint_senses
        ):

            raise ValueError(
                "Invalid constraint sense."
            )

        if not self.allowed_objective_senses:

            raise ValueError(
                "At least one objective sense is required."
            )

        if any(
            sense not in ("max", "min")
            for sense in self.allowed_objective_senses
        ):

            raise ValueError(
                "Invalid objective sense."
            )


DEFAULT_INPUT_OPTIONS = ProblemInputOptions()


# ============================================================
# PROBLEM CONSTRUCTION
# ============================================================

def build_problem(
    objective: Sequence[float],
    constraints: Sequence[Constraint],
    sense: ObjectiveSense = "max",
    variable_names: Sequence[str] = (),
    name: str = "Custom LP problem",
    description: str = "",
) -> LPProblem:
    """Construct an immutable LPProblem from input values."""

    return LPProblem(
        objective=tuple(
            float(value)
            for value in objective
        ),

        constraints=tuple(constraints),

        sense=sense,

        variable_names=tuple(variable_names),

        name=name,

        description=description,
    )


def create_empty_constraint(
    n_variables: int,
    index: int,
    sense: ConstraintSense = "<=",
) -> Constraint:
    """Create a default constraint for a new input row."""

    if n_variables < 1:

        raise ValueError(
            "At least one decision variable is required."
        )

    if index < 0:

        raise ValueError(
            "Constraint index must be non-negative."
        )

    return Constraint(
        coefficients=tuple(
            1.0
            for _ in range(n_variables)
        ),

        sense=sense,

        rhs=10.0,

        name=f"C{index + 1}",
    )


def create_default_problem(
    options: ProblemInputOptions = DEFAULT_INPUT_OPTIONS,
) -> LPProblem:
    """Create a generic problem compatible with the options."""

    n_constraints = min(
        options.max_constraints,
        max(
            options.min_constraints,
            options.n_variables,
        ),
    )

    constraints = tuple(
        create_empty_constraint(
            n_variables=options.n_variables,
            index=index,
            sense=options.allowed_constraint_senses[0],
        )
        for index in range(n_constraints)
    )

    return LPProblem(
        objective=tuple(
            1.0
            for _ in range(options.n_variables)
        ),

        constraints=constraints,

        sense=options.allowed_objective_senses[0],

        name="Custom LP problem",
    )


# ============================================================
# EXAMPLE PROBLEM FILTERING
# ============================================================

def is_compatible_problem(
    problem: LPProblem,
    options: ProblemInputOptions,
) -> bool:
    """Check whether a problem can be edited by this component."""

    if not validate_problem(problem).is_valid:
        return False

    if problem.n_variables != options.n_variables:
        return False

    if not (
        options.min_constraints
        <= problem.n_constraints
        <= options.max_constraints
    ):
        return False

    if problem.sense not in options.allowed_objective_senses:
        return False

    if any(
        constraint.sense
        not in options.allowed_constraint_senses
        for constraint in problem.constraints
    ):
        return False

    return True


def get_compatible_examples(
    options: ProblemInputOptions = DEFAULT_INPUT_OPTIONS,
) -> dict[str, LPProblem]:
    """Return examples compatible with the input configuration."""

    return {
        problem_id: problem

        for problem_id, problem
        in get_all_problems().items()

        if is_compatible_problem(
            problem,
            options,
        )
    }


def get_initial_problem(
    options: ProblemInputOptions = DEFAULT_INPUT_OPTIONS,
) -> LPProblem:
    """Return the preferred initial problem."""

    if not options.show_examples:
        return create_default_problem(options)

    examples = get_compatible_examples(options)

    if options.default_problem_id in examples:

        return examples[
            options.default_problem_id
        ]

    if examples:

        return next(
            iter(examples.values())
        )

    return create_default_problem(options)


# ============================================================
# SESSION STATE KEYS
# ============================================================

def _key(
    prefix: str,
    name: str,
) -> str:
    """Create a namespaced Streamlit session state key."""

    return f"{prefix}__{name}"


def _constraint_key(
    prefix: str,
    row: int,
    field: str,
) -> str:
    """Create a session state key for a constraint field."""

    return _key(
        prefix,
        f"constraint_{row}_{field}",
    )


# ============================================================
# SESSION STATE INITIALISATION
# ============================================================

def _write_constraint_state(
    constraint: Constraint,
    index: int,
    prefix: str,
) -> None:
    """Write a constraint to Streamlit session state."""

    for j, coefficient in enumerate(
        constraint.coefficients
    ):

        st.session_state[
            _constraint_key(
                prefix,
                index,
                f"coefficient_{j}",
            )
        ] = float(coefficient)

    st.session_state[
        _constraint_key(
            prefix,
            index,
            "sense",
        )
    ] = constraint.sense

    st.session_state[
        _constraint_key(
            prefix,
            index,
            "rhs",
        )
    ] = float(constraint.rhs)

    st.session_state[
        _constraint_key(
            prefix,
            index,
            "name",
        )
    ] = constraint.name or f"C{index + 1}"


def load_problem_state(
    problem: LPProblem,
    prefix: str,
) -> None:
    """Load a complete LP problem into session state.

    Call before rendering the associated widgets,
    or from a Streamlit callback.
    """

    old_count = st.session_state.get(
        _key(prefix, "n_constraints"),
        0,
    )

    # Remove fields belonging to old constraint rows.

    for index in range(old_count):

        row_prefix = _constraint_key(
            prefix,
            index,
            "",
        )

        for state_key in list(st.session_state.keys()):

            if state_key.startswith(row_prefix):

                del st.session_state[state_key]

    st.session_state[
        _key(prefix, "problem_name")
    ] = problem.name

    st.session_state[
        _key(prefix, "description")
    ] = problem.description

    st.session_state[
        _key(prefix, "sense")
    ] = problem.sense

    st.session_state[
        _key(prefix, "variable_names")
    ] = problem.variables

    st.session_state[
        _key(prefix, "n_constraints")
    ] = problem.n_constraints

    for index, coefficient in enumerate(
        problem.objective
    ):

        st.session_state[
            _key(
                prefix,
                f"objective_{index}",
            )
        ] = float(coefficient)

    for index, constraint in enumerate(
        problem.constraints
    ):

        _write_constraint_state(
            constraint,
            index,
            prefix,
        )

    st.session_state[
        _key(prefix, "initialised")
    ] = True


def initialise_problem_state(
    prefix: str,
    options: ProblemInputOptions,
    initial_problem: LPProblem | None = None,
) -> None:
    """Initialise input state once per component."""

    if st.session_state.get(
        _key(prefix, "initialised"),
        False,
    ):

        return

    if initial_problem is None:

        initial_problem = get_initial_problem(
            options
        )

    if not is_compatible_problem(
        initial_problem,
        options,
    ):

        raise ValueError(
            "Initial problem is incompatible "
            "with the input options."
        )

    load_problem_state(
        initial_problem,
        prefix,
    )


# ============================================================
# CONSTRAINT CALLBACKS
# ============================================================

def _add_constraint(
    prefix: str,
    options: ProblemInputOptions,
) -> None:
    """Add a new constraint row."""

    count_key = _key(
        prefix,
        "n_constraints",
    )

    count = st.session_state[count_key]

    if count >= options.max_constraints:
        return

    constraint = create_empty_constraint(
        n_variables=options.n_variables,

        index=count,

        sense=options.allowed_constraint_senses[0],
    )

    _write_constraint_state(
        constraint,
        count,
        prefix,
    )

    st.session_state[count_key] = count + 1


def _remove_constraint(
    prefix: str,
    options: ProblemInputOptions,
) -> None:
    """Remove the last constraint row."""

    count_key = _key(
        prefix,
        "n_constraints",
    )

    count = st.session_state[count_key]

    if count <= options.min_constraints:
        return

    index = count - 1

    row_prefix = _constraint_key(
        prefix,
        index,
        "",
    )

    for state_key in list(st.session_state.keys()):

        if state_key.startswith(row_prefix):

            del st.session_state[state_key]

    st.session_state[count_key] = count - 1


# ============================================================
# EXAMPLE SELECTION
# ============================================================

def _load_selected_example(
    prefix: str,
    examples: dict[str, LPProblem],
) -> None:
    """Load the example selected by the user."""

    problem_id = st.session_state[
        _key(prefix, "example")
    ]

    if problem_id in examples:

        load_problem_state(
            examples[problem_id],
            prefix,
        )


def render_example_selector(
    prefix: str,
    options: ProblemInputOptions,
) -> None:
    """Render example selection and reset controls."""

    if not options.show_examples:
        return

    examples = get_compatible_examples(options)

    if not examples:
        return

    example_key = _key(
        prefix,
        "example",
    )

    # The empty selection avoids overwriting a custom
    # initial problem when the component first appears.

    choices = [""] + list(examples.keys())

    selection_col, reset_col = st.columns([4, 1])

    with selection_col:

        st.selectbox(
            "Example problem",

            options=choices,

            format_func=lambda problem_id: (
                "Select an example"
                if problem_id == ""
                else examples[problem_id].name
            ),

            key=example_key,

            on_change=_load_selected_example,

            args=(prefix, examples),
        )

    with reset_col:

        st.write("")

        st.button(
            "Reset",

            key=_key(prefix, "reset"),

            disabled=(
                st.session_state.get(example_key, "")
                not in examples
            ),

            on_click=_load_selected_example,

            args=(prefix, examples),
        )


# ============================================================
# OBJECTIVE INPUT
# ============================================================

def render_objective_input(
    prefix: str,
    options: ProblemInputOptions,
) -> tuple[ObjectiveSense, tuple[float, ...]]:
    """Render the objective sense and coefficients."""

    st.markdown("#### Objective function")

    sense = st.radio(
        "Optimisation direction",

        options=options.allowed_objective_senses,

        format_func=lambda value: (
            "Maximise"
            if value == "max"
            else "Minimise"
        ),

        horizontal=True,

        key=_key(prefix, "sense"),
    )

    variable_names = st.session_state[
        _key(prefix, "variable_names")
    ]

    coefficients = []

    # Limit the number of widgets per row.

    for start in range(
        0,
        options.n_variables,
        4,
    ):

        stop = min(
            start + 4,
            options.n_variables,
        )

        columns = st.columns(
            stop - start
        )

        for column, index in zip(
            columns,
            range(start, stop),
        ):

            with column:

                value = st.number_input(
                    label=format_variable(
                        variable_names[index]
                    ),

                    step=options.coefficient_step,

                    format="%.10g",

                    key=_key(
                        prefix,
                        f"objective_{index}",
                    ),
                )

                coefficients.append(
                    float(value)
                )

    return sense, tuple(coefficients)


# ============================================================
# CONSTRAINT INPUT
# ============================================================

def render_constraint_row(
    index: int,
    prefix: str,
    options: ProblemInputOptions,
) -> Constraint:
    """Render one editable LP constraint."""

    variable_names = st.session_state[
        _key(prefix, "variable_names")
    ]

    name = st.session_state[
        _constraint_key(
            prefix,
            index,
            "name",
        )
    ]

    columns = st.columns(
        [0.6]
        + [1.0] * options.n_variables
        + [0.9, 1.2]
    )

    columns[0].markdown(
        f"**{name}**"
    )

    coefficients = []

    for j in range(
        options.n_variables
    ):

        with columns[j + 1]:

            value = st.number_input(
                label=(
                    f"{name}: "
                    f"{format_variable(variable_names[j])}"
                ),

                step=options.coefficient_step,

                format="%.10g",

                key=_constraint_key(
                    prefix,
                    index,
                    f"coefficient_{j}",
                ),

                label_visibility="collapsed",
            )

            coefficients.append(
                float(value)
            )

    with columns[-2]:

        sense = st.selectbox(
            label=f"{name}: sense",

            options=options.allowed_constraint_senses,

            format_func=lambda value: (
                SENSE_LABELS[value]
            ),

            key=_constraint_key(
                prefix,
                index,
                "sense",
            ),

            label_visibility="collapsed",
        )

    with columns[-1]:

        rhs = st.number_input(
            label=f"{name}: RHS",

            step=options.coefficient_step,

            format="%.10g",

            key=_constraint_key(
                prefix,
                index,
                "rhs",
            ),

            label_visibility="collapsed",
        )

    return Constraint(
        coefficients=tuple(coefficients),

        sense=sense,

        rhs=float(rhs),

        name=name,
    )


def render_constraints_input(
    prefix: str,
    options: ProblemInputOptions,
) -> tuple[Constraint, ...]:
    """Render the complete constraint input section."""

    st.markdown("#### Constraints")

    count = st.session_state[
        _key(prefix, "n_constraints")
    ]

    variable_names = st.session_state[
        _key(prefix, "variable_names")
    ]

    if count > 0:

        headers = st.columns(
            [0.6]
            + [1.0] * options.n_variables
            + [0.9, 1.2]
        )

        headers[0].caption("")

        for index, name in enumerate(
            variable_names
        ):

            headers[index + 1].caption(
                format_variable(name)
            )

        headers[-2].caption("Sense")
        headers[-1].caption("RHS")

    else:

        st.caption(
            "No explicit constraints defined."
        )

    constraints = tuple(
        render_constraint_row(
            index,
            prefix,
            options,
        )

        for index in range(count)
    )

    add_col, remove_col = st.columns(2)

    with add_col:

        st.button(
            "＋ Add constraint",

            key=_key(
                prefix,
                "add_constraint",
            ),

            disabled=(
                count >= options.max_constraints
            ),

            on_click=_add_constraint,

            args=(prefix, options),
        )

    with remove_col:

        st.button(
            "− Remove last constraint",

            key=_key(
                prefix,
                "remove_constraint",
            ),

            disabled=(
                count <= options.min_constraints
            ),

            on_click=_remove_constraint,

            args=(prefix, options),
        )

    st.caption(
        f"{count} of "
        f"{options.max_constraints} constraints"
    )

    return constraints


# ============================================================
# PROBLEM PREVIEW
# ============================================================

def _format_objective_preview(
    problem: LPProblem,
) -> str:
    """Create a readable objective expression."""

    terms = []

    for coefficient, variable in zip(
        problem.objective,
        problem.variables,
    ):

        if coefficient == 0:
            continue

        magnitude = abs(coefficient)

        coefficient_text = (
            ""
            if magnitude == 1
            else format_number(magnitude)
        )

        term = (
            coefficient_text
            + format_variable(variable)
        )

        if not terms:

            terms.append(
                f"-{term}"
                if coefficient < 0
                else term
            )

        else:

            terms.append(
                f" - {term}"
                if coefficient < 0
                else f" + {term}"
            )

    expression = "".join(terms) or "0"

    sense = (
        "Maximise"
        if problem.sense == "max"
        else "Minimise"
    )

    return f"{sense} Z = {expression}"


def render_problem_preview(
    problem: LPProblem,
) -> None:
    """Display the current mathematical formulation."""

    st.markdown("#### Mathematical formulation")

    st.latex(latex_problem(problem))


# ============================================================
# VALIDATION FEEDBACK
# ============================================================

def render_validation_feedback(
    problem: LPProblem,
) -> bool:
    """Display validation issues and return validity."""

    result = validate_problem(problem)

    for issue in result.errors:

        st.error(
            f"{issue.field}: {issue.message}"
            if issue.field
            else issue.message
        )

    for issue in result.warnings:

        st.warning(
            f"{issue.field}: {issue.message}"
            if issue.field
            else issue.message
        )

    return result.is_valid


# ============================================================
# MAIN INPUT COMPONENT
# ============================================================

def render_problem_input(
    prefix: str = "lp_input",

    options: ProblemInputOptions = DEFAULT_INPUT_OPTIONS,

    initial_problem: LPProblem | None = None,

) -> LPProblem | None:
    """Render a reusable Streamlit LP input component.

    Parameters
    ----------
    prefix:
        Unique identifier for this component instance.

    options:
        Configuration of the input component.

    initial_problem:
        Optional initial LP problem. Applied only when
        the component is first initialised.

    Returns
    -------
    LPProblem | None
        The current valid LP problem, or None when
        structural validation fails.
    """

    if not prefix.strip():

        raise ValueError(
            "Component prefix must not be empty."
        )

    initialise_problem_state(
        prefix,
        options,
        initial_problem,
    )

    st.markdown("### Define your LP problem")

    render_example_selector(
        prefix,
        options,
    )

    if options.show_problem_name:

        st.text_input(
            "Problem name",

            key=_key(
                prefix,
                "problem_name",
            ),
        )

    st.divider()

    sense, objective = render_objective_input(
        prefix,
        options,
    )

    st.divider()

    constraints = render_constraints_input(
        prefix,
        options,
    )

    variable_names = st.session_state[
        _key(prefix, "variable_names")
    ]

    problem = build_problem(
        objective=objective,

        constraints=constraints,

        sense=sense,

        variable_names=variable_names,

        name=st.session_state[
            _key(prefix, "problem_name")
        ],

        description=st.session_state[
            _key(prefix, "description")
        ],
    )

    st.divider()

    valid = render_validation_feedback(
        problem
    )

    if options.show_preview and valid:

        render_problem_preview(
            problem
        )

    if not valid:
        return None

    return problem
