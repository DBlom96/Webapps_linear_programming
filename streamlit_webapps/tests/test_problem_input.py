
"""
tests/test_problem_input.py

Unit and Streamlit integration tests for
the reusable LP problem input component.
"""

import pytest

from streamlit.testing.v1 import AppTest

from core.models import Constraint, LPProblem

from core.validation import validate_problem

from examples.lp_problems import get_problem

from components.problem_input import (
    ProblemInputOptions,
    DEFAULT_INPUT_OPTIONS,
    build_problem,
    create_empty_constraint,
    create_default_problem,
    is_compatible_problem,
    get_compatible_examples,
    get_initial_problem,
)


# ============================================================
# TEST APPLICATION
# ============================================================

def input_test_app():
    """Minimal Streamlit app used by integration tests."""

    import streamlit as st

    from components.problem_input import (
        render_problem_input,
    )

    problem = render_problem_input(
        prefix="test",
    )

    # Store the returned problem for test assertions.

    st.session_state["test_result"] = problem


@pytest.fixture
def app():

    return AppTest.from_function(
        input_test_app,
        default_timeout=10,
    ).run()


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_options():

    assert DEFAULT_INPUT_OPTIONS.n_variables == 2

    assert DEFAULT_INPUT_OPTIONS.min_constraints == 0

    assert DEFAULT_INPUT_OPTIONS.max_constraints == 10


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_variables": 0},
        {"min_constraints": -1},
        {"max_constraints": -1},
        {
            "min_constraints": 5,
            "max_constraints": 3,
        },
        {"coefficient_step": 0},
        {"coefficient_step": -1},
        {"coefficient_step": float("nan")},
        {"coefficient_step": float("inf")},
        {"allowed_constraint_senses": ()},
        {"allowed_constraint_senses": ("invalid",)},
        {"allowed_objective_senses": ()},
        {"allowed_objective_senses": ("invalid",)},
    ],
)
def test_invalid_options(kwargs):

    with pytest.raises(ValueError):

        ProblemInputOptions(**kwargs)


# ============================================================
# PROBLEM CONSTRUCTION
# ============================================================

def test_build_problem():

    constraints = [
        Constraint(
            coefficients=(1, 2),
            sense="<=",
            rhs=10,
        )
    ]

    problem = build_problem(
        objective=[3, 5],
        constraints=constraints,
    )

    assert isinstance(problem, LPProblem)

    assert problem.objective == (3.0, 5.0)

    assert problem.constraints == tuple(
        constraints
    )

    assert problem.sense == "max"

    assert validate_problem(problem).is_valid


def test_build_minimisation_problem():

    problem = build_problem(
        objective=[3, 2],
        constraints=[],
        sense="min",
        variable_names=["a", "b"],
    )

    assert problem.sense == "min"

    assert problem.variables == ("a", "b")


def test_build_problem_independence():

    objective = [3, 5]

    problem = build_problem(
        objective=objective,
        constraints=[],
    )

    objective[0] = 100

    assert problem.objective == (3, 5)


# ============================================================
# DEFAULT CONSTRAINTS
# ============================================================

def test_create_empty_constraint():

    constraint = create_empty_constraint(
        n_variables=2,
        index=0,
    )

    assert constraint.coefficients == (1, 1)

    assert constraint.sense == "<="

    assert constraint.rhs == 10

    assert constraint.name == "C1"


def test_create_three_variable_constraint():

    constraint = create_empty_constraint(
        n_variables=3,
        index=2,
        sense=">=",
    )

    assert constraint.coefficients == (1, 1, 1)

    assert constraint.name == "C3"

    assert constraint.sense == ">="


@pytest.mark.parametrize(
    "n_variables, index",
    [
        (0, 0),
        (2, -1),
    ],
)
def test_invalid_empty_constraint(
    n_variables,
    index,
):

    with pytest.raises(ValueError):

        create_empty_constraint(
            n_variables,
            index,
        )


# ============================================================
# DEFAULT PROBLEMS
# ============================================================

@pytest.mark.parametrize(
    "n_variables",
    [1, 2, 3, 4],
)
def test_default_problem(n_variables):

    options = ProblemInputOptions(
        n_variables=n_variables,
    )

    problem = create_default_problem(
        options
    )

    assert problem.n_variables == n_variables

    assert validate_problem(problem).is_valid


def test_default_problem_constraint_limit():

    options = ProblemInputOptions(
        n_variables=4,
        max_constraints=2,
    )

    problem = create_default_problem(
        options
    )

    assert problem.n_constraints == 2


def test_default_problem_without_constraints():

    options = ProblemInputOptions(
        max_constraints=0,
    )

    problem = create_default_problem(
        options
    )

    assert problem.n_constraints == 0


def test_default_problem_minimum_constraints():

    options = ProblemInputOptions(
        n_variables=2,
        min_constraints=5,
    )

    problem = create_default_problem(
        options
    )

    assert problem.n_constraints == 5


def test_default_problem_allowed_senses():

    options = ProblemInputOptions(
        allowed_objective_senses=("min",),
        allowed_constraint_senses=(">=",),
    )

    problem = create_default_problem(
        options
    )

    assert problem.sense == "min"

    assert all(
        constraint.sense == ">="
        for constraint in problem.constraints
    )


# ============================================================
# EXAMPLE FILTERING
# ============================================================

def test_all_examples_compatible():

    examples = get_compatible_examples()

    assert len(examples) == 8


def test_simplex_example_filter():

    options = ProblemInputOptions(
        allowed_constraint_senses=("<=",),
        allowed_objective_senses=("max",),
    )

    examples = get_compatible_examples(
        options
    )

    assert set(examples) == {
        "basic_max",
        "redundant",
        "multiple_optima",
        "degenerate",
    }


def test_three_variable_examples():

    options = ProblemInputOptions(
        n_variables=3,
    )

    assert get_compatible_examples(
        options
    ) == {}


def test_maximum_constraints_filter():

    options = ProblemInputOptions(
        max_constraints=1,
    )

    examples = get_compatible_examples(
        options
    )

    assert set(examples) == {
        "unbounded"
    }


def test_minimum_constraints_filter():

    options = ProblemInputOptions(
        min_constraints=3,
    )

    examples = get_compatible_examples(
        options
    )

    assert all(
        problem.n_constraints >= 3
        for problem in examples.values()
    )


def test_incompatible_problem():

    options = ProblemInputOptions(
        n_variables=3,
    )

    assert not is_compatible_problem(
        get_problem("basic_max"),
        options,
    )


# ============================================================
# INITIAL PROBLEM
# ============================================================

def test_initial_problem():

    assert get_initial_problem() == (
        get_problem("basic_max")
    )


def test_custom_initial_example():

    options = ProblemInputOptions(
        default_problem_id="basic_min",
    )

    assert get_initial_problem(
        options
    ) == get_problem("basic_min")


def test_initial_problem_fallback():

    options = ProblemInputOptions(
        n_variables=3,
    )

    problem = get_initial_problem(
        options
    )

    assert problem.n_variables == 3


def test_initial_problem_without_examples():

    options = ProblemInputOptions(
        show_examples=False,
    )

    problem = get_initial_problem(
        options
    )

    assert problem.name == "Custom LP problem"


# ============================================================
# STREAMLIT INTEGRATION TESTS
# ============================================================

def test_app_initialisation(app):

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.objective == (3, 5)

    assert problem.n_constraints == 3


def test_edit_objective(app):

    app.number_input(
        key="test__objective_0"
    ).set_value(7.0).run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.objective == (7, 5)


def test_edit_objective_sense(app):

    app.radio(
        key="test__sense"
    ).set_value("min").run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.sense == "min"


def test_edit_constraint_rhs(app):

    app.number_input(
        key="test__constraint_0_rhs"
    ).set_value(8.0).run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.constraints[0].rhs == 8


def test_edit_constraint_sense(app):

    app.selectbox(
        key="test__constraint_0_sense"
    ).select(">=").run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.constraints[0].sense == ">="


def test_add_constraint(app):

    app.button(
        key="test__add_constraint"
    ).click().run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.n_constraints == 4

    assert problem.constraints[-1].name == "C4"


def test_remove_constraint(app):

    app.button(
        key="test__remove_constraint"
    ).click().run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.n_constraints == 2


def test_select_example(app):

    app.selectbox(
        key="test__example"
    ).select("basic_min").run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.sense == "min"

    assert problem.objective == (3, 2)

    assert problem.n_constraints == 2


def test_reset_example(app):

    app.selectbox(
        key="test__example"
    ).select("basic_max").run()

    app.number_input(
        key="test__objective_0"
    ).set_value(100.0).run()

    app.button(
        key="test__reset"
    ).click().run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.objective == (3, 5)


def test_state_persistence(app):

    app.number_input(
        key="test__objective_0"
    ).set_value(7.0).run()

    app.button(
        key="test__add_constraint"
    ).click().run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.objective == (7, 5)

    assert problem.n_constraints == 4


def test_remove_all_constraints(app):

    for _ in range(3):

        app.button(
            key="test__remove_constraint"
        ).click().run()

    assert len(app.exception) == 0

    problem = app.session_state[
        "test_result"
    ]

    assert problem.n_constraints == 0

    assert app.button(
        key="test__remove_constraint"
    ).disabled


def test_zero_objective_warning(app):

    app.number_input(
        key="test__objective_0"
    ).set_value(0.0).run()

    app.number_input(
        key="test__objective_1"
    ).set_value(0.0).run()

    assert len(app.exception) == 0

    assert len(app.warning) >= 1

    problem = app.session_state[
        "test_result"
    ]

    assert problem.objective == (0, 0)


def test_preview_uses_latex(monkeypatch):
    from unittest.mock import Mock
    from components import problem_input
    from visualization.math_notation import latex_problem

    problem = get_problem("basic_max")
    latex = Mock()
    monkeypatch.setattr(problem_input.st, "latex", latex)
    monkeypatch.setattr(problem_input.st, "markdown", Mock())
    problem_input.render_problem_preview(problem)
    latex.assert_called_once_with(latex_problem(problem))
