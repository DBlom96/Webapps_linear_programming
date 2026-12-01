
"""
tests/test_results.py

Tests for LP result analysis and presentation.
"""

import pytest

from streamlit.testing.v1 import AppTest

from core.models import (
    Constraint,
    LPProblem,
    LPSolution,
    SolutionStatus,
)

from core.solver import solve_graphical

from examples.lp_problems import get_problem

from components.results import (
    ResultsOptions,
    analyse_constraint,
    analyse_constraints,
    get_binding_constraints,
    analyse_vertices,
    create_vertex_dataframe,
    create_constraint_dataframe,
)


# ============================================================
# CONFIGURATION
# ============================================================

@pytest.mark.parametrize(
    "tolerance",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_tolerance(tolerance):

    with pytest.raises(ValueError):

        ResultsOptions(
            tolerance=tolerance,
        )


# ============================================================
# CONSTRAINT ANALYSIS
# ============================================================

@pytest.mark.parametrize(
    "sense, rhs, slack, surplus, binding, satisfied",
    [
        ("<=", 5, 2, None, False, True),
        ("<=", 3, 0, None, True, True),
        ("<=", 2, -1, None, False, False),

        (">=", 2, None, 1, False, True),
        (">=", 3, None, 0, True, True),
        (">=", 4, None, -1, False, False),

        ("=", 3, None, None, True, True),
        ("=", 4, None, None, False, False),
        ("=", 2, None, None, False, False),
    ],
)
def test_analyse_constraint(
    sense,
    rhs,
    slack,
    surplus,
    binding,
    satisfied,
):

    constraint = Constraint(
        coefficients=(1, 1),
        sense=sense,
        rhs=rhs,
    )

    analysis = analyse_constraint(
        constraint,
        values=(1, 2),
    )

    assert analysis.lhs == pytest.approx(3)

    assert analysis.rhs == rhs

    assert analysis.slack == slack

    assert analysis.surplus == surplus

    assert analysis.residual == pytest.approx(
        3 - rhs
    )

    assert analysis.is_binding is binding

    assert analysis.is_satisfied is satisfied


def test_floating_point_residual():

    constraint = Constraint(
        coefficients=(1, 0),
        sense="<=",
        rhs=3,
    )

    analysis = analyse_constraint(
        constraint,

        values=(
            3.0000000000000004,
            0,
        ),
    )

    assert analysis.slack == 0

    assert analysis.residual == 0

    assert analysis.is_binding

    assert analysis.is_satisfied


def test_scaled_constraint():

    constraint = Constraint(
        coefficients=(1e-12, 0),
        sense="<=",
        rhs=3e-12,
    )

    analysis = analyse_constraint(
        constraint,
        values=(4, 0),
    )

    assert not analysis.is_satisfied

    assert not analysis.is_binding


def test_zero_constraint():

    constraint = Constraint(
        coefficients=(0, 0),
        sense="<=",
        rhs=-1e-12,
    )

    analysis = analyse_constraint(
        constraint,
        values=(0, 0),
    )

    assert not analysis.is_satisfied


@pytest.mark.parametrize(
    "values",
    [
        (1,),
        (1, 2, 3),
        (float("nan"), 2),
        (1, float("inf")),
    ],
)
def test_invalid_solution_values(values):

    constraint = Constraint(
        coefficients=(1, 1),
        sense="<=",
        rhs=5,
    )

    with pytest.raises(ValueError):

        analyse_constraint(
            constraint,
            values,
        )


# ============================================================
# COMPLETE CONSTRAINT ANALYSIS
# ============================================================

def test_basic_max_constraints():

    problem = get_problem("basic_max")

    analyses = analyse_constraints(
        problem,
        values=(2, 6),
    )

    assert len(analyses) == 3

    assert [
        analysis.slack

        for analysis in analyses
    ] == [2, 0, 0]

    assert all(
        analysis.is_satisfied

        for analysis in analyses
    )


def test_binding_constraints():

    problem = get_problem("basic_max")

    analyses = analyse_constraints(
        problem,
        values=(2, 6),
    )

    binding = get_binding_constraints(
        analyses
    )

    assert [
        analysis.constraint.name

        for analysis in binding
    ] == ["C2", "C3"]


def test_non_negativity_constraints():

    problem = get_problem("basic_max")

    analyses = analyse_constraints(
        problem,

        values=(0, 6),

        include_non_negativity=True,
    )

    assert len(analyses) == 5

    assert analyses[-2].is_binding

    assert not analyses[-1].is_binding

    assert analyses[-2].surplus == 0

    assert analyses[-1].surplus == 6


def test_negative_variable():

    problem = get_problem("basic_max")

    analyses = analyse_constraints(
        problem,

        values=(-1, 2),

        include_non_negativity=True,
    )

    assert not analyses[-2].is_satisfied


def test_mixed_constraints():

    problem = get_problem(
        "mixed_constraints"
    )

    analyses = analyse_constraints(
        problem,
        values=(4, 2),
    )

    assert analyses[0].slack == 0

    assert analyses[1].surplus == 2

    assert analyses[2].residual == 0

    assert analyses[2].is_binding


def test_three_variable_problem():

    problem = LPProblem(
        objective=(1, 2, 3),

        constraints=(
            Constraint(
                coefficients=(1, 1, 1),
                sense="<=",
                rhs=10,
            ),
        ),
    )

    analyses = analyse_constraints(
        problem,
        values=(1, 2, 3),
    )

    assert analyses[0].lhs == 6

    assert analyses[0].slack == 4


def test_no_constraints():

    problem = LPProblem(
        objective=(1, 1),
        constraints=(),
    )

    analyses = analyse_constraints(
        problem,
        values=(0, 0),
    )

    assert analyses == ()


# ============================================================
# VERTEX ANALYSIS
# ============================================================

def test_basic_max_vertices():

    problem = get_problem("basic_max")

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    assert len(analyses) == 5

    optimal = [
        analysis

        for analysis in analyses

        if analysis.is_optimal
    ]

    assert len(optimal) == 1

    assert optimal[0].point == pytest.approx(
        (2, 6)
    )

    assert optimal[0].objective_value == (
        pytest.approx(36)
    )


def test_basic_min_vertices():

    problem = get_problem("basic_min")

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    optimal = [
        analysis

        for analysis in analyses

        if analysis.is_optimal
    ]

    assert len(optimal) == 1

    assert optimal[0].point == pytest.approx(
        (0, 4)
    )

    assert optimal[0].objective_value == (
        pytest.approx(8)
    )


def test_multiple_optimal_vertices():

    problem = get_problem(
        "multiple_optima"
    )

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    optimal = [
        analysis

        for analysis in analyses

        if analysis.is_optimal
    ]

    assert len(optimal) == 2

    points = {
        tuple(
            round(value, 8)
            for value in analysis.point
        )

        for analysis in optimal
    }

    assert points == {
        (2, 4),
        (4, 2),
    }


def test_vertices_without_solution():

    problem = get_problem("basic_max")

    analyses = analyse_vertices(
        problem
    )

    assert len(analyses) == 5

    assert not any(
        analysis.is_optimal

        for analysis in analyses
    )


def test_infeasible_vertices():

    problem = get_problem("infeasible")

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    assert analyses == ()


def test_unbounded_vertices():

    problem = get_problem("unbounded")

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    assert len(analyses) == 2

    assert not any(
        analysis.is_optimal

        for analysis in analyses
    )


def test_zero_objective():

    problem = LPProblem(
        objective=(0, 0),

        constraints=(
            Constraint(
                coefficients=(1, 1),
                sense="<=",
                rhs=4,
            ),
        ),
    )

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    assert len(analyses) == 3

    assert all(
        analysis.is_optimal

        for analysis in analyses
    )


def test_non_2d_vertices():

    problem = LPProblem(
        objective=(1, 2, 3),
        constraints=(),
    )

    with pytest.raises(ValueError):

        analyse_vertices(problem)


# ============================================================
# DATAFRAME CONSTRUCTION
# ============================================================

def test_vertex_dataframe():

    problem = get_problem("basic_max")

    solution = solve_graphical(problem)

    analyses = analyse_vertices(
        problem,
        solution,
    )

    df = create_vertex_dataframe(
        problem,
        analyses,
    )

    assert len(df) == 5

    assert "Z" in df.columns

    assert "Status" in df.columns

    optimal = df[
        df["Status"] == "Optimal"
    ]

    assert len(optimal) == 1

    assert optimal.iloc[0]["Z"] == "36"


def test_hidden_vertex_results():

    problem = get_problem("basic_max")

    analyses = analyse_vertices(
        problem
    )

    df = create_vertex_dataframe(
        problem,

        analyses,

        show_objective_values=False,

        show_optimal=False,
    )

    assert "Z" not in df.columns

    assert "Status" not in df.columns

    assert len(df) == 5


def test_constraint_dataframe():

    problem = get_problem("basic_max")

    analyses = analyse_constraints(
        problem,
        values=(2, 6),
    )

    df = create_constraint_dataframe(
        problem,
        analyses,
    )

    assert len(df) == 3

    assert df["Slack"].tolist() == [
        "2",
        "0",
        "0",
    ]

    assert df["Binding"].tolist() == [
        "No",
        "Yes",
        "Yes",
    ]


def test_empty_constraint_dataframe():

    problem = LPProblem(
        objective=(1, 1),
        constraints=(),
    )

    df = create_constraint_dataframe(
        problem,
        analyses=(),
    )

    assert df.empty

    assert "Constraint" in df.columns


# ============================================================
# STREAMLIT TEST APPLICATION
# ============================================================

def results_test_app():

    import streamlit as st

    from examples.lp_problems import (
        get_problem,
        get_problem_ids,
    )

    from core.solver import solve_graphical

    from components.results import (
        ResultsOptions,
        render_results,
    )

    problem_id = st.selectbox(
        "Problem",
        options=get_problem_ids(),
        key="problem",
    )

    reveal = st.checkbox(
        "Reveal solution",
        value=True,
        key="reveal",
    )

    problem = get_problem(problem_id)

    solution = solve_graphical(problem)

    render_results(
        problem,

        solution,

        options=ResultsOptions(
            reveal_solution=reveal,
        ),
    )


@pytest.fixture
def app():

    return AppTest.from_function(
        results_test_app,
        default_timeout=10,
    ).run()


# ============================================================
# STREAMLIT INTEGRATION TESTS
# ============================================================

def test_render_optimal_results(app):

    assert len(app.exception) == 0

    assert len(app.metric) == 3

    metrics = {
        metric.label: metric.value

        for metric in app.metric
    }

    assert metrics["Optimal Z"] == "36"

    assert len(app.dataframe) == 2


def test_render_infeasible_results(app):

    app.selectbox(
        key="problem"
    ).select("infeasible").run()

    assert len(app.exception) == 0

    status_panels = [
        item.value
        for item in app.markdown
        if 'class="lp-result-panel ' in item.value
    ]

    assert len(status_panels) == 1

    assert "Infeasible problem" in status_panels[0]

    assert "lp-result-error" in status_panels[0]

    assert len(app.metric) == 0

    assert len(app.dataframe) == 0


def test_render_unbounded_results(app):

    app.selectbox(
        key="problem"
    ).select("unbounded").run()

    assert len(app.exception) == 0

    status_panels = [
        item.value
        for item in app.markdown
        if 'class="lp-result-panel ' in item.value
    ]

    assert len(status_panels) == 1

    assert "Unbounded problem" in status_panels[0]

    assert "lp-result-warning" in status_panels[0]

    assert len(app.metric) == 0

    assert len(app.dataframe) == 1


def test_render_hidden_solution(app):

    app.checkbox(
        key="reveal"
    ).set_value(False).run()

    assert len(app.exception) == 0

    assert len(app.metric) == 0

    assert len(app.success) == 0

    assert len(app.dataframe) == 1

    df = app.dataframe[0].value

    assert "Z" not in df.columns

    assert "Status" not in df.columns


def test_render_multiple_optima(app):

    app.selectbox(
        key="problem"
    ).select("multiple_optima").run()

    assert len(app.exception) == 0

    assert any(
        "2 optimal vertices" in message.value

        for message in app.info
    )


@pytest.mark.parametrize(
    "show_solver_message",
    [True, False],
)
def test_solution_status_preserves_solver_message_option(
    monkeypatch,
    show_solver_message,
):

    from unittest.mock import Mock

    from components import results

    from core.models import (
        LPSolution,
        SolutionStatus,
    )

    renderer = Mock()

    monkeypatch.setattr(
        results,
        "render_solution_status_panel",
        renderer,
    )

    solution = LPSolution(
        status=SolutionStatus.OPTIMAL,
        values=(2.0, 6.0),
        objective_value=36.0,
        message="Solver message",
    )

    results.render_solution_status(
        solution,
        show_solver_message=show_solver_message,
    )

    renderer.assert_called_once_with(
        solution,
        options=results.ResultPanelOptions(
            show_guidance=True,
            show_solver_message=show_solver_message,
        ),
    )
