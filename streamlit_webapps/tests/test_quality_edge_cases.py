"""Focused edge-case tests for validation, geometry and solver safeguards."""

from fractions import Fraction

import pytest

import core.geometry as geometry
import core.solver as solver

from core.models import Constraint, LPProblem, LPSolution, SolutionStatus
from core.validation import (
    LPValidationError,
    is_valid_number,
    require_valid_problem,
    validate_graphical_problem,
    validate_problem,
)
from examples.lp_problems import get_problem


# ============================================================
# VALIDATION EDGE CASES
# ============================================================


def test_is_valid_number_handles_float_conversion_overflow():
    """A finite Real too large for float conversion is rejected safely."""
    assert not is_valid_number(Fraction(10**10000, 1))


def test_validate_problem_rejects_non_problem_object():
    result = validate_problem({"objective": (1, 2)})

    assert not result.is_valid
    assert result.errors[0].field == "problem"
    assert result.errors[0].message == "Expected an LPProblem object."


def test_validate_variable_names_reports_count_and_invalid_entries():
    problem = LPProblem(
        objective=(1, 2),
        constraints=(),
        variable_names=("x1", " ", 3),
    )

    result = validate_problem(problem)

    fields = {issue.field for issue in result.errors}
    assert "variable_names" in fields
    assert "variable_names[1]" in fields
    assert "variable_names[2]" in fields


def test_validate_problem_reports_non_constraint_entry():
    problem = LPProblem(
        objective=(1, 2),
        constraints=(object(),),
    )

    result = validate_problem(problem)

    assert not result.is_valid
    assert any(
        issue.field == "constraints[0]"
        and issue.message == "Expected a Constraint object."
        for issue in result.errors
    )


def test_validate_constraint_reports_invalid_coefficients():
    problem = LPProblem(
        objective=(1, 2),
        constraints=(Constraint((1, float("nan")), "<=", 5),),
    )

    result = validate_problem(problem)

    assert not result.is_valid
    assert any(
        issue.field == "constraints[0].coefficients[1]"
        for issue in result.errors
    )


def test_validate_graphical_problem_rejects_non_problem_object():
    result = validate_graphical_problem(None)

    assert not result.is_valid
    assert result.errors[0].field == "problem"


def test_require_valid_problem_raises_for_graphical_dimension():
    problem = LPProblem(
        objective=(1, 2, 3),
        constraints=(Constraint((1, 1, 1), "<=", 10),),
    )

    with pytest.raises(LPValidationError, match="exactly two decision variables"):
        require_valid_problem(problem, graphical=True)


# ============================================================
# GEOMETRY EDGE CASES
# ============================================================


def test_clean_number_preserves_non_finite_value():
    assert geometry._clean_number(float("inf")) == float("inf")
    assert geometry._clean_number(float("nan")) != geometry._clean_number(float("nan"))


@pytest.mark.parametrize(
    "bounds",
    [
        (0.0, float("inf"), 0.0, 5.0),
        (2.0, 1.0, 0.0, 5.0),
        (0.0, 5.0, 3.0, 3.0),
    ],
)
def test_invalid_plot_bounds_are_rejected(bounds):
    with pytest.raises(ValueError):
        geometry._validate_bounds(bounds)


def test_satisfies_constraint_rejects_unknown_sense():
    constraint = Constraint((1, 1), ">", 5)

    with pytest.raises(ValueError, match="Unknown constraint sense"):
        geometry.satisfies_constraint((1, 1), constraint)


def test_satisfies_all_rejects_non_finite_point():
    assert not geometry._satisfies_all(
        (float("nan"), 1.0),
        (Constraint((1, 1), "<=", 5),),
        1e-9,
    )


def test_clip_polygon_handles_empty_and_constant_half_planes():
    polygon = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]

    assert geometry._clip_polygon([], 1.0, 1.0, 2.0) == []
    assert geometry._clip_polygon(polygon, 0.0, 0.0, 1.0) == polygon
    assert geometry._clip_polygon(polygon, 0.0, 0.0, -1.0) == []


def test_objective_line_rejects_non_finite_objective_value():
    with pytest.raises(ValueError, match="Objective value must be finite"):
        geometry.calculate_objective_line(
            get_problem("basic_max"),
            float("inf"),
            (0.0, 10.0, 0.0, 10.0),
        )


def test_plot_bounds_reject_invalid_padding_and_extent():
    problem = get_problem("basic_max")

    with pytest.raises(ValueError, match="Padding"):
        geometry.calculate_plot_bounds(problem, padding=-0.1)

    with pytest.raises(ValueError, match="Minimum extent"):
        geometry.calculate_plot_bounds(problem, minimum_extent=0.0)


# ============================================================
# SOLVER EDGE CASES
# ============================================================


@pytest.mark.parametrize("tolerance", [-1.0, float("inf"), float("nan")])
def test_evaluate_vertices_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="Tolerance"):
        solver.evaluate_vertices(
            get_problem("basic_max"),
            tolerance=tolerance,
        )


def test_graphical_solver_returns_numerical_error_without_vertices(monkeypatch):
    reference = LPSolution(
        status=SolutionStatus.OPTIMAL,
        values=(2.0, 6.0),
        objective_value=36.0,
    )
    monkeypatch.setattr(solver, "solve_lp", lambda problem: reference)
    monkeypatch.setattr(solver, "evaluate_vertices", lambda *args, **kwargs: [])

    result = solver.solve_graphical(get_problem("basic_max"))

    assert result.status == SolutionStatus.NUMERICAL_ERROR
    assert "no feasible vertices" in result.message


def test_graphical_solver_detects_objective_disagreement(monkeypatch):
    reference = LPSolution(
        status=SolutionStatus.OPTIMAL,
        values=(2.0, 6.0),
        objective_value=36.0,
    )
    evaluations = [
        solver.VertexEvaluation(
            point=(2.0, 6.0),
            objective_value=35.0,
            is_optimal=False,
        )
    ]
    monkeypatch.setattr(solver, "solve_lp", lambda problem: reference)
    monkeypatch.setattr(solver, "evaluate_vertices", lambda *args, **kwargs: evaluations)

    result = solver.solve_graphical(get_problem("basic_max"))

    assert result.status == SolutionStatus.NUMERICAL_ERROR
    assert "do not agree" in result.message
