
"""
tests/test_simplex_error_paths.py

Tests for defensive error handling in the
educational simplex implementation.
"""

import pytest

import core.simplex as simplex_module

from core.models import (
    Constraint,
    LPProblem,
    SolutionStatus,
    StepType,
)

from examples.lp_problems import get_problem


# ============================================================
# INITIAL TABLEAU CONSTRUCTION
# ============================================================

def test_initial_tableau_construction_failure(
    monkeypatch,
):
    """Return a numerical error if initial construction fails."""

    def fail_construction(problem):
        raise FloatingPointError(
            "Forced initial tableau failure."
        )

    monkeypatch.setattr(
        simplex_module,
        "create_standard_tableau",
        fail_construction,
    )

    result = simplex_module.solve_simplex(
        get_problem("basic_max")
    )

    assert result.status == SolutionStatus.NUMERICAL_ERROR

    assert result.solution.values is None

    assert result.solution.objective_value is None

    assert (
        "Forced initial tableau failure."
        in result.solution.message
    )

    assert result.steps == ()


# ============================================================
# TABLEAU VALIDATION FAILURE
# ============================================================

def test_iteration_validation_failure(
    monkeypatch,
):
    """Stop iterations when tableau validation fails."""

    tableau = simplex_module.create_standard_tableau(
        get_problem("basic_max")
    )

    def fail_validation(*args, **kwargs):
        raise FloatingPointError(
            "Forced tableau validation failure."
        )

    monkeypatch.setattr(
        simplex_module,
        "validate_tableau",
        fail_validation,
    )

    steps = []

    status, iteration, message = (
        simplex_module.run_simplex_iterations(
            tableau,
            steps,
            0,
            simplex_module.SimplexOptions(),
        )
    )

    assert status == SolutionStatus.NUMERICAL_ERROR

    assert iteration == 0

    assert (
        "Forced tableau validation failure."
        in message
    )

    assert len(steps) == 1

    assert steps[0].step_type == StepType.NUMERICAL_ERROR


# ============================================================
# RATIO TEST FAILURE
# ============================================================

def test_ratio_calculation_failure(
    monkeypatch,
):
    """Handle numerical errors during the ratio test."""

    tableau = simplex_module.create_standard_tableau(
        get_problem("basic_max")
    )

    def fail_ratios(*args, **kwargs):
        raise FloatingPointError(
            "Forced ratio calculation failure."
        )

    monkeypatch.setattr(
        simplex_module,
        "calculate_ratios",
        fail_ratios,
    )

    steps = []

    status, iteration, message = (
        simplex_module.run_simplex_iterations(
            tableau,
            steps,
            0,
            simplex_module.SimplexOptions(),
        )
    )

    assert status == SolutionStatus.NUMERICAL_ERROR

    assert iteration == 0

    assert (
        "Forced ratio calculation failure."
        in message
    )

    assert len(steps) == 1

    assert steps[0].explanation == message


# ============================================================
# PIVOT OPERATION FAILURE
# ============================================================




def test_pivot_operation_failure(
    monkeypatch,
):
    """Handle numerical errors during Gauss-Jordan elimination."""

    def fail_pivot(*args, **kwargs):
        raise FloatingPointError(
            "Forced pivot operation failure."
        )

    monkeypatch.setattr(
        simplex_module,
        "perform_pivot",
        fail_pivot,
    )

    result = simplex_module.solve_simplex(
        get_problem("basic_max")
    )

    assert result.status == SolutionStatus.NUMERICAL_ERROR

    assert result.final_step.step_type == (
        StepType.NUMERICAL_ERROR
    )

    assert (
        "Forced pivot operation failure."
        in result.solution.message
    )

    assert result.solution.values is None

    assert result.solution.objective_value is None

    # The failed pivot is not recorded as a successful pivot.
    assert result.n_iterations == 0

    assert not result.final_step.has_pivot




# ============================================================
# PHASE I CLEANUP FAILURE
# ============================================================

def test_phase_one_cleanup_pivot_failure(
    monkeypatch,
):
    """Return a numerical error when cleanup pivoting fails."""

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    original_perform_pivot = (
        simplex_module.perform_pivot
    )

    def fail_cleanup_pivot(*args, **kwargs):

        if kwargs.get("allow_negative", False):
            raise ValueError(
                "Forced Phase I cleanup failure."
            )

        return original_perform_pivot(
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        simplex_module,
        "perform_pivot",
        fail_cleanup_pivot,
    )

    result = simplex_module.solve_simplex(problem)

    assert result.status == SolutionStatus.NUMERICAL_ERROR

    assert result.final_step.step_type == (
        StepType.NUMERICAL_ERROR
    )

    assert (
        "Forced Phase I cleanup failure."
        in result.solution.message
    )

    assert result.solution.values is None


# ============================================================
# UNEXPECTED PHASE I UNBOUNDEDNESS
# ============================================================

def test_unexpected_phase_one_unbounded_status(
    monkeypatch,
):
    """Phase I unboundedness is classified as numerical error."""

    def force_unbounded_phase_one(
        tableau,
        steps,
        iteration,
        options,
    ):

        steps.append(
            simplex_module.create_simplex_step(
                tableau,
                iteration=iteration,
                explanation="Forced Phase I result.",
            )
        )

        return (
            SolutionStatus.UNBOUNDED,
            iteration,
            "Forced unbounded Phase I result.",
        )

    monkeypatch.setattr(
        simplex_module,
        "run_simplex_iterations",
        force_unbounded_phase_one,
    )

    result = simplex_module.solve_simplex(
        get_problem("basic_min")
    )

    assert result.status == SolutionStatus.NUMERICAL_ERROR

    assert result.final_step.step_type == (
        StepType.NUMERICAL_ERROR
    )

    assert (
        "unexpectedly classified as unbounded"
        in result.solution.message
    )


# ============================================================
# PHASE II OBJECTIVE RESTORATION FAILURE
# ============================================================

def test_original_objective_restoration_failure(
    monkeypatch,
):
    """Handle a numerical error when restoring Phase II."""

    def fail_objective_restoration(
        tableau,
        problem,
    ):
        raise FloatingPointError(
            "Forced objective restoration failure."
        )

    monkeypatch.setattr(
        simplex_module,
        "restore_original_objective",
        fail_objective_restoration,
    )

    result = simplex_module.solve_simplex(
        get_problem("basic_min")
    )

    assert result.status == SolutionStatus.NUMERICAL_ERROR

    assert result.final_step.step_type == (
        StepType.NUMERICAL_ERROR
    )

    assert (
        "Forced objective restoration failure."
        in result.solution.message
    )

    assert result.solution.values is None
