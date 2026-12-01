
"""
examples/lp_problems.py

Collection of predefined linear programming problems
for educational purposes, development and testing.
"""

from core.models import Constraint, LPProblem


# ============================================================
# 1. BASIC MAXIMISATION
# ============================================================

BASIC_MAX = LPProblem(
    name="Basic maximisation",
    description=(
        "A standard maximisation problem with two decision "
        "variables and three constraints."
    ),
    objective=(3, 5),
    constraints=(
        Constraint((1, 0), "<=", 4, name="C1"),
        Constraint((0, 2), "<=", 12, name="C2"),
        Constraint((3, 2), "<=", 18, name="C3"),
    ),
    sense="max",
)


# ============================================================
# 2. BASIC MINIMISATION
# ============================================================

BASIC_MIN = LPProblem(
    name="Basic minimisation",
    description=(
        "A minimisation problem with minimum resource "
        "requirements."
    ),
    objective=(3, 2),
    constraints=(
        Constraint((1, 1), ">=", 4, name="C1"),
        Constraint((1, 2), ">=", 6, name="C2"),
    ),
    sense="min",
)


# ============================================================
# 3. REDUNDANT CONSTRAINT
# ============================================================

REDUNDANT = LPProblem(
    name="Redundant constraint",
    description=(
        "The third constraint does not affect the "
        "feasible region."
    ),
    objective=(3, 2),
    constraints=(
        Constraint((1, 0), "<=", 4, name="C1"),
        Constraint((0, 1), "<=", 3, name="C2"),
        Constraint((1, 1), "<=", 10, name="C3"),
    ),
    sense="max",
)


# ============================================================
# 4. MULTIPLE OPTIMAL SOLUTIONS
# ============================================================

MULTIPLE_OPTIMA = LPProblem(
    name="Multiple optimal solutions",
    description=(
        "The objective function is parallel to a binding "
        "constraint, resulting in multiple optimal solutions."
    ),
    objective=(2, 2),
    constraints=(
        Constraint((1, 0), "<=", 4, name="C1"),
        Constraint((0, 1), "<=", 4, name="C2"),
        Constraint((1, 1), "<=", 6, name="C3"),
    ),
    sense="max",
)


# ============================================================
# 5. INFEASIBLE PROBLEM
# ============================================================

INFEASIBLE = LPProblem(
    name="Infeasible problem",
    description=(
        "The constraints are contradictory. "
        "No feasible solution exists."
    ),
    objective=(3, 2),
    constraints=(
        Constraint((1, 1), "<=", 3, name="C1"),
        Constraint((1, 1), ">=", 5, name="C2"),
    ),
    sense="max",
)


# ============================================================
# 6. UNBOUNDED PROBLEM
# ============================================================

UNBOUNDED = LPProblem(
    name="Unbounded problem",
    description=(
        "The objective function can increase indefinitely "
        "within the feasible region."
    ),
    objective=(3, 2),
    constraints=(
        Constraint((1, 1), ">=", 4, name="C1"),
    ),
    sense="max",
)


# ============================================================
# 7. DEGENERATE PROBLEM
# ============================================================

DEGENERATE = LPProblem(
    name="Degenerate problem",
    description=(
        "Three constraints intersect at the same optimal "
        "vertex, resulting in a degenerate basic solution."
    ),
    objective=(3, 2),
    constraints=(
        Constraint((1, 0), "<=", 2, name="C1"),
        Constraint((0, 1), "<=", 2, name="C2"),
        Constraint((1, 1), "<=", 4, name="C3"),
    ),
    sense="max",
)


# ============================================================
# 8. MIXED CONSTRAINTS
# ============================================================

MIXED_CONSTRAINTS = LPProblem(
    name="Mixed constraints",
    description=(
        "A problem containing less-than-or-equal, "
        "greater-than-or-equal and equality constraints."
    ),
    objective=(4, 3),
    constraints=(
        Constraint((1, 1), "<=", 6, name="C1"),
        Constraint((1, 0), ">=", 2, name="C2"),
        Constraint((1, 2), "=", 8, name="C3"),
    ),
    sense="max",
)


# ============================================================
# CENTRAL PROBLEM REGISTRY
# ============================================================

LP_PROBLEMS: dict[str, LPProblem] = {
    "basic_max": BASIC_MAX,
    "basic_min": BASIC_MIN,
    "redundant": REDUNDANT,
    "multiple_optima": MULTIPLE_OPTIMA,
    "infeasible": INFEASIBLE,
    "unbounded": UNBOUNDED,
    "degenerate": DEGENERATE,
    "mixed_constraints": MIXED_CONSTRAINTS,
}


DEFAULT_PROBLEM_ID = "basic_max"


# ============================================================
# PUBLIC FUNCTIONS
# ============================================================

def get_problem(problem_id: str) -> LPProblem:
    """Return a predefined problem by its unique ID."""

    if problem_id not in LP_PROBLEMS:
        raise KeyError(f"Unknown LP problem: {problem_id}")

    return LP_PROBLEMS[problem_id]


def get_default_problem() -> LPProblem:
    """Return the default linear programming problem."""

    return get_problem(DEFAULT_PROBLEM_ID)


def get_problem_ids() -> list[str]:
    """Return all available problem IDs."""

    return list(LP_PROBLEMS.keys())


def get_problem_names() -> dict[str, str]:
    """Return a mapping of problem IDs to display names."""

    return {
        problem_id: problem.name
        for problem_id, problem in LP_PROBLEMS.items()
    }


def get_all_problems() -> dict[str, LPProblem]:
    """Return a copy of the problem registry."""

    return LP_PROBLEMS.copy()
