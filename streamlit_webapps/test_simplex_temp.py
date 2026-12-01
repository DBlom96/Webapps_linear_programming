
"""
Demonstrate the completed simplex solver and analysis.
"""

from core.simplex import solve_simplex

from core.simplex_analysis import (
    analyse_alternative_optima,
    verify_simplex_result,
)

from examples.lp_problems import get_all_problems

from visualization.formatting import (
    format_number,
    format_point,
)


for problem_id, problem in get_all_problems().items():

    result = solve_simplex(problem)

    alternatives = analyse_alternative_optima(
        problem,
        result,
    )

    verification = verify_simplex_result(
        problem,
        result,
    )

    print("\n" + "=" * 70)

    print(problem.name)

    print("=" * 70)

    print("Status:", result.status.value)

    print("Verified:", verification.is_verified)

    print("Phase I required:", result.used_phase_one)

    print(
        "Phase I pivots:",
        result.n_phase_one_iterations,
    )

    print(
        "Phase II pivots:",
        result.n_phase_two_iterations,
    )

    print(
        "Degenerate pivots:",
        len(result.degenerate_pivots),
    )

    print(
        "Alternative optima:",
        alternatives.status.value,
    )

    if result.solution.is_optimal:

        print(
            "Optimal solution:",
            format_point(result.solution.values),
        )

        print(
            "Objective value:",
            format_number(
                result.solution.objective_value
            ),
        )

    if alternatives.alternative_solution is not None:

        print(
            "Alternative solution:",
            format_point(
                alternatives.alternative_solution
            ),
        )

    print("\nTableau history:")

    for index, step in enumerate(result.steps):

        print(
            f"Step {index:02d} | "
            f"Phase {step.phase} | "
            f"Iteration {step.iteration:02d} | "
            f"{step.step_type.value:20s} | "
            f"x = {format_point(step.solution)} | "
            f"Objective = "
            f"{format_number(step.objective_value)}"
        )

        if step.is_degenerate:

            print("    Degenerate basic solution")

        if step.is_degenerate_pivot:

            print("    Zero-length pivot")

        if step.has_pivot:

            print(
                f"    Entering: {step.entering_variable}"
                f" | Leaving: {step.leaving_variable}"
            )
