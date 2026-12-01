
from examples.lp_problems import get_all_problems

from core.solver import (
    solve_lp,
    solve_graphical,
    find_optimal_vertices,
)


for problem_id, problem in get_all_problems().items():

    print("\n" + "=" * 60)
    print(problem.name)
    print("=" * 60)

    numerical = solve_lp(problem)
    graphical = solve_graphical(problem)

    print("Numerical solution:")
    print(f"  Status: {numerical.status.value}")
    print(f"  Values: {numerical.values}")
    print(f"  Objective: {numerical.objective_value}")

    print("\nGraphical solution:")
    print(f"  Status: {graphical.status.value}")
    print(f"  Values: {graphical.values}")
    print(f"  Objective: {graphical.objective_value}")

    optimal_vertices = find_optimal_vertices(
        problem,
        solution=numerical,
    )

    print("\nOptimal vertices:")
    print(optimal_vertices)
