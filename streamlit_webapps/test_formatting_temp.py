
from examples.lp_problems import get_problem

from core.solver import (
    solve_graphical,
    evaluate_vertices,
)

from visualization.formatting import (
    FormatOptions,
    format_number,
    format_point,
    format_problem,
    format_solution_status,
)


problem = get_problem("basic_max")

options = FormatOptions(
    mode="fraction",
    decimals=4,
)

solution = solve_graphical(problem)


print("=" * 50)
print("LINEAR PROGRAMMING PROBLEM")
print("=" * 50)

print(format_problem(problem, options))


print("\n" + "=" * 50)
print("FEASIBLE VERTICES")
print("=" * 50)

for vertex in evaluate_vertices(
    problem,
    solution=solution,
):

    point = format_point(
        vertex.point,
        options,
    )

    value = format_number(
        vertex.objective_value,
        options,
    )

    marker = " <-- Optimal" if vertex.is_optimal else ""

    print(f"{point:15} Z = {value}{marker}")


print("\n" + "=" * 50)
print("SOLUTION")
print("=" * 50)

print(format_solution_status(solution.status))

if solution.is_optimal:

    print(
        "Coordinates:",
        format_point(solution.values, options),
    )

    print(
        "Objective value:",
        format_number(
            solution.objective_value,
            options,
        ),
    )
