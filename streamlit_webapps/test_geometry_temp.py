from examples.lp_problems import get_problem

from core.geometry import (
    calculate_vertices,
    evaluate_objective,
    calculate_plot_bounds,
    calculate_feasible_region,
)


problem = get_problem("basic_max")

vertices = calculate_vertices(problem)

print("Feasible vertices:")

for vertex in vertices:

    z = evaluate_objective(vertex, problem)

    print(f"Point: {vertex}, Z = {z:.2f}")


bounds = calculate_plot_bounds(problem)

print("\nPlot bounds:")
print(bounds)


region = calculate_feasible_region(
    problem,
    bounds,
)

print("\nVisible feasible region:")
print(region)