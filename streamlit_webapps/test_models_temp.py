from core.models import Constraint, LPProblem

problem = LPProblem(
    name="Example problem",
    objective=(3, 5),
    constraints=(
        Constraint((1, 0), "<=", 4),
        Constraint((0, 2), "<=", 12),
        Constraint((3, 2), "<=", 18),
    ),
    sense="max",
)

print("Problem:", problem.name)
print("Variables:", problem.variables)
print("Number of variables:", problem.n_variables)
print("Number of constraints:", problem.n_constraints)
print("Two-dimensional:", problem.is_2d)
print("Objective:", problem.objective)