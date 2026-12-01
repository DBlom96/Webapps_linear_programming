
"""
core/geometry.py

Geometrical operations for two-dimensional linear
programming problems.

This module is independent of Streamlit, NumPy,
SciPy and Plotly.
"""

from itertools import combinations
from math import atan2, hypot, isfinite

from core.models import Constraint, LPProblem
from core.validation import require_valid_problem


# ============================================================
# TYPE DEFINITIONS AND CONSTANTS
# ============================================================

Point = tuple[float, float]
LineSegment = tuple[Point, Point]
Bounds = tuple[float, float, float, float]

DEFAULT_TOLERANCE = 1e-9


# ============================================================
# INTERNAL HELPER FUNCTIONS
# ============================================================

def _clean_number(
    value: float,
    tolerance: float = DEFAULT_TOLERANCE,
) -> float:
    """Remove small floating-point artefacts near integers."""

    if not isfinite(value):
        return float(value)

    nearest_integer = round(value)

    if abs(value - nearest_integer) <= tolerance:
        return float(nearest_integer)

    return float(value)


def _clean_point(
    point: Point,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Point:
    """Remove small floating-point artefacts from coordinates."""

    return (
        _clean_number(point[0], tolerance),
        _clean_number(point[1], tolerance),
    )


def _unique_points(
    points: list[Point],
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[Point]:
    """Remove duplicate points within numerical tolerance."""

    unique = []

    for point in points:

        if not any(
            hypot(
                point[0] - other[0],
                point[1] - other[1],
            ) <= tolerance
            for other in unique
        ):
            unique.append(point)

    return unique


def _validate_bounds(bounds: Bounds) -> None:
    """Validate rectangular plotting bounds."""

    x_min, x_max, y_min, y_max = bounds

    if not all(isfinite(value) for value in bounds):
        raise ValueError("Plot bounds must be finite.")

    if x_min >= x_max or y_min >= y_max:
        raise ValueError("Invalid plot bounds.")


def _rectangle(bounds: Bounds) -> list[Point]:
    """Return the four corners of a rectangle."""

    x_min, x_max, y_min, y_max = bounds

    return [
        (x_min, y_min),
        (x_max, y_min),
        (x_max, y_max),
        (x_min, y_max),
    ]


# ============================================================
# BOUNDARY CONSTRAINTS
# ============================================================

def get_boundary_constraints(
    problem: LPProblem,
) -> tuple[Constraint, ...]:
    """Return all explicit and non-negativity constraints."""

    require_valid_problem(problem, graphical=True)

    non_negativity = (
        Constraint(
            coefficients=(1, 0),
            sense=">=",
            rhs=0,
            name="Non-negativity x1",
        ),
        Constraint(
            coefficients=(0, 1),
            sense=">=",
            rhs=0,
            name="Non-negativity x2",
        ),
    )

    return problem.constraints + non_negativity


# ============================================================
# LINE INTERSECTIONS
# ============================================================

def calculate_intersection(
    constraint1: Constraint,
    constraint2: Constraint,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Point | None:
    """Calculate the intersection of two boundary lines.

    Returns None if the lines are parallel or coincident.
    """

    a1, b1 = constraint1.coefficients
    a2, b2 = constraint2.coefficients

    c1 = constraint1.rhs
    c2 = constraint2.rhs

    # Normalise both equations to reduce sensitivity
    # to differences in coefficient magnitude.

    norm1 = hypot(a1, b1)
    norm2 = hypot(a2, b2)

    if norm1 == 0 or norm2 == 0:
        return None

    a1, b1, c1 = a1 / norm1, b1 / norm1, c1 / norm1
    a2, b2, c2 = a2 / norm2, b2 / norm2, c2 / norm2

    determinant = a1 * b2 - a2 * b1

    if abs(determinant) <= tolerance:
        return None

    x = (c1 * b2 - c2 * b1) / determinant
    y = (a1 * c2 - a2 * c1) / determinant

    return _clean_point((x, y), tolerance)


# ============================================================
# FEASIBILITY
# ============================================================

def satisfies_constraint(
    point: Point,
    constraint: Constraint,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Check whether a point satisfies a constraint."""

    x, y = point
    a, b = constraint.coefficients

    residual = a * x + b * y - constraint.rhs

    # Express tolerance in coordinate-distance units.

    norm = hypot(a, b)

    if norm > 0:
        residual /= norm

    else:
        # A zero-coefficient constraint is constant.
        tolerance = 0.0

    if constraint.sense == "<=":
        return residual <= tolerance

    if constraint.sense == ">=":
        return residual >= -tolerance

    if constraint.sense == "=":
        return abs(residual) <= tolerance

    raise ValueError(
        f"Unknown constraint sense: {constraint.sense}"
    )


def _satisfies_all(
    point: Point,
    constraints: tuple[Constraint, ...],
    tolerance: float,
) -> bool:
    """Check a point against an existing constraint set."""

    if not all(isfinite(value) for value in point):
        return False

    return all(
        satisfies_constraint(
            point,
            constraint,
            tolerance,
        )
        for constraint in constraints
    )


def is_feasible(
    point: Point,
    problem: LPProblem,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    """Check all explicit and non-negativity constraints."""

    constraints = get_boundary_constraints(problem)

    return _satisfies_all(
        point,
        constraints,
        tolerance,
    )


# ============================================================
# VERTICES
# ============================================================

def sort_vertices(
    vertices: list[Point],
) -> list[Point]:
    """Sort vertices counterclockwise around their centroid."""

    if len(vertices) <= 2:
        return sorted(vertices)

    center_x = sum(p[0] for p in vertices) / len(vertices)
    center_y = sum(p[1] for p in vertices) / len(vertices)

    return sorted(
        vertices,
        key=lambda point: atan2(
            point[1] - center_y,
            point[0] - center_x,
        ),
    )


def calculate_vertices(
    problem: LPProblem,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[Point]:
    """Calculate all feasible vertices of a 2D LP problem.

    For unbounded regions, only actual finite vertices
    are returned.
    """

    constraints = get_boundary_constraints(problem)

    vertices = []

    for constraint1, constraint2 in combinations(
        constraints, 2
    ):

        point = calculate_intersection(
            constraint1,
            constraint2,
            tolerance,
        )

        if point is None:
            continue

        if _satisfies_all(
            point,
            constraints,
            tolerance,
        ):
            vertices.append(point)

    vertices = _unique_points(vertices, tolerance)

    return sort_vertices(vertices)


# ============================================================
# OBJECTIVE FUNCTION
# ============================================================

def evaluate_objective(
    point: Point,
    problem: LPProblem,
) -> float:
    """Evaluate the original objective at a given point."""

    require_valid_problem(problem, graphical=True)

    x, y = point
    c1, c2 = problem.objective

    return float(c1 * x + c2 * y)


# ============================================================
# POLYGON CLIPPING
# ============================================================

def _clip_polygon(
    polygon: list[Point],
    a: float,
    b: float,
    rhs: float,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[Point]:
    """Clip a polygon against the half-plane ax + by <= rhs.

    Uses the Sutherland-Hodgman clipping principle.
    """

    if not polygon:
        return []

    norm = hypot(a, b)

    if norm == 0:
        return polygon.copy() if rhs >= 0 else []

    a, b, rhs = a / norm, b / norm, rhs / norm

    def signed_distance(point: Point) -> float:

        distance = (
            a * point[0]
            + b * point[1]
            - rhs
        )

        if abs(distance) <= tolerance:
            return 0.0

        return distance

    def intersection(
        start: Point,
        end: Point,
        start_distance: float,
        end_distance: float,
    ) -> Point:

        t = start_distance / (
            start_distance - end_distance
        )

        x = start[0] + t * (end[0] - start[0])
        y = start[1] + t * (end[1] - start[1])

        return _clean_point((x, y), tolerance)

    output = []

    previous = polygon[-1]
    previous_distance = signed_distance(previous)

    for current in polygon:

        current_distance = signed_distance(current)

        previous_inside = previous_distance <= 0
        current_inside = current_distance <= 0

        if current_inside:

            if not previous_inside:

                output.append(
                    intersection(
                        previous,
                        current,
                        previous_distance,
                        current_distance,
                    )
                )

            output.append(current)

        elif previous_inside:

            output.append(
                intersection(
                    previous,
                    current,
                    previous_distance,
                    current_distance,
                )
            )

        previous = current
        previous_distance = current_distance

    return _unique_points(output, tolerance)


def calculate_feasible_region(
    problem: LPProblem,
    bounds: Bounds,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[Point]:
    """Calculate the feasible region within plotting bounds.

    The result may be a polygon, a line segment,
    a single point or an empty list.

    Points on the plot boundary are not necessarily
    actual vertices of the LP problem.
    """

    constraints = get_boundary_constraints(problem)

    _validate_bounds(bounds)

    polygon = _rectangle(bounds)

    for constraint in constraints:

        a, b = constraint.coefficients
        rhs = constraint.rhs

        if constraint.sense in ("<=", "="):

            polygon = _clip_polygon(
                polygon,
                a,
                b,
                rhs,
                tolerance,
            )

        if constraint.sense in (">=", "="):

            polygon = _clip_polygon(
                polygon,
                -a,
                -b,
                -rhs,
                tolerance,
            )

        if not polygon:
            return []

    return sort_vertices(polygon)


# ============================================================
# CONSTRAINT LINE SEGMENTS
# ============================================================

def calculate_constraint_line(
    constraint: Constraint,
    bounds: Bounds,
    tolerance: float = DEFAULT_TOLERANCE,
) -> LineSegment | None:
    """Calculate the visible part of a constraint line.

    Returns None when no line segment is visible.
    """

    _validate_bounds(bounds)

    x_min, x_max, y_min, y_max = bounds

    a, b = constraint.coefficients

    if a == 0 and b == 0:
        return None

    boundaries = (
        Constraint((1, 0), "=", x_min),
        Constraint((1, 0), "=", x_max),
        Constraint((0, 1), "=", y_min),
        Constraint((0, 1), "=", y_max),
    )

    points = []

    for boundary in boundaries:

        point = calculate_intersection(
            constraint,
            boundary,
            tolerance,
        )

        if point is None:
            continue

        x, y = point

        if (
            x_min - tolerance <= x <= x_max + tolerance
            and
            y_min - tolerance <= y <= y_max + tolerance
        ):
            points.append(point)

    points = _unique_points(points, tolerance)

    if len(points) < 2:
        return None

    # Select the two most distant points.

    return max(
        combinations(points, 2),
        key=lambda pair: hypot(
            pair[0][0] - pair[1][0],
            pair[0][1] - pair[1][1],
        ),
    )


# ============================================================
# OBJECTIVE LINE
# ============================================================

def calculate_objective_line(
    problem: LPProblem,
    objective_value: float,
    bounds: Bounds,
    tolerance: float = DEFAULT_TOLERANCE,
) -> LineSegment | None:
    """Calculate a visible objective iso-value line."""

    require_valid_problem(problem, graphical=True)

    if not isfinite(objective_value):
        raise ValueError("Objective value must be finite.")

    objective_constraint = Constraint(
        coefficients=problem.objective,
        sense="=",
        rhs=objective_value,
        name="Objective function",
    )

    return calculate_constraint_line(
        objective_constraint,
        bounds,
        tolerance,
    )


# ============================================================
# AUTOMATIC PLOT BOUNDS
# ============================================================

def calculate_plot_bounds(
    problem: LPProblem,
    padding: float = 0.15,
    minimum_extent: float = 5.0,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Bounds:
    """Estimate suitable plotting bounds.

    Uses feasible vertices and positive axis intercepts.
    These bounds are intended for visualisation only.
    """

    require_valid_problem(problem, graphical=True)

    if not isfinite(padding) or padding < 0:
        raise ValueError("Padding must be non-negative.")

    if not isfinite(minimum_extent) or minimum_extent <= 0:
        raise ValueError("Minimum extent must be positive.")

    x_values = [minimum_extent]
    y_values = [minimum_extent]

    vertices = calculate_vertices(problem, tolerance)

    for x, y in vertices:

        if x >= 0 and isfinite(x):
            x_values.append(x)

        if y >= 0 and isfinite(y):
            y_values.append(y)

    for constraint in problem.constraints:

        a, b = constraint.coefficients
        rhs = constraint.rhs

        if a != 0:

            x_intercept = rhs / a

            if x_intercept >= 0 and isfinite(x_intercept):
                x_values.append(x_intercept)

        if b != 0:

            y_intercept = rhs / b

            if y_intercept >= 0 and isfinite(y_intercept):
                y_values.append(y_intercept)

    x_max = max(x_values) * (1 + padding)
    y_max = max(y_values) * (1 + padding)

    bounds = (0.0, x_max, 0.0, y_max)

    _validate_bounds(bounds)

    return bounds
