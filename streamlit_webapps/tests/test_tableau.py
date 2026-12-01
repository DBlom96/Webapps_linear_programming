
"""
tests/test_tableau.py

Tests for simplex tableau presentation utilities.
"""

from dataclasses import replace

import pandas as pd
import pytest

from pandas.io.formats.style import Styler

from core.models import (
    LPProblem,
    Constraint,
    LPSolution,
    SimplexResult,
    SolutionStatus,
    StepType,
    VariableType,
)

from core.simplex import solve_simplex

from examples.lp_problems import get_problem

from visualization.formatting import (
    FormatOptions,
    FRACTION_FORMAT,
)

from visualization.tableau import (
    DEFAULT_TABLEAU_OPTIONS,
    LIGHT_TABLEAU_STYLE,
    DARK_TABLEAU_STYLE,
    TableauOptions,
    create_tableau_dataframe,
    create_tableau_styles,
    create_styled_tableau,
    create_iteration_dataframe,
    get_tableau_style,
    get_variable_colour,
    get_objective_label,
    get_tableau_columns,
    get_tableau_row_labels,
    get_pivot_information,
    get_step_title,
    get_step_summary,
    validate_step,
)


EXAMPLE_IDS = [
    "basic_max",
    "basic_min",
    "redundant",
    "multiple_optima",
    "infeasible",
    "unbounded",
    "degenerate",
    "mixed_constraints",
]


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def result():

    return solve_simplex(
        get_problem("basic_max")
    )


@pytest.fixture
def initial_step(result):

    return result.steps[0]


@pytest.fixture
def final_step(result):

    return result.final_step


@pytest.fixture
def phase_one_step():

    result = solve_simplex(
        get_problem("basic_min")
    )

    return result.phase_one_steps[0]


# ============================================================
# STYLE SELECTION
# ============================================================

def test_light_style():

    assert get_tableau_style("light") == (
        LIGHT_TABLEAU_STYLE
    )


def test_dark_style():

    assert get_tableau_style("dark") == (
        DARK_TABLEAU_STYLE
    )


def test_invalid_theme():

    with pytest.raises(ValueError):

        get_tableau_style("invalid")


@pytest.mark.parametrize(
    "variable_type, attribute",
    [
        (VariableType.DECISION, "decision"),
        (VariableType.SLACK, "slack"),
        (VariableType.SURPLUS, "surplus"),
        (VariableType.ARTIFICIAL, "artificial"),
    ],
)
def test_variable_colours(
    variable_type,
    attribute,
):

    assert get_variable_colour(
        variable_type
    ) == getattr(
        LIGHT_TABLEAU_STYLE,
        attribute,
    )


# ============================================================
# VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "problem_id",
    EXAMPLE_IDS,
)
def test_validate_all_example_steps(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    for step in result.steps:

        validate_step(step)


def test_invalid_row_count(initial_step):

    step = replace(
        initial_step,
        tableau=initial_step.tableau[:-1],
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_column_count(initial_step):

    step = replace(
        initial_step,
        tableau=tuple(
            row[:-1]
            for row in initial_step.tableau
        ),
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_basis(initial_step):

    step = replace(
        initial_step,
        basis=(999,) + initial_step.basis[1:],
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_duplicate_basis(initial_step):

    step = replace(
        initial_step,
        basis=(0, 0, 0),
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_variable_metadata(initial_step):

    step = replace(
        initial_step,
        variable_types=(
            VariableType.DECISION,
        ),
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_ratio_count(initial_step):

    step = replace(
        initial_step,
        ratios=(1.0,),
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_reduced_cost_count(initial_step):

    step = replace(
        initial_step,
        reduced_costs=(1.0,),
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_pivot_row(initial_step):

    step = replace(
        initial_step,
        pivot_row=999,
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_pivot_column(initial_step):

    step = replace(
        initial_step,
        pivot_column=999,
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_invalid_phase(initial_step):

    step = replace(
        initial_step,
        phase=3,
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_pivot_row_without_column(initial_step):

    step = replace(
        initial_step,
        pivot_column=None,
    )

    with pytest.raises(ValueError):

        validate_step(step)


def test_entering_column_without_leaving_row(
    initial_step,
):

    step = replace(
        initial_step,
        pivot_row=None,
        step_type=StepType.UNBOUNDED,
    )

    validate_step(step)


# ============================================================
# LABELS
# ============================================================

def test_phase_two_objective_label(initial_step):

    assert get_objective_label(
        initial_step
    ) == "Z"


def test_phase_one_objective_label(phase_one_step):

    assert get_objective_label(
        phase_one_step
    ) == "Phase I"


def test_tableau_columns(initial_step):

    assert get_tableau_columns(initial_step) == [
        "Basis",
        "x₁",
        "x₂",
        "s₁",
        "s₂",
        "s₃",
        "RHS",
        "Ratio",
    ]


def test_tableau_row_labels(initial_step):

    assert get_tableau_row_labels(
        initial_step
    ) == [
        "s₁",
        "s₂",
        "s₃",
        "Q",
    ]


def test_ascii_variable_labels(initial_step):

    formatting = FormatOptions(
        unicode_subscripts=False,
    )

    columns = get_tableau_columns(
        initial_step,
        formatting=formatting,
    )

    assert "x1" in columns

    assert "x₁" not in columns


def test_reserved_column_names(initial_step):

    step = replace(
        initial_step,
        column_names=(
            "Basis",
            "RHS",
            "Ratio",
            "s2",
            "s3",
        ),
    )

    dataframe = create_tableau_dataframe(step)

    assert dataframe.columns.is_unique

    assert "Basis (2)" in dataframe.columns

    assert "RHS (2)" in dataframe.columns

    assert "Ratio (2)" in dataframe.columns


def test_duplicate_formatted_names(initial_step):

    step = replace(
        initial_step,
        column_names=(
            "x1",
            "x₁",
            "s1",
            "s2",
            "s3",
        ),
    )

    dataframe = create_tableau_dataframe(step)

    assert dataframe.columns.is_unique


# ============================================================
# DATAFRAME CONSTRUCTION
# ============================================================

def test_dataframe_type(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step
    )

    assert isinstance(
        dataframe,
        pd.DataFrame,
    )


def test_initial_dataframe_dimensions(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step
    )

    assert dataframe.shape == (4, 8)


def test_initial_dataframe_values(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step
    )

    assert dataframe.loc[0, "x₁"] == "1"

    assert dataframe.loc[1, "x₂"] == "2"

    assert dataframe.loc[2, "RHS"] == "18"

    assert dataframe.loc[3, "x₁"] == "-3"

    assert dataframe.loc[3, "x₂"] == "-5"


def test_final_objective_value(final_step):

    dataframe = create_tableau_dataframe(
        final_step
    )

    assert dataframe.iloc[-1]["RHS"] == "36"


def test_fraction_format(final_step):

    dataframe = create_tableau_dataframe(
        final_step,
        formatting=FRACTION_FORMAT,
    )

    assert dataframe.loc[1, "s₂"] == "1/2"


def test_decimal_format(final_step):

    dataframe = create_tableau_dataframe(
        final_step,
        formatting=FormatOptions(
            mode="decimal",
            decimals=4,
        ),
    )

    assert dataframe.loc[1, "s₂"] == "0.5"


def test_initial_ratios(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step
    )

    assert dataframe["Ratio"].tolist() == [
        "—",
        "6",
        "9",
        "",
    ]


def test_no_ratios(final_step):

    dataframe = create_tableau_dataframe(
        final_step
    )

    assert dataframe["Ratio"].tolist() == [
        "—",
        "—",
        "—",
        "",
    ]


def test_hide_ratios(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step,
        TableauOptions(show_ratios=False),
    )

    assert "Ratio" not in dataframe.columns

    assert dataframe.shape == (4, 7)


def test_hide_basis(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step,
        TableauOptions(show_basis=False),
    )

    assert "Basis" not in dataframe.columns


def test_hide_rhs(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step,
        TableauOptions(show_rhs=False),
    )

    assert "RHS" not in dataframe.columns


def test_variables_only(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step,
        TableauOptions(
            show_basis=False,
            show_rhs=False,
            show_ratios=False,
        ),
    )

    assert dataframe.shape == (4, 5)


def test_phase_one_artificial_columns(
    phase_one_step,
):

    dataframe = create_tableau_dataframe(
        phase_one_step
    )

    artificial_columns = [
        index
        for index, variable_type in enumerate(
            phase_one_step.variable_types
        )
        if variable_type == VariableType.ARTIFICIAL
    ]

    assert artificial_columns

    assert dataframe.iloc[-1]["Basis"] == (
        "Q"
    )

    assert dataframe.shape[1] == (
        len(phase_one_step.column_names) + 3
    )


def test_numerical_error_snapshot(initial_step):

    rows = list(initial_step.tableau)

    rows[0] = (
        float("nan"),
    ) + rows[0][1:]

    step = replace(
        initial_step,
        tableau=tuple(rows),
        step_type=StepType.NUMERICAL_ERROR,
    )

    dataframe = create_tableau_dataframe(step)

    assert dataframe.loc[0, "x₁"] == "NaN"


def test_non_finite_regular_snapshot(initial_step):

    rows = list(initial_step.tableau)

    rows[0] = (
        float("inf"),
    ) + rows[0][1:]

    step = replace(
        initial_step,
        tableau=tuple(rows),
    )

    with pytest.raises(ValueError):

        create_tableau_dataframe(step)


def test_dataframe_does_not_modify_snapshot(
    initial_step,
):

    original = initial_step.tableau

    dataframe = create_tableau_dataframe(
        initial_step
    )

    dataframe.iloc[0, 1] = "changed"

    assert initial_step.tableau == original


# ============================================================
# CELL STYLING
# ============================================================

def test_style_dimensions(initial_step):

    dataframe = create_tableau_dataframe(
        initial_step
    )

    styles = create_tableau_styles(
        initial_step
    )

    assert styles.shape == dataframe.shape

    assert styles.columns.equals(
        dataframe.columns
    )


def test_pivot_element_style(initial_step):

    styles = create_tableau_styles(
        initial_step
    )

    css = styles.iloc[
        initial_step.pivot_row,
        initial_step.pivot_column + 1,
    ]

    assert LIGHT_TABLEAU_STYLE.pivot_background in css

    assert "font-weight: bold" in css


def test_pivot_row_style(initial_step):

    styles = create_tableau_styles(
        initial_step
    )

    css = styles.iloc[
        initial_step.pivot_row,
        0,
    ]

    assert (
        LIGHT_TABLEAU_STYLE.pivot_row_background
        in css
    )


def test_pivot_column_style(initial_step):

    styles = create_tableau_styles(
        initial_step
    )

    css = styles.iloc[
        0,
        initial_step.pivot_column + 1,
    ]

    assert (
        LIGHT_TABLEAU_STYLE.pivot_column_background
        in css
    )


def test_disable_pivot_highlighting(initial_step):

    styles = create_tableau_styles(
        initial_step,
        TableauOptions(
            highlight_pivot=False,
        ),
    )

    css = styles.iloc[
        initial_step.pivot_row,
        initial_step.pivot_column + 1,
    ]

    assert (
        LIGHT_TABLEAU_STYLE.pivot_background
        not in css
    )


def test_basic_variable_highlighting(initial_step):

    styles = create_tableau_styles(
        initial_step
    )

    column = initial_step.basis[0] + 1

    assert (
        LIGHT_TABLEAU_STYLE.basic_background
        in styles.iloc[0, column]
    )


def test_disable_basic_highlighting(initial_step):

    styles = create_tableau_styles(
        initial_step,
        TableauOptions(
            highlight_basic_variables=False,
        ),
    )

    column = initial_step.basis[0] + 1

    assert (
        LIGHT_TABLEAU_STYLE.basic_background
        not in styles.iloc[0, column]
    )


def test_objective_row_style(final_step):

    styles = create_tableau_styles(
        final_step
    )

    assert (
        LIGHT_TABLEAU_STYLE.objective_background
        in styles.iloc[-1, 0]
    )


def test_improving_reduced_cost(initial_step):

    styles = create_tableau_styles(
        initial_step
    )

    assert (
        LIGHT_TABLEAU_STYLE.improving_cost
        in styles.iloc[-1, 1]
    )


def test_disable_reduced_cost_highlighting(
    initial_step,
):

    styles = create_tableau_styles(
        initial_step,
        TableauOptions(
            highlight_reduced_costs=False,
            highlight_pivot=False,
        ),
    )

    assert (
        LIGHT_TABLEAU_STYLE.improving_cost
        not in styles.iloc[-1, 1]
    )


def test_zero_reduced_cost_highlighting():

    result = solve_simplex(
        get_problem("multiple_optima")
    )

    step = result.final_step

    styles = create_tableau_styles(step)

    candidates = [
        column
        for column in step.non_basic_columns
        if abs(step.tableau[-1][column]) <= 1e-9
    ]

    assert candidates

    for column in candidates:

        assert (
            LIGHT_TABLEAU_STYLE.zero_cost
            in styles.iloc[-1, column + 1]
        )


def test_degenerate_rhs_highlighting():

    result = solve_simplex(
        get_problem("degenerate")
    )

    step = result.final_step

    styles = create_tableau_styles(step)

    rows = [
        index
        for index, row in enumerate(
            step.tableau[:-1]
        )
        if abs(row[-1]) <= 1e-9
    ]

    assert rows

    for row in rows:

        assert (
            LIGHT_TABLEAU_STYLE.degenerate_background
            in styles.loc[row, "RHS"]
        )


def test_dark_pivot_style(initial_step):

    styles = create_tableau_styles(
        initial_step,
        style=DARK_TABLEAU_STYLE,
    )

    css = styles.iloc[
        initial_step.pivot_row,
        initial_step.pivot_column + 1,
    ]

    assert DARK_TABLEAU_STYLE.pivot_background in css


def test_pivot_without_basis_column(initial_step):

    styles = create_tableau_styles(
        initial_step,
        TableauOptions(show_basis=False),
    )

    css = styles.iloc[
        initial_step.pivot_row,
        initial_step.pivot_column,
    ]

    assert LIGHT_TABLEAU_STYLE.pivot_background in css


def test_invalid_style_tolerance(initial_step):

    with pytest.raises(ValueError):

        create_tableau_styles(
            initial_step,
            tolerance=-1,
        )


# ============================================================
# STYLER
# ============================================================

def test_styler_type(initial_step):

    styled = create_styled_tableau(
        initial_step
    )

    assert isinstance(styled, Styler)


def test_styler_data(initial_step):

    styled = create_styled_tableau(
        initial_step
    )

    expected = create_tableau_dataframe(
        initial_step
    )

    pd.testing.assert_frame_equal(
        styled.data,
        expected,
    )


def test_styler_html_rendering(initial_step):

    styled = create_styled_tableau(
        initial_step
    )

    html = styled.to_html()

    assert "<table" in html

    assert "x₁" in html

    assert (
        LIGHT_TABLEAU_STYLE.pivot_background
        in html
    )


def test_styler_escapes_variable_names(initial_step):

    step = replace(
        initial_step,
        column_names=(
            "<script>",
        ) + initial_step.column_names[1:],
    )

    html = create_styled_tableau(
        step
    ).to_html()

    assert "<script>" not in html

    assert "&lt;script&gt;" in html


@pytest.mark.parametrize(
    "problem_id",
    EXAMPLE_IDS,
)
def test_render_all_example_tableaus(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    for step in result.steps:

        styled = create_styled_tableau(step)

        assert "<table" in styled.to_html()


# ============================================================
# PIVOT INFORMATION
# ============================================================

def test_initial_pivot_information(initial_step):

    pivot = get_pivot_information(
        initial_step
    )

    assert pivot.has_pivot

    assert pivot.entering_variable == "x2"

    assert pivot.leaving_variable == "s2"

    assert pivot.pivot_row == 1

    assert pivot.pivot_column == 1

    assert pivot.pivot_value == pytest.approx(2)

    assert pivot.selected_ratio == pytest.approx(6)


def test_final_pivot_information(final_step):

    pivot = get_pivot_information(
        final_step
    )

    assert not pivot.has_pivot

    assert pivot.pivot_value is None

    assert pivot.selected_ratio is None


def test_pivot_information_fallback(initial_step):

    step = replace(
        initial_step,
        entering_variable=None,
        leaving_variable=None,
        pivot_value=None,
    )

    pivot = get_pivot_information(step)

    assert pivot.entering_variable == "x2"

    assert pivot.leaving_variable == "s2"

    assert pivot.pivot_value == pytest.approx(2)


def test_degenerate_pivot_information():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((1,), "<=", 0),
        ),
    )

    result = solve_simplex(problem)

    pivot = get_pivot_information(
        result.steps[0]
    )

    assert pivot.is_degenerate

    assert pivot.selected_ratio == 0


def test_cleanup_pivot_information():

    problem = LPProblem(
        objective=(1,),
        constraints=(
            Constraint((-1,), "=", 0),
        ),
    )

    result = solve_simplex(problem)

    step = next(
        step
        for step in result.steps
        if step.step_type == StepType.CLEANUP_PIVOT
    )

    pivot = get_pivot_information(step)

    assert pivot.is_cleanup

    assert pivot.has_pivot


# ============================================================
# STEP SUMMARIES
# ============================================================

def test_initial_step_title(initial_step):

    assert get_step_title(
        initial_step
    ) == "Initial tableau"


def test_optimal_step_title(final_step):

    assert get_step_title(
        final_step
    ) == "Optimal solution found"


def test_step_summary(final_step):

    summary = get_step_summary(final_step)

    assert summary.phase == 2

    assert summary.iteration == 2

    assert summary.solution == "(2, 6)"

    assert summary.objective_value == "36"

    assert summary.objective_label == "Z"

    assert summary.step_type == StepType.OPTIMAL


def test_phase_one_summary(phase_one_step):

    summary = get_step_summary(
        phase_one_step
    )

    assert summary.phase == 1

    assert summary.objective_label == "Phase I"


def test_phase_transition_title():

    result = solve_simplex(
        get_problem("basic_min")
    )

    step = next(
        step
        for step in result.steps
        if step.is_phase_transition
    )

    assert get_step_title(step) == (
        "Phase I completed"
    )


@pytest.mark.parametrize(
    "problem_id, expected",
    [
        ("infeasible", "Infeasible problem"),
        ("unbounded", "Unbounded problem"),
    ],
)
def test_terminal_titles(
    problem_id,
    expected,
):

    result = solve_simplex(
        get_problem(problem_id)
    )

    assert get_step_title(
        result.final_step
    ) == expected


# ============================================================
# ITERATION HISTORY
# ============================================================

def test_iteration_dataframe_length(result):

    dataframe = create_iteration_dataframe(
        result
    )

    assert len(dataframe) == len(result.steps)


def test_iteration_dataframe_indices(result):

    dataframe = create_iteration_dataframe(
        result
    )

    assert dataframe["Step"].tolist() == list(
        range(len(result.steps))
    )


def test_iteration_dataframe_objectives(result):

    dataframe = create_iteration_dataframe(
        result
    )

    assert dataframe[
        "Objective value"
    ].tolist() == [
        "0",
        "30",
        "36",
    ]


def test_iteration_dataframe_explanations(result):

    dataframe = create_iteration_dataframe(
        result,
        show_explanations=True,
    )

    assert "Explanation" in dataframe.columns

    assert dataframe.iloc[0]["Explanation"] == (
        result.steps[0].explanation
    )


def test_iteration_dataframe_no_explanations(
    result,
):

    dataframe = create_iteration_dataframe(
        result
    )

    assert "Explanation" not in dataframe.columns


def test_iteration_dataframe_two_phase():

    result = solve_simplex(
        get_problem("basic_min")
    )

    dataframe = create_iteration_dataframe(
        result
    )

    assert set(dataframe["Phase"]) == {1, 2}

    assert len(dataframe) == len(result.steps)

    assert dataframe["Step"].is_unique


def test_empty_iteration_history():

    result = SimplexResult(
        solution=LPSolution(
            status=SolutionStatus.NUMERICAL_ERROR,
        ),
        steps=(),
    )

    dataframe = create_iteration_dataframe(
        result
    )

    assert dataframe.empty

    assert "Step" in dataframe.columns

    assert "Objective value" in dataframe.columns


@pytest.mark.parametrize(
    "problem_id",
    EXAMPLE_IDS,
)
def test_iteration_history_all_examples(problem_id):

    result = solve_simplex(
        get_problem(problem_id)
    )

    dataframe = create_iteration_dataframe(
        result
    )

    assert len(dataframe) == len(result.steps)

    assert dataframe["Step"].is_unique


@pytest.mark.parametrize("problem_id", ["basic_max", "basic_min"])
def test_internal_objective_row(problem_id):
    problem = get_problem(problem_id)
    for step in solve_simplex(problem).steps:
        frame = create_tableau_dataframe(step)
        assert frame.iloc[-1]["Basis"] == "Q"
        multiplier = -1 if step.phase == 1 or problem.sense == "min" else 1
        assert step.tableau[-1][-1] == pytest.approx(multiplier * step.objective_value)


@pytest.mark.parametrize("style", [LIGHT_TABLEAU_STYLE, DARK_TABLEAU_STYLE])
def test_tableau_semantic_separators(initial_step, style):
    css = create_tableau_styles(initial_step, style=style)
    assert "border-left: 2px solid" in css.iloc[0]["RHS"]
    assert "border-left: 2px solid" in css.iloc[0]["Ratio"]
    assert "border-top: 2px solid" in css.iloc[-1]["Basis"]
