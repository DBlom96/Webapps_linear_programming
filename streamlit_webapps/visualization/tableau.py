
"""
visualization/tableau.py

Reusable presentation utilities for simplex tableaus.

The module converts immutable simplex snapshots into
formatted pandas DataFrames and styled tableaus.

Independent of Streamlit and the simplex algorithm.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import pandas as pd

from pandas.io.formats.style import Styler

from core.models import (
    SimplexResult,
    SimplexStep,
    StepType,
    VariableType,
)

from visualization.formatting import (
    DEFAULT_FORMAT,
    FormatOptions,
    format_number,
    format_point,
    format_variable,
)


TableauTheme = Literal["light", "dark"]


# ============================================================
# CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class TableauOptions:
    """Control the presentation of a simplex tableau."""

    show_ratios: bool = True

    highlight_pivot: bool = True

    highlight_basic_variables: bool = True

    highlight_variable_types: bool = True

    highlight_reduced_costs: bool = True

    highlight_degeneracy: bool = True

    show_basis: bool = True

    show_rhs: bool = True


DEFAULT_TABLEAU_OPTIONS = TableauOptions()


@dataclass(frozen=True)
class TableauStyle:
    """Colour palette for tableau presentation."""

    background: str

    text: str

    muted_text: str

    border: str

    header_background: str

    decision: str

    slack: str

    surplus: str

    artificial: str

    basic_background: str

    objective_background: str

    pivot_row_background: str

    pivot_column_background: str

    pivot_background: str

    pivot_text: str

    improving_cost: str

    zero_cost: str

    degenerate_background: str


LIGHT_TABLEAU_STYLE = TableauStyle(
    background="#FFFFFF",
    text="#334155",
    muted_text="#64748b",
    border="#e2e8f0",
    header_background="#E8EFF8",
    decision="#1d4ed8",
    slack="#15803d",
    surplus="#b45309",
    artificial="#7e22ce",
    basic_background="#f0fdf4",
    objective_background="#f1f5f9",
    pivot_row_background="#FEF3C7",
    pivot_column_background="#DBEAFE",
    pivot_background="#86EFAC",
    pivot_text="#14532D",
    improving_cost="#1d4ed8",
    zero_cost="#7e22ce",
    degenerate_background="#fee2e2",
)


DARK_TABLEAU_STYLE = TableauStyle(
    background="#0F172A",
    text="#E2E8F0",
    muted_text="#94a3b8",
    border="#374151",
    header_background="#1E293B",
    decision="#93c5fd",
    slack="#86efac",
    surplus="#fbbf24",
    artificial="#d8b4fe",
    basic_background="#143329",
    objective_background="#1f2937",
    pivot_row_background="#422d17",
    pivot_column_background="#172554",
    pivot_background="#15803D",
    pivot_text="#FFFFFF",
    improving_cost="#93c5fd",
    zero_cost="#d8b4fe",
    degenerate_background="#450a0a",
)


DEFAULT_TABLEAU_STYLE = LIGHT_TABLEAU_STYLE

DEFAULT_TOLERANCE = 1e-9


# ============================================================
# PRESENTATION MODELS
# ============================================================

@dataclass(frozen=True)
class PivotInformation:
    """Presentation-ready pivot information."""

    has_pivot: bool = False

    entering_variable: str | None = None

    leaving_variable: str | None = None

    pivot_row: int | None = None

    pivot_column: int | None = None

    pivot_value: float | None = None

    selected_ratio: float | None = None

    is_degenerate: bool = False

    is_cleanup: bool = False


@dataclass(frozen=True)
class StepSummary:
    """Presentation-ready summary of a simplex step."""

    title: str

    phase: int

    iteration: int

    solution: str

    objective_value: str

    objective_label: str

    explanation: str

    is_degenerate: bool

    is_degenerate_pivot: bool

    step_type: StepType


# ============================================================
# STYLE SELECTION
# ============================================================

def get_tableau_style(
    theme: TableauTheme = "light",
) -> TableauStyle:
    """Return the tableau palette for a theme."""

    if theme == "light":
        return LIGHT_TABLEAU_STYLE

    if theme == "dark":
        return DARK_TABLEAU_STYLE

    raise ValueError(
        f"Unsupported tableau theme: {theme}"
    )


def get_variable_colour(
    variable_type: VariableType,
    style: TableauStyle = DEFAULT_TABLEAU_STYLE,
) -> str:
    """Return the colour associated with a variable type."""

    colours = {
        VariableType.DECISION: style.decision,
        VariableType.SLACK: style.slack,
        VariableType.SURPLUS: style.surplus,
        VariableType.ARTIFICIAL: style.artificial,
    }

    return colours[variable_type]


# ============================================================
# VALIDATION
# ============================================================

def validate_step(step: SimplexStep) -> None:
    """Validate the structure of a simplex snapshot.

    Non-finite numerical values are allowed in numerical
    error snapshots so that diagnostic tableaus can still
    be displayed.
    """

    n_columns = len(step.column_names)

    n_rows = len(step.basis)

    if len(step.tableau) != n_rows + 1:

        raise ValueError(
            "Incorrect number of tableau rows."
        )

    if any(
        len(row) != n_columns + 1
        for row in step.tableau
    ):

        raise ValueError(
            "Incorrect number of tableau columns."
        )

    if len(set(step.basis)) != n_rows:

        raise ValueError(
            "Duplicate basic variables."
        )

    if any(
        column < 0 or column >= n_columns
        for column in step.basis
    ):

        raise ValueError(
            "Invalid basic variable index."
        )

    if step.phase not in (1, 2):

        raise ValueError(
            "Invalid simplex phase."
        )

    if step.variable_types and (
        len(step.variable_types) != n_columns
    ):

        raise ValueError(
            "Incorrect variable metadata dimensions."
        )

    if step.ratios and (
        len(step.ratios) != n_rows
    ):

        raise ValueError(
            "Incorrect number of ratios."
        )

    if step.reduced_costs and (
        len(step.reduced_costs) != n_columns
    ):

        raise ValueError(
            "Incorrect number of reduced costs."
        )

    if step.pivot_row is not None:

        if not 0 <= step.pivot_row < n_rows:

            raise ValueError(
                "Invalid pivot row."
            )

    if step.pivot_column is not None:

        if not 0 <= step.pivot_column < n_columns:

            raise ValueError(
                "Invalid pivot column."
            )

    if step.pivot_row is not None and (
        step.pivot_column is None
    ):

        raise ValueError(
            "A pivot row requires a pivot column."
        )

    if step.step_type != StepType.NUMERICAL_ERROR:

        if not all(
            isfinite(value)
            for row in step.tableau
            for value in row
        ):

            raise ValueError(
                "The tableau contains non-finite values."
            )


# ============================================================
# TABLEAU LABELS
# ============================================================

def get_objective_label(step: SimplexStep) -> str:
    """Return the label of the reported objective value."""

    return "Phase I" if step.phase == 1 else "Z"


def _unique_label(
    label: str,
    used: set[str],
) -> str:
    """Create a unique display label."""

    candidate = label

    index = 2

    while candidate in used:

        candidate = f"{label} ({index})"

        index += 1

    used.add(candidate)

    return candidate


def get_tableau_columns(
    step: SimplexStep,
    options: TableauOptions = DEFAULT_TABLEAU_OPTIONS,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> list[str]:
    """Create unique, formatted tableau column labels."""

    validate_step(step)

    columns = []

    used = set()

    # Reserve presentation column names.

    if options.show_basis:
        used.add("Basis")

    if options.show_rhs:
        used.add("RHS")

    if options.show_ratios:
        used.add("Ratio")

    if options.show_basis:
        columns.append("Basis")

    for name in step.column_names:

        label = format_variable(
            name,
            formatting,
        )

        columns.append(
            _unique_label(label, used)
        )

    if options.show_rhs:
        columns.append("RHS")

    if options.show_ratios:
        columns.append("Ratio")

    return columns


def get_tableau_row_labels(
    step: SimplexStep,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> list[str]:
    """Return basic variable and objective row labels."""

    validate_step(step)

    return [
        format_variable(
            step.column_names[column],
            formatting,
        )
        for column in step.basis
    ] + ["Q"]  # Internal maximisation objective, not necessarily Z.


# ============================================================
# NUMBER FORMATTING
# ============================================================

def _format_cell(
    value: float,
    formatting: FormatOptions,
) -> str:
    """Format numerical cells, including diagnostics."""

    if not isfinite(value):

        if value != value:
            return "NaN"

        return "∞" if value > 0 else "−∞"

    return format_number(
        value,
        formatting,
    )


# ============================================================
# DATAFRAME CONSTRUCTION
# ============================================================

def create_tableau_dataframe(
    step: SimplexStep,
    options: TableauOptions = DEFAULT_TABLEAU_OPTIONS,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> pd.DataFrame:
    """Create a formatted tableau DataFrame.

    Q denotes the internal maximisation objective.
    All displayed numerical values are strings.
    The original snapshot remains unchanged.
    """

    validate_step(step)

    columns = get_tableau_columns(
        step,
        options,
        formatting,
    )

    row_labels = get_tableau_row_labels(
        step,
        formatting,
    )

    rows = []

    n_rows = len(step.basis)

    for index, tableau_row in enumerate(
        step.tableau
    ):

        row = []

        is_objective = index == n_rows

        if options.show_basis:

            row.append(
                row_labels[index]
            )

        row.extend(
            _format_cell(value, formatting)
            for value in tableau_row[:-1]
        )

        if options.show_rhs:

            row.append(
                _format_cell(
                    tableau_row[-1],
                    formatting,
                )
            )

        if options.show_ratios:

            if is_objective:

                row.append("")

            elif not step.ratios:

                row.append("—")

            else:

                ratio = step.ratios[index]

                row.append(
                    "—"
                    if ratio is None
                    else _format_cell(
                        ratio,
                        formatting,
                    )
                )

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=columns,
    )


# ============================================================
# CELL STYLING
# ============================================================

def create_tableau_styles(
    step: SimplexStep,
    options: TableauOptions = DEFAULT_TABLEAU_OPTIONS,
    style: TableauStyle = DEFAULT_TABLEAU_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
    tolerance: float = DEFAULT_TOLERANCE,
) -> pd.DataFrame:
    """Create a DataFrame containing CSS for every cell.

    Styling is determined by the original numerical
    snapshot, not by the formatted display values.
    """

    validate_step(step)

    if not isfinite(tolerance) or tolerance < 0:

        raise ValueError(
            "Tolerance must be finite and non-negative."
        )

    dataframe = create_tableau_dataframe(
        step,
        options,
        formatting,
    )

    n_rows = len(step.basis)

    n_variables = len(step.column_names)

    offset = int(options.show_basis)

    rhs_column = offset + n_variables

    ratio_column = (
        rhs_column + int(options.show_rhs)
    )

    styles = []

    for row in range(len(dataframe)):

        row_styles = []

        is_objective = row == n_rows

        for column in range(len(dataframe.columns)):

            variable_column = column - offset

            is_variable = (
                0 <= variable_column < n_variables
            )

            is_basis_label = (
                options.show_basis
                and column == 0
            )

            is_rhs = (
                options.show_rhs
                and column == rhs_column
            )

            is_ratio = (
                options.show_ratios
                and column == ratio_column
            )

            background = style.background

            colour = style.text

            weight = "normal"

            # Basic variable columns.

            if (
                options.highlight_basic_variables
                and is_variable
                and variable_column in step.basis
            ):

                background = style.basic_background

            # Basis labels.

            if is_basis_label:

                weight = "bold"

                if (
                    not is_objective
                    and options.highlight_variable_types
                    and step.variable_types
                ):

                    variable_type = step.variable_types[
                        step.basis[row]
                    ]

                    colour = get_variable_colour(
                        variable_type,
                        style,
                    )

            # Objective row.

            if is_objective:

                background = style.objective_background

                weight = "bold"

                if (
                    options.highlight_reduced_costs
                    and is_variable
                    and variable_column not in step.basis
                ):

                    value = step.tableau[-1][
                        variable_column
                    ]

                    if value < -tolerance:

                        colour = style.improving_cost

                    elif abs(value) <= tolerance:

                        colour = style.zero_cost

            # Right-hand side.

            if is_rhs:

                weight = "bold"

                if (
                    options.highlight_degeneracy
                    and not is_objective
                    and abs(
                        step.tableau[row][-1]
                    ) <= tolerance
                ):

                    background = (
                        style.degenerate_background
                    )

            # Ratio column.

            if is_ratio:

                colour = style.muted_text

            # Pivot highlighting has priority over
            # regular background colours.

            if options.highlight_pivot:

                is_pivot_row = (
                    step.pivot_row is not None
                    and row == step.pivot_row
                )

                is_pivot_column = (
                    step.pivot_column is not None
                    and is_variable
                    and variable_column
                    == step.pivot_column
                )

                if is_pivot_row:

                    background = (
                        style.pivot_row_background
                    )

                if is_pivot_column:

                    background = (
                        style.pivot_column_background
                    )

                if is_pivot_row and is_pivot_column:

                    background = style.pivot_background

                    colour = style.pivot_text

                    weight = "bold"

                if is_pivot_row and is_ratio:

                    colour = style.text

                    weight = "bold"

            css = (
                f"background-color: {background}; "
                f"color: {colour}; "
                f"font-weight: {weight}; "
                "text-align: center;"
            )

            if is_rhs or is_ratio:
                css += f" border-left: 2px solid {style.border};"
            if is_objective:
                css += f" border-top: 2px solid {style.border};"

            row_styles.append(css)

        styles.append(row_styles)

    return pd.DataFrame(
        styles,
        index=dataframe.index,
        columns=dataframe.columns,
    )


# ============================================================
# STYLED TABLEAU
# ============================================================

def create_styled_tableau(
    step: SimplexStep,
    options: TableauOptions = DEFAULT_TABLEAU_OPTIONS,
    style: TableauStyle = DEFAULT_TABLEAU_STYLE,
    formatting: FormatOptions = DEFAULT_FORMAT,
    tolerance: float = DEFAULT_TOLERANCE,
) -> Styler:
    """Create a styled tableau suitable for Streamlit."""

    dataframe = create_tableau_dataframe(
        step,
        options,
        formatting,
    )

    cell_styles = create_tableau_styles(
        step,
        options,
        style,
        formatting,
        tolerance,
    )

    styled = dataframe.style.apply(
        lambda _: cell_styles,
        axis=None,
    )

    styled = styled.format(escape="html")

    styled = styled.format_index(
        escape="html",
        axis=1,
    )

    styled = styled.hide(axis="index")

    header_styles = [
        {
            "selector": "th",
            "props": [
                (
                    "background-color",
                    style.header_background,
                ),
                ("color", style.text),
                ("font-weight", "bold"),
                ("text-align", "center"),
            ],
        },
        {
            "selector": "td",
            "props": [
                (
                    "border",
                    f"1px solid {style.border}",
                ),
                ("padding", "8px"),
            ],
        },
    ]

    offset = int(options.show_basis)

    if (
        options.highlight_variable_types
        and step.variable_types
    ):

        for column, variable_type in enumerate(
            step.variable_types
        ):

            header_styles.append(
                {
                    "selector": (
                        f"th.col{column + offset}"
                    ),
                    "props": [
                        (
                            "color",
                            get_variable_colour(
                                variable_type,
                                style,
                            ),
                        ),
                    ],
                }
            )

    if (
        options.highlight_pivot
        and step.pivot_column is not None
    ):

        header_styles.append(
            {
                "selector": (
                    f"th.col{step.pivot_column + offset}"
                ),
                "props": [
                    (
                        "background-color",
                        style.pivot_column_background,
                    ),
                    (
                        "color",
                        style.improving_cost,
                    ),
                ],
            }
        )

    return styled.set_table_styles(
        header_styles
    )


# ============================================================
# PIVOT INFORMATION
# ============================================================

def get_pivot_information(
    step: SimplexStep,
) -> PivotInformation:
    """Extract pivot information from a snapshot."""

    validate_step(step)

    entering = step.entering_variable

    leaving = step.leaving_variable

    if (
        entering is None
        and step.pivot_column is not None
    ):

        entering = step.column_names[
            step.pivot_column
        ]

    if (
        leaving is None
        and step.pivot_row is not None
    ):

        leaving = step.column_names[
            step.basis[step.pivot_row]
        ]

    pivot_value = step.pivot_value

    if step.has_pivot and pivot_value is None:

        pivot_value = step.tableau[
            step.pivot_row
        ][step.pivot_column]

    selected_ratio = None

    if (
        step.pivot_row is not None
        and step.ratios
    ):

        selected_ratio = step.ratios[
            step.pivot_row
        ]

    return PivotInformation(
        has_pivot=step.has_pivot,
        entering_variable=entering,
        leaving_variable=leaving,
        pivot_row=step.pivot_row,
        pivot_column=step.pivot_column,
        pivot_value=pivot_value,
        selected_ratio=selected_ratio,
        is_degenerate=step.is_degenerate_pivot,
        is_cleanup=(
            step.step_type
            == StepType.CLEANUP_PIVOT
        ),
    )


# ============================================================
# STEP TITLES AND SUMMARIES
# ============================================================

STEP_TITLES = {
    StepType.PIVOT:
        "Simplex pivot",

    StepType.CLEANUP_PIVOT:
        "Remove artificial basic variable",

    StepType.REDUNDANT_ROW:
        "Remove redundant constraint",

    StepType.PHASE_TRANSITION:
        "Phase I completed",

    StepType.OPTIMAL:
        "Optimal solution found",

    StepType.INFEASIBLE:
        "Infeasible problem",

    StepType.UNBOUNDED:
        "Unbounded problem",

    StepType.ITERATION_LIMIT:
        "Iteration limit reached",

    StepType.NUMERICAL_ERROR:
        "Numerical error",

    StepType.SNAPSHOT:
        "Tableau snapshot",
}


def get_step_title(step: SimplexStep) -> str:
    """Return a descriptive title for a simplex step."""

    if (
        step.iteration == 0
        and step.step_type in (
            StepType.PIVOT,
            StepType.SNAPSHOT,
        )
    ):

        return "Initial tableau"

    return STEP_TITLES[step.step_type]


def get_step_summary(
    step: SimplexStep,
    formatting: FormatOptions = DEFAULT_FORMAT,
) -> StepSummary:
    """Create a formatted summary of the current step."""

    validate_step(step)

    solution = (
        format_point(
            step.solution,
            formatting,
        )
        if all(
            isfinite(value)
            for value in step.solution
        )
        else "(" + ", ".join(
            _format_cell(value, formatting)
            for value in step.solution
        ) + ")"
    )

    return StepSummary(
        title=get_step_title(step),
        phase=step.phase,
        iteration=step.iteration,
        solution=solution,
        objective_value=_format_cell(
            step.objective_value,
            formatting,
        ),
        objective_label=get_objective_label(step),
        explanation=step.explanation,
        is_degenerate=step.is_degenerate,
        is_degenerate_pivot=step.is_degenerate_pivot,
        step_type=step.step_type,
    )


# ============================================================
# ITERATION HISTORY
# ============================================================

def create_iteration_dataframe(
    result: SimplexResult,
    formatting: FormatOptions = DEFAULT_FORMAT,
    show_explanations: bool = False,
) -> pd.DataFrame:
    """Create a chronological overview of simplex steps.

    Step indices are distinct from iteration numbers:
    phase transitions and redundant-row operations
    do not necessarily increment the pivot counter.
    """

    columns = [
        "Step",
        "Phase",
        "Iteration",
        "Operation",
        "Solution",
        "Objective",
        "Objective value",
        "Entering",
        "Leaving",
        "Degenerate basis",
        "Degenerate pivot",
    ]

    if show_explanations:

        columns.append("Explanation")

    rows = []

    for index, step in enumerate(result.steps):

        summary = get_step_summary(
            step,
            formatting,
        )

        pivot = get_pivot_information(step)

        row = {
            "Step": index,
            "Phase": step.phase,
            "Iteration": step.iteration,
            "Operation": summary.title,
            "Solution": summary.solution,
            "Objective": summary.objective_label,
            "Objective value": summary.objective_value,
            "Entering": (
                format_variable(
                    pivot.entering_variable,
                    formatting,
                )
                if pivot.entering_variable is not None
                else "—"
            ),
            "Leaving": (
                format_variable(
                    pivot.leaving_variable,
                    formatting,
                )
                if pivot.leaving_variable is not None
                else "—"
            ),
            "Degenerate basis": step.is_degenerate,
            "Degenerate pivot": step.is_degenerate_pivot,
        }

        if show_explanations:

            row["Explanation"] = step.explanation

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=columns,
    )
