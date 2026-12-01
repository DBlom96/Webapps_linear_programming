
"""
tests/test_page_layout.py

Unit tests and Streamlit integration tests
for reusable page composition.
"""

from dataclasses import (
    FrozenInstanceError,
    replace,
)

from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from components import page_layout as layout

from components.application import (
    initialise_application,
)

from components.session import (
    get_active_problem,
    set_active_problem,
    get_problem_revision,
    get_mathematical_revision,
    get_solution_cache_size,
    get_simplex_cache_size,
)

from components.simplex_settings import (
    resize_problem,
)

from core.models import (
    LPProblem,
    Constraint,
)

from examples.lp_problems import (
    get_problem,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def problem():

    return get_problem("basic_max")


@pytest.fixture
def session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        layout.st,
        "session_state",
        state,
    )

    initialise_application()

    return state


# ============================================================
# PAGE CONFIGURATION
# ============================================================

def test_default_page_layout():

    options = layout.PageLayoutOptions(
        title="Test page",
    )

    assert options.title == "Test page"

    assert options.layout == "wide"

    assert (
        options.initial_sidebar_state
        == "expanded"
    )

    assert options.show_title

    assert options.show_caption


def test_page_layout_is_immutable():

    options = layout.PageLayoutOptions(
        title="Test page",
    )

    with pytest.raises(FrozenInstanceError):

        options.title = "Other page"


@pytest.mark.parametrize(
    "title",
    ["", " "],
)
def test_empty_page_title(title):

    with pytest.raises(ValueError):

        layout.PageLayoutOptions(
            title=title,
        )


def test_invalid_page_layout():

    with pytest.raises(ValueError):

        layout.PageLayoutOptions(
            title="Test",
            layout="unknown",
        )


def test_invalid_sidebar_state():

    with pytest.raises(ValueError):

        layout.PageLayoutOptions(
            title="Test",
            initial_sidebar_state="unknown",
        )


def test_graphical_page_title():

    assert (
        layout.GRAPHICAL_PAGE_LAYOUT.title
        == "Graphical method"
    )


def test_simplex_page_title():

    assert (
        layout.SIMPLEX_PAGE_LAYOUT.title
        == "Simplex method"
    )


def test_graphical_simplex_page_title():

    assert (
        layout.GRAPHICAL_SIMPLEX_PAGE_LAYOUT.title
        == "Graphical simplex method"
    )


# ============================================================
# PROBLEM DEFINITION CONFIGURATION
# ============================================================

def test_default_problem_definition_options():

    options = layout.ProblemDefinitionOptions()

    assert options.required_n_variables is None

    assert options.min_constraints == 0

    assert options.max_constraints == 10

    assert options.show_examples

    assert options.show_preview

    assert options.show_problem_name

    assert options.show_heading


def test_problem_definition_options_immutable():

    options = layout.ProblemDefinitionOptions()

    with pytest.raises(FrozenInstanceError):

        options.max_constraints = 20


def test_graphical_problem_definition_options():

    options = (
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS
    )

    assert options.required_n_variables == 2

    assert options.max_constraints == 8

    assert not options.dimension_specific_prefix


def test_simplex_problem_definition_options():

    options = (
        layout.SIMPLEX_PROBLEM_DEFINITION_OPTIONS
    )

    assert options.required_n_variables is None

    assert options.max_constraints == 10

    assert options.dimension_specific_prefix


def test_graphical_simplex_definition_options():

    options = (
        layout
        .GRAPHICAL_SIMPLEX_PROBLEM_DEFINITION_OPTIONS
    )

    assert options.required_n_variables == 2

    assert options.max_constraints == 10

    assert not options.dimension_specific_prefix


@pytest.mark.parametrize(
    "dimension",
    [
        0,
        -1,
        2.5,
        True,
    ],
)
def test_invalid_required_dimension(dimension):

    with pytest.raises(ValueError):

        layout.ProblemDefinitionOptions(
            required_n_variables=dimension,
        )


def test_negative_minimum_constraints():

    with pytest.raises(ValueError):

        layout.ProblemDefinitionOptions(
            min_constraints=-1,
        )


def test_invalid_constraint_limits():

    with pytest.raises(ValueError):

        layout.ProblemDefinitionOptions(
            min_constraints=5,
            max_constraints=3,
        )


@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_coefficient_step(value):

    with pytest.raises(ValueError):

        layout.ProblemDefinitionOptions(
            coefficient_step=value,
        )


# ============================================================
# DIMENSIONALITY
# ============================================================

@pytest.mark.parametrize(
    "dimension",
    [2, 3, 4, 5, 10],
)
def test_simplex_supports_multiple_dimensions(
    problem,
    dimension,
):

    resized = resize_problem(
        problem,
        dimension,
    )

    assert layout.is_problem_supported(
        resized,
        layout.SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    )


@pytest.mark.parametrize(
    "dimension, expected",
    [
        (2, True),
        (3, False),
        (4, False),
        (10, False),
    ],
)
def test_graphical_dimensionality(
    problem,
    dimension,
    expected,
):

    resized = resize_problem(
        problem,
        dimension,
    )

    assert layout.is_problem_supported(
        resized,
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    ) == expected


@pytest.mark.parametrize(
    "dimension, expected",
    [
        (2, True),
        (3, False),
        (4, False),
    ],
)
def test_graphical_simplex_dimensionality(
    problem,
    dimension,
    expected,
):

    resized = resize_problem(
        problem,
        dimension,
    )

    assert layout.is_problem_supported(
        resized,
        layout.GRAPHICAL_SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    ) == expected


def test_supported_dimension_does_not_render_warning(
    problem,
    monkeypatch,
):

    warning = Mock()

    monkeypatch.setattr(
        layout,
        "render_unsupported_problem",
        warning,
    )

    assert layout.require_supported_dimension(
        problem,
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    )

    warning.assert_not_called()


def test_unsupported_dimension_renders_warning(
    problem,
    monkeypatch,
):

    problem = resize_problem(
        problem,
        3,
    )

    warning = Mock()

    monkeypatch.setattr(
        layout,
        "render_unsupported_problem",
        warning,
    )

    options = (
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS
    )

    assert not layout.require_supported_dimension(
        problem,
        options,
    )

    warning.assert_called_once_with(
        problem,
        options,
    )


# ============================================================
# INPUT PREFIXES
# ============================================================

def test_graphical_input_prefix(problem):

    prefix = layout.get_problem_input_prefix(
        "graphical",
        problem,
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    )

    assert prefix == "graphical"


def test_simplex_two_dimensional_prefix(problem):

    prefix = layout.get_problem_input_prefix(
        "simplex_method__input",
        problem,
        layout.SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    )

    assert prefix == (
        "simplex_method__input_2d"
    )


def test_simplex_three_dimensional_prefix(problem):

    problem = resize_problem(
        problem,
        3,
    )

    prefix = layout.get_problem_input_prefix(
        "simplex_method__input",
        problem,
        layout.SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    )

    assert prefix == (
        "simplex_method__input_3d"
    )


def test_graphical_simplex_input_prefix(problem):

    prefix = layout.get_problem_input_prefix(
        "graphical_simplex__input",
        problem,
        layout.GRAPHICAL_SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    )

    assert prefix == (
        "graphical_simplex__input"
    )


@pytest.mark.parametrize(
    "prefix",
    ["", " ", None, 123],
)
def test_invalid_prefix(problem, prefix):

    with pytest.raises(ValueError):

        layout.get_problem_input_prefix(
            prefix,
            problem,
        )


# ============================================================
# INPUT CONFIGURATION
# ============================================================

def test_graphical_input_options(problem):

    options = layout.build_problem_input_options(
        problem,
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    )

    assert options.n_variables == 2

    assert options.max_constraints == 8

    assert options.show_examples

    assert options.show_preview


def test_simplex_input_options(problem):

    problem = resize_problem(
        problem,
        4,
    )

    options = layout.build_problem_input_options(
        problem,
        layout.SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    )

    assert options.n_variables == 4

    assert options.max_constraints == 10


def test_unsupported_input_options(problem):

    problem = resize_problem(
        problem,
        3,
    )

    with pytest.raises(ValueError):

        layout.build_problem_input_options(
            problem,
            layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
        )


def test_existing_constraints_are_preserved(problem):

    problem = replace(
        problem,
        constraints=tuple(
            Constraint(
                coefficients=(1.0, 1.0),
                sense="<=",
                rhs=float(index + 1),
                name=f"C{index + 1}",
            )
            for index in range(12)
        ),
    )

    options = layout.build_problem_input_options(
        problem,
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    )

    assert options.max_constraints == 12


def test_custom_input_options(problem):

    configuration = layout.ProblemDefinitionOptions(
        coefficient_step=0.5,
        show_examples=False,
        show_preview=False,
        show_problem_name=False,
    )

    options = layout.build_problem_input_options(
        problem,
        configuration,
    )

    assert options.coefficient_step == 0.5

    assert not options.show_examples

    assert not options.show_preview

    assert not options.show_problem_name


# ============================================================
# PROBLEM VALIDATION
# ============================================================

def test_valid_problem(problem):

    assert layout.is_valid_problem_definition(
        problem
    )


def test_missing_problem():

    assert not layout.is_valid_problem_definition(
        None
    )


def test_invalid_problem(problem):

    invalid = replace(
        problem,
        objective=(
            float("nan"),
            2.0,
        ),
    )

    assert not layout.is_valid_problem_definition(
        invalid
    )


def test_invalid_graphical_dimension(problem):

    problem = resize_problem(
        problem,
        3,
    )

    assert not layout.is_valid_problem_definition(
        problem,
        layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    )


def test_infeasible_problem_is_valid_input():

    problem = get_problem("infeasible")

    assert layout.is_valid_problem_definition(
        problem
    )


def test_unbounded_problem_is_valid_input():

    problem = get_problem("unbounded")

    assert layout.is_valid_problem_definition(
        problem
    )


# ============================================================
# PAGE HEADER MOCK TESTS
# ============================================================


def test_render_page_header(monkeypatch):

    banner = Mock()

    monkeypatch.setattr(
        layout,
        "render_page_banner",
        banner,
    )

    options = layout.PageLayoutOptions(
        title="Test page",
        caption="Test caption",
    )

    layout.render_page_header(
        options
    )

    banner.assert_called_once_with(
        title="Test page",
        description="Test caption",
    )



def test_hidden_page_header(monkeypatch):

    banner = Mock()

    caption = Mock()

    monkeypatch.setattr(
        layout,
        "render_page_banner",
        banner,
    )

    monkeypatch.setattr(
        layout.st,
        "caption",
        caption,
    )

    options = layout.PageLayoutOptions(
        title="Test page",
        caption="Test caption",
        show_title=False,
        show_caption=False,
    )

    layout.render_page_header(
        options
    )

    banner.assert_not_called()

    caption.assert_not_called()


def test_standalone_configuration(monkeypatch):

    configure = Mock()

    apply_style = Mock()

    monkeypatch.setattr(
        layout.st,
        "set_page_config",
        configure,
    )

    monkeypatch.setattr(
        layout,
        "apply_application_style",
        apply_style,
    )

    options = layout.GRAPHICAL_PAGE_LAYOUT

    layout.configure_standalone_page(
        options
    )

    configure.assert_called_once_with(
        page_title=options.title,
        page_icon=options.page_icon,
        layout=options.layout,
        initial_sidebar_state=(
            options.initial_sidebar_state
        ),
    )

    apply_style.assert_called_once_with()



@pytest.mark.parametrize(
    "standalone",
    [True, False],
)
def test_initialise_learning_page(
    monkeypatch,
    standalone,
):

    configure = Mock()

    initialise = Mock()

    header = Mock()

    monkeypatch.setattr(
        layout,
        "configure_standalone_page",
        configure,
    )

    monkeypatch.setattr(
        layout,
        "initialise_application",
        initialise,
    )

    monkeypatch.setattr(
        layout,
        "render_page_header",
        header,
    )

    options = layout.SIMPLEX_PAGE_LAYOUT

    layout.initialise_learning_page(
        options,
        standalone=standalone,
    )

    initialise.assert_called_once()

    header.assert_called_once_with(
        options
    )

    if standalone:

        configure.assert_called_once_with(
            options
        )

    else:

        configure.assert_not_called()


# ============================================================
# PROBLEM EDITOR MOCK TESTS
# ============================================================

def mock_problem_editor(
    monkeypatch,
    edited_problem,
):

    editor = Mock(
        return_value=edited_problem
    )

    synchronise = Mock()

    monkeypatch.setattr(
        layout,
        "render_problem_input",
        editor,
    )

    monkeypatch.setattr(
        layout,
        "synchronise_problem_input",
        synchronise,
    )

    monkeypatch.setattr(
        layout.st,
        "header",
        Mock(),
    )

    monkeypatch.setattr(
        layout.st,
        "info",
        Mock(),
    )

    return editor, synchronise


def test_valid_problem_is_committed(
    session,
    problem,
    monkeypatch,
):

    edited = replace(
        problem,
        objective=(7.0, 5.0),
    )

    editor, synchronise = mock_problem_editor(
        monkeypatch,
        edited,
    )

    options = replace(
        layout.DEFAULT_PROBLEM_DEFINITION_OPTIONS,
        use_expander=False,
    )

    returned = layout.render_problem_definition(
        prefix="test",
        options=options,
    )

    assert returned == edited

    assert get_active_problem() == edited

    synchronise.assert_called_once_with(
        "test"
    )

    editor.assert_called_once()

    assert get_mathematical_revision() == 1


def test_invalid_input_preserves_active_problem(
    session,
    monkeypatch,
):

    original = get_active_problem()

    mock_problem_editor(
        monkeypatch,
        None,
    )

    commit = Mock()

    monkeypatch.setattr(
        layout,
        "commit_problem_input",
        commit,
    )

    options = replace(
        layout.DEFAULT_PROBLEM_DEFINITION_OPTIONS,
        use_expander=False,
    )

    returned = layout.render_problem_definition(
        prefix="test",
        options=options,
    )

    assert returned is None

    assert get_active_problem() is original

    assert get_mathematical_revision() == 0

    commit.assert_not_called()


def test_unsupported_problem_does_not_render_editor(
    session,
    monkeypatch,
):

    problem = resize_problem(
        get_active_problem(),
        3,
    )

    set_active_problem(problem)

    editor = Mock()

    synchronise = Mock()

    monkeypatch.setattr(
        layout,
        "render_problem_input",
        editor,
    )

    monkeypatch.setattr(
        layout,
        "synchronise_problem_input",
        synchronise,
    )

    monkeypatch.setattr(
        layout,
        "render_unsupported_problem",
        Mock(),
    )

    monkeypatch.setattr(
        layout.st,
        "header",
        Mock(),
    )

    revision = get_problem_revision()

    returned = layout.render_problem_definition(
        prefix="test",
        options=(
            layout.GRAPHICAL_PROBLEM_DEFINITION_OPTIONS
        ),
    )

    assert returned is None

    assert get_active_problem() == problem

    assert get_problem_revision() == revision

    editor.assert_not_called()

    synchronise.assert_not_called()


def test_editor_does_not_populate_solver_caches(
    session,
    problem,
    monkeypatch,
):

    mock_problem_editor(
        monkeypatch,
        problem,
    )

    options = replace(
        layout.DEFAULT_PROBLEM_DEFINITION_OPTIONS,
        use_expander=False,
    )

    layout.render_problem_definition(
        prefix="test",
        options=options,
    )

    assert get_solution_cache_size() == 0

    assert get_simplex_cache_size() == 0


# ============================================================
# STREAMLIT INTEGRATION
# ============================================================

TEST_APP = """
import streamlit as st

from components.application import (
    initialise_application,
)

from components.page_layout import (
    render_problem_definition,
    GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,
    SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
    GRAPHICAL_SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
)

from components.session import (
    get_active_problem,
    set_active_problem,
)

from components.simplex_settings import (
    resize_problem,
)

initialise_application()

page = st.selectbox(
    "Test page",
    options=[
        "graphical",
        "simplex",
        "graphical_simplex",
    ],
    key="test_page",
)

def change_dimension():

    current = get_active_problem()

    resized = resize_problem(
        current,
        3,
    )

    set_active_problem(resized)

st.button(
    "Resize to 3D",
    key="resize",
    on_click=change_dimension,
)

options = {
    "graphical":
        GRAPHICAL_PROBLEM_DEFINITION_OPTIONS,

    "simplex":
        SIMPLEX_PROBLEM_DEFINITION_OPTIONS,

    "graphical_simplex":
        GRAPHICAL_SIMPLEX_PROBLEM_DEFINITION_OPTIONS,
}[page]

prefix = {
    "graphical": "graphical",
    "simplex": "simplex_method__input",
    "graphical_simplex": "graphical_simplex__input",
}[page]

problem = render_problem_definition(
    prefix=prefix,
    options=options,
)

if problem is not None:

    st.write(
        f"Accepted dimension: "
        f"{problem.n_variables}"
    )
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        TEST_APP,
        default_timeout=30,
    ).run()


def assert_no_exceptions(app):

    assert not app.exception


def markdown_contains(app, text):

    return any(
        text in item.value
        for item in app.markdown
    )


def test_component_starts(app):

    assert_no_exceptions(app)


def test_component_problem_heading(app):

    assert any(
        item.value == "1. Problem definition"
        for item in app.header
    )


def test_component_graphical_input(app):

    widget = app.number_input(
        key="graphical__objective_0"
    )

    assert widget.value == 3.0


def test_component_simplex_input(app):

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    assert_no_exceptions(app)

    widget = app.number_input(
        key="simplex_method__input_2d__objective_0"
    )

    assert widget.value == 3.0


def test_component_graphical_simplex_input(app):

    app.selectbox(
        key="test_page"
    ).select("graphical_simplex").run()

    assert_no_exceptions(app)

    widget = app.number_input(
        key="graphical_simplex__input__objective_0"
    )

    assert widget.value == 3.0


def test_component_edit_objective(app):

    app.number_input(
        key="graphical__objective_0"
    ).set_value(7.0).run()

    assert_no_exceptions(app)

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    assert_no_exceptions(app)

    assert app.number_input(
        key="simplex_method__input_2d__objective_0"
    ).value == 7.0


def test_component_shared_problem_round_trip(app):

    app.number_input(
        key="graphical__objective_0"
    ).set_value(7.0).run()

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    app.number_input(
        key="simplex_method__input_2d__objective_0"
    ).set_value(9.0).run()

    app.selectbox(
        key="test_page"
    ).select("graphical").run()

    assert_no_exceptions(app)

    assert app.number_input(
        key="graphical__objective_0"
    ).value == 9.0


def test_component_simplex_supports_3d(app):

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    app.button(
        key="resize"
    ).click().run()

    assert_no_exceptions(app)

    assert markdown_contains(
        app,
        "Accepted dimension: 3",
    )

    assert app.number_input(
        key="simplex_method__input_3d__objective_2"
    ).value == 0.0


@pytest.mark.parametrize(
    "page",
    [
        "graphical",
        "graphical_simplex",
    ],
)
def test_component_graphical_dimension_guard(
    app,
    page,
):

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    app.button(
        key="resize"
    ).click().run()

    app.selectbox(
        key="test_page"
    ).select(page).run()

    assert_no_exceptions(app)

    assert any(
        "exactly two decision variables"
        in item.value
        for item in app.warning
    )

    assert not markdown_contains(
        app,
        "Accepted dimension:",
    )


def test_component_preserves_unsupported_problem(app):

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    app.button(
        key="resize"
    ).click().run()

    app.selectbox(
        key="test_page"
    ).select("graphical").run()

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    assert_no_exceptions(app)

    assert markdown_contains(
        app,
        "Accepted dimension: 3",
    )


def test_component_example_selection(app):

    app.selectbox(
        key="graphical__example"
    ).select("basic_min").run()

    assert_no_exceptions(app)

    app.selectbox(
        key="test_page"
    ).select("simplex").run()

    assert_no_exceptions(app)

    assert app.number_input(
        key="simplex_method__input_2d__objective_1"
    ).value == 2.0
