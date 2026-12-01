
"""
tests/test_home.py

Tests for the application home page.
"""

from dataclasses import (
    FrozenInstanceError,
    replace,
)

from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from components import home

from components.simplex_settings import (
    resize_problem,
)

from examples.lp_problems import (
    get_default_problem,
    get_problem,
)


@pytest.fixture
def problem():

    return get_default_problem()


# ============================================================
# LEARNING METHODS
# ============================================================

def test_learning_methods():

    assert len(home.LEARNING_METHODS) == 3

    assert {
        method.page_id
        for method in home.LEARNING_METHODS
    } == {
        "graphical",
        "simplex",
        "graphical_simplex",
    }


def test_learning_method_is_immutable():

    method = home.LEARNING_METHODS[0]

    with pytest.raises(FrozenInstanceError):

        method.title = "Other method"


@pytest.mark.parametrize(
    "page_id",
    [
        "graphical",
        "simplex",
        "graphical_simplex",
    ],
)
def test_get_learning_method(page_id):

    method = home.get_learning_method(
        page_id
    )

    assert method.page_id == page_id

    assert method.title

    assert method.description

    assert method.learning_objectives


def test_unknown_learning_method():

    with pytest.raises(KeyError):

        home.get_learning_method(
            "unknown"
        )


# ============================================================
# DIMENSIONAL COMPATIBILITY
# ============================================================

def test_all_methods_available_in_2d(problem):

    methods = (
        home.get_available_learning_methods(
            problem
        )
    )

    assert len(methods) == 3


def test_only_simplex_available_in_3d(problem):

    problem = resize_problem(
        problem,
        3,
    )

    methods = (
        home.get_available_learning_methods(
            problem
        )
    )

    assert len(methods) == 1

    assert methods[0].page_id == "simplex"


def test_graphical_method_unavailable_in_3d(problem):

    problem = resize_problem(
        problem,
        3,
    )

    method = home.get_learning_method(
        "graphical"
    )

    assert not home.is_method_available(
        method,
        problem,
    )


def test_dimension_check_preserves_problem(problem):

    before = problem

    home.get_available_learning_methods(
        problem
    )

    assert problem == before


# ============================================================
# OBJECTIVE SENSE
# ============================================================

def test_maximisation_label(problem):

    assert (
        home.get_objective_sense_label(problem)
        == "Maximise"
    )


def test_minimisation_label():

    problem = get_problem(
        "basic_min"
    )

    assert (
        home.get_objective_sense_label(problem)
        == "Minimise"
    )


# ============================================================
# CONFIGURATION
# ============================================================

def test_default_home_options():

    options = home.HomePageOptions()

    assert options.show_banner

    assert options.show_active_problem

    assert options.show_learning_methods

    assert options.show_learning_objectives

    assert options.show_learning_sequence

    assert options.show_dimension_warnings


def test_home_options_are_immutable():

    options = home.HomePageOptions()

    with pytest.raises(FrozenInstanceError):

        options.show_banner = False


# ============================================================
# NAVIGATION VALIDATION
# ============================================================

def test_missing_navigation_pages(problem):

    with pytest.raises(
        ValueError,
        match="Missing navigation pages",
    ):

        home.render_learning_methods(
            problem,
            {},
        )


# ============================================================
# COMPLETE HOME PAGE
# ============================================================

def test_render_home(monkeypatch, problem):

    banner = Mock()

    active_problem = Mock()

    methods = Mock()

    sequence = Mock()

    monkeypatch.setattr(
        home,
        "get_active_problem",
        lambda: problem,
    )

    monkeypatch.setattr(
        home,
        "render_home_banner",
        banner,
    )

    monkeypatch.setattr(
        home,
        "render_active_problem",
        active_problem,
    )

    monkeypatch.setattr(
        home,
        "render_learning_methods",
        methods,
    )

    monkeypatch.setattr(
        home,
        "render_learning_sequence",
        sequence,
    )

    pages = {
        "graphical": Mock(),
        "simplex": Mock(),
        "graphical_simplex": Mock(),
    }

    home.render_home(pages)

    banner.assert_called_once()

    active_problem.assert_called_once_with(
        problem
    )

    methods.assert_called_once_with(
        problem,
        pages,
        home.DEFAULT_HOME_OPTIONS,
    )

    sequence.assert_called_once()


def test_hidden_home_sections(
    monkeypatch,
    problem,
):

    banner = Mock()

    active_problem = Mock()

    methods = Mock()

    sequence = Mock()

    monkeypatch.setattr(
        home,
        "get_active_problem",
        lambda: problem,
    )

    monkeypatch.setattr(
        home,
        "render_home_banner",
        banner,
    )

    monkeypatch.setattr(
        home,
        "render_active_problem",
        active_problem,
    )

    monkeypatch.setattr(
        home,
        "render_learning_methods",
        methods,
    )

    monkeypatch.setattr(
        home,
        "render_learning_sequence",
        sequence,
    )

    options = home.HomePageOptions(
        show_banner=False,
        show_active_problem=False,
        show_learning_methods=False,
        show_learning_sequence=False,
    )

    home.render_home(
        {},
        options,
    )

    banner.assert_not_called()

    active_problem.assert_not_called()

    methods.assert_not_called()

    sequence.assert_not_called()


# ============================================================
# STREAMLIT INTEGRATION
# ============================================================

TEST_APP = """
import streamlit as st

from components.home import (
    render_home_banner,
    render_active_problem,
    render_learning_sequence,
)

from examples.lp_problems import (
    get_default_problem,
)

from components.simplex_settings import (
    resize_problem,
)

problem = get_default_problem()

dimension = st.number_input(
    "Dimension",
    min_value=2,
    max_value=10,
    value=2,
    key="dimension",
)

problem = resize_problem(
    problem,
    dimension,
)

render_home_banner()

render_active_problem(
    problem
)

render_learning_sequence()
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        TEST_APP,
        default_timeout=30,
    ).run()


def test_home_component_starts(app):

    assert not app.exception


def test_home_component_banner(app):

    assert any(
        "Linear Programming Learning Environment"
        in item.value
        for item in app.markdown
    )


def test_home_component_problem_dimension(app):

    metrics = {
        item.label: item.value
        for item in app.metric
    }

    assert metrics["Decision variables"] == "2"

    assert metrics["Constraints"] == "3"


def test_home_component_dimension_change(app):

    app.number_input(
        key="dimension"
    ).set_value(3).run()

    assert not app.exception

    metrics = {
        item.label: item.value
        for item in app.metric
    }

    assert metrics["Decision variables"] == "3"


def test_home_component_learning_sequence(app):

    content = " ".join(
        item.value
        for item in app.markdown
    )

    for stage in (
        "Understand",
        "Calculate",
        "Connect",
        "Practise",
    ):

        assert stage in content


def test_home_component_version(app):
    from core.project_info import get_application_version

    assert any(item.value == f"Version {get_application_version()}" for item in app.caption)
