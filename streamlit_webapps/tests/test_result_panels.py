
"""
tests/test_result_panels.py

Tests for shared LP solution status panels.
"""

from dataclasses import FrozenInstanceError

from unittest.mock import Mock

import pytest

from streamlit.testing.v1 import AppTest

from core.models import (
    LPSolution,
    SolutionStatus,
)

from components import result_panels as panels


# ============================================================
# STATUS INFORMATION
# ============================================================

@pytest.mark.parametrize(
    "status",
    list(SolutionStatus),
)
def test_all_statuses_have_information(status):

    information = (
        panels.get_solution_status_information(
            status
        )
    )

    assert information.title

    assert information.description

    assert information.guidance

    assert information.css_class

    assert information.icon


@pytest.mark.parametrize(
    "status, message_type",
    [
        (
            SolutionStatus.OPTIMAL,
            "success",
        ),
        (
            SolutionStatus.INFEASIBLE,
            "error",
        ),
        (
            SolutionStatus.UNBOUNDED,
            "warning",
        ),
        (
            SolutionStatus.ITERATION_LIMIT,
            "warning",
        ),
        (
            SolutionStatus.NUMERICAL_ERROR,
            "error",
        ),
    ],
)
def test_status_message_type(
    status,
    message_type,
):

    information = (
        panels.get_solution_status_information(
            status
        )
    )

    assert (
        information.message_type
        == message_type
    )


def test_invalid_status():

    with pytest.raises(ValueError):

        panels.get_solution_status_information(
            "unknown"
        )


def test_status_information_is_immutable():

    information = (
        panels.get_solution_status_information(
            SolutionStatus.OPTIMAL
        )
    )

    with pytest.raises(FrozenInstanceError):

        information.title = "Other status"


# ============================================================
# HTML GENERATION
# ============================================================

@pytest.mark.parametrize(
    "status",
    list(SolutionStatus),
)
def test_status_html(status):

    html = (
        panels.build_solution_status_html(
            status
        )
    )

    information = (
        panels.get_solution_status_information(
            status
        )
    )

    assert "lp-result-panel" in html

    assert information.css_class in html

    assert information.title in html

    assert information.description in html

    assert information.guidance in html

    assert 'role="status"' in html


def test_hidden_guidance():

    options = panels.ResultPanelOptions(
        show_guidance=False,
    )

    html = panels.build_solution_status_html(
        SolutionStatus.OPTIMAL,
        options,
    )

    assert "lp-result-guidance" not in html


def test_optimal_status_style():

    html = panels.build_solution_status_html(
        SolutionStatus.OPTIMAL
    )

    assert "lp-result-success" in html


def test_infeasible_status_style():

    html = panels.build_solution_status_html(
        SolutionStatus.INFEASIBLE
    )

    assert "lp-result-error" in html


def test_unbounded_status_style():

    html = panels.build_solution_status_html(
        SolutionStatus.UNBOUNDED
    )

    assert "lp-result-warning" in html


# ============================================================
# RENDERING
# ============================================================

def test_render_custom_panel(monkeypatch):

    markdown = Mock()

    monkeypatch.setattr(
        panels.st,
        "markdown",
        markdown,
    )

    solution = LPSolution(
        status=SolutionStatus.OPTIMAL,
        values=(2.0, 6.0),
        objective_value=36.0,
    )

    panels.render_solution_status_panel(
        solution
    )

    markdown.assert_called_once_with(
        panels.build_solution_status_html(
            SolutionStatus.OPTIMAL
        ),
        unsafe_allow_html=True,
    )


def test_native_panel_fallback(monkeypatch):

    renderer = Mock()

    monkeypatch.setattr(
        panels,
        "render_message",
        renderer,
    )

    solution = LPSolution(
        status=SolutionStatus.INFEASIBLE,
    )

    options = panels.ResultPanelOptions(
        use_custom_style=False,
    )

    panels.render_solution_status_panel(
        solution,
        options,
    )

    renderer.assert_called_once()

    assert (
        renderer.call_args.kwargs[
            "message_type"
        ]
        == "error"
    )


def test_solver_message_hidden_by_default(
    monkeypatch,
):

    caption = Mock()

    monkeypatch.setattr(
        panels.st,
        "markdown",
        Mock(),
    )

    monkeypatch.setattr(
        panels.st,
        "caption",
        caption,
    )

    solution = LPSolution(
        status=SolutionStatus.OPTIMAL,
        message="Solver message",
    )

    panels.render_solution_status_panel(
        solution
    )

    caption.assert_not_called()


def test_solver_message_can_be_displayed(
    monkeypatch,
):

    caption = Mock()

    monkeypatch.setattr(
        panels.st,
        "markdown",
        Mock(),
    )

    monkeypatch.setattr(
        panels.st,
        "caption",
        caption,
    )

    solution = LPSolution(
        status=SolutionStatus.OPTIMAL,
        message="Solver message",
    )

    options = panels.ResultPanelOptions(
        show_solver_message=True,
    )

    panels.render_solution_status_panel(
        solution,
        options,
    )

    caption.assert_called_once_with(
        "Solver message"
    )


# ============================================================
# STREAMLIT INTEGRATION
# ============================================================

TEST_APP = """
import streamlit as st

from core.models import (
    LPSolution,
    SolutionStatus,
)

from components.result_panels import (
    render_solution_status_panel,
    ResultPanelOptions,
)

status = st.selectbox(
    "Solution status",
    options=[
        status.value
        for status in SolutionStatus
    ],
    key="status",
)

show_guidance = st.checkbox(
    "Show guidance",
    value=True,
    key="guidance",
)

solution = LPSolution(
    status=SolutionStatus(status),
)

render_solution_status_panel(
    solution,
    ResultPanelOptions(
        show_guidance=show_guidance,
    ),
)
"""


@pytest.fixture
def app():

    return AppTest.from_string(
        TEST_APP,
        default_timeout=30,
    ).run()


def test_component_starts(app):

    assert not app.exception


@pytest.mark.parametrize(
    "status",
    list(SolutionStatus),
)
def test_component_status_change(
    app,
    status,
):

    app.selectbox(
        key="status"
    ).select(
        status.value
    ).run()

    assert not app.exception

    information = (
        panels.get_solution_status_information(
            status
        )
    )

    assert any(
        information.title in item.value
        for item in app.markdown
    )


def test_component_hidden_guidance(app):

    app.checkbox(
        key="guidance"
    ).uncheck().run()

    assert not app.exception

    assert not any(
        "lp-result-guidance" in item.value
        for item in app.markdown
    )
