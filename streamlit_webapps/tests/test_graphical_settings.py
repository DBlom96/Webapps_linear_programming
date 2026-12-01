
"""
tests/test_graphical_settings.py

Tests for shared graphical display preferences.
"""

import pytest

from components import graphical_settings as settings


@pytest.fixture
def session(monkeypatch):

    state = {}

    monkeypatch.setattr(
        settings.st,
        "session_state",
        state,
    )

    return state


def test_default_preferences(session):

    preferences = (
        settings.get_graphical_preferences()
    )

    assert (
        preferences
        == settings.DEFAULT_GRAPHICAL_PREFERENCES
    )


def test_preferences_stored_in_session(session):

    preferences = (
        settings.get_graphical_preferences()
    )

    assert session[
        settings.PLOT_PREFERENCES_KEY
    ] is preferences


def test_update_single_preference(session):

    preferences = (
        settings.update_graphical_preferences(
            show_future_path=True,
        )
    )

    assert preferences.show_future_path

    assert preferences.show_constraints


def test_update_multiple_preferences(session):

    preferences = (
        settings.update_graphical_preferences(
            show_path=False,
            show_vertices=False,
        )
    )

    assert not preferences.show_path

    assert not preferences.show_vertices


def test_update_preserves_other_preferences(session):

    settings.update_graphical_preferences(
        show_future_path=True,
    )

    preferences = (
        settings.update_graphical_preferences(
            show_path_labels=False,
        )
    )

    assert preferences.show_future_path

    assert not preferences.show_path_labels


def test_default_preferences_unchanged(session):

    settings.update_graphical_preferences(
        show_future_path=True,
    )

    assert not (
        settings.DEFAULT_GRAPHICAL_PREFERENCES
        .show_future_path
    )


def test_reset_preferences(session):

    settings.update_graphical_preferences(
        show_future_path=True,
        show_path=False,
    )

    settings.reset_graphical_preferences()

    assert (
        settings.get_graphical_preferences()
        == settings.DEFAULT_GRAPHICAL_PREFERENCES
    )


def test_invalid_preference_field(session):

    with pytest.raises(TypeError):

        settings.update_graphical_preferences(
            unknown_setting=True,
        )


def test_preferences_are_immutable(session):

    from dataclasses import FrozenInstanceError

    preferences = (
        settings.get_graphical_preferences()
    )

    with pytest.raises(FrozenInstanceError):

        preferences.show_path = False
