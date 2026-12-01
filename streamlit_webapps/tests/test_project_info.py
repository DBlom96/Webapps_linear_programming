"""Tests for source-tree project metadata."""

import tomllib
from dataclasses import FrozenInstanceError

import pytest

from core.project_info import PROJECT_FILE, get_project_info, get_application_version


def test_actual_metadata():
    with PROJECT_FILE.open('rb') as source:
        expected = tomllib.load(source)['project']
    info = get_project_info()
    assert info.version == expected['version'] == get_application_version()
    assert info.name == expected['name']
    assert info.description == expected['description']
    assert info.requires_python == expected['requires-python']


def test_independent_of_working_directory(tmp_path, monkeypatch):
    expected = get_project_info()
    monkeypatch.chdir(tmp_path)
    assert get_project_info() == expected


def test_metadata_immutable():
    with pytest.raises(FrozenInstanceError):
        get_project_info().version = '9.0.0'


@pytest.mark.parametrize('field', ['name', 'version', 'description', 'requires-python'])
@pytest.mark.parametrize('invalid', [None, '" "', '123'])
def test_invalid_field(tmp_path, field, invalid):
    values = dict.fromkeys(['name', 'version', 'description', 'requires-python'], '"valid"')
    values[field] = invalid
    path = tmp_path / 'pyproject.toml'
    path.write_text('[project]\n' + '\n'.join(f'{k} = {v}' for k, v in values.items() if v is not None))
    with pytest.raises(ValueError, match=field):
        get_project_info(path)


def test_missing_project(tmp_path):
    path = tmp_path / 'pyproject.toml'
    path.write_text('[tool]\n')
    with pytest.raises(ValueError, match='project'):
        get_project_info(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_project_info(tmp_path / 'missing.toml')


def test_invalid_toml(tmp_path):
    path = tmp_path / 'pyproject.toml'
    path.write_text('[project')
    with pytest.raises(tomllib.TOMLDecodeError):
        get_project_info(path)
