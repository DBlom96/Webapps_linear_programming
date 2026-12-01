"""Read source-tree project metadata without third-party dependencies."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

PROJECT_FILE = Path(__file__).resolve().parents[1] / "pyproject.toml"


@dataclass(frozen=True)
class ProjectInfo:
    """Immutable project metadata."""

    name: str
    version: str
    description: str
    requires_python: str


def get_project_info(path: Path = PROJECT_FILE) -> ProjectInfo:
    """Read metadata, rejecting missing or empty required fields."""
    with path.open("rb") as source:
        project = tomllib.load(source).get("project")
    if not isinstance(project, dict):
        raise ValueError("Missing [project] metadata")
    fields = ("name", "version", "description", "requires-python")
    values = []
    for field in fields:
        value = project.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid project metadata: {field}")
        values.append(value.strip())
    return ProjectInfo(*values)


def get_application_version() -> str:
    """Return the version from the central project configuration."""
    return get_project_info().version
