"""Regression tests for the public deployment configuration."""

from pathlib import Path
import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / ".streamlit" / "config.toml"


def test_streamlit_config_is_valid_toml():
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    assert isinstance(config, dict)


def test_public_deployment_hides_internal_error_details():
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    assert config["client"]["showErrorDetails"] == "none"


def test_server_runs_headlessly():
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    assert config["server"]["headless"] is True


def test_usage_statistics_remain_disabled():
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    assert config["browser"]["gatherUsageStats"] is False


def test_existing_visual_theme_is_preserved():
    with CONFIG_PATH.open("rb") as config_file:
        config = tomllib.load(config_file)

    assert config["theme"]["primaryColor"] == "#2563EB"
    assert config["theme"]["backgroundColor"] == "#F8FAFC"
    assert config["theme"]["secondaryBackgroundColor"] == "#E8EFF8"
