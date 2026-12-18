"""Shared fixtures for the SuperKart API and Streamlit app tests."""

import json
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_features() -> dict:
    """The example record shipped with the project (sample_api_request.json)."""
    with open(PROJECT_DIR / "sample_api_request.json", encoding="utf-8") as handle:
        return json.load(handle)["features"]


@pytest.fixture(scope="session")
def input_schema() -> dict:
    with open(PROJECT_DIR / "input_schema.json", encoding="utf-8") as handle:
        return json.load(handle)
