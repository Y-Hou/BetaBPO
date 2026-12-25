"""Keep default data, model and run directories inside each test's temporary directory."""

import pytest


@pytest.fixture(autouse=True)
def isolated_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("BETABPO_WORKSPACE", str(tmp_path))
    return tmp_path
