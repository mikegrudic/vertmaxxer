import pytest

from vertmaxxer import core


@pytest.fixture(autouse=True)
def no_user_gap_tables(monkeypatch, tmp_path):
    """Tests never see the GAP tables of whoever runs them."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(core, "USER_GAP_DIR", tmp_path / "config" / "vertmaxxer")
