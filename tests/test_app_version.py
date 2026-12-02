"""The web app must report the package version (no hardcoded copies)."""

from monarchagents import __version__
from monarchagents.web import create_app


def test_app_version_matches_package(tmp_path):
    app = create_app(db_path=tmp_path / "monarch.sqlite")
    assert app.version == __version__
