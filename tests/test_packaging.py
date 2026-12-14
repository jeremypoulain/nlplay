"""The fallback version in nlplay/__init__.py and project.version in pyproject.toml are two copies
of the same value (the installed metadata is derived from pyproject at build time); this test keeps
them from drifting apart at a version bump. In an installed-wheel run the pyproject.toml next to the
tests is the one the wheel was built from, so the comparison still holds."""
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 has no tomllib
    tomllib = None

import nlplay


def test_fallback_version_matches_pyproject():
    if tomllib is None:
        pytest.skip("tomllib needs Python 3.11+")
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject.is_file():
        pytest.skip("pyproject.toml not present (installed-wheel run outside a checkout)")
    version = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert nlplay._FALLBACK_VERSION == version
    assert nlplay.__version__ == version
