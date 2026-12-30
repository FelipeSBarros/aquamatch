"""The version recorded in scenes_index.csv is the one that ran."""

from __future__ import annotations

import json
import subprocess
import tomllib
from pathlib import Path
from unittest.mock import patch

import aquamatch
from aquamatch.acolite_spec import _aquamatch_version

REPO = Path(aquamatch.__file__).resolve().parents[1]


def _git_repo(path: Path) -> str:
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@t", *args],
            capture_output=True, text=True, check=True,
        ).stdout.strip()

    path.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "x")
    return git("rev-parse", "HEAD")


def _version_from(package_dir: Path, distribution=None) -> str:
    package_dir.mkdir(parents=True, exist_ok=True)
    with patch("aquamatch.acolite_spec.__file__", str(package_dir / "acolite_spec.py")):
        with patch("importlib.metadata.distribution", side_effect=distribution):
            return _aquamatch_version()


class _Dist:
    def __init__(self, root, direct_url):
        self.root, self.direct_url = root, direct_url

    def locate_file(self, name):
        return Path(self.root) / name

    def read_text(self, name):
        assert name == "direct_url.json"
        return self.direct_url


def test_version_matches_pyproject():
    data = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert aquamatch.__version__ == data["tool"]["poetry"]["version"]


def test_stale_install_metadata_is_ignored(tmp_path):
    with patch("importlib.metadata.version", return_value="0.1.7"):
        assert _aquamatch_version().startswith(aquamatch.__version__)


def test_commit_of_the_aquamatch_repository(tmp_path):
    commit = _git_repo(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[tool.poetry]\nname = "aquamatch"\n')
    assert _version_from(tmp_path / "aquamatch") == (
        f"{aquamatch.__version__}+{commit[:7]}"
    )


def test_commit_of_another_repository_is_not_used(tmp_path):
    _git_repo(tmp_path)
    site = tmp_path / ".venv/lib/python3.13/site-packages"
    dist = _Dist(site, None)
    v = _version_from(site / "aquamatch", lambda name: dist)
    assert v == aquamatch.__version__


def test_other_repository_with_the_package_at_its_root(tmp_path):
    _git_repo(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "thesis"\n')
    dist = _Dist(tmp_path, None)
    v = _version_from(tmp_path / "aquamatch", lambda name: dist)
    assert v == aquamatch.__version__


def test_commit_of_an_install_from_git(tmp_path):
    direct_url = json.dumps(
        {"url": "https://x", "vcs_info": {"vcs": "git", "commit_id": "c2df38e" + "0" * 33}}
    )
    dist = _Dist(tmp_path, direct_url)
    v = _version_from(tmp_path / "aquamatch", lambda name: dist)
    assert v == f"{aquamatch.__version__}+c2df38e"


def test_metadata_of_another_installation_is_not_used(tmp_path):
    direct_url = json.dumps({"vcs_info": {"commit_id": "c2df38e" + "0" * 33}})
    dist = _Dist(tmp_path / "elsewhere", direct_url)
    v = _version_from(tmp_path / "aquamatch", lambda name: dist)
    assert v == aquamatch.__version__
