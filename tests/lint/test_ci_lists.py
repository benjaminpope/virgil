"""Three hand-kept lists in CI settings; a stale one skips tests silently."""

import importlib.util
import re
import tomllib
from pathlib import Path

from tests.conftest import DTYPE_INDEPENDENT

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "ci_matrix", ROOT / ".github" / "scripts" / "ci_matrix.py"
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def test_no_file_skipped_in_float64_carries_evidence():
    for name in DTYPE_INDEPENDENT:
        assert "validates(" not in (ROOT / "tests" / name).read_text(), name


def test_the_census_paths_exist():
    # A renamed file would stop a pull request running the census tests.
    assert [p for p in ci.CENSUS_PATHS if not (ROOT / p).is_file()] == []


def test_ci_covers_the_supported_pythons():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    named = re.findall(r"Python :: (3\.\d+)\b", str(project["classifiers"]))
    assert project["requires-python"] == f">={ci.OLDEST_PYTHON}"
    assert (min(named), max(named)) == (ci.OLDEST_PYTHON, ci.NEWEST_PYTHON)
