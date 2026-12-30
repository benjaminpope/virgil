"""Hand-kept lists in CI settings; a stale one goes unnoticed."""

import importlib.util
import re
import tomllib
from pathlib import Path

from tests.conftest import DTYPE_INDEPENDENT, FORCES_FLOAT64

ROOT = Path(__file__).resolve().parents[2]


def _load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ci = _load(".github/scripts/ci_matrix.py")


def test_no_file_skipped_in_float64_carries_evidence():
    for name in DTYPE_INDEPENDENT:
        assert "validates(" not in (ROOT / "tests" / name).read_text(), name


def test_no_file_is_skipped_in_both_precisions():
    assert set(DTYPE_INDEPENDENT).isdisjoint(FORCES_FLOAT64)


def test_files_skipped_in_float32_force_float64():
    fixture = re.compile(
        r"@pytest\.fixture\([^)]*autouse=True[^)]*\)\ndef \w+\(\):\n"
        r"    with jax\.enable_x64\(True\):\n        yield\n"
    )
    for name in FORCES_FLOAT64:
        text = (ROOT / "tests" / name).read_text()
        assert fixture.search(text), name
        assert "validates(" not in text, name


def test_the_census_paths_exist():
    # A renamed file would stop a pull request running the census tests.
    assert [p for p in ci.CENSUS_PATHS if not (ROOT / p).is_file()] == []


def test_ci_covers_the_supported_pythons():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    named = re.findall(r"Python :: (3\.\d+)\b", str(project["classifiers"]))
    assert project["requires-python"] == f">={ci.OLDEST_PYTHON}"
    assert (min(named), max(named)) == (ci.OLDEST_PYTHON, ci.NEWEST_PYTHON)


def test_the_release_check_wants_the_carbon_sources_that_exist():
    check = _load(".github/scripts/release_check.py")
    carbon = _load("scripts/dev_carbon.py")
    assert check.CARBON_SOURCES == set(carbon.SOURCES)


def test_the_floor_jobs_run_every_float32_file():
    # They have no float64 counterpart.
    jobs = ci.choose("pull_request", pyproject=True)["include"]
    floors = [j for j in jobs if j.get("lowest")]
    assert floors and not any(j["skip_forced_x64"] for j in floors)
