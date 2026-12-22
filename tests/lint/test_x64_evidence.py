"""The float64 evidence (.github/scripts/join_junit.py, tests.yml).

Pure stdlib: nothing here compiles JAX.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github" / "scripts"
spec = importlib.util.spec_from_file_location(
    "ci_matrix", SCRIPTS / "ci_matrix.py"
)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)

FULL = ci.choose("workflow_dispatch")
X64 = [j["id"] for j in FULL["include"] if j["x64"] == "1"]


def _junit_tree(tmp_path):
    for leg in FULL["include"]:
        d = tmp_path / f"junit-{leg['id']}"
        d.mkdir()
        suite = f'<testsuite name="{leg["id"]}" tests="4"/>'
        (d / "junit-evidence.xml").write_text(suite)


def _join(tmp_path, matrix):
    out = tmp_path / "out.xml"
    script = str(SCRIPTS / "join_junit.py")
    run = subprocess.run(
        [sys.executable, script, str(tmp_path), str(out)],
        env={**os.environ, "MATRIX": matrix},
        capture_output=True,
        text=True,
    )
    return run, out


def test_the_evidence_joins_every_float64_leg_and_no_other(tmp_path):
    _junit_tree(tmp_path)
    run, out = _join(tmp_path, json.dumps(FULL))
    assert run.returncode == 0, run.stderr
    assert [s.get("name") for s in ET.parse(out).getroot()] == X64


@pytest.mark.parametrize(
    "report",
    [
        None,
        '<testsuite tests="3" skipped="3"/>',
        "<testsuites/>",
        # A collection error, or a shard cut short after a crash.
        '<testsuite tests="1" errors="1"/>',
        '<testsuite tests="4" failures="1"/>',
    ],
)
def test_the_evidence_fails_on_an_incomplete_float64_leg(tmp_path, report):
    _junit_tree(tmp_path)
    path = tmp_path / f"junit-{X64[-1]}" / "junit-evidence.xml"
    path.unlink() if report is None else path.write_text(report)
    run, out = _join(tmp_path, json.dumps(FULL))
    assert run.returncode == 1 and X64[-1] in run.stderr
    assert not out.exists()


@pytest.mark.parametrize("matrix", ["", '{"include": []}'])
def test_the_evidence_fails_without_a_matrix(tmp_path, matrix):
    _junit_tree(tmp_path)
    run, out = _join(tmp_path, matrix)
    assert run.returncode != 0 and not out.exists()


def test_the_evidence_job_gets_the_matrix_and_keeps_its_name():
    tests = (ROOT / ".github/workflows/tests.yml").read_text()
    after = tests.split("\n  x64-evidence:\n")[1]
    job = "\n" + re.split(r"\n  [\w-]+:\n", after)[0]
    assert "\n    needs: [matrix, build]\n" in job
    assert "MATRIX: ${{ needs.matrix.outputs.matrix }}" in job
    assert 'pattern: "junit-*"' in job
    # virgil-validation downloads it by this name.
    assert "name: virgil-evidence-ubuntu-latest-py3.12-x641," in job
