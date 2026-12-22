"""The failing-test list (nightly_report.py) and update_test_durations.py.

Pure stdlib: nothing here compiles JAX.
"""

import importlib.util
import json
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nr = _load("nightly_report", ".github/scripts/nightly_report.py")
durations = _load("update_test_durations", "scripts/update_test_durations.py")

CONFIG = "ubuntu-latest-py3.12-x641-shard1of3"
TWIN = "tests/test_pipeline_orbit_cases.py::test_a_twin_is_labels_free"
STEADY = "tests/test_a.py::test_steady"


def _junit(directory, config, cases):
    """cases: [(classname, name, kind, message)], kind in pass/fail/skip."""
    folder = Path(directory) / f"junit-{config}"
    folder.mkdir(parents=True)
    out = []
    for classname, name, kind, message in cases:
        attrs = f'classname="{classname or ""}" name="{name}"' if name else ""
        inner = {
            "pass": "",
            "skip": '<skipped type="pytest.skip" message="s"/>',
            "xfail": f'<skipped type="pytest.xfail" message="{message}"/>',
            "error": f'<error message="{message}">{message}</error>',
            "fail": f'<failure message="{message}">{message}</failure>',
        }[kind]
        out.append(f'<testcase {attrs} time="1">{inner}</testcase>')
    (folder / "junit-evidence.xml").write_text(
        f"<testsuites><testsuite>{''.join(out)}</testsuite></testsuites>"
    )


def test_a_crashed_worker_counts_as_a_failure_of_the_named_test(tmp_path):
    # Under --dist loadgroup xdist names the test with its "@group" suffix.
    crash = (
        "worker 'gw1' crashed while running '"
        + TWIN
        + "@pipeline_orbit_cases'"
    )
    _junit(
        tmp_path,
        CONFIG,
        [
            ("tests.test_a", "test_steady", "pass", ""),
            ("tests.test_a", "test_skipped", "skip", ""),
            ("tests.test_a", "test_known", "xfail", "known issue #1"),
            (None, None, "fail", crash),  # the nameless case xdist writes
        ],
    )
    assert nr.failures(tmp_path) == {CONFIG: [TWIN]}


def test_a_collection_error_is_a_failure_of_the_module(tmp_path):
    _junit(
        tmp_path, CONFIG, [("", "tests.test_x", "error", "collection failure")]
    )
    assert nr.failures(tmp_path) == {CONFIG: ["tests.test_x"]}


@pytest.mark.parametrize("tier, sha", [("nightly", "b"), ("weekly", "a")])
def test_the_last_green_run_is_of_the_same_scheduled_tier(
    monkeypatch, tier, sha
):
    runs = [
        {"headSha": "b", "createdAt": "2026-12-21T03:00:00Z"},  # a Monday
        {"headSha": "a", "createdAt": "2026-12-20T03:00:00Z"},  # a Sunday
    ]
    monkeypatch.setattr(nr, "TIER", nr.TIERS[tier])
    monkeypatch.setattr(nr, "gh", lambda *args: json.dumps(runs))
    assert nr.last_green() == sha


def test_a_nameless_testcase_does_not_crash_the_durations_script(tmp_path):
    report = tmp_path / "junit.xml"
    report.write_text(
        textwrap.dedent(
            """\
            <testsuites><testsuite>
            <testcase classname="tests.test_a" name="test_ok" time="2.5"/>
            <testcase time="300"><failure message="worker crashed"/></testcase>
            <testcase classname="tests.test_a" time="9"/>
            </testsuite></testsuites>
            """
        )
    )
    assert dict(durations.read([report])) == {"tests/test_a.py::test_ok": 2.5}
    assert durations.node_id("tests.test_a", "@group") is None
    assert (
        json.dumps(durations.per_file([report])) == '{"tests/test_a.py": 2.5}'
    )
