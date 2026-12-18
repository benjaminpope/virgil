"""The nightly failure ledger (nightly_report.py) and update_test_durations.py.

Pure stdlib: nothing here compiles JAX.
"""

import importlib.util
import json
import textwrap
from types import SimpleNamespace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


nr = _load("nightly_report", ".github/scripts/nightly_report.py")
durations = _load("update_test_durations", "scripts/update_test_durations.py")

CONFIG = "ubuntu-latest-py3.12-x641-shard1of3"
BASE = "ubuntu-latest-py3.12-x641"
TWIN = "tests/test_pipeline_orbit_cases.py::test_a_twin_is_labels_free"
STEADY = "tests/test_a.py::test_steady"
BROKEN = "tests/test_a.py::test_broken_since_night_30"
PIN = "tests/test_a.py::test_pin"


def _night(n):
    """Date and 40-hex sha of night ``n`` (1 = oldest)."""
    return (
        f"2026-11-{n:02d}" if n <= 30 else f"2026-12-{n - 30:02d}",
        f"{n:040x}",
    )


# The twin test failed on these nights of 36 (12 of them); test_broken has
# failed on every night from the 31st; test_steady never.
TWIN_FAILS = {3, 5, 8, 11, 14, 17, 20, 23, 26, 29, 33, 36}


def _fed_ledger():
    ledger = {}
    for n in range(1, 37):
        date, sha = _night(n)
        res = {STEADY: "p", TWIN: "f" if n in TWIN_FAILS else "p"}
        res[BROKEN] = "f" if n > 30 else "p"
        nr.update_ledger(ledger, date, sha, {CONFIG: res})
    return ledger


def test_the_ledger_counts_failures_over_the_last_30_nights():
    rec = _fed_ledger()["tests"][f"{CONFIG}::{TWIN}"]
    # Nights 7-36 hold failures on 8, 11, 14, 17, 20, 23, 26, 29, 33, 36: 10.
    assert nr.rate(rec) == (10, 30)
    assert len(TWIN_FAILS) == 12  # the full history has 12 in 36
    assert rec["last_pass"] == [*_night(35)]
    assert rec["first_failure"] == [*_night(36), _night(35)[1]]


def test_a_test_failing_since_a_commit_names_the_range():
    rec = _fed_ledger()["tests"][f"{CONFIG}::{BROKEN}"]
    assert nr.rate(rec) == (6, 30)
    assert rec["last_pass"] == [*_night(30)]
    assert rec["first_failure"] == [*_night(31), _night(30)[1]]


def test_a_test_that_never_failed_has_a_clean_record():
    rec = _fed_ledger()["tests"][f"{CONFIG}::{STEADY}"]
    assert nr.rate(rec) == (0, 30) and rec["first_failure"] is None


def test_a_rerun_on_one_date_replaces_that_night():
    ledger = {}
    for res in ("f", "p"):
        nr.update_ledger(
            ledger, "2026-12-01", "a" * 40, {CONFIG: {STEADY: res}}
        )
    assert ledger["tests"][f"{CONFIG}::{STEADY}"]["history"] == [
        ["2026-12-01", "p"]
    ]


def test_the_issue_lists_new_failures_before_known_ones():
    ledger = _fed_ledger()
    tonight = {CONFIG: {STEADY: "p", TWIN: "x", BROKEN: "f"}}
    known = [(TWIN, ["*"], 788)]
    lines = nr.ledger_lines(ledger, "o/r", tonight, known, {})
    text = "\n".join(lines)
    assert text.index("New failures") < text.index("Known issues")
    new, old = text.split("**Known issues**")
    assert BROKEN in new and TWIN not in new
    assert TWIN in old and "(known: #788)" in old
    assert "6/30 nights failed" in new and "last pass 2026-11-30" in new
    assert f"compare/{_night(30)[1][:12]}...{_night(31)[1][:12]}" in new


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
            (None, None, "fail", crash),  # the nameless case xdist writes
        ],
    )
    results, crashes = nr.read_results(tmp_path)
    assert results == {BASE: {STEADY: "p", TWIN: "f"}}
    assert crashes == {CONFIG: [TWIN]}


def test_a_registry_xfail_is_a_failed_night_and_an_inline_pin_a_pass(tmp_path):
    _junit(
        tmp_path,
        CONFIG,
        [
            ("tests.test_a", "test_steady", "pass", ""),
            (
                "tests.test_pipeline_orbit_cases",
                "test_a_twin_is_labels_free",
                "xfail",
                "known issue #788: blind-grid pool",
            ),
            (
                "tests.test_a",
                "test_pin",
                "xfail",
                "a strict pin, not a registry entry",
            ),
        ],
    )
    results, _ = nr.read_results(tmp_path)
    assert results == {BASE: {STEADY: "p", TWIN: "x", PIN: "p"}}


def test_an_unexpected_failure_of_a_registered_test_is_new():
    ledger = _fed_ledger()
    known = [(TWIN, ["*"], 788)]
    text = "\n".join(
        nr.ledger_lines(ledger, "o/r", {CONFIG: {TWIN: "f"}}, known, {})
    )
    assert "New failures" in text and "Known issues" not in text


def test_a_dropped_macos_shard_after_one_crash_keeps_its_baseline():
    ledger, mac = {}, "macos-latest-py3.11-x640"
    ids = [f"tests/test_a.py::test_{i}" for i in range(6)]
    nr.update_ledger(
        ledger, "2026-12-01", "a" * 40, {mac: dict.fromkeys(ids, "p")}
    )
    cut = {mac: {ids[0]: "f"}}
    first = nr.update_ledger(
        ledger,
        "2026-12-02",
        "b" * 40,
        cut,
        nr.aborted({f"{mac}-shard1of4": [ids[0]]}),
    )
    again = nr.update_ledger(
        ledger,
        "2026-12-03",
        "c" * 40,
        cut,
        nr.aborted({f"{mac}-shard1of4": [ids[0]]}),
    )
    assert first == again == {mac: ids[1:]}  # the baseline is not shrunk


def test_a_collection_error_is_a_failure_of_the_module(tmp_path):
    _junit(
        tmp_path, CONFIG, [("", "tests.test_x", "error", "collection failure")]
    )
    results, _ = nr.read_results(tmp_path)
    assert results == {BASE: {"tests.test_x": "f"}}


def test_the_ledger_is_fetched_by_artifact_name_whatever_the_event(
    monkeypatch, tmp_path
):
    calls = []

    def fake_gh(*args):
        calls.append(args)
        if args[0] == "api":
            return json.dumps(
                {
                    "artifacts": [
                        {
                            "expired": True,
                            "workflow_run": {"id": 1, "head_branch": "main"},
                        },
                        {
                            "expired": False,
                            "workflow_run": {
                                "id": 3,
                                "head_branch": "feature",
                            },
                        },
                        {
                            "expired": False,
                            "workflow_run": {"id": 2, "head_branch": "main"},
                        },
                    ]
                }
            )
        (tmp_path / "ledger.json").write_text('{"tests": {}}')
        return ""

    monkeypatch.setattr(nr, "gh", fake_gh)
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(
        nr.tempfile, "TemporaryDirectory", lambda: _Dir(tmp_path)
    )
    assert nr.fetch_ledger() == {"tests": {}}
    assert "name=nightly-ledger" in calls[0][1] and calls[1][2] == "2"


class _Dir:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        return str(self.path)

    def __exit__(self, *exc):
        return False


def test_the_registry_applies_to_a_loadgroup_node_id():
    conftest = _load("virgil_tests_conftest", "tests/conftest.py")
    marks = []
    item = SimpleNamespace(
        nodeid=TWIN + "@pipeline_orbit_cases", add_marker=marks.append
    )
    conftest._apply_known_issues([item])
    assert [m.name for m in marks] == ["xfail"] and marks[0].kwargs[
        "strict"
    ] is False


def test_tests_that_never_ran_after_a_second_killed_worker_are_reported(
    tmp_path,
):
    ledger = {}
    ids = [f"tests/test_a.py::test_{i}" for i in range(5)]
    nr.update_ledger(
        ledger, "2026-12-01", "a" * 40, {BASE: dict.fromkeys(ids, "p")}
    )
    tonight = {BASE: {ids[0]: "f", ids[1]: "f", ids[2]: "p"}}
    never = nr.update_ledger(
        ledger,
        "2026-12-02",
        "b" * 40,
        tonight,
        nr.aborted({CONFIG: [ids[0], ids[1]]}),
    )
    assert never == {BASE: ids[3:]}
    one = nr.update_ledger(
        ledger,
        "2026-12-03",
        "c" * 40,
        {BASE: {ids[0]: "p"}},
        nr.aborted({CONFIG: [ids[0]]}),
    )
    assert one == {}  # a single crash is a restart, not a dropped shard


def test_a_file_moving_between_shards_keeps_its_history_and_is_not_lost():
    """Full tiers repack shards by timings: the key has no shard."""
    ledger = {}
    for night, shard in ((1, "shard1of3"), (2, "shard2of3")):
        out = {STEADY: "p", f"tests/test_{shard}.py::test_x": "p"}
        base = nr.base_config(f"ubuntu-latest-py3.12-x641-{shard}")
        nr.update_ledger(ledger, f"2026-12-0{night}", "a" * 40, {base: out})
    # tonight STEADY's file moved to shard 3, and both other files are gone
    # from the shards it ran in; nothing crashed.
    never = nr.update_ledger(
        ledger, "2026-12-03", "b" * 40, {BASE: {STEADY: "p"}}
    )
    assert never == {}
    assert len(ledger["tests"][f"{BASE}::{STEADY}"]["history"]) == 3


def test_two_shards_with_one_crash_each_are_not_an_aborted_run(tmp_path):
    crashes = {f"{BASE}-shard1of3": ["a"], f"{BASE}-shard2of3": ["b"]}
    assert nr.aborted(crashes) == set()
    crashes[f"{BASE}-shard2of3"].append("c")
    assert nr.aborted(crashes) == {BASE}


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
