#!/usr/bin/env python3
"""Refresh the test timings CI uses to shard the suite and police its budget.

Reads one or more JUnit reports from CI (the ``virgil-evidence-*`` artifacts
of a run on main, or the nightly's ``junit-*`` artifacts) and writes

- ``tests/test_durations.json``: seconds per test file, the largest over the
  reports given, without the ``acceptance`` tests (the gate and main tiers do
  not run them). ``--shard K/N`` (tests/conftest.py) packs whole files into
  shards with these, so module-scoped fixtures run once per job.
- ``tests/test_durations_full.json``: the same with the ``acceptance`` tests,
  which the full and nightly tiers pack by (``VIRGIL_FULL_DURATIONS=1``).
- with ``--over-budget SECONDS``, ``tests/over_budget.txt``: the tests that
  are not marked integration and took longer than SECONDS in any report, and their
  files. JUnit times include setup, so each such test is exempt from the
  budget on its call and its file on setup (module fixtures), until they
  are shrunk or marked integration; the list should only ever get shorter.

    gh run download RUN_ID -R benjaminpope/virgil -D /tmp/junit
    python scripts/update_test_durations.py /tmp/junit/*/*.xml

``--profile-table test-profile-*.jsonl`` instead prints the per-test compile
and memory tables that tests.yml adds to the run summary.

Only the standard library is used.
"""

import argparse
import ast
import collections
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DURATIONS = ROOT / "tests" / "test_durations.json"
DURATIONS_FULL = ROOT / "tests" / "test_durations_full.json"
OVER_BUDGET = ROOT / "tests" / "over_budget.txt"


def node_id(classname, name):
    """The pytest node id of a JUnit test case (xdist group suffix dropped), or
    None for a case with no test name (a killed worker's)."""
    parts = (classname or "").split(".")
    name = re.sub(r"@[^\]]*$", "", name or "")
    # tests.test_x.TestClass -> tests/test_x.py::TestClass
    module = next(
        (i for i, p in enumerate(parts) if p.startswith("test_")), None
    )
    if module is None or not name:
        return None
    path = "/".join(parts[: module + 1]) + ".py"
    return "::".join([path, *parts[module + 1 :], name])


def read(reports):
    tests = collections.defaultdict(float)
    for report in reports:
        for case in ET.parse(report).getroot().iter("testcase"):
            skipped = case.find("skipped")
            # An xfail ran (its time counts); any other skip did not.
            if skipped is not None and skipped.get("type") != "pytest.xfail":
                continue
            nid = node_id(case.get("classname"), case.get("name"))
            if nid is None:  # the nameless case of a killed grouped test
                continue
            tests[nid] = max(tests[nid], float(case.get("time", 0)))
    return tests


def per_file(reports, skip=frozenset()):
    """Seconds per file; ``skip`` holds ``(path, function name)`` pairs.

    A file whose tests are all skipped still gets an entry (0.0).
    """
    files = collections.Counter()
    for report in reports:
        one = collections.Counter()
        for nid, seconds in read([report]).items():
            path = nid.split("::")[0]
            name = re.sub(r"\[.*$", "", nid.split("::")[-1])
            one[path] += 0.0 if (path, name) in skip else seconds
        for path, seconds in one.items():
            files[path] = max(files[path], seconds)
    return files


def marked(marker):
    """``(path, function name)`` of the tests carrying ``@pytest.mark.<marker>``.

    Read from the source (a decorator on the function or its class, or a
    module ``pytestmark``), not by collecting: a collection run skips every
    module whose optional dependencies are missing (``importorskip``) and
    would lose their tests.
    """

    def names(node):
        for dec in getattr(node, "decorator_list", []):
            for part in ast.walk(dec):
                if isinstance(part, ast.Attribute):
                    yield part.attr

    found = set()
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text())
        rel = f"tests/{path.name}"
        module_marks = any(
            isinstance(n, ast.Assign)
            and any(getattr(t, "id", "") == "pytestmark" for t in n.targets)
            and any(
                isinstance(a, ast.Attribute) and a.attr == marker
                for a in ast.walk(n.value)
            )
            for n in tree.body
        )

        def visit(body, inherited):
            for node in body:
                here = inherited or marker in names(node)
                if isinstance(node, ast.ClassDef):
                    visit(node.body, here)
                elif isinstance(
                    node, ast.FunctionDef
                ) and node.name.startswith("test"):
                    if here:
                        found.add((rel, node.name))

        visit(tree.body, module_marks)
    return found


def integration_tests():
    """Node ids of the integration tests (a collection run: needs the test extras)."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "-m", "integration"]
        + ["--collect-only", "-q", "-p", "no:cacheprovider", "-W", "ignore"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    ).stdout
    return {line for line in out.splitlines() if "::" in line}


def profile_table(files, top=50):
    """Markdown tables of the tests that compile longest and use most memory.

    ``files`` are the ``test-profile-<pid>.jsonl`` files that
    ``tests/_compiles.py::TestProfiler`` writes (``VIRGIL_TEST_PROFILE=1``).
    A test seen twice (a rerun) keeps its larger figures; a truncated line (a
    killed worker's last write) is skipped.
    """
    numeric = (
        "wall_s",
        "compile_s",
        "compiles",
        "trace_s",
        "cache_s",
        "cached",
        "peak_mb",
        "rise_mb",
    )
    rows = {}
    for path in files:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                r["test"] = re.sub(r"@[^\]]*$", "", r["test"])
                r = {"test": r["test"], **{k: r.get(k, 0) for k in numeric}}
            except (ValueError, KeyError):
                print(f"{path}: skipped a malformed line", file=sys.stderr)
                continue
            old = rows.setdefault(r["test"], r)
            for k in numeric:
                old[k] = max(old[k], r[k])
    if not rows:
        return "No test profile records.\n"
    total = sum(r["compile_s"] for r in rows.values())
    wall = sum(r["wall_s"] for r in rows.values())
    out = [
        f"### Test profile: {len(rows)} tests, {wall:.0f} s in tests, "
        f"{total:.0f} s of it XLA compile\n"
    ]
    for title, key, cols in (
        (
            f"Top {top} by compile seconds (persistent-cache hits excluded)",
            ("compile_s",),
            ("compile_s", "compiles", "cache_s", "trace_s", "wall_s"),
        ),
        (
            f"Top {top} by peak memory (whole worker process RSS, MB)",
            ("peak_mb", "rise_mb"),
            ("peak_mb", "rise_mb", "compile_s", "wall_s"),
        ),
        (
            f"Top {top} by rise in the worker's high-water mark (MB)",
            ("rise_mb", "peak_mb"),
            ("rise_mb", "peak_mb", "compile_s", "wall_s"),
        ),
    ):
        out.append(f"**{title}**\n")
        out.append("| test | " + " | ".join(cols) + " |")
        out.append("|---|" + "---:|" * len(cols))
        ranked = sorted(rows.values(), key=lambda r: [-r[k] for k in key])
        for r in ranked[:top]:
            cells = " | ".join(f"{r[c]:g}" for c in cols)
            name = r["test"].replace("|", "\\|")
            out.append(f"| `{name}` | {cells} |")
        out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", nargs="*", type=Path)
    parser.add_argument("--over-budget", type=float, metavar="SECONDS")
    parser.add_argument(
        "--profile-table",
        nargs="+",
        type=Path,
        metavar="JSONL",
        help="print the top-50 compile and memory tables (markdown) from "
        "test-profile-*.jsonl files and exit (tests.yml run summary)",
    )
    args = parser.parse_args()
    if args.profile_table:
        print(profile_table(args.profile_table))
        return
    if not args.reports:
        parser.error("give JUnit reports, or --profile-table")

    for path, files in (
        (DURATIONS, per_file(args.reports, marked("acceptance"))),
        (DURATIONS_FULL, per_file(args.reports)),
    ):
        path.write_text(
            json.dumps(
                {k: round(v, 1) for k, v in sorted(files.items())}, indent=1
            )
            + "\n"
        )
        print(f"{len(files)} files -> {path.relative_to(ROOT)}")

    if args.over_budget is not None:
        integration = integration_tests()
        over = sorted(
            nid
            for nid, seconds in read(args.reports).items()
            if seconds > args.over_budget and nid not in integration
        )
        header = (
            "# Tests over the per-test budget (tests/conftest.py), exempt "
            "until they are\n# shrunk or marked integration. Remove lines; never "
            "add them. Written by\n# scripts/update_test_durations.py "
            f"--over-budget {args.over_budget:g}.\n"
        )
        files = sorted({nid.split("::")[0] for nid in over})
        OVER_BUDGET.write_text(
            header
            + "".join(n + "\n" for n in over)
            + "# Files whose setup (module fixtures) is exempt.\n"
            + "".join(f + "\n" for f in files)
        )
        print(f"{len(over)} tests -> {OVER_BUDGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
