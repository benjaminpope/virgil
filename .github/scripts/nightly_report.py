"""Open, update or close the one failure issue of a tests.yml tier.

    RESULT=failure RUN_URL=... python3 .github/scripts/nightly_report.py DIR

DIR holds the run's JUnit reports (one ``junit-*`` artifact per job).
On failure, the failing test ids, the run and the commits since the last
green run go into the open issue labelled ``nightly-failure``, or a new
one. On success, an open issue is closed. Either way the nightly then
deletes the JAX caches of earlier weeks, keeping the store under GitHub's
10 GB. Uses the ``gh`` CLI and the standard library only.

``REPORT=main`` reports a push to main instead (label ``red-main``, the
last green push, no cache cleaning, no ledger).

The nightly also keeps a failure ledger (``nightly-ledger`` artifact, 90 days):
per test and configuration (shards merged) the last pass, the first failure since it (so a
commit range) and the outcome of each of the last 30 nights. The issue lists
new failures first and the ones in ``tests/known_issues.toml`` apart. A test
whose worker crashed counts as failed; when a job loses the rest of its shard
to crashes, the tests that configuration ran last night but not tonight
"never ran".
"""

import fnmatch
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

TIERS = {
    "nightly": {
        "label": "nightly-failure",
        "event": "schedule",
        "name": "Nightly",
        "title": "Nightly CI is failing",
        "description": "The nightly CI run is failing",
    },
    "main": {
        "label": "red-main",
        "event": "push",
        "name": "Main",
        "title": "main is red",
        "description": "Tests on main are failing",
    },
}
TIER = TIERS[os.environ.get("REPORT", "nightly")]
LABEL = TIER["label"]


def gh(*args):
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


WINDOW = 30  # nights in the failure rate
CRASH = re.compile(r"worker '(gw\d+)' crashed while running '([^']+)'")


def node_id(classname, name):
    """The pytest node id of a JUnit test case (xdist group suffix dropped)."""
    parts = (classname or "").split(".")
    name = re.sub(r"@[^\]]*$", "", name or "")
    module = next(
        (i for i, p in enumerate(parts) if p.startswith("test_")), None
    )
    if module is None or not name:
        return None
    path = "/".join(parts[: module + 1]) + ".py"
    return "::".join([path, *parts[module + 1 :], name])


def base_config(job):
    """A job id without its shard: full tiers repack shards by timings, so a
    test's history must not depend on which shard it ran in."""
    return re.sub(r"-shard\d+of\d+$", "", job)


def aborted(crashes):
    """Configs where some job lost the rest of its shard to crashed workers.

    ``crashes`` is ``{job: [crashed ids]}``. xdist drops the rest of a shard
    at its cap: 1 crash on macOS (``--max-worker-restart 0``), 2 on Linux.
    """
    return {
        base_config(job)
        for job, ids in crashes.items()
        if len(ids) >= (1 if job.startswith("macos-") else 2)
    }


def read_results(directory):
    """``({config: {test id: "p" | "f" | "x"}}, {job: [crashed ids]})``.

    Results are per configuration, shards merged; crashes per job.
    ``x`` is an xfail from tests/known_issues.toml (a failure the registry
    expects: its rate is what a renewal is judged by), ``f`` any other
    failure, ``p`` a pass (an xpass, and the expected failure of an inline
    ``strict`` pin, included). Other skips are none of them. A ``worker 'gwN' crashed while
    running '<id>'`` failure is the failure of ``<id>``, whatever testcase
    carries it.
    """
    results, crashes = {}, {}
    for report in sorted(Path(directory).glob("*/*.xml")):
        job = report.parent.name.removeprefix("junit-")
        out = results.setdefault(base_config(job), {})
        for case in ET.parse(report).getroot().iter("testcase"):
            bad = case.find("failure")
            bad = case.find("error") if bad is None else bad
            tid = node_id(case.get("classname"), case.get("name"))
            if tid is None and bad is not None:
                # e.g. a module that fails to import: name is its dotted path
                tid = (
                    "::".join(
                        x
                        for x in (case.get("classname"), case.get("name"))
                        if x
                    )
                    or None
                )
            if bad is not None:
                crash = CRASH.search(
                    (bad.get("message") or "") + (bad.text or "")
                )
                if crash:
                    tid = re.sub(r"@[^\]]*$", "", crash.group(2))
                    crashes.setdefault(job, []).append(tid)
                if tid:
                    out[tid] = "f"
            elif tid and case.find("skipped") is None:
                out.setdefault(tid, "p")
            elif tid and case.find("skipped").get("type") == "pytest.xfail":
                reason = case.find("skipped").get("message") or ""
                out[tid] = "x" if reason.startswith("known issue #") else "p"
    return results, crashes


def update_ledger(ledger, date, sha, results, aborted=()):
    """Add one night's results; return the tests that never ran after crashes.

    ``results`` is ``{config: {test id: "p" | "f" | "x"}}``. Per ``config::id``:
    ``last_pass`` (date, sha), ``first_failure`` (date, sha, the last-pass sha
    before it) and ``history`` (``[date, "p" | "f" | "x"]``, the last WINDOW nights;
    a rerun on one date replaces that date). ``ledger["ran"][config]`` is the
    ids of that night's job.
    """
    tests = ledger.setdefault("tests", {})
    ran = ledger.setdefault("ran", {})
    never = {}
    for config, outcome in results.items():
        cut = config in aborted
        before = set(ran.get(config, ()))
        if cut and before - set(outcome):
            never[config] = sorted(before - set(outcome))
        # A shard cut short must not shrink the baseline of the next night.
        ran[config] = sorted(before | set(outcome) if cut else outcome)
        for tid, res in outcome.items():
            rec = tests.setdefault(
                f"{config}::{tid}",
                {"last_pass": None, "first_failure": None, "history": []},
            )
            rec["history"] = [h for h in rec["history"] if h[0] != date]
            rec["history"] = (rec["history"] + [[date, res]])[-WINDOW:]
            if res == "p":
                rec["last_pass"], rec["first_failure"] = [date, sha], None
            elif rec["first_failure"] is None:
                since = rec["last_pass"][1] if rec["last_pass"] else None
                rec["first_failure"] = [date, sha, since]
    return never


def rate(record):
    """(failed nights, nights) over the last WINDOW."""
    hist = record["history"]
    return sum(1 for _, r in hist if r != "p"), len(hist)


def known_issues(path):
    """[(test id, config globs, issue)] from tests/known_issues.toml."""
    try:
        entries = tomllib.loads(Path(path).read_text()).get("issue", [])
    except FileNotFoundError:
        return []
    return [(e["test"], e["configs"], e["issue"]) for e in entries]


def is_known(known, config, tid):
    return next(
        (
            issue
            for test, globs, issue in known
            if test == tid
            and any(fnmatch.fnmatchcase(config, g) or g == "*" for g in globs)
        ),
        None,
    )


def ledger_lines(ledger, repo, tonight, known, never):
    """Markdown for tonight's failures: new first, then the known ones apart."""
    new, old = [], []
    for config, outcome in tonight.items():
        for tid in sorted(t for t, r in outcome.items() if r != "p"):
            rec = ledger["tests"][f"{config}::{tid}"]
            n, total = rate(rec)
            last = rec["last_pass"]
            first = rec["first_failure"]
            text = f"- `{tid}` [{config}]: {n}/{total} nights failed"
            text += f"; last pass {last[0]}" if last else "; never passed here"
            if first and first[2]:
                text += (
                    f"; first failure {first[0]}, commits "
                    f"https://github.com/{repo}/compare/{first[2][:12]}...{first[1][:12]}"
                )
            elif first:
                text += f"; first failure {first[0]}"
            # An xfail is the registry's; any other failure of a registered
            # test (a timeout, another exception) is new.
            issue = (
                is_known(known, config, tid) if outcome[tid] == "x" else None
            )
            (old if issue else new).append(
                text + (f" (known: #{issue})" if issue else "")
            )
    lines = []
    if new:
        lines += [f"**New failures** ({len(new)})", *new[:40], ""]
    if len(new) > 40:
        lines += [f"- ... and {len(new) - 40} more", ""]
    if old:
        lines += [
            f"**Known issues** ({len(old)}, tests/known_issues.toml)",
            *old,
            "",
        ]
    for config, ids in never.items():
        lines += [
            f"**Never ran in {config}** (a worker was killed twice, once on macOS; {len(ids)} "
            "tests that ran last night did not run tonight)",
            *[f"- `{i}`" for i in ids[:30]],
            "",
        ]
    return lines


def fetch_ledger():
    """The newest unexpired ``nightly-ledger`` artifact's content, or {}.

    Looked up by name, whichever run (scheduled or dispatched) uploaded it.
    """
    repo = os.environ["GITHUB_REPOSITORY"]
    found = json.loads(
        gh(
            "api",
            f"repos/{repo}/actions/artifacts?name=nightly-ledger&per_page=10",
        )
    )["artifacts"]
    for artifact in found:
        if (
            artifact["expired"]
            or artifact["workflow_run"].get("head_branch") != "main"
        ):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            try:
                gh(
                    "run",
                    "download",
                    str(artifact["workflow_run"]["id"]),
                    "--name",
                    "nightly-ledger",
                    "--dir",
                    tmp,
                )
            except subprocess.CalledProcessError:
                continue
            return json.loads((Path(tmp) / "ledger.json").read_text())
    return {}


def replay_history(ledger):
    """Seed an empty ledger from the JUnit artifacts of the earlier nightlies."""
    runs = json.loads(
        gh(
            "run",
            "list",
            "--workflow",
            "tests.yml",
            "--event",
            "schedule",
            "--branch",
            "main",
            "--limit",
            "20",
            "--json",
            "databaseId,headSha,createdAt,status",
        )
    )
    this = os.environ.get("GITHUB_RUN_ID")
    for run in reversed(runs):
        if run["status"] != "completed" or str(run["databaseId"]) == this:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            try:
                gh(
                    "run",
                    "download",
                    str(run["databaseId"]),
                    "--pattern",
                    "junit-*",
                    "--dir",
                    tmp,
                )
            except subprocess.CalledProcessError:
                continue
            results, crashes = read_results(tmp)
        update_ledger(
            ledger,
            run["createdAt"][:10],
            run["headSha"],
            results,
            aborted(crashes),
        )


def failures(directory):
    """{job: [failing test ids]} from the JUnit reports."""
    results, _ = read_results(directory)
    return {
        job: [t for t, r in out.items() if r == "f"]
        for job, out in results.items()
        if "f" in out.values()
    }


def unsuccessful_jobs():
    """[(job name, conclusion)] of the run's finished jobs that did not pass.

    A job cancelled at its ``timeout-minutes`` has no failing test in any
    JUnit report, so the issue names it from the run itself. Jobs still
    running (this reporter) and skipped ones do not count.
    """
    run = os.environ.get("GITHUB_RUN_ID")
    if not run:
        return []
    jobs = json.loads(gh("run", "view", run, "--json", "jobs"))["jobs"]
    return [
        (job["name"], job["conclusion"])
        for job in jobs
        if job["conclusion"] not in ("success", "skipped", "", None)
    ]


def last_green():
    runs = json.loads(
        gh(
            "run",
            "list",
            "--workflow",
            "tests.yml",
            "--event",
            TIER["event"],
            "--status",
            "success",
            "--limit",
            "1",
            "--json",
            "headSha",
        )
    )
    return runs[0]["headSha"] if runs else None


def nightly_ledger(directory, path):
    """Update the ledger file at ``path`` with tonight's JUnit; return the
    lines for the issue (empty if there are no failures)."""
    ledger = fetch_ledger()
    if not ledger:
        replay_history(ledger)
    results, crashes = read_results(directory)
    date = time.strftime("%Y-%m-%d", time.gmtime())
    sha = os.environ["GITHUB_SHA"]
    never = update_ledger(ledger, date, sha, results, aborted(crashes))
    Path(path).write_text(json.dumps(ledger))
    return ledger_lines(
        ledger,
        os.environ["GITHUB_REPOSITORY"],
        results,
        known_issues(Path("tests") / "known_issues.toml"),
        never,
    )


def body(directory, ledger_text=None):
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = os.environ["GITHUB_SHA"]
    lines = [
        f"{TIER['name']} run {os.environ['RUN_URL']} failed at {sha[:12]}.",
        "",
    ]
    found = failures(directory)
    bad = unsuccessful_jobs()
    if bad:
        lines.append("Jobs that did not pass:")
        lines += [f"- {name}: **{how}**" for name, how in bad]
        lines.append("")
    if not found and not ledger_text:
        lines.append(
            "No failing tests in the JUnit reports: a job failed or was "
            "cancelled outside pytest (environment, timeout, packaging). "
            "See the run."
        )
    if ledger_text:
        lines += ledger_text
        found = {}
    for job, ids in found.items():
        lines.append(f"**{job}** ({len(ids)})")
        lines += [f"- `{i}`" for i in ids[:30]]
        if len(ids) > 30:
            lines.append(f"- ... and {len(ids) - 30} more")
        lines.append("")
    green = last_green()
    if green and green != sha:
        lines.append(
            f"Commits since the last green run: "
            f"https://github.com/{repo}/compare/{green[:12]}...{sha[:12]}"
        )
    elif not green:
        lines.append("No green run on record yet.")
    return "\n".join(lines)


def clean_caches():
    """Delete every ``jax-`` cache not of the current ISO week."""
    week = time.strftime("%G-W%V", time.gmtime())
    caches = json.loads(
        gh(
            "cache",
            "list",
            "--key",
            "jax-",
            "--limit",
            "500",
            "--json",
            "id,key",
        )
    )
    for cache in caches:
        if not cache["key"].endswith(f"-{week}"):
            gh("cache", "delete", str(cache["id"]))


def report(directory):
    ledger_text = None
    if TIER is TIERS["nightly"] and os.environ.get("LEDGER"):
        try:
            ledger_text = nightly_ledger(directory, os.environ["LEDGER"])
        except Exception as error:  # the ledger must never stop the report
            print(f"ledger skipped: {error!r}")
    open_issue = gh(
        "issue",
        "list",
        "--label",
        LABEL,
        "--state",
        "open",
        "--json",
        "number",
        "--jq",
        ".[0].number // empty",
    )
    if os.environ["RESULT"] == "success":
        if open_issue:
            gh(
                "issue",
                "close",
                open_issue,
                "--comment",
                f"{TIER['name']} run {os.environ['RUN_URL']} is green.",
            )
        return
    text = body(directory, ledger_text)
    print(text)
    if open_issue:
        gh("issue", "comment", open_issue, "--body", text)
    else:
        gh(
            "label",
            "create",
            LABEL,
            "--force",
            "--color",
            "B60205",
            "--description",
            TIER["description"],
        )
        gh(
            "issue",
            "create",
            "--title",
            TIER["title"],
            "--label",
            LABEL,
            "--body",
            text,
        )


def main():
    try:
        report(sys.argv[1])
    finally:
        if TIER is TIERS["nightly"]:
            clean_caches()


if __name__ == "__main__":
    main()
