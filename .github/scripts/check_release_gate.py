"""Refuse a release whose commit has no green ``release-gate`` (publish.yml).

    GH_REPO=owner/repo SHA=<tagged commit> python3 .github/scripts/check_release_gate.py

Passes when a dispatched or scheduled tests.yml run on exactly SHA has a
``release-gate`` job that concluded ``success``. The decision (every job ran
and passed, the matrix is the full tier, every leg ran tests) is made by
that job in the run (release_gate.py), not here. Uses the ``gh`` CLI and the
standard library only.
"""

import json
import os
import subprocess
import sys

GATE_JOB = "release-gate"
# The gate job does not run on other events; this only keeps the message short.
FULL_EVENTS = ("workflow_dispatch", "schedule")


def gh_api(path):
    out = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", path],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)


def gate_conclusion(jobs):
    """The conclusion of the one ``release-gate`` job, or why there is none."""
    gates = [j for j in jobs if j["name"] == GATE_JOB]
    if len(gates) != 1:
        return f"{len(gates)} {GATE_JOB} jobs"
    return gates[0]["conclusion"]


def main():
    repo, sha = os.environ["GH_REPO"], os.environ["SHA"]
    pages = gh_api(
        f"repos/{repo}/actions/workflows/tests.yml/runs"
        f"?head_sha={sha}&status=completed&per_page=100"
    )
    runs = [
        r
        for page in pages
        for r in page["workflow_runs"]
        if r["event"] in FULL_EVENTS and r["head_sha"] == sha
    ]
    notes = []
    for run in runs:
        jobs = [
            j
            for page in gh_api(
                f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100"
            )
            for j in page["jobs"]
        ]
        conclusion = gate_conclusion(jobs)
        if conclusion == "success":
            print(f"{sha}: {GATE_JOB} passed in {run['html_url']}")
            return 0
        notes.append(f"  {run['html_url']} ({run['event']}): {conclusion}")
    print(
        f"::error::No passed {GATE_JOB} on {sha}. Tag only a commit on which "
        "the full tier of tests.yml passed. Run it with\n"
        f"  gh workflow run tests.yml --ref <branch or tag at {sha[:12]}>\n"
        "wait for it to pass, then publish the release again (re-run this "
        "workflow)."
    )
    print(
        "\n".join(notes)
        or "  no dispatched or scheduled tests.yml run on this commit."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
