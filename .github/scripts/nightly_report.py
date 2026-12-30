"""Open, add to or close the one issue listing what failed in a tier.

    RESULT=failure RUN_URL=... REPORT=nightly \\
        python3 .github/scripts/nightly_report.py DIR

DIR holds the run's ``junit-*`` artifacts. Each tier (``nightly``, ``weekly``
or ``main``) has its own label, so a green nightly does not close a weekly
failure. Uses the ``gh`` CLI and the standard library.
"""

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

LABELS = {
    "nightly": "nightly-failure",
    "weekly": "weekly-failure",
    "main": "red-main",
}


def gh(*args):
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def failures(directory):
    """One line for each failed test of each job."""
    found = []
    for report in sorted(Path(directory).glob("*/*.xml")):
        for case in ET.parse(report).getroot().iter("testcase"):
            bad = [b for b in case if b.tag in ("failure", "error")]
            if not bad:
                continue
            # A crashed worker leaves a nameless case; its message names it.
            parts = (case.get("classname"), case.get("name"))
            name = "::".join(filter(None, parts))
            if not case.get("name"):
                text = bad[0].get("message") or bad[0].text or "unknown failure"
                name = text.strip().split("\n")[0]
            job = report.parent.name.removeprefix("junit-")
            found.append(f"- `{name}` ({job})")
    return found


def unfinished(directory):
    """Jobs that did not succeed, and matrix legs that left no report."""
    jobs = json.loads(os.environ.get("JOBS") or "{}")
    found = [
        f"- job `{name}`: {job['result']}"
        for name, job in jobs.items()
        if job["result"] not in ("success", "skipped")
    ]
    matrix = json.loads(os.environ.get("MATRIX") or "{}")
    return found + [
        f"- leg `{leg['id']}` left no test report"
        for leg in matrix.get("include", [])
        if not Path(directory, f"junit-{leg['id']}").is_dir()
    ]


def main(directory):
    label = LABELS[os.environ["REPORT"]]
    run = os.environ["RUN_URL"]
    issue = gh(
        "issue", "list", "--label", label, "--state", "open",
        "--json", "number", "--jq", ".[0].number // empty",
    )
    if os.environ["RESULT"] == "success":
        if issue:
            gh("issue", "close", issue, "--comment", f"{run} is green.")
        return
    # Unfinished jobs first, so that a long list of tests cannot hide them.
    found = unfinished(directory) + failures(directory)
    found = found or ["No failing test or job is recorded: see the run."]
    text = "\n".join([f"{run} failed.", "", *found[:50]])
    if len(found) > 50:
        text += f"\n- and {len(found) - 50} more"
    print(text)
    if issue:
        gh("issue", "comment", issue, "--body", text)
        return
    gh("label", "create", label, "--force", "--color", "B60205")
    gh(
        "issue", "create", "--label", label, "--body", text,
        "--title", f"CI is failing ({label})",
    )


if __name__ == "__main__":
    main(sys.argv[1])
