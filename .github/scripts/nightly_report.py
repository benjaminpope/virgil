"""Open, add to or close the one issue listing a tier's failing tests.

    RESULT=failure RUN_URL=... REPORT=nightly \\
        python3 .github/scripts/nightly_report.py DIR

DIR holds the run's ``junit-*`` artifacts. Each tier (``nightly``, ``weekly``
or ``main``) has its own label, so a green nightly does not close a weekly
failure. Uses the ``gh`` CLI and the standard library.
"""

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
            name = f"{case.get('classname')}::{case.get('name')}"
            if not case.get("name"):
                name = bad[0].get("message", "").split("\n")[0]
            job = report.parent.name.removeprefix("junit-")
            found.append(f"- `{name}` ({job})")
    return found


def main(directory):
    label = LABELS[os.environ["REPORT"]]
    run = os.environ["RUN_URL"]
    issue = gh(
        "issue", "list", "--label", label, "--state", "open",
        "--json", "number", "--jq", ".[0].number // empty",
    )  # fmt: skip
    if os.environ["RESULT"] == "success":
        if issue:
            gh("issue", "close", issue, "--comment", f"{run} is green.")
        return
    found = failures(directory) or [
        "No failing test is recorded: a job failed or timed out outside one."
    ]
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
    )  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1])
