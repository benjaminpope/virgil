"""Refuse a release whose commit or notes lack the evidence (publish.yml).

    GH_REPO=owner/repo SHA=<tagged commit> GITHUB_REF_NAME=vX.Y.Z \\
        python3 .github/scripts/check_release_gate.py

Every check must pass, and every failure is listed:

- the checkout is SHA itself (a tag moved since publishing is refused);
- a dispatched or scheduled tests.yml run on exactly SHA has a
  ``release-gate`` job that concluded ``success`` (release_gate.py decides
  that in the run, not here);
- the release notes attest the manual gates, one line each, with full shas::

      evidence-gate: <virgil-validation sha>
      docs-examples: <OzSTAR job id> <virgil sha>
      known-issue: <node id> #<issue>    (the set in tests/known_issues.toml)

  and none of those known issues has expired;

  The virgil shas (in the second line and in the evidence) are SHA, or an
  ancestor that differs from it only in the carbon-stamp files. The evidence
  may be on any commit of virgil-validation; its ``main``'s
  check_evidence_pin.py judges it. It must hold a run from outside virgil's CI
  and a passed test in every file; failed tests are for the notes to explain;
- changelog.d/ holds only README.md;
- re-locking would not move jax, jaxlib, numpy, scipy or ml-dtypes, unless
  the notes say ``lock-stale: <reason>``.

Run from a full checkout of SHA. Uses ``gh``, ``git``, ``uv`` and the
standard library only.
"""

import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GATE_JOB = "release-gate"
# The gate job does not run on other events.
FULL_EVENTS = ("workflow_dispatch", "schedule")
VALIDATION_URL = "https://github.com/benjaminpope/virgil-validation"
PIN_SCRIPT = "scripts/check_evidence_pin.py"
# The files the carbon refresh writes (CONTRIBUTING.md, "Releasing"), which
# may change after the manual runs without invalidating them.
STAMP_FILES = re.compile(
    r"docs/dev_carbon\.md|docs/generated/dev_carbon[^/]*\.json"
    r"|docs/index\.md|README\.md"
)
# A release note line starting `<key>:` is an attestation; its value must
# match in full, so a malformed one fails instead of being ignored.
ATTESTATIONS = {
    "evidence-gate": re.compile(r"([0-9a-f]{40})"),
    "docs-examples": re.compile(r"(\d+)[ \t]+([0-9a-f]{40})"),
    "known-issue": re.compile(r"(\S.*?)[ \t]+#(\d+)"),
    "lock-stale": re.compile(r"([^<\s].*)"),  # not the docs' `<reason>`
}
LOCKED = ("jax", "jaxlib", "numpy", "scipy", "ml-dtypes")


def gh_api(path):
    out = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", path],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)


def release_body(repo, tag):
    """The release notes as they are now, so a re-run sees an edit."""
    out = subprocess.run(
        ["gh", "release", "view", tag, "--repo", repo, "--json", "body"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(out)["body"] or ""


def gate_conclusion(jobs):
    """The conclusion of the one ``release-gate`` job, or why there is none."""
    gates = [j for j in jobs if j["name"] == GATE_JOB]
    if len(gates) != 1:
        return f"{len(gates)} {GATE_JOB} jobs"
    return gates[0]["conclusion"]


def gate_problems(repo, sha):
    """[] if a full run passed the gate on ``sha``; prints every run on it."""
    pages = gh_api(
        f"repos/{repo}/actions/workflows/tests.yml/runs"
        f"?head_sha={sha}&status=completed&per_page=100"
    )
    passed, notes = False, []
    for run in (r for page in pages for r in page["workflow_runs"]):
        if run["head_sha"] != sha:
            continue
        note = f"  {run['html_url']} ({run['event']}): {run.get('conclusion')}"
        if run["event"] in FULL_EVENTS:
            jobs = [
                j
                for page in gh_api(
                    f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100"
                )
                for j in page["jobs"]
            ]
            conclusion = gate_conclusion(jobs)
            passed = passed or conclusion == "success"
            note += f", {GATE_JOB} {conclusion}"
        notes.append(note)
    # All of them, so that a pass beside a red run (a flaky pass) is visible.
    print(f"tests.yml runs on {sha}:")
    print("\n".join(notes) or "  none")
    if passed:
        return []
    return [
        f"no passed {GATE_JOB} on {sha}. Tag only a commit on which the full "
        "tier of tests.yml passed: run `gh workflow run tests.yml --ref "
        f"<branch or tag at {sha[:12]}>`, wait, then re-run this workflow."
    ]


def attestations(body):
    """({key: [matched groups of each line]}, [problems]) of the notes."""
    found, bad = {key: [] for key in ATTESTATIONS}, []
    for line in body.splitlines():
        key, colon, value = line.partition(":")
        if not colon or key not in ATTESTATIONS:
            continue
        if match := ATTESTATIONS[key].fullmatch(value.strip()):
            found[key].append(match.groups())
        else:
            bad.append(f"release notes: malformed line {line!r}")
    for key, value in (
        ("evidence-gate", "<virgil-validation sha>"),
        ("docs-examples", "<OzSTAR job id> <virgil sha>"),
    ):
        if len(found[key]) != 1:
            bad.append(
                f"release notes: {len(found[key])} `{key}:` lines, need "
                f"exactly one `{key}: {value}` (shas in full)"
            )
    return found, bad


def known_issues(root):
    text = (root / "tests" / "known_issues.toml").read_text("utf-8")
    return tomllib.loads(text).get("issue", [])


def known_issue_problems(lines, entries):
    """The `known-issue:` lines must be exactly the registry's entries."""
    want = {(e["test"], str(e["issue"])) for e in entries}
    got = set(lines)
    return [
        f"release notes lack the line `known-issue: {t} #{n}`"
        for t, n in sorted(want - got)
    ] + [
        f"`known-issue: {t} #{n}` is not in tests/known_issues.toml"
        for t, n in sorted(got - want)
    ]


def git(cwd, *args, check=False):
    return subprocess.run(
        ["git", *args], cwd=cwd, check=check, capture_output=True, text=True
    )


def commit_problem(root, sha, tagged):
    """Why evidence at ``sha`` does not stand for ``tagged``; None if it does."""
    if not re.fullmatch("[0-9a-f]{7,40}", sha or ""):
        return f"{sha!r} is not a commit sha"
    if sha == tagged:
        return None
    if git(root, "merge-base", "--is-ancestor", sha, tagged).returncode:
        return f"{sha} is not the tagged commit {tagged} or an ancestor of it"
    names = ("diff", "--name-only", "--no-renames", "-z", sha, tagged)
    diff = git(root, *names, check=True).stdout
    other = [f for f in diff.split("\0") if f and not STAMP_FILES.fullmatch(f)]
    if other:
        return (
            f"{sha} differs from the tagged commit in more than the "
            f"carbon-stamp files: {', '.join(other[:5])}"
        )
    return None


def fetch_validation(sha, into, checker):
    """Check out virgil-validation at ``sha`` (any pushed commit) in ``into``
    and write its ``main``'s pin script to ``checker``: the commit under
    test supplies the evidence, never the rules it is judged by."""
    git(into, "init", "-q", check=True)
    fetch = ("fetch", "-q", "--depth=1", VALIDATION_URL)
    git(into, *fetch, "main", check=True)
    script = git(into, "show", f"FETCH_HEAD:{PIN_SCRIPT}", check=True).stdout
    checker.write_text(script, "utf-8")
    git(into, *fetch, sha, check=True)
    git(into, "checkout", "-q", "FETCH_HEAD", check=True)


def evidence_files(validation):
    return sorted(Path(validation, "trust", "evidence").glob("*.jsonl"))


def evidence_records(path):
    lines = path.read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def evidence_commits(validation):
    """The virgil commits named by the run headers of the evidence."""
    return {
        (record.get("virgil") or {}).get("commit") or ""
        for path in evidence_files(validation)
        for record in evidence_records(path)
        if record.get("record") == "run"
    }


def evidence_gaps(validation):
    """Why the evidence could not have shown a failure; [] if it could."""
    bad, independent = [], False
    for path in evidence_files(validation):
        records = evidence_records(path)
        if not any(
            r.get("record") == "test" and r.get("outcome") == "passed"
            for r in records
        ):
            bad.append(f"{path.name} records no passed test")
        independent |= any(
            r.get("record") == "run"
            and r.get("runner") not in (None, "", "virgil-ci")
            for r in records
        )
    if not independent:
        bad.append("no run from outside virgil's own CI")
    return bad


def evidence_problems(root, validation_sha, tagged):
    """virgil-validation's evidence at its sha pins an acceptable commit."""
    where = f"virgil-validation {validation_sha}"
    with tempfile.TemporaryDirectory() as tmp:
        validation = Path(tmp, "validation")
        validation.mkdir()
        checker = Path(tmp, "check_evidence_pin.py")
        try:
            fetch_validation(validation_sha, validation, checker)
        except subprocess.CalledProcessError as e:
            return [f"{where}: could not check it out: {e.stderr!r}"]
        commits = evidence_commits(validation)
        # Its script passes an empty evidence directory, so check here.
        if not commits:
            return [f"{where}: no evidence run headers"]
        if bad := [
            f"{where}: evidence: {why}"
            for c in sorted(commits)
            if (why := commit_problem(root, c, tagged))
        ]:
            return bad
        if gaps := evidence_gaps(validation):
            return [f"{where}: evidence: {why}" for why in gaps]
        # virgil-validation's own rules: one commit in every file, from a
        # clean tree. The files are named, or it would read its own.
        run = subprocess.run(
            [sys.executable, "-I", str(checker)]
            + ["--release", "--expect", min(commits)]
            + [str(f) for f in evidence_files(validation)],
            cwd=tmp,
            env={"PATH": os.environ["PATH"]},
            capture_output=True,
            text=True,
        )
    print(run.stdout + run.stderr)
    if run.returncode:
        return [f"{where}: check_evidence_pin.py --release failed (above)"]
    return []


def fragment_problems(root):
    fragments = (root / "changelog.d").iterdir()
    left = sorted(p.name for p in fragments if p.name != "README.md")
    if not left:
        return []
    return [
        f"changelog.d/ still holds {len(left)} fragments (collect them with "
        f"towncrier): {', '.join(left[:5])}"
    ]


def locked_versions(text):
    packages = tomllib.loads(text).get("package", [])
    return {
        name: sorted(p["version"] for p in packages if p["name"] == name)
        for name in LOCKED
    }


def relock(root):
    """uv.lock as `uv lock --upgrade` would write it, on a copy."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("pyproject.toml", "uv.lock"):
            shutil.copy(root / name, tmp)
        subprocess.run(
            ["uv", "lock", "--upgrade"],
            cwd=tmp,
            check=True,
            capture_output=True,
            text=True,
        )
        return Path(tmp, "uv.lock").read_text("utf-8")


def lock_problems(root, stale_reason=None):
    """Watched packages that a re-lock would move (unless ``stale_reason``)."""
    old = locked_versions((root / "uv.lock").read_text("utf-8"))
    if absent := [name for name in LOCKED if not old[name]]:
        return [f"uv.lock pins no {', '.join(absent)}"]
    try:
        new = locked_versions(relock(root))
    except (OSError, subprocess.CalledProcessError) as e:
        # Not overridden by lock-stale: the freshness is unknown.
        why = getattr(e, "stderr", None) or str(e)
        return [f"could not re-lock: {' '.join(why.split())}"]
    moved = "; ".join(
        f"{n} {', '.join(old[n])} -> {', '.join(new[n]) or 'removed'}"
        for n in LOCKED
        if old[n] != new[n]
    )
    if not moved:
        return []
    if stale_reason:
        print(f"::warning::stale lock accepted ({stale_reason}): {moved}")
        return []
    return [
        f"uv.lock is stale: {moved}. Update it, or put a line "
        "`lock-stale: <reason>` in the release notes."
    ]


def release_problems(root, sha, body):
    """Every check of the tagged checkout and its release notes."""
    found, bad = attestations(body)
    head = git(root, "rev-parse", "HEAD", check=True).stdout.strip()
    if head != sha:
        bad.append(
            f"the checkout is {head}, not the released commit {sha}: was the "
            "tag moved? Publish a new release"
        )
    entries = known_issues(root)
    bad += known_issue_problems(found["known-issue"], entries)
    today = datetime.date.today()
    for e in entries:
        if e["expires"] >= today:
            print(
                f"known issue applied: {e['test']} #{e['issue']} "
                f"(configs {', '.join(e['configs'])}, expires {e['expires']})"
            )
        else:
            bad.append(
                f"tests/known_issues.toml: {e['test']} #{e['issue']} expired "
                f"on {e['expires']}"
            )
    for _, virgil_sha in found["docs-examples"]:
        if why := commit_problem(root, virgil_sha, sha):
            bad.append(f"docs-examples: {why}")
    for (validation_sha,) in found["evidence-gate"]:
        bad += evidence_problems(root, validation_sha, sha)
    bad += fragment_problems(root)
    bad += lock_problems(root, next((r for (r,) in found["lock-stale"]), None))
    return bad


def main():
    repo, sha = os.environ["GH_REPO"], os.environ["SHA"]
    body = release_body(repo, os.environ["GITHUB_REF_NAME"])
    found = gate_problems(repo, sha) + release_problems(ROOT, sha, body)
    for problem in found:
        print(f"::error::{problem}")
    if not found:
        print(f"{sha}: every release check passed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
