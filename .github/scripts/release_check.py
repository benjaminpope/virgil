"""Refuse to publish a release that lacks its evidence (publish.yml).

    GH_REPO=owner/repo SHA=<tagged commit> GITHUB_REF_NAME=vX.Y.Z \\
        python3 -P .github/scripts/release_check.py

Run from a full checkout of SHA; CONTRIBUTING.md, "Releasing", says how to
meet each check. Every failure is listed. Uses ``gh``, ``git``, ``uv`` and the
standard library.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path.cwd()
VALIDATION_URL = "https://github.com/benjaminpope/virgil-validation"
PIN_SCRIPT = "scripts/check_evidence_pin.py"
# The files the carbon refresh writes, which may change after the manual runs.
STAMP_FILES = (
    r"docs/dev_carbon\.md|docs/generated/dev_carbon[^/]*\.json"
    r"|docs/index\.md|README\.md"
)
CARBON_SOURCES = {"claude", "vscode", "gemini", "copilot", "gha", "slurm"}
LOCKED = ("jax", "jaxlib", "numpy", "scipy", "ml-dtypes")


def run(*args, cwd=ROOT, check=True, **kwargs):
    return subprocess.run(
        args, cwd=cwd, check=check, capture_output=True, text=True, **kwargs
    )


def lines(body, key, value):
    """The matched groups of each ``key: value`` line of the release notes."""
    pattern = rf"^{key}:[ \t]*{value}[ \t\r]*$"
    return [m.groups() for m in re.finditer(pattern, body, re.M)]


def one(body, key, value, shown):
    """(the single ``key:`` line, []) or (None, [why there is not one])."""
    found = lines(body, key, value)
    # A second or malformed `key:` line fails too.
    if len(found) == 1 and len(lines(body, key, "(.*?)")) == 1:
        return found[0], []
    return None, [
        f"release notes: need exactly one line `{key}: {shown}` "
        "(shas in full)"
    ]


# 1. The complete test suite passed on this very commit.
def full_suite(repo, sha):
    def pages(path):
        return json.loads(
            run("gh", "api", "--paginate", "--slurp", path).stdout
        )

    runs = f"repos/{repo}/actions/workflows/tests.yml/runs"
    passed = False
    for page in pages(f"{runs}?head_sha={sha}&status=completed&per_page=100"):
        for r in page["workflow_runs"]:
            # The `release-gate` job runs only on a full dispatch.
            if r["head_sha"] != sha or r["event"] != "workflow_dispatch":
                continue
            jobs = f"repos/{repo}/actions/runs/{r['id']}/jobs?per_page=100"
            gate = [
                j["conclusion"]
                for p in pages(jobs)
                for j in p["jobs"]
                if j["name"] == "release-gate"
            ]
            print(f"{r['html_url']}: release-gate {gate}")
            passed = passed or gate == ["success"]
    # Every run is printed above, so a pass beside a red run is visible.
    if passed:
        return []
    return [
        f"the full suite has not passed on {sha}: run `gh workflow run "
        "tests.yml --ref <branch or tag at that commit>`, wait, then re-run"
    ]


# 2. virgil-validation's evidence, and the docs run, are of this code.
def same_code(sha, tagged):
    """Why ``sha`` does not stand for ``tagged``; None if it does."""
    if not re.fullmatch("[0-9a-f]{7,40}", sha):
        return f"{sha!r} is not a commit sha"
    if sha == tagged:
        return None
    ancestor = run(
        "git", "merge-base", "--is-ancestor", sha, tagged, check=False
    )
    if ancestor.returncode:
        return f"{sha} is not the tagged commit {tagged} or an ancestor of it"
    diff = run("git", "diff", "--name-only", "--no-renames", sha, tagged)
    other = [
        f
        for f in diff.stdout.splitlines()
        if not re.fullmatch(STAMP_FILES, f)
    ]
    if other:
        return (
            f"{sha} differs from the tagged commit in more than the "
            f"carbon-stamp files: {', '.join(other[:5])}"
        )
    return None


def evidence(validation_sha, tagged):
    """The evidence at ``validation_sha``, judged by validation's main."""
    where = f"virgil-validation {validation_sha}"
    with tempfile.TemporaryDirectory() as tmp:
        clone, checker = Path(tmp, "validation"), Path(tmp, "pin.py")
        clone.mkdir()
        try:
            run("git", "init", "-q", cwd=clone)
            fetch = ("git", "fetch", "-q", "--depth=1", VALIDATION_URL)
            run(*fetch, "main", cwd=clone)
            # The commit under test supplies the evidence, never the rules.
            script = run("git", "show", f"FETCH_HEAD:{PIN_SCRIPT}", cwd=clone)
            checker.write_text(script.stdout, "utf-8")
            run(*fetch, validation_sha, cwd=clone)
            run("git", "checkout", "-q", "FETCH_HEAD", cwd=clone)
        except subprocess.CalledProcessError as e:
            return [f"{where}: could not check it out: {e.stderr!r}"]

        files = sorted(clone.glob("trust/evidence/*.jsonl"))
        commits, runners, bad = set(), set(), []
        for path in files:
            text = path.read_text("utf-8")
            records = [json.loads(x) for x in text.splitlines() if x.strip()]
            for r in records:
                if r.get("record") == "run":
                    commits.add((r.get("virgil") or {}).get("commit") or "")
                    runners.add(r.get("runner"))
            tests = [r for r in records if r.get("record") == "test"]
            if not any(r.get("outcome") == "passed" for r in tests):
                bad.append(f"{path.name} records no passed test")
            for r in tests:
                if r.get("outcome") not in ("passed", "skipped", "xfailed"):
                    # For the release notes to name and explain.
                    outcome, test = r.get("outcome"), r.get("test")
                    print(f"::warning::evidence {outcome}: {test}")
        if not runners - {"virgil-ci"}:
            bad.append("no evidence run headers but virgil's own CI's")
        bad += filter(None, (same_code(c, tagged) for c in sorted(commits)))
        if bad:
            return [f"{where}: {why}" for why in bad]

        # validation's own rules: one commit in every file, from a clean tree.
        pin = run(
            sys.executable, "-I", str(checker), "--release", "--expect",
            min(commits), *map(str, files),
            cwd=tmp, check=False, env={"PATH": os.environ["PATH"]},
        )
        print(pin.stdout + pin.stderr)
        if pin.returncode:
            return [f"{where}: {PIN_SCRIPT} --release failed (above)"]
    return []


# 3. The notes name the known failures; no changelog fragment is left over.
def known_issues(body):
    text = (ROOT / "tests" / "known_issues.toml").read_text("utf-8")
    entries = tomllib.loads(text).get("issue", [])
    want = {(e["test"], str(e["issue"])) for e in entries}
    got = set(lines(body, "known-issue", r"(\S.*?)[ \t]+#(\d+)"))
    return (
        [
            f"release notes lack `known-issue: {t} #{n}`"
            for t, n in want - got
        ]
        + [
            f"`known-issue: {t} #{n}` is not registered"
            for t, n in got - want
        ]
        + [
            f"known issue expired on {e['expires']}: {e['test']}"
            for e in entries
            if e["expires"] < date.today()
        ]
    )


def fragments():
    names = (p.name for p in (ROOT / "changelog.d").iterdir())
    left = sorted(n for n in names if n != "README.md")
    return [f"changelog.d/ is not collected: {left[:5]}"] if left else []


# 4. The suite ran on current versions of the numerical stack.
def fresh_lock(body):
    def versions(folder):
        lock = tomllib.loads(Path(folder, "uv.lock").read_text("utf-8"))
        return {
            (name, p["version"])
            for p in lock["package"]
            for name in LOCKED
            if p["name"] == name
        }

    old = versions(ROOT)
    if absent := set(LOCKED) - {name for name, _ in old}:
        return [f"uv.lock pins no {', '.join(sorted(absent))}"]
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("pyproject.toml", "uv.lock"):
            Path(tmp, name).write_bytes((ROOT / name).read_bytes())
        try:
            run("uv", "lock", "--upgrade", cwd=tmp)
        except (OSError, subprocess.CalledProcessError) as e:
            return [f"could not re-lock: {getattr(e, 'stderr', e)}"]
        new = versions(tmp)
    if old == new:
        return []
    moved = f"locked {sorted(old - new)}, now {sorted(new - old)}"
    # `<reason>` itself, copied from the docs, is not a reason.
    if reason := lines(body, "lock-stale", r"([^<\s].*?)"):
        print(f"::warning::stale lock accepted ({reason[0][0]}): {moved}")
        return []
    return [f"uv.lock is stale ({moved}): update it, or add `lock-stale:`"]


# 5. The development-carbon page was refreshed for this version.
def carbon_page(body, tag):
    summary = ROOT / "docs" / "generated" / "dev_carbon.json"
    stamp = json.loads(summary.read_text("utf-8")).get("release") or {}
    made = run("git", "show", "-s", "--format=%cI", "HEAD").stdout.strip()
    ok = (
        stamp.get("version") == tag.removeprefix("v")
        and set(stamp.get("sources") or ()) == CARBON_SOURCES
        and "generated" in stamp
        and -timedelta(hours=1)
        <= datetime.fromisoformat(made)
        - datetime.fromisoformat(stamp["generated"])
        <= timedelta(days=7)
    )
    if ok:
        return []
    why = f"the carbon page is not refreshed for {tag} (stamp {stamp})"
    if reason := lines(body, "carbon-gate", r"skip[ \t]+([^<\s].*?)"):
        print(f"::warning::carbon page accepted ({reason[0][0]}): {why}")
        return []
    return [f"{why}: run `python3 scripts/dev_carbon.py --release`"]


def release_problems(sha, tag, body):
    found = []
    head = run("git", "rev-parse", "HEAD").stdout.strip()
    if head != sha:
        found.append(f"the checkout is at {head}, not {sha}")
    validation, why = one(
        body, "evidence-gate", "([0-9a-f]{40})", "<virgil-validation sha>"
    )
    found += why or evidence(validation[0], sha)
    docs, why = one(
        body,
        "docs-examples",
        r"(\d+)[ \t]+([0-9a-f]{40})",
        "<OzSTAR job id> <virgil sha>",
    )
    found += why or [w for w in [same_code(docs[1], sha)] if w]
    found += known_issues(body) + fragments() + fresh_lock(body)
    return found + carbon_page(body, tag)


def main():
    repo, sha = os.environ["GH_REPO"], os.environ["SHA"]
    tag = os.environ["GITHUB_REF_NAME"]
    # Read the notes as they are now, so that a re-run sees an edit.
    view = run("gh", "release", "view", tag, "--repo", repo, "--json", "body")
    body = json.loads(view.stdout)["body"] or ""
    found = full_suite(repo, sha) + release_problems(sha, tag, body)
    for problem in found:
        print(f"::error::{problem}")
    if not found:
        print(f"{sha}: every release check passed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
