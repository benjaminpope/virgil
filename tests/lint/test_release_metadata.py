"""Release metadata: CITATION parity, changelog fragments and their CI job.

Pure stdlib: nothing here compiles JAX.
"""

import json
import os
import re
import subprocess
import textwrap
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _read(name):
    return (ROOT / name).read_text("utf-8")


PYPROJECT = _read("pyproject.toml")
TYPES = [
    t["directory"]
    for t in tomllib.loads(PYPROJECT)["tool"]["towncrier"]["type"]
]
# <PR>.<type>.md, or +slug.<type>.md with no PR; .<n> for a further entry.
FRAGMENT = re.compile(
    rf"(\d+|\+[\w-]+)\.({'|'.join(TYPES)})(\.\d+)?\.md", re.ASCII
)


def citation_problems(pyproject, citation, changelog):
    """Where the version or date of a release disagrees between the files."""
    version = tomllib.loads(pyproject)["project"]["version"]
    cff = dict(
        re.findall(
            r'^(version|date-released): "?([^"\n]*?)"?[ \t]*$', citation, re.M
        )
    )
    newest = re.search(r"^## (.*)$", changelog, re.M)
    section = newest and re.fullmatch(
        r"(\S+) \((\d{4}-\d{2}-\d{2})\)", newest.group(1)
    )
    if not section:
        return ["CHANGELOG.md: the newest section is not `## X (date)`"]
    out = []
    if cff.get("version") != version:
        out.append(f"CITATION.cff version {cff.get('version')} != {version}")
    if section.group(1) != version:
        out.append(f"CHANGELOG.md's newest is {section.group(1)} != {version}")
    if cff.get("date-released") != section.group(2):
        out.append(
            f"CITATION.cff date-released {cff.get('date-released')} != "
            f"{section.group(2)}"
        )
    return out


def test_the_release_metadata_agrees():
    assert (
        citation_problems(
            PYPROJECT, _read("CITATION.cff"), _read("CHANGELOG.md")
        )
        == []
    )


GOOD = {
    "pyproject": '[project]\nversion = "1.2.0"\n',
    "citation": 'cff-version: 1.2.0\nversion: 1.2.0\ndate-released: "2026-01-02"\n',
    "changelog": "# Changelog\n\n## 1.2.0 (2026-01-02)\n\n## 1.1.0 (2025-01-02)\n",
}


@pytest.mark.parametrize(
    "file, old, new, message",
    [
        ("citation", None, None, None),
        ("citation", "\nversion: 1.2.0", "\nversion: 1.1.0", "version 1.1.0"),
        ("citation", "2026-01-02", "2026-01-03", "date-released"),
        ("citation", "\nversion: 1.2.0", "", "version None"),
        ("changelog", "## 1.2.0 (2026-01-02)\n\n", "", "newest is 1.1.0"),
        ("changelog", "## 1.2.0 (2026-01-02)", "## Unreleased", "not `## X"),
        ("pyproject", "1.2.0", "1.3.0", "CITATION.cff version"),
    ],
)
def test_a_metadata_mismatch_fails(file, old, new, message):
    texts = dict(GOOD)
    if old:
        texts[file] = texts[file].replace(old, new)
    found = citation_problems(**texts)
    if message is None:
        assert found == []
    else:
        assert any(message in line for line in found), found


def bad_fragments(folder):
    """Entries of changelog.d that towncrier would misread or print blank."""
    return sorted(
        p.name
        for p in folder.iterdir()
        if p.name != "README.md"
        and not (
            FRAGMENT.fullmatch(p.name)
            and p.is_file()
            and p.read_text("utf-8").strip()
        )
    )


def test_every_fragment_is_named_for_towncrier():
    assert bad_fragments(ROOT / "changelog.d") == []


def test_a_blank_or_misnamed_fragment_fails(tmp_path):
    for name, text in {
        "README.md": "",
        "1.fixed.md": "Something.\n",
        "2.fixed.md": " \n",
        "notes.md": "Something.\n",
    }.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "3.fixed.md").mkdir()
    assert bad_fragments(tmp_path) == ["2.fixed.md", "3.fixed.md", "notes.md"]


@pytest.mark.parametrize(
    "name, ok",
    [
        ("12.added.md", True),
        ("12.added.1.md", True),
        ("+a-slug.default.md", True),
        ("a-slug.fixed.md", False),
        ("12.feature.md", False),
        ("12.added.txt", False),
        ("12.md", False),
        (".DS_Store", False),
    ],
)
def test_fragment_names(name, ok):
    assert bool(FRAGMENT.fullmatch(name)) == ok


def _changelog_script():
    """The shell script of lint.yml's ``changelog`` job."""
    job = _read(".github/workflows/lint.yml").split("\n  changelog:\n")[1]
    block = job.split("        run: |\n")[1]
    return textwrap.dedent(
        re.match(r"(?:(?: {10}.*)?\n|(?: {10}.*)$)+", block)[0]
    )


def test_the_changelog_job_runs_on_pull_requests_and_may_fail():
    job = _read(".github/workflows/lint.yml").split("\n  changelog:\n")[1]
    assert "\n    if: github.event_name == 'pull_request'\n" in "\n" + job
    assert "continue-on-error" not in job


def _run_changelog(tmp_path, files, body="", head="topic", fail=False):
    """Run the job's script with a fake ``gh``; ``files`` as the API's JSON."""
    gh = tmp_path / "gh"
    gh.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = pr ]; then printf "%s" "$FAKE_BODY"; exit 0; fi\n'
        '[ -z "$FAKE_FAIL" ] || exit 1\n'
        'for filter; do :; done\nprintf "%s" "$FAKE_FILES" | jq -r "$filter"\n'
    )
    gh.chmod(0o755)
    entries = [
        dict(zip(("status", "filename", "previous_filename"), f))
        for f in files
    ]
    env = {
        **os.environ,
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "o/r",
        "PR": "1",
        "HEAD": head,
        "FAKE_FILES": json.dumps(entries),
        "FAKE_BODY": body,
        "FAKE_FAIL": "1" if fail else "",
    }
    # As Actions runs a step with no `shell:` (bash -e, no pipefail).
    return subprocess.run(
        ["bash", "-e", "-c", _changelog_script()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


SRC = ("modified", "src/virgil/a.py")
FRAG = ("added", "changelog.d/1.fixed.md")
LOG = ("modified", "CHANGELOG.md")


@pytest.mark.parametrize(
    "files, kwargs, passes",
    [
        ([SRC, FRAG], {}, True),
        ([("modified", "docs/a.md")], {}, True),
        ([SRC], {}, False),
        ([SRC, ("modified", "changelog.d/1.fixed.md")], {}, False),
        # Renaming another change's fragment adds no entry.
        (
            [SRC, ("renamed", "changelog.d/+a.fixed.md", "changelog.d/a.md")],
            {},
            False,
        ),
        ([("removed", "src/virgil/a.py")], {}, False),
        ([("renamed", "scripts/a.py", "src/virgil/a.py")], {}, False),
        ([SRC], {"body": "Intro\r\nchangelog: none a refactor\r\n"}, True),
        ([SRC], {"body": "changelog: none\r\nbecause"}, False),
        ([SRC], {"body": "I could write changelog: none here"}, False),
        # The documents' placeholder is not a reason.
        ([SRC], {"body": "changelog: none <reason>"}, False),
        (
            [SRC],
            {"body": "changelog: none $(touch pwned) `touch pwned`"},
            True,
        ),
        ([LOG], {}, False),
        ([LOG, SRC], {"head": "release-1.2.0"}, True),
        ([SRC], {"head": "release-1.2.0"}, False),
        ([SRC, FRAG], {"fail": True}, False),
    ],
)
def test_the_changelog_job(tmp_path, files, kwargs, passes):
    run = _run_changelog(tmp_path, files, **kwargs)
    # 1 exactly: a missing tool (127) is not the job refusing.
    assert run.returncode == (0 if passes else 1), run.stdout + run.stderr
    assert not (tmp_path / "pwned").exists()


def test_the_release_documents_name_every_attestation():
    template = _read(".github/ISSUE_TEMPLATE/release.md")
    contributing = _read("CONTRIBUTING.md")
    # The lines publish.yml reads from the release notes.
    for key in ("evidence-gate", "docs-examples", "known-issue", "lock-stale"):
        assert f"`{key}:`" in template
        assert f"\n{key}: " in contributing
    assert "\ncarbon-gate: skip " in contributing  # check_carbon_fresh.py's
