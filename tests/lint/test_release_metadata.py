"""Release metadata: CITATION parity and changelog fragments.

Pure stdlib: nothing here compiles JAX.
"""

import re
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


def test_the_release_documents_name_every_attestation():
    template = _read(".github/ISSUE_TEMPLATE/release.md")
    contributing = _read("CONTRIBUTING.md")
    # The lines publish.yml reads from the release notes.
    for key in ("evidence-gate", "docs-examples", "known-issue", "lock-stale"):
        assert f"`{key}:`" in template
        assert f"\n{key}: " in contributing
    assert "\ncarbon-gate: skip " in contributing  # check_carbon_fresh.py's
