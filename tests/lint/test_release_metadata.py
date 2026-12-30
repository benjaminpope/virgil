"""Release metadata: CITATION parity and changelog fragments.

Pure stdlib: nothing here compiles JAX.
"""

import re
import tomllib
from pathlib import Path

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
