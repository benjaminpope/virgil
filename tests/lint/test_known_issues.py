"""tests/known_issues.toml: every entry complete, unexpired and still collecting."""

import ast
import builtins
import datetime
import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "tests" / "known_issues.toml"
MAX_ENTRIES = 10
MAX_TERM = datetime.timedelta(days=183)  # six months
FIELDS = {"test", "configs", "issue", "signed_off", "expires", "reason"}
OPTIONAL = {"raises"}


def problems(entries, today, max_entries=MAX_ENTRIES):
    """Messages for each malformed or expired entry (empty when all is well)."""
    out = []
    if len(entries) > max_entries:
        out.append(f"{len(entries)} entries; the cap is {max_entries}")
    for i, e in enumerate(entries):
        name = e.get("test", f"entry {i}")
        missing = FIELDS - e.keys()
        extra = e.keys() - FIELDS - OPTIONAL
        if missing:
            out.append(f"{name}: missing {sorted(missing)}")
        if extra:
            out.append(f"{name}: unknown fields {sorted(extra)}")
        if missing:
            continue
        for key in ("signed_off", "expires"):
            if type(e[key]) is not datetime.date:
                out.append(f"{name}: {key} must be a TOML date")
        if type(e["issue"]) is not int or e["issue"] <= 0:
            out.append(f"{name}: issue must be a number")
        if not isinstance(e["configs"], list) or not (
            e["configs"] and all(isinstance(c, str) for c in e["configs"])
        ):
            out.append(f"{name}: configs must be a list of globs")
        if "::" not in e["test"]:
            out.append(f"{name}: test must be a node id")
        raises = getattr(builtins, e.get("raises", "Exception"), None)
        if not (
            isinstance(raises, type) and issubclass(raises, BaseException)
        ):
            out.append(f"{name}: raises is not a builtin exception")
        if isinstance(e["expires"], datetime.date) and isinstance(
            e["signed_off"], datetime.date
        ):
            if e["expires"] <= e["signed_off"]:
                out.append(f"{name}: expires before it was signed off")
            if e["expires"] < today:
                out.append(f"{name}: expired on {e['expires']}")
            if e["expires"] > e["signed_off"] + MAX_TERM:
                out.append(f"{name}: expires over 6 months after sign-off")
    ids = [e.get("test") for e in entries]
    out += [f"{t}: listed twice" for t in set(ids) if ids.count(t) > 1]
    return out


def _entries():
    return tomllib.loads(REGISTRY.read_text()).get("issue", [])


def _collect(tmp_path, source):
    """Collect a one-file suite under tests/conftest.py as a plugin."""
    (tmp_path / "test_case.py").write_text(source)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tests")}
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "conftest"]
        + ["--collect-only", "-q", "-p", "no:cacheprovider", "-W", "ignore"]
        + ["--rootdir", str(tmp_path), str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )


def test_an_inline_non_strict_xfail_fails_the_session(tmp_path):
    body = "import pytest\n@pytest.mark.xfail\ndef test_a():\n    assert 0\n"
    run = _collect(tmp_path, body)
    assert run.returncode == 4
    assert "known_issues.toml" in run.stderr + run.stdout


def test_a_bad_entry_is_reported():
    today = datetime.date.today()
    late = {
        "test": "a::b",
        "issue": 1,
        "reason": "r",
        "configs": ["*"],
        "signed_off": today,
        "expires": today + datetime.timedelta(days=730),
    }
    assert problems([{"test": "a::b"}], today)
    assert any("6 months" in p for p in problems([late], today))
    assert any("cap" in p for p in problems([late], today, max_entries=0))


def test_the_registry_is_valid_today():
    assert problems(_entries(), datetime.date.today()) == []


def _defined(path, names):
    """Whether the dotted ``names`` (class..., function) are defined in ``path``."""
    body = ast.parse(path.read_text()).body
    for name in names:
        node = next(
            (
                n
                for n in body
                if isinstance(n, (ast.ClassDef, ast.FunctionDef))
                and n.name == name
            ),
            None,
        )
        if node is None:
            return False
        body = node.body
    return True


def _listed(nodeid):
    """Node ids a collection run lists under ``nodeid`` (empty if the module
    is skipped for a missing optional import in this environment)."""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "--collect-only"]
        + ["-q", "-p", "no:cacheprovider", "-W", "ignore", nodeid],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return {line for line in run.stdout.splitlines() if "::" in line}


def test_every_registered_id_still_collects():
    """The file and function exist; a parametrized id is among the collected ids
    (checked only where the module's optional imports are installed)."""
    for entry in _entries():
        path, *names = entry["test"].split("::")
        names[-1] = names[-1].split("[")[0]
        assert (ROOT / path).is_file(), entry["test"]
        assert _defined(ROOT / path, names), entry["test"]
        if "[" in entry["test"]:
            base = entry["test"].split("[")[0]
            listed = _listed(base)
            assert not listed or entry["test"] in listed, entry["test"]
