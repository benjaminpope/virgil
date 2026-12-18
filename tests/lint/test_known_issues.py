"""tests/known_issues.toml: every entry complete, unexpired and still collecting."""

import ast
import builtins
import datetime
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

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


def _good(**kw):
    e = {
        "test": "tests/test_x.py::test_y",
        "configs": ["*"],
        "issue": 1,
        "signed_off": datetime.date(2026, 12, 17),
        "expires": datetime.date(2027, 3, 31),
        "reason": "r",
    }
    return {**e, **kw}


TODAY = datetime.date(2026, 12, 18)


def test_a_complete_entry_passes():
    assert problems([_good()], TODAY) == []


def test_an_expired_entry_fails():
    (msg,) = problems(
        [
            _good(
                signed_off=datetime.date(2026, 12, 1),
                expires=datetime.date(2026, 12, 17),
            )
        ],
        TODAY,
    )
    assert "expired on 2026-12-17" in msg


@pytest.mark.parametrize("field", sorted(FIELDS))
def test_a_missing_field_fails(field):
    e = _good()
    del e[field]
    assert any("missing" in m for m in problems([e], TODAY))


def test_a_string_date_fails():
    assert problems([_good(expires="2027-03-31")], TODAY)


def test_the_cap_is_enforced():
    entries = [_good(test=f"tests/test_x.py::test_{i}") for i in range(3)]
    assert any(
        "cap is 2" in m for m in problems(entries, TODAY, max_entries=2)
    )


def test_a_string_for_configs_fails():
    assert problems([_good(configs="ubuntu-latest-*")], TODAY)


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


@pytest.mark.parametrize(
    "mark",
    [
        "@pytest.mark.xfail",
        "@pytest.mark.xfail(strict=False)",
        "@pytest.mark.xfail(reason='r')",
        "@mark.xfail(reason='r')",
        "@alias(reason='r')",
        "@pytest.mark.parametrize('x', [pytest.param(1, marks=pytest.mark.xfail)])",
    ],
)
def test_an_inline_non_strict_xfail_fails_the_session(tmp_path, mark):
    body = (
        "import pytest\nfrom pytest import mark\nalias = pytest.mark.xfail\n"
        f"{mark}\ndef test_a(x):\n    assert False\n"
    )
    run = _collect(tmp_path, body)
    assert (
        run.returncode == 4 and "known_issues.toml" in run.stderr + run.stdout
    )


def test_a_strict_xfail_pin_is_allowed(tmp_path):
    body = (
        "import pytest\n@pytest.mark.xfail(strict=True, reason='r')\n"
        "def test_a():\n    assert False\n"
    )
    assert _collect(tmp_path, body).returncode == 0


def test_an_expiry_over_six_months_after_sign_off_fails():
    assert problems([_good(expires=datetime.date(2027, 6, 30))], TODAY)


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
