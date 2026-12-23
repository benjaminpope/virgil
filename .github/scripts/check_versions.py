"""Print this environment's Python, jax and jaxlib versions and check them.

    .venv/bin/python .github/scripts/check_versions.py --python 3.12 [--jax lock|lowest]

Run with the interpreter under test. Fails (exit 1, one line per problem) if
it is not the requested minor version of Python or, with ``--jax``, if jax or
jaxlib is not the version the job asked for: uv.lock's (``lock``) or
pyproject.toml's lower bound (``lowest``). Standard library only.
"""

import argparse
import platform
import re
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("jax", "jaxlib")


def allowed(source, root=ROOT):
    """``{package: versions}`` that a job installing from ``source`` may have."""
    if source == "lock":
        locked = tomllib.loads((root / "uv.lock").read_text())["package"]
        return {
            name: {p["version"] for p in locked if p["name"] == name}
            for name in PACKAGES
        }
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    floor = next(
        m[1]
        for dependency in project["dependencies"]
        if (m := re.fullmatch(r"jax>=([\d.]+)", dependency))
    )
    # jax pins its jaxlib to at most its own version, so the newest jaxlib
    # that the oldest jax accepts is that version.
    return {name: {floor} for name in PACKAGES}


def problems(python, installed, asked_python, asked=None):
    """Why the environment is not the one asked for; [] if it is.

    ``python``: the interpreter's full version; ``installed``: package to
    version; ``asked_python``: ``major.minor``; ``asked``: ``allowed()``'s
    result, or None to leave the packages unchecked.
    """
    out = []
    if python.rsplit(".", 1)[0] != asked_python:
        out.append(f"Python is {python}, asked for {asked_python}")
    for name, versions in (asked or {}).items():
        if installed[name] not in versions:
            out.append(
                f"{name} is {installed[name]}, asked for {sorted(versions)}"
            )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", required=True)
    parser.add_argument("--jax", choices=("lock", "lowest"))
    args = parser.parse_args(argv)
    python = platform.python_version()
    installed = {name: version(name) for name in PACKAGES}
    print(
        f"Python {python}, "
        + ", ".join(f"{name} {v}" for name, v in installed.items())
    )
    asked = allowed(args.jax) if args.jax else None
    found = problems(python, installed, args.python, asked)
    for line in found:
        print(f"::error::{line}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
