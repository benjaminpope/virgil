"""The ``release-gate`` job of tests.yml: pass only if nothing was skipped.

    NEEDS=<toJSON(needs)> MATRIX=<matrix json> EVENT=... NIGHTLY=... TIER=... \\
        python3 .github/scripts/release_gate.py JUNIT_DIR

Fails (exit 1, one line per problem) unless every required job finished
``success`` and nothing else is in ``needs``, the reusable workflows really
ran their jobs, the matrix is the full tier, and every leg ran tests.
publish.yml checks only this job (check_release_gate.py). Standard library only.
"""

import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

REQUIRED = ("matrix", "build", "package", "lint", "docs", "x64-evidence")
# Reusable workflows report `success` when their inner jobs skip; each sets
# these outputs to "true" in its last step, so an empty one means it did not run.
OUTPUTS = {"lint": ("ruff_ok", "checks_ok"), "docs": ("docs_ok",)}

_spec = importlib.util.spec_from_file_location(
    "ci_matrix", Path(__file__).with_name("ci_matrix.py")
)
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)


def _id(leg):
    return leg["id"]


def leg_ids(matrix):
    return sorted(map(_id, matrix["include"]))


def executed_tests(path):
    """Tests run (not skipped) in a JUnit file; None if it does not exist."""
    if not Path(path).is_file():
        return None
    return sum(
        int(s.get("tests", 0)) - int(s.get("skipped", 0))
        for s in ET.parse(path).getroot().iter("testsuite")
    )


def problems(needs, matrix, expected, counts, tier):
    """Why the run is not a release; [] if it is.

    ``needs``: the ``needs`` context; ``matrix``: what the matrix job
    produced; ``expected``: ``ci_matrix.choose`` for the same inputs;
    ``counts``: leg id to executed tests (None if no report); ``tier``:
    ``ci_matrix.tier_of`` of the event.
    """
    out = []
    for name in REQUIRED:
        result = needs.get(name, {}).get("result", "missing")
        if result != "success":
            out.append(f"job {name}: {result}, not success")
    out += [
        f"unexpected job in needs: {n}" for n in needs if n not in REQUIRED
    ]
    for name, keys in OUTPUTS.items():
        outputs = needs.get(name, {}).get("outputs") or {}
        out += [
            f"{name}: output {k} is {outputs.get(k)!r}, not 'true'"
            for k in keys
            if outputs.get(k) != "true"
        ]
    if tier not in ("full", "nightly"):
        out.append(f"tier is {tier}, not full or nightly")
    ids, want = leg_ids(matrix), leg_ids(expected)
    if not want:
        out.append("the expected matrix is empty")
    if ids != want:
        out.append(
            f"matrix legs differ from the {tier} tier: "
            f"missing {sorted(set(want) - set(ids))}, "
            f"extra {sorted(set(ids) - set(want))}, "
            f"{len(ids)} legs against {len(want)}"
        )
    elif sorted(matrix["include"], key=_id) != sorted(
        expected["include"], key=_id
    ):
        # The id omits the test-selection flags (integration, acceptance).
        out.append("a matrix leg differs from the expected one in its flags")
    legs = expected["include"]
    # What the support policy promises: a platform, float64, the floors, and
    # more than one Python.
    if not any(j["os"].startswith("macos") for j in legs):
        out.append("the full tier has no macOS leg")
    if not any(j["x64"] == "1" for j in legs):
        out.append("the full tier has no float64 leg")
    for x64, label in (("0", "float32"), ("1", "float64")):
        if not any(
            j["x64"] == x64
            and j.get("integration")
            and not j.get("skip_acceptance")
            and not j.get("fast_only")
            for j in legs
        ):
            out.append(
                f"no {label} leg runs the integration and acceptance tests"
            )
    if not any(j.get("lowest") for j in legs):
        out.append("the full tier has no dependency-floor leg")
    if len({j["python-version"] for j in legs}) < 2:
        out.append("the full tier covers one Python version only")
    for leg in want:
        if (counts.get(leg) or 0) <= 0:
            out.append(f"leg {leg}: {counts.get(leg)} tests ran")
    return out


def main(junit_dir):
    event = os.environ["EVENT"]
    if os.environ["NIGHTLY"] == "true":
        event = "schedule"
    tier = os.environ["TIER"]
    expected = ci.choose(event, tier=tier)
    counts = {
        leg: executed_tests(f"{junit_dir}/junit-{leg}/junit-evidence.xml")
        for leg in leg_ids(expected)
    }
    found = problems(
        json.loads(os.environ["NEEDS"]),
        json.loads(os.environ["MATRIX"] or '{"include": []}'),
        expected,
        counts,
        ci.tier_of(event, tier=tier),
    )
    print("\n".join(found) or "release gate: every check passed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
