"""Join the float64 legs' JUnit reports into one file (tests.yml).

    MATRIX=<matrix json> python3 .github/scripts/join_junit.py DIR [OUT.xml]

virgil-validation reads one x64 report from main,
``virgil-evidence-ubuntu-latest-py3.12-x641``, which this builds (a fixed
name that does not follow the runner image). ``MATRIX``
is the matrix job's output: every float64 leg in it must have a report
(``DIR/junit-<leg id>/junit-evidence.xml``) with tests run and no failure or
error, so that a crashed shard cannot publish partial evidence under the usual
name.

Without ``OUT.xml``, nothing is written and every leg of the matrix, float32
too, must pass the same test: pytest exits 0 when every test is skipped.
"""

import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

matrix = json.loads(os.environ["MATRIX"])["include"]
out = sys.argv[2] if len(sys.argv) > 2 else None
legs = [j["id"] for j in matrix if out is None or j["x64"] == "1"]
joined = ET.Element("testsuites")
bad = [] if legs else ["the matrix has no leg to check"]
for leg in legs:
    path = Path(sys.argv[1], f"junit-{leg}", "junit-evidence.xml")
    root = ET.parse(path).getroot() if path.is_file() else ET.Element("none")
    total = {
        key: sum(int(s.get(key, 0)) for s in root.iter("testsuite"))
        for key in ("tests", "skipped", "failures", "errors")
    }
    if total["tests"] - total["skipped"] <= 0:
        bad.append(f"leg {leg}: no tests ran")
    # pytest-xdist still writes a report when it drops the rest of a shard.
    elif failed := total["failures"] + total["errors"]:
        bad.append(f"leg {leg}: its report records {failed} failures")
    else:
        joined.extend(root if root.tag == "testsuites" else [root])
if bad:
    sys.exit("\n".join(bad))
if out:
    ET.ElementTree(joined).write(out, encoding="utf-8", xml_declaration=True)
print(len(joined), "suites")
