"""Join the float64 legs' JUnit reports into one file (tests.yml).

    MATRIX=<matrix json> python3 .github/scripts/join_junit.py DIR OUT.xml

virgil-validation reads one x64 report from main,
``virgil-evidence-ubuntu-latest-py3.12-x641``, which this builds (a fixed
name that does not follow the runner image). ``MATRIX``
is the matrix job's output: every float64 leg in it must have a report
(``DIR/junit-<leg id>/junit-evidence.xml``) with tests run and no failure or
error, so that a crashed shard cannot publish partial evidence under the usual
name.
"""

import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "release_gate", Path(__file__).with_name("release_gate.py")
)
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

legs = [
    j["id"]
    for j in json.loads(os.environ["MATRIX"])["include"]
    if j["x64"] == "1"
]
joined = ET.Element("testsuites")
bad = [] if legs else ["the matrix has no float64 leg"]
for leg in legs:
    path = Path(sys.argv[1], f"junit-{leg}", "junit-evidence.xml")
    ran = gate.executed_tests(path)
    if (ran or 0) <= 0:
        bad.append(f"leg {leg}: {ran} tests ran")
        continue
    # pytest-xdist still writes a report when it drops the rest of a shard.
    if failed := gate.failed_tests(path):
        bad.append(f"leg {leg}: its report records {failed} failures")
        continue
    root = ET.parse(path).getroot()
    joined.extend(root if root.tag == "testsuites" else [root])
if bad:
    sys.exit("\n".join(bad))
ET.ElementTree(joined).write(
    sys.argv[2], encoding="utf-8", xml_declaration=True
)
print(len(joined), "suites")
