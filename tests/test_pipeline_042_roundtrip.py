"""Run folders written by virgil 0.4.2 still load and resume.

``tests/data/pipeline_0.4.2`` holds one tiny run folder per pipeline, written
at the 0.4.2 tag by ``make_fixture.py`` (PNG and notebook files are empty
placeholders; the input OIFITS file is kept so the data hash can be rebuilt).
Loading must work, a resumed run must raise no ``ConfigMismatchError`` and
rerun no stage, and the regenerated summary must carry the same checks.
"""

import json
import shutil
from pathlib import Path

import jax
import pytest

pytest.importorskip("h5py")

from virgil.pipeline import (  # noqa: E402
    BinaryPipeline,
    DiskPipeline,
    ImagingPipeline,
    OrbitPipeline,
    StarPipeline,
    _core,
    load,
)

FIXTURE = Path(__file__).parent / "data" / "pipeline_0.4.2"
CASES = {
    "binary": (BinaryPipeline, None),
    "star": (StarPipeline, None),
    "disk_gp": (DiskPipeline, None),
    "disk_rings": (DiskPipeline, "rings"),
    "image": (ImagingPipeline, None),
    "orbit": (OrbitPipeline, None),
}


def _checks(path):
    summary = json.loads((path / "summary.json").read_text())
    checks = [(c["name"], c["status"]) for c in summary["checks"]]
    return summary["status"], checks


@pytest.mark.parametrize("name", CASES)
def test_a_042_run_folder_loads_and_resumes_without_rerunning(
    name, tmp_path, monkeypatch
):
    cls, model = CASES[name]
    case = tmp_path / name
    shutil.copytree(FIXTURE / name, case)
    run = case / "run"
    result = load(run)
    assert result.status == "complete"
    assert [c.name for c in result.checks]
    before = _checks(run)

    record = json.loads((run / "run.json").read_text())
    inputs = sorted((case / "input").glob("*.oifits"))

    def never(*args, **kwargs):
        raise AssertionError("a stage was rerun")

    monkeypatch.setattr(_core._Pipeline, "_run_stage", never)
    # The data hash is of the float32 arrays 0.4.2 hashed: read them as then.
    with jax.enable_x64(False):
        pipeline = cls.from_oifits(
            inputs, *([model] if model else []), output=run, **record["config"]
        )
        pipeline.run()  # no ConfigMismatchError
    assert _checks(run) == before
