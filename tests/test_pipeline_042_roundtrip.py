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
    cli,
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


def _artefacts(result, run, name):
    """Open every artefact of the run folder that its pipeline wrote."""
    assert result.describe()
    if (run / "data" / "processed.oifits").exists():
        assert result.data() is not None
    for sub in sorted((run / "models").glob("*")):
        if sub.name in ("best", "uniform", "limb_darkened"):
            which = None if sub.name == "best" else sub.name
            assert result.model(which) is not None
            assert result.model_values(which)
            assert result.fit_result(which) is not None
    if (run / "samples.h5").exists():
        assert result.samples() and result.sample_stats()
    if (run / "grids.h5").exists() and name != "image":  # not grid()s
        assert result.grid()
    for kind in ("mean", "sigma"):
        if (run / "images" / f"{kind}.fits").exists():
            assert result.image(kind) is not None
    if (run / "stages" / "search" / "aliases.json").exists():
        assert result.aliases() is not None


def _assert_same(a, b, where="summary"):
    """Equal, with the same keys in the same order; floats to 1e-9 relative.

    A last-bit difference in a quantile between platforms is not a rerun.
    """
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), where
        for key in a:
            _assert_same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_same(x, y, f"{where}[{i}]")
    elif isinstance(a, float):
        assert isinstance(b, float) and a == pytest.approx(
            b, rel=1e-9, abs=0
        ), where
    else:
        assert a == b and type(a) is type(b), where


@pytest.mark.parametrize("name", CASES)
def test_a_042_run_folder_loads_and_resumes_without_rerunning(
    name, tmp_path, monkeypatch
):
    cls, model = CASES[name]
    case = tmp_path / name
    shutil.copytree(FIXTURE / name, case)
    run = case / "run"
    assert cli.main(["validate", str(run)]) == 0
    result = load(run)
    assert result.status == "complete"
    assert [c.name for c in result.checks]
    _artefacts(result, run, name)
    # 0.4.2 worded this message more strongly; the check is unchanged.
    before = (run / "summary.json").read_text()
    before = before.replace(
        "is inaccurate; use a finer", "may be inaccurate; use a finer"
    )

    record = json.loads((run / "run.json").read_text())
    # Only the orbit keeps its inputs: the others' data are in the run folder.
    inputs = sorted((case / "input").glob("*.oifits")) or [
        run / "data" / "processed.oifits"
    ]

    def never(*args, **kwargs):
        raise AssertionError("a stage was rerun")

    monkeypatch.setattr(_core._Pipeline, "_run_stage", never)
    # The data and model hashes depend on the float width the run used.
    with jax.enable_x64(bool(record["provenance"]["x64"])):
        pipeline = cls.from_oifits(
            inputs, *([model] if model else []), output=run, **record["config"]
        )
        pipeline.run()  # no ConfigMismatchError
        # Every output a stage declares now was recorded by 0.4.2.
        for stage in pipeline._stages():
            assert set(stage.outputs) <= set(
                record["stages"][stage.name]["outputs"]
            )
    _assert_same(
        json.loads((run / "summary.json").read_text()), json.loads(before)
    )
    assert cli.main(["validate", str(run)]) == 0
