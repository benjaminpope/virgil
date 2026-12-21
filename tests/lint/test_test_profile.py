"""The per-test profile of tests/_compiles.py and its CI table (scripts/update_test_durations.py)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import jax

from tests._compiles import TestProfiler

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "update_test_durations", ROOT / "scripts" / "update_test_durations.py"
)
upd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upd)


def _profiler(monkeypatch, tmp_path):
    monkeypatch.setattr(
        jax.monitoring, "register_event_duration_secs_listener", lambda f: None
    )
    monkeypatch.chdir(tmp_path)
    return TestProfiler()


def test_a_cache_hit_counts_as_cached_not_compiled(monkeypatch, tmp_path):
    p = _profiler(monkeypatch, tmp_path)
    p._event("/jax/core/compile/backend_compile_duration", 2.0)  # cold
    p._event("/jax/compilation_cache/cache_retrieval_time_sec", 0.1)
    p._event("/jax/core/compile/backend_compile_duration", 0.3)  # the hit
    p._event("/jax/core/compile/jaxpr_trace_duration", 0.5)
    p._event("/jax/core/compile/jaxpr_to_mlir_module_duration", 0.25)
    assert (p.compiles, p.compile_s) == (1, 2.0)
    assert (p.cached, p.cache_s) == (1, 0.3)
    assert p.trace_s == 0.75


def test_rows_strip_the_group_suffix_and_skips_leave_none(
    monkeypatch, tmp_path
):
    p = _profiler(monkeypatch, tmp_path)
    p._start()
    p._finish(SimpleNamespace(nodeid="tests/test_a.py::test_x[1]@grp"))
    p._start()
    p._skipped = True
    p._finish(SimpleNamespace(nodeid="tests/test_a.py::test_skipped"))
    rows = [json.loads(line) for line in Path(p.path).read_text().splitlines()]
    assert [r["test"] for r in rows] == ["tests/test_a.py::test_x[1]"]


def test_peak_is_not_below_a_high_water_rise(monkeypatch, tmp_path):
    p = _profiler(monkeypatch, tmp_path)
    p._start()
    marks = iter([p._t0[3] + 100.0])
    monkeypatch.setattr(p, "_maxrss_mb", lambda: next(marks))
    p._finish(SimpleNamespace(nodeid="tests/test_a.py::test_y"))
    row = json.loads(Path(p.path).read_text())
    assert row["rise_mb"] == 100.0
    assert row["peak_mb"] >= row["rise_mb"]


def _row(test, **kw):
    base = dict(
        wall_s=1, compile_s=0, compiles=0, trace_s=0, cache_s=0, cached=0,
        peak_mb=100, rise_mb=0,
    )  # fmt: skip
    return json.dumps({"test": test, **base, **kw})


def test_table_survives_truncation_escapes_pipes_and_ranks_rise(tmp_path):
    f = tmp_path / "test-profile-1.jsonl"
    f.write_text(
        "\n".join(
            [
                _row("a.py::big", peak_mb=3000, rise_mb=2500, compile_s=5),
                _row("a.py::p[a|b]@grp", peak_mb=3010, rise_mb=10),
                *(_row(f"a.py::t{i}", peak_mb=3010) for i in range(60)),
                _row("a.py::big", peak_mb=3000, rise_mb=2500, cached=2),
                '{"test": "a.py::killed", "wall_s',  # a killed worker's last write
            ]
        )
    )
    text = upd.profile_table([f])
    sections = text.split("**Top 50")
    assert "a.py::big" not in sections[2]  # evicted by peak, as expected
    assert "a.py::big" in sections[3]  # first by rise
    assert "p[a\\|b]" in text and "@grp" not in text
    assert "killed" not in text
