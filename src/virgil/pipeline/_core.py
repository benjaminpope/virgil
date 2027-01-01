"""The base class of the pipelines: settings, stages, resume and ``run.json``."""

from __future__ import annotations

import copy
import dataclasses
import datetime
import importlib.metadata
import json
import platform
import shutil
import time
import traceback
import warnings
from pathlib import Path
from typing import Callable

import numpy as onp

from .._deprecate import CheckWarning
from . import _io
from ._checks import stage_warning_checks, worst_status

SCHEMA = _io.SCHEMA

# Files and folders a run owns, removed by run(resume=False).
_OWNED = (
    "run.json",
    "summary.json",
    "grids.h5",
    "samples.h5",
    "quicklook.ipynb",
    "quicklook.log",
    "data",
    "models",
    "plots",
    "stages",
)


class ConfigMismatchError(ValueError):
    """Resuming a run whose stored configuration differs from this one."""


@dataclasses.dataclass(frozen=True)
class Stage:
    """One step of a pipeline.

    Attributes
    ----------
    name : str
        Stage name, as in the pipeline's ``STAGES``.
    run : callable
        ``run(pipeline) -> dict``: does the work, writes its outputs, and
        returns the stage report (JSON-ready key numbers), which is written
        to ``stages/<name>/report.json``.
    outputs : tuple of str
        Paths, relative to the run folder, the stage must leave behind. A
        completed stage whose outputs are all present is skipped on resume.
    """

    name: str
    run: Callable
    outputs: tuple = ()


def _record_warnings(stage, caught):
    """Caught warnings as ``{"stage", "category", "message"}`` dicts.

    A `CheckWarning` also gives ``check`` and ``counts``, which the checks
    read in place of the message.
    """
    seen, out = set(), []
    for w in caught:
        # ResourceWarning reports whichever object the garbage collector
        # finalized during the stage, not anything the stage did.
        if issubclass(w.category, ResourceWarning):
            continue
        message = str(w.message)
        if message in seen:
            continue
        seen.add(message)
        record = {
            "stage": stage,
            "category": w.category.__name__,
            "message": message,
        }
        if isinstance(w.message, CheckWarning):
            record.update(check=w.message.check, counts=w.message.counts)
        out.append(record)
    return out


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds"
    )


def _version(dist):
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def provenance():
    """Versions and platform of this process, for ``run.json``."""
    import jax

    from .._precision import _active_device

    return {
        "virgil": _version("virgil-astro"),
        "jax": _version("jax"),
        "jaxlib": _version("jaxlib"),
        "numpyro": _version("numpyro"),
        "numpy": _version("numpy"),
        "equinox": _version("equinox"),
        "zodiax": _version("zodiax"),
        "h5py": _version("h5py"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "backend": jax.default_backend(),
        # the default device when the run started, which backend does not
        # follow; float64 stages still use the CPU
        "device": _active_device().platform,
        "x64": bool(jax.config.jax_enable_x64),
    }


def _normalize(settings):
    """Settings as JSON would return them (tuples become lists)."""
    return json.loads(json.dumps(_io.clean_json(settings)))


def _refuse_bispectrum(data):
    """Raise if ``data``, or anything nested in it, has a bispectrum."""
    if isinstance(data, (dict, list, tuple)):
        for item in data.values() if isinstance(data, dict) else data:
            _refuse_bispectrum(item)
    elif any(b.kind == "bispectrum" for b in getattr(data, "extras", ())):
        raise ValueError(
            "The pipelines do not support bispectrum data "
            "(OIData.with_bispectrum): fit it with virgil.fitting.fit, or give "
            "the pipeline the closure-phase data."
        )


class _Pipeline:
    """Shared machinery of the pipelines; subclasses set the class
    attributes and ``_stages()``."""

    NAME = ""
    STABILITY = "provisional"
    STAGES: tuple = ()
    _DEFAULTS: dict = {}
    # Folders a run of this pipeline owns besides ``_OWNED``.
    _OWNED_EXTRA: tuple = ()
    _progress = False  # set by run(); not a setting, so never resumed
    # The config key that fills the second argument of ``from_oifits`` when
    # that is not the model (the orbit pipeline's ``metadata``).
    _SECOND_KEY = None

    def __init__(self, data, model=None, *, output="run", **settings):
        _refuse_bispectrum(data)
        self.data = data
        self.model = self._default_model() if model is None else model
        self.output = Path(output)
        self._processed = None
        unknown = sorted(set(settings) - set(self._DEFAULTS))
        if unknown:
            raise TypeError(
                f"{type(self).__name__} got unknown settings {unknown}; valid "
                f"settings are {sorted(self._DEFAULTS)}."
            )
        resolved = self.defaults()
        resolved.update(settings)
        self.settings = _normalize(resolved)
        self._validate(self.settings)
        _io.require_extra("h5py")
        self.inputs = getattr(self, "_input_paths", None)

    # --- settings -------------------------------------------------------

    @classmethod
    def defaults(cls):
        """The default settings, as a new dict."""
        return copy.deepcopy(cls._DEFAULTS)

    @classmethod
    def _validate(cls, settings):
        """Raise ``ValueError`` for invalid settings."""

    @classmethod
    def from_oifits(cls, paths, model=None, *, output="run", **settings):
        """Build a pipeline from OIFITS files.

        Parameters
        ----------
        paths : str, os.PathLike or list of them
            OIFITS files, read together into one ``OIData``.
        model : SourceModel, optional
            Model template (default: the pipeline's canonical model).
        output : str or os.PathLike, optional
            Run folder.
        **settings
            Settings overriding the defaults.
        """
        from ..oidata import OIData

        paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
        if not paths:
            raise ValueError(
                f"{cls.__name__}.from_oifits needs at least one OIFITS file; "
                "got an empty list."
            )
        data = OIData(
            [str(p) for p in paths] if len(paths) > 1 else str(paths[0])
        )
        pipeline = cls.__new__(cls)
        pipeline._input_paths = [str(Path(p).resolve()) for p in paths]
        cls.__init__(pipeline, data, model, output=output, **settings)
        return pipeline

    @classmethod
    def from_config(cls, path, model=None, **overrides):
        """Build a pipeline from a JSON config file.

        The file holds ``{"data": [OIFITS paths], "output": folder,
        "settings": {...}}``; paths are relative to the file. Settings
        resolve as defaults, then the file, then ``overrides`` (which may
        also give ``output``).
        """
        path = Path(path)
        config = _io.read_json(path)
        known = {"pipeline", "data", "output", "settings", cls._SECOND_KEY}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}.")
        if config.get("pipeline", cls.NAME) != cls.NAME:
            raise ValueError(
                f"{path} is a {config['pipeline']!r} config, not {cls.NAME!r}."
            )
        data = config["data"]
        data = [data] if isinstance(data, str) else data
        paths = [path.parent / p for p in data]
        settings = dict(config.get("settings", {}))
        output = overrides.pop("output", config.get("output", "run"))
        settings.update(overrides)
        if not Path(output).is_absolute() and "output" in config:
            output = path.parent / output
        if model is None and cls._SECOND_KEY:
            model = config.get(cls._SECOND_KEY)
        return cls.from_oifits(paths, model, output=output, **settings)

    # --- shared state, rebuilt on demand so that resume works ------------

    @property
    def processed(self):
        """The data after the ``wavel_range`` and ``error_floor`` settings."""
        if self._processed is None:
            data = self.data
            s = self.settings
            if s["wavel_range"] is not None:
                data = data.select(*s["wavel_range"])
            if s["error_floor"] is not None:
                data = data.with_error_floor(absolute=s["error_floor"])
            self._processed = data
        return self._processed

    def _noise(self):
        """Log-uniform error-scale priors with ``error_scale="fit"``, else None."""
        import numpyro.distributions as dist

        if self.settings["error_scale"] != "fit":
            return None
        noise = {"vis_scale": dist.LogUniform(0.1, 10.0)}
        if onp.asarray(self.processed.phi).size:
            noise["phi_scale"] = dist.LogUniform(0.1, 10.0)
        return noise

    def _report(self, stage):
        return _io.read_json(self.output / "stages" / stage / "report.json")

    # --- running --------------------------------------------------------

    def _stages(self):
        raise NotImplementedError

    def _default_model(self):
        raise NotImplementedError

    def _summarize(self, reports):
        """``(sections, checks)`` from the stage reports so far."""
        raise NotImplementedError

    def _data_fingerprint(self):
        """The hash of the data, for ``run.json`` and the resume check."""
        return _io.data_fingerprint(self.data)

    def _input_files(self):
        """The input files for ``run.json``: ``{"path", "sha256", ...}``."""
        return [
            {"path": p, "sha256": _io.sha256_file(p)}
            for p in self.inputs or []
        ]

    def _model_digest(self):
        try:
            spec, arrays = _io.model_spec(self.model)
        except _io.ModelSpecError:
            return {"class": type(self.model).__name__, "digest": None}
        return {
            "class": type(self.model).__name__,
            "digest": _io.spec_digest(spec, arrays),
        }

    def _check_resume(self, record):
        stored = self.defaults()
        config = record.get("config", {})
        gone = sorted(set(config) - set(self._DEFAULTS))
        if gone:
            warnings.warn(
                f"{self.output} recorded settings that no longer exist, "
                f"ignored: {gone}.",
                UserWarning,
                stacklevel=3,
            )
        stored.update({k: v for k, v in config.items() if k in self._DEFAULTS})
        stored = _normalize(stored)
        diffs = [
            f"{key}: stored {stored.get(key)!r}, now {self.settings.get(key)!r}"
            for key in sorted(set(stored) | set(self.settings))
            if stored.get(key) != self.settings.get(key)
        ]
        stored_hash = record["inputs"]["data_sha256"]
        if stored_hash != self._data_fingerprint():
            # A 0.4.2 folder holds the old, platform-dependent hash: accept
            # it on the platform that wrote it, and store the portable one.
            with _io.legacy_fingerprints():
                legacy = self._data_fingerprint()
            if stored_hash == legacy:
                record["inputs"]["data_sha256"] = self._data_fingerprint()
            else:
                diffs.append("the data differ")
        if record.get("model") != self._model_digest():
            diffs.append("the model template differs")
        if record.get("pipeline") != self.NAME:
            diffs.append(
                f"pipeline {record.get('pipeline')!r} != {self.NAME!r}"
            )
        if diffs:
            raise ConfigMismatchError(
                f"{self.output} holds a run with a different configuration "
                f"({'; '.join(diffs)}). Use a new output folder, or "
                "run(resume=False) to start this one over."
            )

    def _write_record(self, record):
        record["updated"] = _now()
        _io.write_json(self.output / "run.json", record)

    @property
    def _progress_kw(self):
        """The ``progress`` keyword for a stage's ``fit`` (empty when off)."""
        return {"progress": True} if self._progress else {}

    def run(self, through=None, *, resume=True, progress=False):
        """Run the stages in order, up to and including ``through``.

        Parameters
        ----------
        through : str, optional
            Last stage to run (default: all). A later ``run()`` continues.
        resume : bool, optional
            Skip stages already completed in ``output`` (default True); the
            stored configuration, data and model must match, otherwise
            [`ConfigMismatchError`][virgil.pipeline.ConfigMismatchError] is
            raised. ``False`` removes the previous outputs and starts over.
        progress : bool, optional
            Report the progress of each stage's ``fit`` (default False). Not
            part of the stored configuration. The orbit pipeline has none.

        Returns
        -------
        Result
            The reloaded outputs (see [`load`][virgil.pipeline.load]).
        """
        names = list(self.STAGES)
        if through is not None and through not in names:
            raise ValueError(
                f"through must be one of {names}; got {through!r}."
            )
        selected = (
            names if through is None else names[: names.index(through) + 1]
        )
        versions = provenance()
        run_file = self.output / "run.json"
        if not resume:
            for name in (*_OWNED, *self._OWNED_EXTRA):
                path = self.output / name
                if path.is_dir():
                    shutil.rmtree(path)
                elif path.exists():
                    path.unlink()
        if resume and run_file.exists():
            record = _io.read_json(run_file)
            self._check_resume(record)
            # The latest run's versions; each stage keeps its own.
            record["provenance"] = versions
            record.pop("files", None)  # stale until the run is closed
        else:
            record = {
                "schema": SCHEMA,
                "pipeline": self.NAME,
                "class": type(self).__name__,
                "stability": self.STABILITY,
                "status": "running",
                "error": None,
                "config": self.settings,
                "model": self._model_digest(),
                "inputs": {
                    "data_sha256": self._data_fingerprint(),
                    "files": self._input_files(),
                },
                "provenance": versions,
                "stages": {},
                "created": _now(),
            }
        record["status"], record["error"] = "running", None
        self.output.mkdir(parents=True, exist_ok=True)
        self._write_record(record)
        stages = {stage.name: stage for stage in self._stages()}
        rerun = False
        self._progress = bool(progress)
        try:
            for name in selected:
                entry = record["stages"].get(name, {})
                if (
                    not rerun
                    and entry.get("status") == "complete"
                    and all(
                        (self.output / p).exists()
                        for p in stages[name].outputs
                    )
                ):
                    continue
                rerun = True  # later stages depend on this one
                for later in names[names.index(name) :]:
                    record["stages"].pop(later, None)
                    self._discard(stages[later])
                self._run_stage(
                    record, stages[name], versions, name == names[-1]
                )
        finally:
            self._progress = False
        complete = all(
            record["stages"].get(n, {}).get("status") == "complete"
            for n in names
        )
        record["status"] = "complete" if complete else "partial"
        self._write_summary(record)
        record["files"] = {
            str(p.relative_to(self.output)): _io.sha256_file(p)
            for p in sorted(self.output.rglob("*"))
            if p.is_file()
            and p.name != "run.json"
            and not p.name.startswith(".")
        }
        self._write_record(record)
        return _io.load(self.output)

    def _run_stage(
        self, record, stage, versions, last
    ):  # deliberate: named step
        """Run one stage, writing its report and updating ``record``."""
        name = stage.name
        started, t0 = _now(), time.perf_counter()
        record["stages"][name] = {"status": "running", "started": started}
        if last:
            # The last stage (the quicklook) reports on a run whose
            # analysis is complete; a failure here still marks it failed.
            record["status"] = "complete"
        self._write_record(record)
        caught = []
        try:
            # Warnings raised inside a stage are recorded, not printed:
            # they land in the report, the summary and its checks.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                report = stage.run(self) or {}
            report = dict(report, warnings=_record_warnings(name, caught))
            _io.write_json(
                self.output / "stages" / name / "report.json", report
            )
        except BaseException as err:
            record["stages"][name].update(
                status="failed", seconds=time.perf_counter() - t0
            )
            record["status"] = "failed"
            record["error"] = {
                "stage": name,
                "type": type(err).__name__,
                "message": str(err),
                "traceback": traceback.format_exc(),
                # The warnings often explain the failure.
                "warnings": _record_warnings(name, caught),
            }
            self._write_record(record)
            raise
        record["stages"][name] = {
            "status": "complete",
            "started": started,
            "finished": _now(),
            "seconds": round(time.perf_counter() - t0, 3),
            "outputs": list(stage.outputs),
            "provenance": versions,
        }
        self._write_summary(record)
        self._write_record(record)

    # deliberate: stale-output rule, applied to one stage by test_band_checkpoints_survive_a_rerun_but_not_a_fresh_run
    def _discard(self, stage):
        """Delete a stage's report and declared outputs (they are stale)."""
        report = self.output / "stages" / stage.name / "report.json"
        for path in (report, *(self.output / p for p in stage.outputs)):
            if path.exists():
                path.unlink()

    def _write_summary(self, record):
        reports = {}
        for name in self.STAGES:
            path = self.output / "stages" / name / "report.json"
            if path.exists():
                reports[name] = _io.read_json(path)
        sections, checks = self._summarize(reports)
        caught = [w for r in reports.values() for w in r.get("warnings", [])]
        checks = list(checks) + stage_warning_checks(caught)
        summary = {
            "schema": SCHEMA,
            "pipeline": self.NAME,
            "stability": self.STABILITY,
            "status": record["status"],
            "worst_check": worst_status(checks),
            **sections,
            "warnings": caught,
            "checks": [c.to_dict() for c in checks],
        }
        _io.write_json(self.output / "summary.json", summary)

    def __repr__(self):
        return (
            f"{type(self).__name__}(output={str(self.output)!r}, "
            f"model={type(self.model).__name__})"
        )
