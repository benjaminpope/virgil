"""`fit(progress=True)` shows a bar and changes no result (virgil._progress)."""

import types
import warnings

import jax
import numpy as onp
import numpyro.distributions as dist
import pytest

import virgil._progress
import virgil.fitting
from virgil.coverage import ami_grid_record
from virgil.fitting import fit
from virgil.models import BinaryModelCartesian
from virgil.oidata import OIData

PRIORS = {
    "dra": dist.Uniform(-400.0, 400.0),
    "ddec": dist.Uniform(-400.0, 400.0),
    "flux": dist.Uniform(0.0, 0.5),
}
DATA = OIData(ami_grid_record(pitch_m=0.5)).with_model(
    BinaryModelCartesian(150.0, -80.0, 0.02), key=jax.random.PRNGKey(0)
)
START = BinaryModelCartesian(60.0, -20.0, 0.005)


class FakeTqdm:
    """Stands in for ``tqdm.auto.tqdm``; ``events`` orders closes and warnings."""

    made, events = [], []

    def __init__(self, total=None, desc=None, leave=True, **_):
        self.total, self.desc, self.n = total, desc, 0
        self.postfixes, self.closed = [], False
        FakeTqdm.made.append(self)

    def update(self, k=1):
        self.n += k

    def set_postfix(self, postfix, refresh=True):
        self.postfixes.append(dict(postfix))

    def close(self):
        self.closed = True
        FakeTqdm.events.append("close")


@pytest.fixture
def fake(monkeypatch):
    FakeTqdm.made, FakeTqdm.events = [], []
    monkeypatch.setattr(virgil._progress, "tqdm", FakeTqdm)
    monkeypatch.setattr(virgil._progress.sys.stderr, "isatty", lambda: True)
    # Tiny chunks, so that every method runs several rounds.
    monkeypatch.setattr(virgil.fitting, "_LM_CHUNK", 2)
    monkeypatch.setattr(virgil.fitting, "_LBFGS_CHUNK", 3)
    monkeypatch.setattr(virgil.fitting, "_ADAM_CHUNK", 3)
    return FakeTqdm


def _quiet_fit(**options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fit(START, PRIORS, DATA, **options)


@pytest.mark.parametrize(
    "method, steps", [("lbfgs", 7), ("lm", 4), ("adam", 8), ("lbfgsb", 5)]
)
def test_the_bar_counts_steps_out_of_max_steps(fake, method, steps):
    result = _quiet_fit(method=method, max_steps=steps, progress=True)
    (bar,) = fake.made
    assert bar.total == steps
    assert bar.n == result.info["steps"] > 0
    assert bar.closed


def test_a_converged_fit_ends_the_bar_at_its_steps(fake):
    result = _quiet_fit(method="lbfgs", progress=True)
    (bar,) = fake.made
    assert result.info["converged"]
    assert bar.n == result.info["steps"] < bar.total


@pytest.mark.parametrize("method", ["lbfgs", "lm", "adam", "lbfgsb"])
def test_a_bar_changes_no_result(fake, method):
    options = {"max_steps": 9} if method in ("adam", "lbfgsb") else {}
    plain = _quiet_fit(method=method, **options)
    barred = _quiet_fit(method=method, progress=True, **options)
    assert fake.made
    assert barred.info["steps"] == plain.info["steps"]
    assert barred.info["loss"] == plain.info["loss"]
    for path, value in plain.values.items():
        onp.testing.assert_array_equal(barred.values[path], value)


def test_the_bar_closes_when_the_fit_raises(fake, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(virgil.fitting, "_lm", boom)
    with pytest.raises(RuntimeError, match="boom"):
        fit(START, PRIORS, DATA, method="lm", progress=True)
    (bar,) = fake.made
    assert bar.closed


def test_the_bar_closes_before_the_not_converged_warning(fake, monkeypatch):
    warn = warnings.warn

    def spy(message, category=None, *args, **kwargs):
        if category is RuntimeWarning:
            fake.events.append("warn")
        return warn(message, category, *args, **kwargs)

    monkeypatch.setattr(virgil.fitting.warnings, "warn", spy)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit(START, PRIORS, DATA, method="lbfgs", max_steps=4, progress=True)
    assert fake.events == ["close", "warn"]


def test_a_bar_computes_exact_values_about_once_a_second(fake, monkeypatch):
    calls = []
    loss_and_gradient = virgil.fitting._loss_and_gradient

    def spy(*args, **kwargs):
        calls.append(1)
        return loss_and_gradient(*args, **kwargs)

    monkeypatch.setattr(virgil.fitting, "_loss_and_gradient", spy)
    monkeypatch.setattr(virgil.fitting, "_BAR_VALUES_EVERY", 1e6)
    _quiet_fit(method="lbfgs", max_steps=12, progress=True)
    (bar,) = fake.made
    assert len(bar.postfixes) >= 4  # several reports ...
    assert len(calls) == 1  # ... and one exact pair, at the end
    assert all("loss" in p for p in bar.postfixes)  # the carry's loss between
    # Once the interval has passed, every report has an exact pair.
    calls.clear()
    monkeypatch.setattr(virgil.fitting, "_BAR_VALUES_EVERY", 0.0)
    _quiet_fit(method="lbfgs", max_steps=12, progress=True)
    assert len(calls) == len(fake.made[-1].postfixes) > 2
    # A callable is called, and its values computed, at every chunk.
    calls.clear()
    reports = []
    _quiet_fit(method="lbfgs", max_steps=12, progress=reports.append)
    assert len(calls) == len(reports) > 2


def test_lbfgsb_shows_the_gradient_norm_only_at_the_end(fake):
    _quiet_fit(method="lbfgsb", max_steps=5, progress=True)
    (bar,) = fake.made
    *before, last = bar.postfixes
    assert before and not any("|g|" in p for p in before)  # nothing in flight
    assert "|g|" in last
    assert all("loss" in p for p in bar.postfixes)


def test_a_batch_log_gets_a_plain_line(fake, monkeypatch, capsys):
    monkeypatch.setattr(virgil._progress.sys.stderr, "isatty", lambda: False)
    monkeypatch.setattr(virgil._progress, "_PLAIN_INTERVAL", 0.0)
    _quiet_fit(method="lbfgs", max_steps=6, progress=True)
    captured = capsys.readouterr()
    assert not fake.made  # no tqdm
    assert captured.out == ""  # stdout stays results only
    lines = captured.err.splitlines()
    assert lines
    assert all(line.startswith("fit: ") and "/6" in line for line in lines)
    assert "\r" not in captured.err and "loss" in lines[-1]


def test_a_batch_log_is_quiet_between_intervals_but_ends_with_the_final_state(
    fake, monkeypatch, capsys
):
    monkeypatch.setattr(virgil._progress.sys.stderr, "isatty", lambda: False)
    monkeypatch.setattr(virgil._progress, "_PLAIN_INTERVAL", 1e6)
    result = _quiet_fit(method="lbfgs", max_steps=6, progress=True)
    captured = capsys.readouterr()
    assert captured.out == ""
    (line,) = captured.err.splitlines()  # the closing line only
    assert f"{result.info['steps']}/6" in line and "|g|" in line


def test_bar_picks_tqdm_for_a_terminal_or_a_notebook_shell(fake, monkeypatch):
    class ZMQInteractiveShell:
        pass

    class Shell(ZMQInteractiveShell):  # google.colab._shell.Shell
        pass

    class Terminal:  # terminal IPython
        pass

    def ipython(shell):
        return types.SimpleNamespace(get_ipython=lambda: shell)

    stderr, modules = virgil._progress.sys.stderr, virgil._progress.sys.modules

    def made(tty, shell):
        monkeypatch.setattr(stderr, "isatty", lambda: tty)
        monkeypatch.setitem(modules, "IPython", ipython(shell))
        return type(virgil._progress.bar(3, "x"))

    assert made(True, None) is virgil._progress._Tqdm
    assert made(False, Shell()) is virgil._progress._Tqdm  # Colab
    assert made(False, ZMQInteractiveShell()) is virgil._progress._Tqdm
    assert made(False, Terminal()) is virgil._progress._Plain
    assert made(False, None) is virgil._progress._Plain
    monkeypatch.setitem(modules, "IPython", None)  # not imported
    assert type(virgil._progress.bar(3, "x")) is virgil._progress._Plain
    monkeypatch.setattr(virgil._progress.sys, "stderr", None)
    assert type(virgil._progress.bar(3, "x")) is virgil._progress._Plain


def test_a_loss_only_update_keeps_the_gradient_norm_shown(fake):
    bar = virgil._progress.bar(10, "x")
    bar.update_to(1, loss=2.0, **{"|g|": 3.0})
    bar.update_to(2, loss=1.5)
    assert fake.made[-1].postfixes[-1] == {"loss": "1.5", "|g|": "3"}


def test_a_non_finite_adam_exit_ends_the_bar_at_its_steps(fake, monkeypatch):
    adam, calls = virgil.fitting._adam, []

    def poisoned(*args, **kwargs):  # the second chunk's losses are NaN
        carry, losses = adam(*args, **kwargs)
        calls.append(1)
        return carry, losses * (onp.nan if len(calls) == 2 else 1.0)

    monkeypatch.setattr(virgil.fitting, "_adam", poisoned)
    result = _quiet_fit(method="adam", max_steps=30, progress=True)
    (bar,) = fake.made
    assert result.info["stop"] == "non-finite"
    assert bar.n == result.info["steps"] == 6  # two chunks of 3


def test_injection_recovery_counts_its_chunks_on_a_bar(fake):
    from .test_detection import _recover

    _recover(progress=True)
    (bar,) = fake.made
    assert bar.desc == "injection_recovery" and bar.n == bar.total > 0
    assert bar.closed


def test_the_lbfgsb_bar_loss_includes_the_loss_constant(fake, monkeypatch):
    # FitResult's loss and the other methods' bars include the constants of
    # scalar-chi-squared terms (``loss_constant``); the L-BFGS-B bar must too.
    result = _quiet_fit(method="lbfgsb", max_steps=5, progress=True)
    plain = float(fake.made[-1].postfixes[-1]["loss"])
    assert plain == pytest.approx(result.info["loss"], rel=1e-5)
    monkeypatch.setattr(
        virgil.fitting._Objective, "loss_constant", property(lambda s: 7.0)
    )
    _quiet_fit(method="lbfgsb", max_steps=5, progress=True)
    bar = fake.made[-1]
    assert float(bar.postfixes[-1]["loss"]) == pytest.approx(
        plain + 7.0, rel=1e-5
    )
    assert float(bar.postfixes[0]["loss"]) > 7.0  # also in flight
    # The callable's report has the constant too.
    reports = []
    _quiet_fit(method="lbfgsb", max_steps=5, progress=reports.append)
    assert reports[-1]["loss"] == pytest.approx(plain + 7.0, rel=1e-5)


def test_a_callable_keeps_its_report(fake):
    reports = []
    _quiet_fit(method="adam", max_steps=7, progress=reports.append)
    assert not fake.made
    assert [r["steps"] for r in reports] == [3, 6, 7]
    assert set(reports[0]) == {"steps", "loss", "grad_norm", "elapsed"}
