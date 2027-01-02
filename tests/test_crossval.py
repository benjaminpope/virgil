import json
import warnings

import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil import CalibrationNuisance, ComplexVisData, Image
from virgil._geometry import _FT_DEFAULTS
from virgil.crossval import (
    aggregate,
    aggregate_files,
    cross_validate,
    cv_task,
    fold_masks,
    save_record,
)
from virgil.imaging import MaxEntropy
from virgil.radio import dartboard_folds

from ._compiles import count_compiles

SIGMA = 0.5
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
P, N = 12, 72


class RidgeTerm(eqx.Module):
    """Whitened residuals of y = X beta at the unmasked points."""

    x: np.ndarray
    y: np.ndarray
    mask: np.ndarray

    has_log_norm = False

    def __call__(self, values):
        return self.mask * (self.y - self.x @ values["beta"]) / SIGMA


@pytest.fixture(scope="module")
def ridge():
    rng = onp.random.default_rng(3)
    x = rng.normal(size=(N, P))
    beta = rng.normal(size=P) * 0.5
    y = x @ beta + SIGMA * rng.normal(size=N)
    fold = onp.arange(N) % 4
    return x, y, fold


def _model(**values):  # one function object, so that fits share a compilation
    return None


def _kwargs(setting):
    # Ridge as a Normal prior of scale 1/sqrt(lambda), whitened by SIGMA
    return dict(
        model=_model,
        priors={"beta": dist.Normal(np.zeros(P), 1.0 / np.sqrt(setting))},
        data=(),
    )


def _task_kwargs(x, y, **extra):
    return dict(
        fit_kwargs=_kwargs,
        make_term=lambda m: RidgeTerm(x, y, np.asarray(m, float)),
        init={"beta": onp.zeros(P)},
        **extra,
    )


def _closed_form(x, y, fold, lam, k):
    train = fold != k
    xt, yt = x[train], y[train]
    a = xt.T @ xt / SIGMA**2 + lam * onp.eye(P)
    beta = onp.linalg.solve(a, xt.T @ yt / SIGMA**2)
    r = (y[~train] - x[~train] @ beta) / SIGMA
    return 0.5 * onp.sum(r**2)


def test_masks_are_disjoint_and_cover(ridge):
    _, _, fold = ridge
    seen = onp.zeros(N, int)
    for k in range(4):
        train, test = fold_masks(fold, k)
        assert not (train & test).any()
        assert (train | test).all()
        seen += test
    assert (seen == 1).all()
    with pytest.raises(ValueError, match="no points"):
        fold_masks(fold, 9)


def test_ridge_cv_matches_closed_form_and_one_se(ridge):
    x, y, fold = ridge
    out = cross_validate(
        LAMBDAS, 4, fold, **_task_kwargs(x, y), fit_options={"method": "lm"}
    )
    expected = onp.array(
        [
            [_closed_form(x, y, fold, lam, k) for k in range(4)]
            for lam in LAMBDAS
        ]
    )
    onp.testing.assert_allclose(out["fold_scores"], expected, rtol=1e-5)
    best = int(onp.argmin(expected.mean(axis=1)))
    assert out["best"] == best
    assert 0 < best < len(LAMBDAS) - 1 and not out["edge"]
    # the one-SE rule prefers a larger (more regularized) lambda
    assert out["one_se"] > out["best"]
    # within one standard error of the fold-by-fold differences from the best
    diff = expected - expected[best]
    near = diff.mean(axis=1) <= diff.std(axis=1, ddof=1) / onp.sqrt(4)
    near[best] = True
    assert out["one_se"] == max(onp.flatnonzero(near), key=LAMBDAS.__getitem__)
    onp.testing.assert_allclose(out["score"], expected.sum(axis=1), rtol=1e-5)


def test_groups_and_edge_flag(ridge):
    x, y, fold = ridge
    groups = onp.arange(N) % 3
    record = cv_task(
        1.0,
        0,
        fold,
        **_task_kwargs(x, y, groups=groups),
        fit_options={"method": "lm"},
    )
    assert record["chi2"] is None
    assert sum(record["group_score"]) == pytest.approx(
        record["score"], rel=1e-9
    )
    assert sum(record["group_n"]) == record["n_test"]
    # an optimum at the edge of the grid is flagged
    edge = cross_validate(
        LAMBDAS[:2],
        4,
        fold,
        **_task_kwargs(x, y),
        fit_options={"method": "lm"},
    )
    assert edge["edge"]
    assert json.dumps(record)  # JSON-friendly


def test_array_records_aggregate_to_single_process(ridge, tmp_path):
    x, y, fold = ridge
    kw = _task_kwargs(x, y, groups=onp.arange(N) % 3)
    single = cross_validate(
        LAMBDAS[:3], 4, fold, **kw, fit_options={"method": "lm"}
    )
    paths = []
    for i, s in enumerate(LAMBDAS[:3]):
        for k in range(4):  # one array task each, in any order
            record = cv_task(s, k, fold, **kw, fit_options={"method": "lm"})
            paths.append(tmp_path / f"{i}_{k}.json")
            save_record(record, paths[-1])
    out = aggregate_files(paths[::-1])
    for key in (
        "fold_scores",
        "score",
        "mean",
        "sd",
        "group_score",
        "group_n",
    ):
        onp.testing.assert_array_equal(out[key], single[key])
    assert (out["best"], out["one_se"]) == (single["best"], single["one_se"])
    with pytest.raises(ValueError, match="missing"):
        aggregate_files(paths[1:])
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_files(paths + paths[:1])


def test_no_recompiles_across_folds_and_settings(ridge):
    x, y, fold = ridge
    kw = _task_kwargs(x, y, groups=onp.arange(N) % 3)
    opts = {"method": "lm"}
    cv_task(1.0, 0, fold, **kw, fit_options=opts)  # warm up
    with count_compiles() as compiles:
        for s, k in [(10.0, 1), (0.1, 2), (1.0, 3)]:
            cv_task(s, k, fold, **kw, fit_options=opts)
    assert compiles == []


def test_ft_settings_are_restored(ridge):
    x, y, fold = ridge
    before = dict(_FT_DEFAULTS)
    seen = []

    def make_term(m):
        seen.append(_FT_DEFAULTS["eps_f64"])
        return RidgeTerm(x, y, np.asarray(m, float))

    cv_task(
        1.0,
        0,
        fold,
        fit_kwargs=_kwargs,
        make_term=make_term,
        init={"beta": onp.zeros(P)},
        fit_ft={"eps_f64": 1e-5},
        score_ft={"eps_f64": 1e-13},
        fit_options={"method": "lm"},
    )
    assert seen == [1e-5, 1e-13]
    assert dict(_FT_DEFAULTS) == before


@pytest.mark.filterwarnings("ignore:.*did not converge:RuntimeWarning")
def test_radio_smoke():
    rng = onp.random.default_rng(0)
    n, npix, pix = 4000, 32, 2.0
    u, v = rng.uniform(-2e6, 2e6, n), rng.uniform(-2e6, 2e6, n)
    sigma = 0.05
    r = onp.hypot(u, v)
    vis = 1.0 * onp.exp(-0.5 * (r / 1.0e6) ** 2) + sigma * (
        rng.normal(size=n) + 1j * rng.normal(size=n)
    )
    data = ComplexVisData.from_arrays(u, v, vis, onp.full(n, sigma**-2), 230e9)
    nuis = CalibrationNuisance(data, sigmas=True, alpha=False)
    fold, annulus = dartboard_folds(data, k=2, n_q=4, n_phi=6)

    def scene(values):
        return Image(values["log_brightness"], pixel_scale_mas=pix)

    def fit_kwargs(weight):
        priors = nuis.priors()
        priors["log_brightness"] = dist.Normal(np.zeros((npix, npix)), 3.0)
        return dict(
            model=lambda **values: scene(values),
            priors=priors,
            data=(),
            regularizers=[MaxEntropy(weight)],
        )

    init = nuis.defaults()
    init["log_brightness"] = onp.full((npix, npix), -np.log(npix**2))
    unit = lambda values: {
        **values,
        "cal.sigma": np.ones_like(values["cal.sigma"]),
    }  # noqa: E731
    out = cross_validate(
        [1e-3, 1.0],
        2,
        fold,
        fit_kwargs=fit_kwargs,
        make_term=lambda m: data.term(scene, nuis, mask=m),
        init=init,
        groups=annulus,
        unit_scale=unit,
        fit_options={"method": "lbfgs", "max_steps": 30},
    )
    assert out["fold_scores"].shape == (2, 2)
    assert onp.isfinite(out["fold_scores"]).all()
    assert out["chi2"].shape == (2,) and (out["chi2"] > 0).all()
    assert out["group_score"].shape[0] == 2
    onp.testing.assert_allclose(
        out["group_score"].sum(axis=1), out["score"], rtol=1e-6
    )
    assert sum(r["n_test"] for r in out["records"][:2]) == n


def _record(setting, fold, score):
    return {"setting": setting, "fold": fold, "score": score, "chi2": None}


@pytest.mark.parametrize("settings", [[0.1, 1.0, 10.0], ["a", "b", "c"]])
def test_aggregate_ranks_nan_scores_last(settings):
    scores = {settings[0]: onp.nan, settings[1]: 2.0, settings[2]: 3.0}
    records = [_record(s, k, v) for s, v in scores.items() for k in range(3)]
    with pytest.warns(UserWarning, match="NaN"):
        out = aggregate(records)
    assert out["settings"][out["best"]] == settings[1]
    if out["one_se"] is not None:
        assert out["settings"][out["one_se"]] != settings[0]


def test_aggregate_all_nan_scores_raise():
    records = [_record(s, k, onp.nan) for s in (1.0, 2.0) for k in range(2)]
    with pytest.raises(ValueError, match="NaN"):
        aggregate(records)


def test_aggregate_one_fold_has_no_standard_error():
    records = [
        _record(s, 0, v) for s, v in ((0.1, 3.0), (1.0, 1.0), (10.0, 2.0))
    ]
    out = aggregate(records)
    assert out["best"] == 1 and out["one_se"] == 1


def _converged_records(flags):
    """Records of settings 0.1 and 1.0, three folds each, with these flags."""
    return [
        {**_record(s, k, 1.0 + s + 0.1 * k), "converged": flags[i * 3 + k]}
        for i, s in enumerate((0.1, 1.0))
        for k in range(3)
    ]


def test_aggregate_warns_once_about_unconverged_fits_and_keeps_scores():
    flags = [True, False, True, True, True, False]
    records = _converged_records(flags)
    with pytest.warns(UserWarning, match="did not converge") as warned:
        out = aggregate(records)
    assert len(warned) == 1
    message = str(warned[0].message)
    assert "2 of 6" in message and "(0.1, 1)" in message
    assert "(1.0, 2)" in message and "refit" in message
    assert out["n_unconverged"] == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = aggregate(_converged_records([True] * 6))
    for key in ("fold_scores", "score", "mean", "sd", "se"):
        assert onp.array_equal(out[key], clean[key]), key
    assert out["best"] == clean["best"] and out["one_se"] == clean["one_se"]


def test_aggregate_is_silent_when_every_fit_converged():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = aggregate(_converged_records([True] * 6))
    assert out["n_unconverged"] == 0


@pytest.mark.filterwarnings("ignore:1 of 8 fits did not converge")
@pytest.mark.parametrize("last_converged, chosen", [(True, 1), (False, 0)])
def test_one_se_skips_a_setting_with_an_unconverged_fold(
    last_converged, chosen
):
    # one terrible fold gives a large paired error, so setting 2.0 is "near"
    scores = {1.0: [9.0] * 4, 2.0: [8.9, 8.9, 8.9, 1000.0]}
    records = [
        {**_record(s, k, v), "converged": (s, k) != (2.0, 3) or last_converged}
        for s, row in scores.items()
        for k, v in enumerate(row)
    ]
    out = aggregate(records)
    assert out["best"] == 0
    assert out["one_se"] == chosen


def test_aggregate_without_a_converged_key_is_silent():
    records = [_record(s, k, 1.0 + s) for s in (0.1, 1.0) for k in range(3)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = aggregate(records)
    assert out["n_unconverged"] == 0


def test_aggregate_group_with_only_nan_scores_has_no_best():
    def record(setting, fold):
        return {
            **_record(setting, fold, 1.0 + setting),
            "group_labels": ["g0", "g1"],
            "group_score": [1.0 + setting, onp.nan],
            "group_chi2": [None, None],
            "group_n": [1, 1],
        }

    out = aggregate([record(s, k) for s in (1.0, 2.0) for k in range(2)])
    assert out["group_best"].tolist() == [0, -1]


class _Profiled:
    sigmas = "profile"


class ProfiledTerm(eqx.Module):
    """Residuals ``(y - 1) / s`` whose ``s`` is profiled on the unmasked
    points (``s² = mean r²``) unless ``sigma_fixed`` is given."""

    y: np.ndarray
    mask: np.ndarray
    sigma_fixed: object = None
    nuisance: object = eqx.field(static=True, default=_Profiled())

    has_log_norm = True

    def sigma_hat(self, values):
        if self.sigma_fixed is not None:
            return self.sigma_fixed
        r = self.mask * (self.y - 1.0)
        return np.sqrt(np.sum(r**2) / np.sum(self.mask))

    def __call__(self, values):
        return self.mask * (self.y - 1.0) / self.sigma_hat(values)

    def log_norm(self, values):
        return np.sum(self.mask) * np.log(self.sigma_hat(values))


def _profiled_task(y, fold, **extra):
    make = lambda m, sigma=None: ProfiledTerm(  # noqa: E731
        y,
        np.asarray(m, float),
        None if sigma is None else np.asarray(sigma, float),
    )
    return dict(
        fit_kwargs=lambda w: dict(
            model=_model,
            priors={"beta": dist.Normal(np.zeros(1), 1.0)},
            data=(),
        ),
        make_term=make,
        init={"beta": onp.zeros(1)},
        fit_options={"method": "lbfgs", "max_steps": 5},
        **extra,
    )


def test_cv_task_scores_a_profiled_term_at_the_training_sigma():
    rng = onp.random.default_rng(5)
    n = 80
    y = (1.0 + 0.3 * rng.normal(size=n)).astype(onp.float32).astype(float)
    fold = onp.arange(n) % 4
    train, test = fold != 0, fold == 0
    s_train = onp.sqrt(onp.mean((y[train] - 1.0) ** 2))  # independent profile
    record = cv_task(1.0, 0, fold, **_profiled_task(y, fold))
    assert record["sigma_train"] == pytest.approx(s_train, rel=1e-5)
    r2 = onp.sum((y[test] - 1.0) ** 2) / s_train**2
    expected = 0.5 * r2 + test.sum() * onp.log(s_train)
    assert record["score"] == pytest.approx(expected, rel=1e-5)
    # raw χ² is at s = 1
    assert record["chi2"] == pytest.approx(
        onp.sum((y[test] - 1.0) ** 2), rel=1e-5
    )
    # Held-out noise 10x larger is not absorbed by a held-out ŝ: the training
    # ŝ is unchanged and the score grows as predicted.
    y10 = y.copy()
    y10[test] = 1.0 + 10.0 * (y[test] - 1.0)
    big = cv_task(1.0, 0, fold, **_profiled_task(y10, fold))
    assert big["sigma_train"] == pytest.approx(s_train, rel=1e-5)
    assert big["score"] == pytest.approx(
        0.5 * 100 * r2 + test.sum() * onp.log(s_train), rel=1e-5
    )
    # groups use the same ŝ
    groups = onp.arange(n) % 2
    g = cv_task(1.0, 0, fold, **_profiled_task(y, fold, groups=groups))
    assert sum(g["group_score"]) == pytest.approx(g["score"], rel=1e-5)
    assert sum(g["group_chi2"]) == pytest.approx(g["chi2"], rel=1e-5)


def test_cv_task_profiled_term_needs_a_sigma_keyword():
    y = onp.linspace(0.0, 2.0, 40)
    fold = onp.arange(40) % 4
    task = _profiled_task(y, fold)
    make = task["make_term"]
    task["make_term"] = lambda m: make(m)  # no `sigma` keyword
    # refused before the (long) training fit: fit_kwargs is never called
    task["fit_kwargs"] = lambda w: 1 / 0
    with pytest.raises(ValueError, match="sigma"):
        cv_task(1.0, 0, fold, **task)
    # A term that does not profile is called as make_term(mask), as before
    # (the ridge tests above), and has no sigma_train.
    x = onp.ones((40, P))
    plain = cv_task(
        1.0, 0, fold, **_task_kwargs(x, y), fit_options={"method": "lm"}
    )
    assert plain["sigma_train"] is None


def test_antenna_gains_with_negligible_widths_match_no_gains():
    """Gain priors of width 1e-6 pin every gain to 1, so the held-out score
    and raw χ² are those of the term without gains; the gain prior rows do
    not count as data."""
    from tests.test_radio_gains import _data, _nuis, _scene

    with jax.enable_x64(True):
        scene = _scene("disk")
        data = _data(scene, {"x": 0.3}, gains=False, n_time=6)[0]
        fold = onp.arange(len(data)) % 2

        def run(**kw):
            nuis = _nuis(data, **kw)
            return cv_task(
                1.0,
                0,
                fold,
                fit_kwargs=lambda _: dict(
                    model=lambda **v: v,
                    priors={**nuis.priors(), "x": dist.Uniform(-3.0, 3.0)},
                    data=(),
                ),
                make_term=lambda mask: data.term(scene, nuis, mask=mask),
                init={**nuis.defaults(), "x": 0.0},
                unit_scale=lambda values: values,
            )

        plain = run()
        gains = run(
            antenna_gains=True, gain_amp_width=1e-6, gain_phase_width=1e-6
        )

    assert gains["score"] == pytest.approx(plain["score"], rel=1e-4)
    assert gains["chi2"] == pytest.approx(plain["chi2"], rel=1e-4)
    assert gains["n_test"] == plain["n_test"]


def test_antenna_gain_priors_are_not_counted_in_the_raw_chi2():
    """With gain priors of finite width the term ends in one prior row per
    gain; the raw χ² is that of the 2N data rows only."""
    from tests.test_radio_gains import _data, _nuis, _scene

    with jax.enable_x64(True):
        scene = _scene("disk")
        data = _data(scene, {"x": 0.3}, phase=0.1, n_time=6)[0]
        fold = onp.arange(len(data)) % 2
        nuis = _nuis(
            data,
            antenna_gains=True,
            gain_amp_width=0.1,
            gain_phase_width=0.1,
        )
        fitted = {}
        record = cv_task(
            1.0,
            0,
            fold,
            fit_kwargs=lambda _: dict(
                model=lambda **v: v,
                priors={**nuis.priors(), "x": dist.Uniform(-3.0, 3.0)},
                data=(),
            ),
            make_term=lambda mask: data.term(scene, nuis, mask=mask),
            init={**nuis.defaults(), "x": 0.0},
            unit_scale=lambda values: fitted.update(values) or values,
        )
        term = data.term(scene, nuis, mask=fold == 0)
        rows = onp.asarray(term(fitted), dtype=onp.float64)

    data_chi2 = onp.sum(rows[: 2 * len(data)] ** 2)
    assert onp.sum(rows[2 * len(data) :] ** 2) > 1.0  # the priors do matter
    assert record["chi2"] == pytest.approx(data_chi2, rel=1e-6)


def test_one_se_pairs_the_folds():
    # Folds of very different sizes: setting 10 is worse than 1 in every
    # fold, 2 is level with it on average. Their sums scatter by far more.
    base = onp.array([20.0, 100.0, 500.0])
    diffs = {1.0: [0.0, 0.0, 0.0], 2.0: [-1.0, 1.0, 0.3], 10.0: [3, 4, 5]}
    records = [
        _record(s, k, base[k] + d[k])
        for s, d in diffs.items()
        for k in range(3)
    ]
    out = aggregate(records)
    assert out["settings"][out["best"]] == 1.0
    assert out["settings"][out["one_se"]] == 2.0


def test_one_missing_chi2_keeps_the_other_settings():
    records = [
        {
            **_record(s, k, s + k),
            "chi2": None if (s, k) == (2.0, 1) else 2.0,
            "group_labels": [0, 1],
            "group_score": [1.0, 1.0],
            "group_chi2": [None, None] if (s, k) == (2.0, 1) else [1.0, 3.0],
            "group_n": [5, 5],
        }
        for s in (1.0, 2.0)
        for k in range(3)
    ]
    out = aggregate(records)
    onp.testing.assert_equal(out["chi2"], [6.0, onp.nan])
    onp.testing.assert_equal(out["group_chi2"], [[3.0, 9.0], [onp.nan] * 2])
