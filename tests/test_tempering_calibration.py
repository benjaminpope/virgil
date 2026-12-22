"""Calibration of the tempered orbit posterior against the truth (#747).

Twenty seeds of correlated noise per case, in their own file because together
they take about 50 minutes on a CI runner: shards pack whole files. The data
and the true orbit are those of ``test_tempering.py``.
"""

import warnings

import numpy as onp
import pytest

pytest.importorskip("jaxoplanet")

from tests.test_tempering import (  # noqa: E402
    EPOCHS,
    T_REF,
    TRUTH,
    _chain_factor,
    _nights,
)
from virgil import aliases  # noqa: E402
from virgil.orbits import KeplerOrbit  # noqa: E402


# --- calibration of the posterior against the truth --------------------------


def _offset(result, truth_xy, epoch):
    """The sky-plane offset of the posterior mean of the position at
    ``epoch`` from the truth, in standard deviations of the posterior (a
    2-D Mahalanobis distance: about 1.2 for a calibrated posterior)."""
    s = result.samples.get(result.bands[0].n)
    if s is None:  # no valid mode: infinitely far
        return float("inf")
    keys = ("period", "dt_peri", "ecc", "inc", "omega", "Omega", "a_mas")
    xy = onp.array(
        [
            onp.array(
                KeplerOrbit(
                    **{k: float(s[k][i]) for k in keys}, t_ref=T_REF
                ).relative(epoch)[:2]
            ).ravel()
            for i in range(len(s["period"]))
        ]
    )
    d = xy.mean(0) - truth_xy
    return float(onp.sqrt(d @ onp.linalg.solve(onp.cov(xy.T), d)))


def _median_offsets(common, rho, temper, n_seeds=20):
    """``(offsets, median f)`` over seeds of the fit of noise at chi2/N
    about 12 (eight channels, noise 3.5 times the errors); ``f`` is ``None``
    untempered."""
    truth = onp.array(
        KeplerOrbit(**{**TRUTH, "period": 12.1}, t_ref=T_REF).relative(
            EPOCHS[0]
        )[:2]
    ).ravel()
    offsets, fs = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in range(n_seeds):
            data, positions = _nights(
                rho, seed=seed, period=12.1, common=common
            )
            result = aliases.fit_orbit_aliases(
                data, (11.95, 12.25), positions=positions, t_ref=T_REF,
                n_candidates=3, n_refine=1, n_is=100, n_samples=40,
                primary_diam=None, temper=temper,
            )  # fmt: skip
            offsets.append(_offset(result, truth, EPOCHS[0]))
            if temper:
                fs.append(result.temper_f)
    return onp.array(offsets), float(onp.median(fs)) if fs else None


# Each outlier-mixture fit scores a position grid on every night, so the 20
# seeds of one case take minutes: the tempered and the untempered half are
# separate tests, each under the 300 s test timeout on a CI runner. They are
# acceptance: a pull request editing this file would otherwise run them (a CI
# runner is over 5x slower than the laptop). Orbit mixture v2 PR A makes the
# outlier integral cheaper, after which they may return to the PR tier.
CALIBRATION_CASES = pytest.mark.parametrize(
    "common, rho", [(False, 0.85), (True, 0.6)], ids=["ar1-0.85", "common-0.6"]
)


@pytest.mark.integration
@pytest.mark.acceptance
# raised 2026-12-18 (Ben's ruling): worst 858 s on CI; C6p of the 0.4.3 plan (virgil#852) removes this
@pytest.mark.timeout(1320)
@CALIBRATION_CASES
def test_the_tempered_posterior_is_calibrated(common, rho):
    # 20 seeds of correlated noise at chi2/N about 12 (one AR(1) set at
    # rho = 0.85, one common-mode set at c = 0.6). The sky-plane offset of
    # the posterior mean from the truth, over the posterior spread, has a
    # median near 1.2 when calibrated. With the night-outlier mixture it can
    # be worse: at chi2/N ~ 12 the orbit scores below the diffuse outlier
    # component on every night, the weights flatten the likelihood and the
    # band has no valid mode (offset inf).
    offsets, f = _median_offsets(common, rho, True)
    med = float(onp.median(offsets))
    print(f"median offset/spread {med:.2f}, median f {f:.2f}")
    # the estimated f must be the true one (a lag-1 AR(1) estimate gives
    # 3.2 for common mode, truth 5.2, and a median offset near 1.5)
    truth_f = 1 + 7 * rho if common else _chain_factor(rho, 8)
    assert f == pytest.approx(truth_f, rel=0.25)
    assert med < 1.45


@pytest.mark.integration
@pytest.mark.acceptance
# raised 2026-12-18 (Ben's ruling): worst 828 s on CI; C6p of the 0.4.3 plan (virgil#852) removes this
@pytest.mark.timeout(1260)
@pytest.mark.xfail(
    strict=True,
    reason="untempered outlier-mixture fit has no valid mode on 17/20 seeds "
    "(ar1-0.85) and 19/20 (common-0.6): offsets inf (0.4.2 review F3; "
    "tracked in #747, milestone 0.4.3)",
)
@CALIBRATION_CASES
def test_the_untempered_posterior_is_not_calibrated(common, rho):
    # The untempered posterior is too narrow by sqrt(f) (2.2 to 2.3): its
    # median offset is well above 2.
    offsets, _ = _median_offsets(common, rho, False)
    med = float(onp.median(offsets))
    print(f"median offset/spread {med:.2f}, offsets {onp.round(offsets, 2)}")
    # a fit with no valid mode has offset inf, which would pass "> 2"
    # vacuously: every seed must give a finite offset
    assert onp.all(onp.isfinite(offsets)), offsets
    # calibrated, the 2-D offset over spread has median sqrt(2 ln 2) (the
    # median of a chi distribution with 2 degrees of freedom); a posterior
    # too narrow by sqrt(f) multiplies it by sqrt(f): 2.7 for f = 5.2
    assert med > 2.0
