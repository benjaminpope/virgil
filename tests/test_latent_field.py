import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil.coverage import vlti_oidata
from virgil.fields import LatentField
from virgil.fitting import fit
from virgil.imaging import diagnose, image_priors
from virgil.models import Image, PointSource, System

NPIX, SCALE = 16, 1.0
CENTRES = ((-3.0, 2.0), (2.0, 3.0), (0.0, -3.0))  # (column, row) offsets


def _blobs():
    """Three unit-peak Gaussian blobs, sigma 1.5 pixels, as rows of a basis."""
    x = onp.arange(NPIX) - (NPIX - 1) / 2
    xx, yy = onp.meshgrid(x, x)
    return onp.stack(
        [
            onp.exp(-((xx - c) ** 2 + (yy - r) ** 2) / (2 * 1.5**2)).ravel()
            for c, r in CENTRES
        ]
    )


class _Decoder(eqx.Module):
    """Blob amplitudes softplus(z + 1), positive and smooth in the latent;
    with ``tint`` (channels, blobs), a cube whose channels weight the blobs
    differently, so they differ in shape and not only in brightness."""

    basis: jax.Array
    tint: jax.Array | None

    def __call__(self, latent):
        amplitude = jax.nn.softplus(latent + 1.0)
        image = (amplitude @ self.basis).reshape(NPIX, NPIX)
        if self.tint is None:
            return image
        return ((amplitude * self.tint) @ self.basis).reshape(-1, NPIX, NPIX)


BASIS = _blobs()
_decoder = _Decoder(np.asarray(BASIS), None)
_cube_decoder = _Decoder(
    np.asarray(BASIS),
    np.array([[1.0, 1.0, 1.0], [0.5, 1.0, 2.0], [2.0, 1.0, 0.5]]),
)


def test_linear_output_is_the_normalized_decoder_image():
    z = onp.array([0.3, -1.0, 2.0])
    amplitude = onp.log1p(onp.exp(z + 1.0))
    expected = (amplitude @ BASIS).reshape(NPIX, NPIX)
    image = Image(LatentField(z, _decoder), SCALE)
    assert onp.allclose(image.brightness, expected / expected.sum(), atol=1e-6)


def test_linear_output_gives_no_flux_where_the_decoder_is_not_positive():
    def signed(latent):
        return np.outer(np.array([1.0, -1.0, 0.0, 2.0]), np.ones(4)) * latent

    image = Image(LatentField(1.0, signed), SCALE)
    rows = onp.asarray(image.brightness).sum(axis=1)
    assert onp.allclose(rows, [4 / 12, 0.0, 0.0, 8 / 12], atol=1e-6)


def test_log_output_is_the_softmax_of_the_decoder_image():
    ramp = onp.linspace(-2.0, 1.0, NPIX * NPIX).reshape(NPIX, NPIX)
    image = Image(LatentField(1.0, lambda s: s * ramp, output="log"), SCALE)
    expected = onp.exp(ramp) / onp.exp(ramp).sum()
    assert onp.allclose(image.brightness, expected, atol=1e-6)


def test_each_channel_is_its_slice_of_the_cube():
    z = onp.array([0.5, 0.0, -0.5])
    cube = onp.asarray(_cube_decoder(z))
    for channel in range(3):
        field = LatentField(z, _cube_decoder, channel=channel)
        got = Image(field, SCALE).brightness
        want = cube[channel] / cube[channel].sum()
        assert onp.allclose(got, want, atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [{"channel": 3}, {"channel": 0, "cube": False}, {"output": "log10"}],
)
def test_a_wrong_channel_or_output_is_rejected(kwargs):
    decoder = _cube_decoder if kwargs.pop("cube", True) else _decoder
    with pytest.raises(ValueError, match="channel|output"):
        LatentField(onp.zeros(3), decoder, **kwargs)


def test_image_priors_put_a_standard_normal_on_the_latent_vector():
    start = System(
        star=PointSource(),
        env=Image(LatentField(onp.zeros(3), _decoder), SCALE, flux=0.4),
    )
    priors = image_priors(start)
    prior = priors["env.log_brightness.latent"]
    assert list(priors) == ["env.log_brightness.latent"]
    assert prior.event_shape == (3,) and prior.batch_shape == ()
    z = onp.array([0.5, -1.0, 2.0])
    want = dist.Normal(0.0, 1.0).log_prob(z).sum()
    assert onp.isclose(prior.log_prob(z), want)


def _scene(latent, flux, channel=None):
    decoder = _decoder if channel is None else _cube_decoder
    field = LatentField(latent, decoder, channel=channel)
    return System(star=PointSource(), env=Image(field, SCALE, flux=flux))


def _data(model, wavelength, seed):
    data = vlti_oidata(
        hour_angles_h=(-3.0, -1.0, 1.0, 3.0),
        wavelengths_m=[wavelength],
        sigma_v2=0.003,
        sigma_cp_deg=0.3,
    )
    return data.with_model(model, key=jax.random.PRNGKey(seed))


TRUE_Z = onp.array([1.2, -0.6, 0.4])


def test_a_decoded_image_is_recovered_by_fitting_its_latent():
    truth = _scene(TRUE_Z, 0.4)
    data = _data(truth, 3.5e-6, seed=0)
    start = _scene(onp.zeros(3), 0.4)
    result = fit(start, image_priors(start), data)

    assert result.info["converged"]
    got = onp.asarray(result.model.env.brightness)
    want = onp.asarray(truth.env.brightness)
    assert onp.abs(got - want).max() < 0.1 * want.max()
    assert result.info["chi2_red"] < 1.5


def test_a_joint_fit_shares_the_latent_and_recovers_each_filter_flux():
    fluxes = (0.3, 0.4, 0.5)
    wavelengths = (3.8e-6, 4.3e-6, 4.8e-6)
    data_models = [_scene(TRUE_Z, f, channel=i) for i, f in enumerate(fluxes)]
    data = [
        _data(m, wl, seed=i)
        for i, (m, wl) in enumerate(zip(data_models, wavelengths))
    ]

    def three(latent, f0, f1, f2, **_):
        return [
            _scene(latent, f, channel=i) for i, f in enumerate((f0, f1, f2))
        ]

    priors = {"latent": dist.Normal(np.zeros(3), 1.0).to_event(1)}
    priors |= {f"f{i}": dist.LogUniform(1e-3, 1.0) for i in range(3)}
    init = {"latent": onp.zeros(3), "f0": 0.35, "f1": 0.35, "f2": 0.35}
    result = fit(three, priors, data, init=init)

    assert result.info["converged"]
    got = [float(result.values[f"f{i}"]) for i in range(3)]
    assert onp.allclose(got, fluxes, atol=0.02)
    # A common scale of the blob amplitudes leaves the unit-sum image
    # unchanged, so compare images, not latents.
    for model, truth in zip(result.model, data_models):
        got = onp.asarray(model.env.brightness)
        want = onp.asarray(truth.env.brightness)
        assert onp.abs(got - want).max() < 0.1 * want.max()


MAS2RAD = onp.pi / 180.0 / 3600.0 / 1000.0


def test_row_zero_is_north_and_column_zero_is_east():
    # One lit pixel at row 3, column 11 of a 16-pixel grid: North and West of
    # the centre. The phasor is written out, not taken from a virgil model.
    decoder = lambda z: z[0] * np.zeros((NPIX, NPIX)).at[3, 11].set(1.0)  # noqa: E731
    image = Image(LatentField(onp.ones(1), decoder), 2.0)
    offsets = (onp.arange(NPIX) - (NPIX - 1) / 2) * 2.0
    dra, ddec = -offsets[11], -offsets[3]
    assert dra < 0.0 < ddec
    rng = onp.random.default_rng(0)
    u, v = rng.uniform(-6.0, 6.0, (2, 40))
    wavelength = 4.8e-6
    phase = -2j * onp.pi * MAS2RAD * (u * dra + v * ddec) / wavelength
    got = onp.asarray(image.model(u, v, wavelength))
    assert onp.allclose(got, onp.exp(phase), atol=1e-5)


def _mlp():
    class Decoder(eqx.Module):
        net: eqx.nn.MLP

        def __call__(self, latent):
            return self.net(latent).reshape(NPIX, NPIX)

    net = eqx.nn.MLP(
        3,
        NPIX * NPIX,
        24,
        2,
        activation=jax.nn.softplus,
        final_activation=jax.nn.softplus,
        key=jax.random.PRNGKey(1),
    )
    return Decoder(net)


def _conv():
    key = jax.random.split(jax.random.PRNGKey(2), 3)
    return eqx.nn.Sequential(
        [
            eqx.nn.Linear(3, 8 * 4 * 4, key=key[0]),
            eqx.nn.Lambda(jax.nn.softplus),
            eqx.nn.Lambda(lambda x: x.reshape(8, 4, 4)),
            eqx.nn.ConvTranspose2d(
                8, 4, 3, stride=2, padding=1, output_padding=1, key=key[1]
            ),
            eqx.nn.Lambda(jax.nn.softplus),
            eqx.nn.ConvTranspose2d(
                4, 1, 3, stride=2, padding=1, output_padding=1, key=key[2]
            ),
            eqx.nn.Lambda(jax.nn.softplus),
            eqx.nn.Lambda(lambda x: x[0]),
        ]
    )


@pytest.mark.parametrize("make", [_mlp, _conv], ids=["mlp", "conv"])
def test_an_equinox_decoder_goes_through_get_fit_and_diagnose(make):
    # Gain 4: random weights at unit gain barely depend on the latent, so the
    # start would already fit.
    decoder = jax.tree_util.tree_map(
        lambda x: 4.0 * x if eqx.is_array(x) else x, make()
    )

    def scene(latent):
        field = LatentField(latent, decoder)
        return System(star=PointSource(), env=Image(field, SCALE, flux=0.4))

    truth = scene(onp.array([2.0, -1.5, 1.5]))
    start = scene(onp.zeros(3))
    data = _data(truth, 3.5e-6, seed=0)
    assert start.get("env.log_brightness.latent").shape == (3,)

    result = fit(start, image_priors(start), data)
    assert result.info["converged"]
    want = onp.asarray(truth.env.brightness)

    def error(model):
        return onp.abs(onp.asarray(model.env.brightness) - want).max()

    # The start is far from the truth: the fit must have moved to the data.
    assert error(start) > 0.3 * want.max()
    assert error(result.model) < 0.1 * want.max()
    assert result.info["chi2_red"] < 1.5
    checks = diagnose(result.model, data).checks
    assert onp.isclose(
        checks["chi2_red"][0], result.info["chi2_red"], rtol=1e-3
    )


def test_the_latent_gradient_matches_finite_differences():
    with jax.enable_x64(True):
        decoder = _Decoder(np.asarray(BASIS, dtype=float), None)
        u, v = onp.linspace(1e5, 5e6, 7), onp.linspace(-4e6, 3e5, 7)

        def amplitude(z):
            image = Image(LatentField(z, decoder), SCALE)
            return np.abs(image.model(u, v, 1.0)).sum()

        z = np.array([0.4, -0.7, 1.1])
        grad = jax.grad(amplitude)(z)
        step = 1e-5
        fd = onp.array(
            [
                (amplitude(z.at[i].add(step)) - amplitude(z.at[i].add(-step)))
                / (2 * step)
                for i in range(3)
            ]
        )
        assert onp.allclose(grad, fd, rtol=1e-6, atol=1e-9)


def test_a_float32_fit_recovers_the_decoded_image():
    truth = _scene(TRUE_Z, 0.4)
    data = _data(truth, 3.5e-6, seed=0)
    start = _scene(onp.zeros(3), 0.4)
    result = fit(start, image_priors(start), data, dtype="float32")
    assert result.info["converged"]
    got = onp.asarray(result.model.env.brightness)
    want = onp.asarray(truth.env.brightness)
    assert onp.abs(got - want).max() < 0.1 * want.max()


def test_a_float32_conv_decoder_closed_over_by_a_function_model_fits():
    # fit's dtype cast cannot reach a decoder inside a closure; the field
    # casts its own weights, or the conv sees float64 against float32.
    # Cast explicitly: the suite runs with x64 on, so _conv() alone is float64.
    decoder = jax.tree_util.tree_map(
        lambda x: (4.0 * x).astype("float32") if eqx.is_array(x) else x,
        _conv(),
    )
    assert {
        x.dtype for x in jax.tree_util.tree_leaves(decoder) if eqx.is_array(x)
    } == {np.dtype("float32")}

    def scene(latent):
        field = LatentField(latent, decoder, channel=None)
        return System(star=PointSource(), env=Image(field, SCALE, flux=0.4))

    truth = scene(onp.array([2.0, -1.5, 1.5]))
    data = _data(truth, 3.5e-6, seed=0)
    priors = {"latent": dist.Normal(np.zeros(3), 1.0).to_event(1)}
    result = fit(scene, priors, data, init={"latent": onp.zeros(3)})
    assert result.info["converged"]
    want = onp.asarray(truth.env.brightness)
    got = onp.asarray(result.model.env.brightness)
    assert onp.abs(got - want).max() < 0.1 * want.max()


def test_the_gradient_is_finite_where_the_decoder_is_nowhere_positive():
    with jax.enable_x64(True):

        def dead(latent):
            return -np.ones((8, 8)) + 0.0 * latent.sum()

        u, v = onp.linspace(1e5, 5e6, 7), onp.linspace(-4e6, 3e5, 7)

        def loss(z):
            image = Image(LatentField(z, dead), SCALE)
            return (1e6 * np.abs(image.model(u, v, 1.0) - 0.3) ** 2).sum()

        grad = jax.grad(loss)(np.zeros(3))
        assert onp.all(onp.isfinite(grad))


def test_a_nan_decoder_output_raises_rather_than_becoming_zero_flux():
    def broken(latent):
        return np.ones((8, 8)).at[2, 3].set(np.nan) + 0.0 * latent.sum()

    with pytest.raises(ValueError, match="NaN"):
        Image(LatentField(onp.zeros(3), broken), SCALE)


def test_a_float32_decoder_hidden_in_a_closure_fits():
    # The field cannot cast weights it cannot see, so it casts the latent.
    net = jax.tree_util.tree_map(
        lambda x: (4.0 * x).astype("float32") if eqx.is_array(x) else x,
        _conv(),
    )

    def scene(latent):
        field = LatentField(latent, lambda z: net(z))
        return System(star=PointSource(), env=Image(field, SCALE, flux=0.4))

    data = _data(scene(onp.array([2.0, -1.5, 1.5])), 3.5e-6, seed=0)
    priors = {"latent": dist.Normal(np.zeros(3), 1.0).to_event(1)}
    result = fit(scene, priors, data, init={"latent": onp.zeros(3)})
    assert result.info["chi2_red"] < 1.5
