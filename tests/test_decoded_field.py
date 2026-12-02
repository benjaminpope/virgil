import equinox as eqx
import jax
import jax.numpy as np
import numpy as onp
import numpyro.distributions as dist
import pytest

from virgil.coverage import vlti_oidata
from virgil.fields import DecodedField
from virgil.fitting import fit
from virgil.imaging import image_priors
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
    with ``tint``, a cube of three channels whose blobs brighten in turn."""

    basis: jax.Array
    tint: jax.Array | None

    def __call__(self, latent):
        amplitude = jax.nn.softplus(latent + 1.0)
        image = (amplitude @ self.basis).reshape(NPIX, NPIX)
        if self.tint is None:
            return image
        return image[None] * self.tint ** np.arange(3)[:, None, None] / 2.0


BASIS = _blobs()
_decoder = _Decoder(np.asarray(BASIS), None)
_cube_decoder = _Decoder(
    np.asarray(BASIS), np.array([1.0, 1.5, 2.0])[:, None, None]
)


def test_linear_output_is_the_normalised_decoder_image():
    z = onp.array([0.3, -1.0, 2.0])
    amplitude = onp.log1p(onp.exp(z + 1.0))
    expected = (amplitude @ BASIS).reshape(NPIX, NPIX)
    image = Image(DecodedField(z, _decoder), SCALE)
    assert onp.allclose(image.brightness, expected / expected.sum(), atol=1e-6)


def test_linear_output_gives_no_flux_where_the_decoder_is_not_positive():
    def signed(latent):
        return np.outer(np.array([1.0, -1.0, 0.0, 2.0]), np.ones(4)) * latent

    image = Image(DecodedField(1.0, signed), SCALE)
    rows = onp.asarray(image.brightness).sum(axis=1)
    assert onp.allclose(rows, [4 / 12, 0.0, 0.0, 8 / 12], atol=1e-6)


def test_log_output_is_the_softmax_of_the_decoder_image():
    ramp = onp.linspace(-2.0, 1.0, NPIX * NPIX).reshape(NPIX, NPIX)
    image = Image(DecodedField(1.0, lambda s: s * ramp, output="log"), SCALE)
    expected = onp.exp(ramp) / onp.exp(ramp).sum()
    assert onp.allclose(image.brightness, expected, atol=1e-6)


def test_each_channel_is_its_slice_of_the_cube():
    z = onp.array([0.5, 0.0, -0.5])
    cube = onp.asarray(_cube_decoder(z))
    for channel in range(3):
        field = DecodedField(z, _cube_decoder, channel=channel)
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
        DecodedField(onp.zeros(3), decoder, **kwargs)


def test_image_priors_put_a_standard_normal_on_the_latent_vector():
    start = System(
        star=PointSource(),
        env=Image(DecodedField(onp.zeros(3), _decoder), SCALE, flux=0.4),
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
    field = DecodedField(latent, decoder, channel=channel)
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


@pytest.mark.slow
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


@pytest.mark.slow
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
    priors |= {f"f{i}": dist.Uniform(0.0, 1.0) for i in range(3)}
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
