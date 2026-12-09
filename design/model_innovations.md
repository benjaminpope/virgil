# Source models in virgil: departures from published practice

The register that `AGENTS.md` ("Methods beyond published practice") asks for, for source models. The radio
imaging register is `radio_imaging_innovations.md`. Each item gives the claim, the references it rests on, the
tests that pin it, the virgil-validation (vv) check or "none yet", and a **Status**: *established*, *derived* or
*novel / experimental*. Novel or experimental items are opt-in, never defaults.

## M1. Exponential fade along an `ArchimedeanSpiral` arm

- **What.** `ArchimedeanSpiral(fade=f)` weights the arm's brightness per unit arc length by
  $\exp(-f\,\theta/2\pi)$: $f$ e-foldings lost per turn. `fade = 0`, the default, is a uniform arm.
- **Status: novel / experimental.** The geometry of the arm is established: an Archimedean spiral for dust
  carried out at constant speed from a rotating source (Tuthill, Monnier & Danchi 1999; Tuthill et al. 2008;
  Han et al. 2020, appendix C, for Apep). The brightness law is not. Tuthill et al. (2008) measure a profile
  along the arm of WR 104 that has no closed form, and no paper found gives an exponential in the winding
  angle. It is a one-parameter convenience, chosen because it is positive, monotonic and reaches the uniform
  arm continuously.
- **Why opt-in.** The default `fade = 0` keeps the established model; a fit that frees `fade` should say so.
- **Tests.** `tests/test_archimedean_spiral.py`: the visibility of an inclined, faded arm against an
  independent quadrature along the arm, the image against its discrete Fourier transform, and gradients with
  respect to `fade` against finite differences. These check that the code computes the stated law, not that
  the law describes a real pinwheel.
- **vv check.** None yet. An independent check of the spiral's Fourier transform has been requested in
  virgil-validation.
- **References.** In `references/provenance.toml` (checked on arXiv, not on ADS): Tuthill, Monnier & Danchi
  1999, Nature 398, 487 (arXiv:astro-ph/9904092); Tuthill et al. 2008, ApJ 675, 698 (arXiv:0712.2111); Han et
  al. 2020, MNRAS 498, 5604 (arXiv:2008.05834).

## M2. Learned-decoder images (`fields.LatentField`)

- **What.** An `Image` whose log-brightness is `log(decoder(z))` (or `decoder(z)` with `output="log"`) for a
  decoder trained outside virgil, fitted in its latent `z` under a standard-normal prior (`image_priors`). A
  cube-valued decoder with `channel=` ties several filters to one latent, with free per-filter fluxes through a
  function model.
- **Claim.** With `z ~ N(0, I)`, the fit maximizes `log p(data | decoder(z)) + log N(z; 0, I)`: MAP estimation in
  latent space, not the MAP image (the mode of the induced image density differs by the decoder's volume
  factor, and the unit-sum normalization makes the map many-to-one). The standard-normal prior is the
  decoder's own only if it was trained with one (a VAE).
- **Status: experimental, opt-in; source Goldfine et al. (in prep.) (R5, Ben, 2026-12-07).** The paper will
  depend on virgil, is not cited in the virgil paper, and will document the method fully; Ben is a coauthor.
  Ported from J. Goldfine's latent-space models in the frito repository (`JonahDG/frito`, branch `dev`, commit
  `054a646d501b3f2beea3ca8f9dd52decf04373ff`, `src/frito/dorito_updates.py`: `AutoencoderBasis`,
  `TransformedResolvedDiscoModel`, `latent_gaussian_prior`; `[ref.frito]`). Charles et al. (2026) is not the
  source. Related work, context only, ADS-verified 2026-12-07: Bora et al. 2017 (arXiv:1703.03208), recovery of
  a signal by optimizing the latent of a trained generator against linear measurements, which is this fit with
  a Fourier measurement operator; Claes et al. 2020 (ORGANIC, SPIE 11446, arXiv:2012.05947), a GAN prior
  trained on radiative-transfer models for VLTI/CHARA image reconstruction, the closest optical-interferometry
  precedent (it fits images from a generator under a prior, on synthetic data); and Mars et al. 2025
  (arXiv:2507.21270), generative imaging for radio interferometry (a related generative prior, not a latent MAP
  fit). Related, not the method: Sanchez-Bermudez et al. 2026 (SPIE 14148, Deep Image Prior,
  doi:10.1117/12.3104090), which trains no decoder beforehand. What stays unpublished is the use on AMI DISCOs
  and the joint multi-filter latent.
- **Why opt-in.** It is a new class; nothing builds one by default. The decoder, and so the prior, is the
  user's.
- **Tests.** `tests/test_latent_field.py`: linear and log outputs against the normalized decoder image and its
  softmax, computed directly; no flux where the decoder is not positive; channel slices of a cube; the latent
  prior's shape and density; row 0 North and column 0 East, against a written-out point-source phasor; the
  latent gradient against finite differences; `eqx.nn` MLP and `Sequential` conv decoders through `get`, `fit`
  and `diagnose`; recovery of a simulated decoded image (single filter, float64 and float32) and of three
  per-filter fluxes and images with a shared latent (joint).
- **vv check.** None yet (LF-3).
