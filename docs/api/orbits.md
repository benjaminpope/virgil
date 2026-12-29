# `virgil.orbits`

Keplerian orbits of a binary's secondary about its primary, in virgil's
conventions: `dra` East, `ddec` North and `dz` away from the observer (mas);
`inc` below 90° turns the position angle forward; `Omega` is the position
angle of the node where the secondary recedes; `omega` is the secondary's
argument of periastron; and times are days since a static float64 `t_ref`.
Kepler's equation is solved by jaxoplanet, installed with
`pip install "virgil-astro[orbits]"`.

Radial velocities from several spectrographs can share an orbit fit without
fitting their zero points: `RVData(..., instrument=labels)` with
`RVData.term(params, marginalize_offsets=(mean, sd))` marginalizes one velocity
zero point per instrument analytically (Luger, Foreman-Mackey & Hogg 2017,
arXiv:1710.11136), and `term.posterior(values)` reports them after the fit.
With a broad prior this is the profile likelihood plus a log-determinant
correction; only a finite prior width is supported. The prior must be
stated: `marginalize_offsets=True` is an error, not a default of N(0, 1000²)
km/s.

**Angles without a wrap.** `orientation_priors()` samples the node and
periastron as [angle vectors](angles.md): 2Ω and ϖ = Ω + ω for positions
alone, whose (Ω, ω) and (Ω + 180°, ω + 180°) then fall on one point, or Ω and
ϖ (`positions_only=False`) when RVs fix the node.
`KeplerOrbit.from_varpi(..., varpi, a_mas, two_Omega=...)` builds the orbit.
Uniform angles with a prior uniform in cos i are the invariant prior on the
orientation; the map to (2Ω, ϖ) has a constant Jacobian. The vectors follow
Octofitter's `UniformCircular` and exoplanet's `Angle` (see
[`virgil.angles`](angles.md)).

**The position angle at a reference epoch.** For short arcs,
`KeplerOrbit.from_position_angle(period, theta, ecc, inc, omega, Omega, a_mas,
t_ref)` takes θ, the position angle at `t_ref`, which astrometry measures
directly, in place of `dt_peri` (after Thompson et al. 2023). Sample θ as an
[angle vector](angles.md), and add `position_angle_prior(orbit_fn)` to the
`likelihoods=`. It adds log|∂M/∂θ|, so that the prior stays uniform in the
time of periastron, which is the invariant prior, rather than uniform in θ.
The map is singular at i = 90°, where the position angle takes only two values.
Near edge-on, keep `dt_peri` or use `StateVectorOrbit`.

Positions measured by an instrument whose North or plate scale is
uncertain take per-dataset calibration terms:
`PositionData.term(orbit, north_angle="north_b", plate_scale="scale_b")`
compares the data with `m R(δ)` times the orbit's positions, so that every
measured position angle is the true one plus δ and every separation is m
times the true one. `"north_b"` and `"scale_b"` are fitted values, with
priors you supply (there is no default width; a Gaussian should come from
the instrument's astrometric calibration). These terms follow Octofitter
(Thompson et al. 2023, AJ 166, 164). The interferometric counterparts are
the `noise=` terms `north_angle` and `wavel_scale`
(see [`OIData.with_north_angle`][virgil.oidata.OIData.with_north_angle]).

**Several companions.**
[`HierarchicalOrbit`][virgil.orbits.HierarchicalOrbit] places companions of
one primary on nested Kepler orbits, in
[Jacobi coordinates](../conventions.md#several-companions). Its
`companion(k)` and `barycentre()` take the place of an orbit in `PositionData`,
`Attached` and `GaiaEpochAstrometry`. It has no radial velocities yet.

**Credit and related software.** Kepler's equation is solved by
[jaxoplanet](https://github.com/exoplanet-dev/jaxoplanet) (Hattori et al.,
[doi:10.5281/zenodo.10736936](https://doi.org/10.5281/zenodo.10736936)), the
JAX successor to exoplanet (Foreman-Mackey et al. 2021, JOSS 6, 3285); please
cite it with virgil when you fit orbits. The Thiele–Innes solve in
`starting_orbits` is the classical method (Thiele 1883, AN 104, 245;
Hartkopf, McAlister & Franz 1989, AJ 98, 1014). Analytic marginalization of RV
zero points is also done by orvara (Brandt et al. 2021, AJ 162, 186). For
orbit fits to relative and absolute astrometry and RVs without an
interferometric scene, mature codes exist:
[orbitize!](https://github.com/sblunt/orbitize) (Blunt et al. 2020, AJ 159, 89; v3: Blunt et al. 2024, JOSS 9, 6756; the OFTI
sampler: Blunt et al. 2017),
[Octofitter](https://github.com/sefffal/Octofitter.jl) (Thompson et al. 2023,
AJ 166, 164; it also fits closure phases and kernel phases of point sources)
and [orvara](https://github.com/t-brandt/orvara) (Brandt et al. 2021). They
document the same conventions as virgil (the secondary's ω, +z away from the
observer), not yet checked numerically. virgil's orbits exist to drive
time-dependent scenes, extended components included, in JAX.
[`GaiaEpochAstrometry.term`][virgil.orbits.GaiaEpochAstrometry.term] adds
Gaia DR4 along-scan epoch astrometry of the photocentre to `fit`, jointly with
positions, RVs and interferometric scenes; for Hipparcos, HGCA or Gaia
catalogue astrometry use one of those codes and bring the result in as a
prior.

::: virgil.orbits
    options:
      members:
        - KeplerOrbit
        - ThieleInnesOrbit
        - StateVectorOrbit
        - HierarchicalOrbit
        - PositionData
        - RVData
        - GaiaEpochAstrometry
        - period_grid
        - starting_orbits
        - total_mass
        - distance_pc
        - AxialVonMises
        - orientation_priors
        - orientation_from_varpi
        - position_angle_prior
        - position_angle_log_jacobian
