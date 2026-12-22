# Imaging convergence criteria (committed before any held-out run)

Pre-registration for the held-out test of the image-fit certificate of virgil 0.4.3: an image fit reports `converged`
only when an optimality certificate passes. About 2,500 synthetic fits are checked against the rules H1–H4 below by
independent code in virgil-validation. A change after a run is a recorded decision in git; nothing is loosened after a
failure without Ben's ruling.

Sources: the convergence design (D-I, approved by Ben 2026-12-17), sections 1.2–1.5, 6 and 8, with the guard amendment
of 2026-12-21; the finishing plan approved by Ben 2026-12-22.

## Commit rule

- The criteria commit is `git log -1 --first-parent --format=%H origin/main -- design/imaging_convergence_criteria.md`,
  after a fetch. The runner accepts no other, and records it. Both runs use the same one.
- Before run 1, a change is a new commit on main with a change-log row, and gives new seeds. After run 1 has started
  there is no re-roll, except as Ben rules.
- There is no hash registry and no override flag.
- Nothing is loosened after a failure without Ben's ruling.

## Seeds

- **Held-out seeds** come from the criteria commit's hash: its first 8 hex digits, read as an integer, seed a numpy
  `SeedSequence`.
- **Pilot seeds** are the `SeedSequence` entropies **101, 102 and 103**, and no others. The held-out runs never use
  them: the runner refuses a held-out run whose entropy from the hash is one of them.
- A pilot may stop the campaign, but it is never evidence for H1–H4.

## The certificate under test

J is the negative log posterior in nats (½χ² plus the penalties). b is the image in flux per pixel. The free coordinates
are every pixel with lo_j < hi_j plus the fitted nuisances; pixels outside the support are fixed and excluded. On the
support the pixel box is [0, ∞) for a softmax or sqrt image, and the fit's own box for a linear one. Softmax and sqrt
pixels are differentiated at b + 10⁻¹² max_k b_k. A fitted total flux of a softmax image is carried by its pixels, not
scored as a nuisance. d_j = ∂J/∂b_j − μ, with μ = Σ b_j ∂J/∂b_j / F when the total flux F is fixed and μ = 0 when it is
free. H^d_jj is the data-only Gauss–Newton (Fisher) curvature along coordinate j's free direction: e_j − b/F where the
flux of a softmax image is fixed, e_j otherwise. The scaled step is π_j = b_j − clip(b_j − d_j/H^d_jj, lo_j, hi_j), and
z_j = π_j·(H^d_jj)^½; nuisances use the same form in the prior's coordinate, with the prior's box.

**Level 1** (default verdict, every image fit). Certified ⇔ (a) max |z_j| ≤ **τ = 0.1** over all free coordinates, and
(b) the soft-mode guard neither fires nor reports a non-finite bound.

- **Guard.** Jacobi-preconditioned CG (at most 50 iterations) on the pixel block of the flux-space Newton system, H =
  data Gauss–Newton + the penalty's Hessian, nuisances held fixed. It fires when a lower bound on the decrease of the
  quadratic model inside the box of the pixel bounds, at fixed group flux where the flux is fixed, exceeds **½ nat**.
  The bound is evaluated at feasible points, so it holds for any H. A non-finite bound is reported as such, never
  dropped. It is skipped for a non-convex penalty.
- **H^d, by path.** (1) The diagonal is one constant over the free pixels (data linear in the image, on a free flux or
  a `LinearImage`: Σ_i w_i |a(u_i)|²), checked by exact Hessian–vector products at up to 13 pixels to 1e-10 relative.
  (2) Otherwise, exact autodiff over min(coordinates, data rows) passes when that number is at most 1024. (3) Above
  that, Hutchinson probes until each pixel's relative standard error is below 10 %, or 256 probes; `approximate=True`.
  The number of fits on path 3 is reported.
- Level 1 makes no distance claim.

**Level 2** (opt-in gate): an upper bound on the Newton decrement ½gᵀH⁻¹g of the pixel block ≤ **ε = ½τ² = 0.005 nats**.
With X = diag(√b), M = 4X H^D X + (4w/F₀) I and q = −2X g, where H^D is the full data Gauss–Newton matrix, gᵀH⁻¹g =
qᵀM⁻¹q, so the gate is ½ × (upper bound on qᵀM⁻¹q) ≤ ε, from `qᵀM⁻¹q ≤ (2qᵀx − xᵀMx) + ‖r‖²/λ_lo` with r = q − Mx the
true float64 residual and λ_lo = 4w/F₀. Here F₀ is the fixed reference flux of the entropy (`image.reference_flux`), not
the fitted total F. This λ_lo holds when the penalty's Hessian in b is (w/F₀) diag(1/b) (Skilling's entropy): 4X H^D X
is then positive semi-definite and λ_min(M) ≥ 4w/F₀. Computable for a lone `MaxEntropy`, free total flux and a float64
Gauss–Newton Hessian–vector product.

**Verdict and stop rule.** For image fits `converged ⇔ certified`. A fit that reaches `max_steps` or `time_limit`
uncertified is `converged=False`. `fit` runs rounds until the certificate passes or a round gains nothing
(`"stalled"`/`"limit"`); `certify=False` is the pre-certificate path.

## Cases

Synthetic only; no named target.

- **Data:** OI V² plus closure phases on a non-redundant 7-hole grid; OI on a 4-telescope sparse track; radio complex
  visibilities on a sparse track and on a Y snapshot.
- **Morphologies:** point + disc, ring, binary with an extended companion, a field-filling disc, a gapped disc.
- **Regularizers:** MEM, TSV and TV, at weights {10, 1, 0.1, 0.01} × w_D, where w_D is Morozov's raw χ²/N = 1 weight,
  found by virgil-validation.
- **Seeds:** 3 per cell.
- **Size:** 32² for the convex H1/H2 cells and 64² for H3/H4.

`StarletL1` and `Laplacian` are not tested; no claim is made that such fits certify.

**Frozen inputs.** Geometries, noise levels, morphology parameters, the w_D bracket and the exact `fit` calls are in one
table in virgil-validation, `imaging_convergence/cases.toml`. Its commit is written here, with a change-log row, after
the pilot and before run 1; the runner refuses any other.

- Each dataset is simulated once in float64 by virgil-validation from
  `SeedSequence(entropy, spawn_key=(data, morphology, sampling, seed))`, saved, and read by every fit of it: all
  regularizers, weights, starts and both virgil versions.
- Fits use `dtype="float64"`, the `moments` start (except the flat arm), virgil's default method and step limit
  (L-BFGS-B followed by `newton_polish` in the polish arm), no `time_limit`, and no free parameter but the pixels and,
  where free, the total flux.
- w_D is found per dataset and regularizer, with N the number of independent real data. If χ²/N = 1 has no root in the
  bracket, the end nearest 1 is used and flagged, and the fits stay in the denominators.

## Runs

| Arm | Design | Fits | Run |
|---|---|---:|---:|
| main | 4 px per λ/B_max, full factorial: 4 data × 5 morphologies × 3 regularizers × 4 weights × 3 seeds | 720 | 1 |
| oversampling | 2 and 6 px; ring and field-filling disc only | 576 | 1 |
| 0.4.2 baselines for H4 | main arm, run on virgil 0.4.2 | 720 | 1 |
| flat start | report-only; linear data, 4 px | 360 | 1 |
| polish | MEM, 0.1 and 0.01 w_D, 4 px | 120 | 2 |
| **total** | | **2,496** | |

Run 1 is 2,376 fits. Run 2 is the 120 polish fits, after package I6 (`newton_polish` and the Level 2 bound) merges. Both
are OzSTAR stages that Ben submits. The SPIE contest data are report-only: SPIE contest fits are outside the 2,496 and
every rule.

## Independent check (virgil-validation `imaging_convergence/`)

It shares no virgil internals.

- A NumPy certificate and guard with a dense Jacobian and Hessian; z_max agrees to 1e-6 × max(1, z_max) on paths 1–2;
  an infinite or NaN value agrees only with the same.
- The exact decrement: the largest decrease of the quadratic model (data Gauss–Newton + penalty Hessian) inside the
  pixel box, at fixed group flux where the flux is fixed, from a dense solve. A guard firing is correct if the checker
  finds a feasible point whose decrease is at least the reported lower bound, to 1e-6 relative; for an indefinite H any
  such point is enough.
- A float64 reference optimum b* on convex cells (dense projected Newton, 32²), with marginal σ from the face-reduced
  dense inverse of H, the same data Gauss–Newton plus penalty Hessian as in the decrement.

These supply H1 and H2.

## Pass rules

Every cell reports raw χ²/N.

**Counting.** Denominators are fixed at the planned numbers. A fit counts as uncertified unless it returns
`certified=True`: exceptions, non-finite results, `certified=None`, step caps and out-of-memory all count against H3. A
task lost to the cluster (node failure, or the job's time limit) is rerun at the same commits and seeds, and the rerun
counts. No rule is scored until its run is complete. Flat-start fits count for H1a only. Main and oversampling fits at
0.01 w_D are reported, not gated by H3.

- **H1 soundness.** Zero tolerance: one failing fit fails H1. It is then a bug with a reproducing case, fixed in code,
  never by changing τ or ε.
  - **H1a**, all cells: virgil-validation reproduces every reported z_max (paths 1–2, to the tolerance above), and every
    guard firing is correct (as defined above). The checker recomputes the verdict of every fit from the reported
    numbers: certified ⇔ z_max ≤ 0.1, `decrement_lower` ≤ ½ nat and no non-finite bound. A reported `certified` or
    `converged` that differs from it fails H1a.
  - **H1b**, convex cells: every Level-2-certified fit has max_j |b_j − b*_j|/σ_j ≤ 0.2. This is an empirical criterion:
    0.1 by Cauchy–Schwarz for quadratic J, with a 2× margin because the entropy is not quadratic.
  - **H1c**, convex cells: Level 1's distance to b* and κ_s are reported per cell, not gated, because Level 1 makes no
    distance claim.
- **H2 detection.** 100 trials per type, zero tolerance:
  - at b*, Levels 1 and 2 pass;
  - a single-pixel displacement to z = 0.5 fails Level 1;
  - zeroing 1% of lit pixels fails, with `dead_fraction` > 0;
  - a displacement along the softest mode, and (MEM) along an out-of-band ln b mode, each to an exact decrement of 2
    nats, fails Level 1 through the guard, and fails Level 2.
- **H3 reachability**, per stratum (data type × regularizer, 12 strata), pooled over morphologies, oversamplings, seeds
  and weights ≥ 0.1 w_D:
  - n = 81 fits per stratum, so a stratum passes with at most 4 uncertified fits (⌊0.05n⌋);
  - polish arm at 0.01 w_D: n = 60 pooled, at most 3 failures;
  - nominal Clopper–Pearson 95% intervals reported (they assume independent fits);
  - no re-rolls;
  - 100% of uncertified fits must report `converged=False`.
- **H4 no harm.** Where 0.4.2 also ends certified (judged by the new certificate):
  - the new objective is ≤ the old + 0.01 nats;
  - raw χ²/N, old against new, is tabulated;
  - a median runtime ratio above 3× goes to Ben.

## Records

Each run records the criteria, virgil, virgil-validation and case-table commits, the JAX version, the node type,
container and x64 flag, and for every fit the H^d path, rounds, stop code, steps and wall time, with raw χ²/N for every
cell.
Results stay in virgil-validation, never in public docs.

## Consequence

The test gates the **0.4.3 tag**. If it fails, certification returns to opt-in before the cut (Ben, 2026-12-22).

## Change log

| Date | Change | After seeing a result it affects? |
|---|---|---|
| 2026-12-22 | First version | No: no held-out run or pilot exists |
