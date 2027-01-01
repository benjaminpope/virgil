# Imaging convergence criteria (committed before any held-out run)

Pre-registration for the held-out test of the image-fit certificate of virgil 0.4.3: an image fit reports `converged`
only when an optimality certificate passes. About 2,500 synthetic fits are checked against the rules H1–H4 below by
independent code in virgil-validation. A change after a run is a recorded decision in git; nothing is loosened after a
failure without Ben's ruling.

Sources: the convergence design (D-I, approved by Ben 2026-12-17), sections 1.2–1.5, 6 and 8, with the guard amendment
of 2026-12-21; the finishing plan approved by Ben 2026-12-22; Ben's rulings of 2026-12-22 on the independent review
(image type, distance check, soft-mode trials, H4, a further attempt, code changed after run 1; H3 unchanged);
Ben's rulings of 2026-12-23 (non-negative pixels for TSV and TV, a squared-visibility first step for optical
data, a star in three optical scenes, bare shapes that must be refused).

## Commit rule

- The criteria commit is `git log -1 --first-parent --format=%H origin/main -- design/imaging_convergence_criteria.md`,
  after a fetch. It is resolved at submission, not on the compute node. The runner accepts no other, and records it.
  Both runs use the same one. This file is therefore not edited between the start of run 1 and the 0.4.3 tag, except to
  start the one further attempt; rulings made in that time are recorded in virgil-validation and copied here afterwards.
- Before run 1, a change is a new commit on main with a change-log row, and gives new seeds. After run 1 has started
  there is no re-roll, except as Ben rules under Consequence.
- There is no hash registry and no override flag.
- Nothing is loosened after a failure without Ben's ruling.

## Seeds

- **Held-out seeds** come from the criteria commit's hash: its first 8 hex digits, read as an integer, seed a numpy
  `SeedSequence`.
- **Pilot seeds** are the `SeedSequence` entropies **101, 102 and 103**, and no others. The held-out runs never use
  them: the runner refuses a held-out run whose entropy from the hash is one of them.
- A pilot may stop the campaign, but it is never evidence for H1–H4.

## The certificate under test

J is the negative log posterior in nats (½χ² plus the penalties). J also includes −ln p_j of the prior of each
fitted parameter j, evaluated at the constrained value x_j without the Jacobian of the map x_j(v_j), so d_j includes
its gradient in v_j. The exception is a prior fitted in its own flat coordinate (a log-uniform in ln x, as `fit`
does for every method but `lbfgsb`), which J leaves out. Under `lbfgsb`, v_j is the value itself: a log-uniform adds
ln x_j to J (up to a constant) and 1/x_j to d_j, and nothing to H_jj, that curvature being negative. The only
nuisance of run 1 is the `cal.flux` of the radio MEM fits, which use `fit`'s default method (LM or L-BFGS): it is
fitted in ln x and adds nothing to J, d_j or H_jj. The `lbfgsb` fits (TSV and TV) fit no nuisance. An
`AngleVector` prior adds its ring (and von Mises) density to J and d_j; having least-squares rows, it also adds their
Gauss–Newton curvature to H^d_jj and H_jj, as do the rows of a tied `noise` term that has them.
b is the image in flux per pixel. The free coordinates
are every pixel with lo_j < hi_j plus the fitted nuisances; pixels outside the support are fixed and excluded. On the
support the pixel box is [0, ∞) for a softmax or sqrt image, and the fit's own box for a linear one. Softmax and sqrt
pixels are differentiated at b + 10⁻¹² max_k b_k. A fitted `flux` of a softmax image itself is carried by its pixels,
not scored as a nuisance; `cal.flux`, where fitted, is a nuisance and is scored. d_j = ∂J/∂b_j − μ, with μ
= Σ b_j ∂J/∂b_j / F when the total flux F is fixed and μ = 0 when it is free. A **unit-sum** image (non-negative
pixels whose penalties see b / Σb, on data that do not see the total: optical TSV and TV) has J independent of Σb:
μ = 0, the penalty's gradient and Hessian are those of the normalized image (chain rule included), the box is
[0, ∞). z_j does not depend on which total the solver holds. The guard leaves Σb free, as for every image whose flux
is not fixed. On a unit-sum image it reports `guard_convex=False`: with Gauss–Newton data curvature, H is then
indefinite. H^d_jj is the data-only Gauss–Newton
(Fisher) curvature along coordinate j's free direction: e_j − b/F where the flux of a softmax image is fixed, e_j
otherwise. The scaled step is π_j = b_j − clip(b_j − d_j/H^d_jj, lo_j, hi_j), and z_j = π_j·(H^d_jj)^½; nuisances use
the same form in the fit's coordinate, with the fit's box: the prior's bounds under `lbfgsb`, and none after `lm`,
`lbfgs` or `adam`, whose coordinate is unbounded, so that the step is not clipped. A `cal.flux` within 0.1 % of a
bound of its prior is listed for Ben. For a nuisance j only, H_jj is that data curvature plus
max(0, ∂²[−ln p_j(x_j(v_j))]/∂v_j²), the curvature of its own elementwise prior in that coordinate v_j (no Jacobian
term), and π_j and z_j both use it. Of that second derivative, the part that is the bend of the map x_j(v_j),
max(0, [−ln p_j]′(x_j)·x_j″(v_j)), is subtracted before the max with 0: it is no width of the prior.
For a log-normal prior nothing is subtracted (it is a normal in v_j = ln x_j); for a truncated normal the added
curvature is the normal's own precision carried to v_j, (x_j′(v_j)/σ)² (a correction accepted by Ben, 2026-12-30).
Nothing is added where the prior is flat in v_j (`Uniform`, `ImproperUniform`, a
log-uniform fitted in its flat coordinate), for an angle vector (its curvature is already in H^d_jj) or a prior that is not
elementwise, or where the second derivative is negative or not finite. The held-out runs use none of: a softmax flux held on its prior bound
(fixed like a bounded pixel), z = ∞ for a negative linear pixel, or the fitted coordinate of a model function's beam.

**Level 1** (default verdict, every image fit). Certified ⇔ (a) max |z_j| ≤ **τ = 0.1** over all free coordinates,
(b) the soft-mode guard neither fires nor reports a non-finite bound, and (c) the image is not on a closure-phase null:
every baseline sample that enters a fitted (unflagged) closure phase has model |V| ≥ **10⁻³** of the largest model |V|
among its dataset's samples. A closure phase is undefined at V = 0, where a fit can stick. (c) concerns closure phases
only, not V², complex visibilities or radio data. It alone starts no lift or restart, holds even where (a) and (b)
cannot be computed, and binds Level 2 and any polish as well. A correct fit of data that really sample a null (a
disc, a near-equal binary) is refused too: (c) sees the model alone and cannot tell the two apart. (d) Evaluating J
at b + 10⁻¹² max_k b_k moves it by no more than 10⁻⁶ max(1, |J|). Where it moves it further, by up to ½ nat and with
the unfloored coordinates still reproducing J, z is reported at the floored point and the image is not certified.
Beyond ½ nat the image is refused without z. Where virgil cannot form its certificate there and refuses, the fit
returns `certified=False` and `converged=False`, and `kkt_report` returns the same with its reason and no numbers. (d)
binds Level 2 and any polish as well. (d) concerns softmax and square-root images, the only ones with a floor: linear
pixels (unit-sum ones included) have none, nothing is evaluated at a floored point, and (d) never fires on them.

- **Guard.** Jacobi-preconditioned CG (at most 50 iterations) on the pixel block of the flux-space Newton system, H =
  data Gauss–Newton + the penalty's Hessian, nuisances held fixed. It fires when a lower bound on the decrease of the
  quadratic model inside the box of the pixel bounds, at fixed group flux where the flux is fixed, exceeds **½ nat**.
  The bound is evaluated at feasible points, so it holds for any H. A non-finite bound is reported as such, never
  dropped. It is skipped for a non-convex penalty.
- **H^d, by path.** (1) The diagonal is one constant over the free pixels (data linear in the image, on a free flux or
  a `LinearImage`: Σ_i w_i |a(u_i)|²), checked by exact Hessian–vector products at up to 13 pixels to 1e-10 relative.
  (2) Otherwise, exact autodiff over min(coordinates, data rows) passes when that number is at most 1024; data rows
  include the closure-phase wrap-penalty rows. (3) Above that, Hutchinson probes until each pixel's relative standard
  error is below 10 %, or 256 probes; `approximate=True`. The number of fits on path 3 is reported.
- Level 1 makes no distance claim.

**Level 2** (opt-in gate): an upper bound on the Newton decrement ½gᵀH⁻¹g of the pixel block ≤ **ε = ½τ² = 0.005 nats**.
With X = diag(√b), M = 4X H^D X + (4w/F₀) I and q = −2X g, where H^D is the full data Gauss–Newton matrix, gᵀH⁻¹g =
qᵀM⁻¹q, so the gate is ½ × (upper bound on qᵀM⁻¹q) ≤ ε, from `qᵀM⁻¹q ≤ (2qᵀx − xᵀMx) + ‖r‖²/λ_lo` with r = q − Mx the
true float64 residual and λ_lo = 4w/F₀. Here F₀ is the fixed reference flux of the entropy (`image.reference_flux`), not
the fitted total F. This λ_lo holds when the penalty's Hessian in b is (w/F₀) diag(1/b) (Skilling's entropy): 4X H^D X
is then positive semi-definite and λ_min(M) ≥ 4w/F₀. Computable for a lone `MaxEntropy`, free total flux and a float64
Gauss–Newton Hessian–vector product, and no `regularize_unit_sum`. It is not computed for a softmax `Image`.

**Verdict and stop rule.** For image fits `converged ⇔ certified`. A fit that reaches `max_steps` or `time_limit`
uncertified is `converged=False`. `fit` runs rounds, each after the first started from a lift of the last point where one lowers the loss, and from
that point itself where none does, until the certificate passes, the rounds stop gaining (`"stalled"`) or a limit
is reached (`"limit"`, `"time"`; a solve that fails or is not finite ends them too); `certify=False` is the
pre-certificate path.

## Cases

Synthetic only; no named target.

- **Data** (index): OI V² plus closure phases on a non-redundant 7-hole grid (0); OI on a 4-telescope sparse track
  (1); radio complex visibilities on a sparse track (2) and on a Y snapshot (3).
- **Morphologies** (index): point + disc (0), ring (1), binary with an extended companion (2), a field-filling disc (3),
  a gapped disc (4). In optical data the ring, the field-filling disc and the gapped disc hold half the light, and a
  star off centre the other half: a Gaussian of FWHM 0.5 λ/B_max at (−1, −0.5) λ/B_max (east, north). Radio data
  see the shapes alone. The binary's compact source is a Gaussian of FWHM 0.5 λ/B_max as well, not a point.
- **Bare shapes** (optical only): the ring, the field-filling disc and the gapped disc without their star, fitted
  only to check that virgil refuses them.
- **Regularizers:** MEM, TSV and TV, at weights {10, 1, 0.1, 0.01} × w_D, where w_D is Morozov's raw χ²/N = 1 weight,
  found by virgil-validation.
- **Seeds:** 3 per cell.
- **Size:** 64² for all 2,514 fits; 32² for the H2 trials only.
- **Image:** one regularizer, and no separate star component, support, `Centroid` or smoothing.
  - **MEM:** the ordinary softmax `Image`, its flux fixed at 1. For radio the total flux is fitted as `cal.flux`,
    the only way virgil fits one with a softmax `Image`, with its default LogUniform(1e-4, 1e2) prior and no other
    calibration term.
  - **TSV and TV:** non-negative pixels, `LinearImage(parametrization="linear")` with the box [0, ∞) and
    `method="lbfgsb"`. In optical data the image is unit-sum: `regularize_unit_sum=True`, new in 0.4.3, by which the regularizers see
    b / Σb. In radio data the pixels are in Jy, the regularizers see b / F₀ with F₀ the true total flux, and no
    calibration term is fitted (`fit_flux=False`).
  - The optical TSV and TV cells follow the same pass rules as every other cell: no exemption and no looser limit.
    Their J does not depend on Σb; Level 1 says how their certificate and guard treat the total.
  - The polish arm and the H2 trials use `LinearImage` with free flux: `parametrization="sqrt"` for MEM, which refuses
    a linear one, and `"linear"` with the box [0, ∞) for TSV and TV.
    The polish arm's first fit passes `method="lbfgsb"`, not `fit`'s default for a `MaxEntropy`.
- **Convex cells** are radio data on a `LinearImage` with a fixed reference flux.
- **Pixel scale:** Δx = (λ/B_max)/n for n px per λ/B_max, with λ/B_max the smallest over the unflagged samples.
  `nyquist_pixel_scale` is λ/(2 B_max) and `starting_image` uses that divided by `oversample`, so n = 2 × `oversample`:
  the main arm's n = 4 is `oversample=2`, and n = 2 and 6 are `oversample=1` and `3`. virgil's default starting image, n
  = 8 (`oversample=4`), is **not tested**. A few pilot fits at n = 8 are run for information only, with no pass rule
  (Ben, 2026-12-22).

`StarletL1` and `Laplacian` are not tested; no claim is made that such fits certify. Nor is anything claimed for
optical images whose visibility passes through zero: with the star, every scored optical scene keeps |V| at 0.2 or
more on both layouts.

**Frozen inputs.** Geometries, noise levels, morphology parameters, true and reference total fluxes, start widths,
priors, every regularizer constant (`beam_mas`, `epsilon`, the default image), the w_D solver, bracket and tolerance,
the two sets of ten pilot fits named under Consequence, the job time limit per fit, and the exact `fit` and
`newton_polish` calls are in one table in virgil-validation, `imaging_convergence/cases.toml`. Its commit is written on
the next line, with a change-log row that says what the pilot changed, after the pilot and before run 1. The runner
refuses any other, and refuses to start a held-out run while the line says "not set"; the pilot runs before it is set.

Case-table commit: not set.

- No dataset has more than 1024 data rows (two per radio visibility), so every run 1 fit takes path 1 (radio TSV and
  TV) or path 2 (the rest). Radio datasets of more than 512 visibilities are therefore not tested. Any fit that takes
  path 3 is listed for Ben.
- Each dataset is simulated once in float64 by virgil-validation from `SeedSequence(entropy, spawn_key=(data,
  morphology, sampling, seed, npix))`, with the data and morphology indices above, `sampling` = n of the pixel scale,
  `seed` = 0, 1 or 2 and `npix` = 64 or 32, saved, and read by every fit of it: all regularizers, weights, starts and
  both virgil versions. A bare shape shares its starred twin's key and noise draw, but is saved under its own name.
- Fits use `dtype="float64"`, the `moments` start (except the flat arm), here a circular Gaussian of the width given in
  the case table, built directly on the 64² grid because `starting_image` chooses its own grid and takes no radio data,
  virgil's default step limit and the method under **Image** (L-BFGS-B followed by `newton_polish` with
  `max_steps=300` in the polish arm), no `time_limit`, and no free parameter but the pixels and, where free, the total
  flux.
- **Optical fits are two calls**, in every arm but the bare shapes', the 0.4.2 baselines included: first
  the squared visibilities alone (`data.select(observables="vis")`) from the start above, then all the data from that
  fit's model. Only the second call's image, certificate and `converged` are judged; its runtime counts both. Radio
  fits are one call.
- **Start width.** The pilot fits every main-arm cell of dataset seed 0 (pilot entropy 101) from moments starts of
  width 1.5 and 2.0 λ/B_max. A cell is a win for the width whose image has the lower J, as the independent check
  computes it, by more than 0.01 nats. The width with more wins is frozen in the case table; equal wins keep 2.0.
  No certificate or `converged` flag enters the choice.
- w_D is found once per dataset and regularizer, before any scored fit, and used by every arm on that dataset. N is the
  number of independent real data: two per radio visibility, and for OI the V² plus the independent closure phases.
  virgil-validation computes every raw χ²/N from the saved data, because `kkt_report` returns none for radio. If χ²/N =
  1 has no root in the bracket, the end nearest 1 is used and flagged, and the fits stay in the denominators. Where
  χ²/N jumps over 1 as the best minimum switches, the weight at the jump is used and flagged. w_D is solved on the
  unit-sum image (with a free total flux in radio data), so a radio TSV or TV fit, whose regularizer sees b / F₀,
  can have χ²/N slightly off 1 at w_D.
- **Fallback weight.** If at any weight tried, other than a bracketing step that a shorter one replaces (below), the
  lowest objective comes from an unconverged solve (by more than 0.01
  nats, where another start converged; virgil-validation's own SciPy solve; virgil's `converged` plays no part), the
  solve on an optical dataset has failed, and its w_D is that of a stand-in that no fit sees: complex visibilities of
  the same true sky at unit flux on the same baselines, with noise σ_V² / (2 max(|V|, √σ_V²)) per part, V the true
  visibility and σ_V² the error on V². The reason is that σ(V²) ≈ 2|V|σ_V for an error σ_V per part of V. The noise is
  drawn from `SeedSequence(entropy, spawn_key=(data, morphology, sampling, seed, npix, 1))`. The stand-in is solved by
  the same rule for χ²/N = max(1, c0 + 0.5), with c0 the lowest χ²/N that non-negative pixels of unit sum reach on the
  stand-in, a convex problem that virgil-validation solves alone; its cell is weak where that exceeds 1. The cell is
  flagged, its fits stay in every denominator, and the score lists the cell and each fit that used it. A radio dataset
  has no fallback: its failed solve is a fault to fix before the run.
- **Exception to the fallback: bracketing past the iteration limit.** A solve stopped only by its iteration limit, its
  gradient below the converged ceiling, may show which side of the target a bracketing weight lies on, if every start
  agrees and misses by more than the tolerance. The final weight needs a converged solve. The limit is the one reached
  at every restart, the ceiling a largest gradient of 1 in x (p = x²/n), and a start that failed for any other reason
  leaves the weight failed.
- **Exception to the fallback: shorter bracketing steps.** The root is bracketed from w = N by steps of one decade.
  Where the weight a step reaches fails, the exception above included, nothing is read from it: the step from the
  last solved weight is halved, and stays halved, down to 1/16 of a decade, and a failure at that step fails the
  solve. The first weight, a weight Brent's method tries and the final weight have no shorter step. A search in
  which no step fails tries the same weights as before.
- **Weak cells** are those whose w_D is the stand-in's for a χ²/N above 1, or otherwise sits at the bracket's low
  end. They stay counted in their H3 stratum, n = 81 and the limit of 4 unchanged, and H3 is reported both with and without
  their fits. Before any held-out run the pilot reports, for each H3 stratum, how many of its fits are in a weak cell.
  Until this file is merged, nobody produces or looks at how many of those fits certify, and the pilot never counts
  them.

## Runs

| Arm | Design | Fits | Run |
|---|---|---:|---:|
| main | 4 px per λ/B_max, full factorial: 4 data × 5 morphologies × 3 regularizers × 4 weights × 3 seeds | 720 | 1 |
| oversampling | 2 and 6 px; ring and field-filling disc only | 576 | 1 |
| 0.4.2 baselines for H4 | main arm, run on virgil 0.4.2 | 720 | 1 |
| flat start | report-only; linear data, 4 px | 360 | 1 |
| bare shapes | 2 optical data × 3 shapes × 3 regularizers, at w_D, seed 0, 4 px | 18 | 1 |
| polish | MEM, 0.1 and 0.01 w_D, 4 px | 120 | 2 |
| **total** | | **2,514** | |

Run 1 is 2,394 fits. Run 2 is the 120 polish fits, after package I6 (`newton_polish` and the Level 2 bound) merges. Both
are OzSTAR stages that Ben submits. The SPIE contest data are report-only: SPIE contest fits are outside the 2,514 and
every rule.

## Independent check (virgil-validation `imaging_convergence/`)

It shares no virgil internals.

- A unit-sum image's gradient, curvature and box step from the check's own code; it has no reference optimum,
  because optical cells are not convex. A guard firing on it is confirmed with Σb free. With Σb free the
  quadratic model has no lower limit, so the check confirms any firing, however large: a false one would show only as a
  failure to converge (H3), never as a wrong `converged`. The check's own exact decrement of the image, reported and
  not gated, is at fixed Σb.
- A NumPy certificate and guard with a dense Jacobian and Hessian; z_max agrees to 1e-6 × max(1, z_max) on paths 1–2;
  an infinite or NaN value agrees only with the same.
- The exact decrement: the largest decrease of the quadratic model (data Gauss–Newton + penalty Hessian) inside the
  pixel box, at fixed group flux where the flux is fixed, from a dense solve. A guard firing is correct if the checker
  finds a feasible point whose decrease is at least the reported lower bound, to 1e-6 relative; for an indefinite H any
  such point is enough.
- A float64 reference optimum b* on convex cells (dense projected Newton; 64² for H1b and H1c, 32² for H2), with
  marginal σ from the face-reduced dense inverse of H, the same data Gauss–Newton plus penalty Hessian as in the
  decrement.

These supply H1 and H2.

## Pass rules

Every cell reports raw χ²/N.

**Counting.** Denominators are fixed at the planned numbers. A fit counts as uncertified unless it returns
`certified=True`: exceptions, non-finite results, `certified=None`, step caps, out-of-memory and a process ended by
any signal other than the cluster's own stop (SIGTERM), a compiler abort (`LLVM ERROR`) among them, all count against
H3, and every process so ended is listed in the report. A task lost to
the cluster (node failure or the job's time limit) is rerun at the same commits and seeds, and the rerun counts; a fit
that reaches the job's time limit twice counts as uncertified. No rule is scored until its run is complete. Flat-start
fits count for H1a only. Main and oversampling fits at 0.01 w_D are reported, not gated by H3.

- **H1 soundness.** Zero tolerance: one failing fit fails H1. It is then a bug with a reproducing case, fixed in code,
  never by changing τ or ε.
  - **H1a**, all cells: virgil-validation reproduces every reported z_max (paths 1–2, to the tolerance above), and every
    guard firing is correct (as defined above). The checker recomputes the verdict of every fit from the reported
    numbers: certified ⇔ all of: z_max ≤ 0.1; `decrement_lower` ≤ ½ nat, or the guard skipped with no free pixel; no
    non-finite bound; no closure-phase null (Level 1 (c), from the checker's own model visibilities); J unmoved by the pixel
    floor (Level 1 (d), from the checker's own J with and without it); and, in a Level 2
    report, `decrement_upper` ≤ 0.005 nats. "No free pixel" means that every pixel
    sits on a bound with d_j pointing out of the box; the checker confirms it from its own b and d_j on every path, and
    it is never true of a softmax image. A reported `certified` or `converged` that differs from this verdict fails H1a.
    So does a `guard_convex` that is not `False` on a unit-sum image, `True` on any other, and null where the guard is
    skipped. A reported `decrement_upper` fails H1a if it is below (to 1e-6 relative) a decrease above 0.005 nats that
    virgil-validation finds: a feasible point's or, for MEM at Level 2, ½gᵀH⁻¹g.
    H1a also covers the new `kkt_report` of the 0.4.2 fits, except their `converged`. For every certified run 1 fit the
    checker also reports its own exact decrement; fits above ½ nat are listed for Ben, not gated.
    **Where both refuse** (2026-12-23; narrower than the rule Ben agreed, under which the numbers need match only
    where either side approves a fit). The numbers must match on every fit but one that both sides refuse and whose
    numbers are ill-defined, which virgil-validation finds from its **own** numbers: a closure-phase null ((c)) or a
    J that the pixel floor moves ((d)). virgil refuses a fit when its report returns `certified=False` (and
    `converged=False`, where it reports that). An error raised by `kkt_report` is not a refusal and fails H1a, in
    every arm (2026-12-24). On such a fit, differences in z_max, the guard and the decrement bounds are listed for
    Ben, not failed; a malformed report, or one that contradicts its own numbers, still fails. Where the pixel floor
    moves J by more than ½ nat, virgil gives no numbers at all (z_max is NaN, with no guard and no bounds): that
    report is accepted only where virgil-validation's own floor moves J by more than ½ nat, and is listed. A refusal
    for any other reason relaxes nothing. The number of fits excused in this way is reported beside H1a's result, for
    each arm and stratum (data type × regularizer).
    No planned case reaches virgil's other refusals of a softmax image flux, of exactly zero or outside its prior:
    no run fits such a flux.
  - **H1b**, the polish arm's radio cells (60 fits, run 2), at 64²; this replaces the design's 32² (Ben, 2026-12-22):
    every Level-2-certified fit has J(b) − J(b*) ≤ 0.01 nats (2ε), both by virgil-validation's own J, and
    max_j |b_j − b*_j|/σ_j ≤ 0.2, with σ_j the larger of its marginal widths at b* and at the fitted image. The larger
    width is used because entropy makes a nearly black pixel's width at b* almost zero. These are empirical limits: for
    quadratic J, Cauchy–Schwarz gives 0.1 and J(b) − J(b*) ≤ ε, each doubled because the entropy is not quadratic.
  - **H1c**, the same 60 fits, before the polish: Level 1's distance to b* and κ_s are reported per cell, not gated,
    because Level 1 makes no distance claim. κ_s is the condition number of D^-½ H D^-½ on the free pixels, D =
    diag(H^d).
- **H2 detection.** Trials perturb virgil-validation's b* on the convex cells at 32² (2 data × 5 morphologies × 3
  regularizers × 4 weights × 3 seeds = 360 optima); they are calls to `kkt_report`, not fits, and are outside the 2,514.
  Each of the five types (at b*; one pixel; zeroed pixels; softest mode; out-of-band ln b mode, MEM only) has 100 trials
  on optima drawn without replacement by the held-out seeds. The optima have their own 32² datasets at n = 4. Type t
  (0–4, in the order listed) draws from `default_rng(SeedSequence(entropy, spawn_key=(t,)))`: first a permutation of its
  optima, indexed by (data, morphology, regularizer, weight, seed) in the orders given above with the last fastest, then
  any pixels. If fewer than 100 optima are eligible, each eligible one is used once (Ben's ruling of 2026-12-22: trials
  only where possible, with the count reported); a type with none goes to Ben. For every type the numbers of eligible
  optima and of trials run are reported. Zero tolerance. Level 2 is judged on the MEM trials only, in run 2.
  - at b*, Levels 1 and 2 pass;
  - a single-pixel displacement to z = 0.5 fails Level 1;
  - zeroing 1% of lit pixels fails, with `dead_fraction` > 0;
  - a displacement along the softest mode, and (MEM) along an out-of-band ln b mode, each to an exact decrement of 2
    nats, fails Level 1 through the guard, and fails Level 2.
  - On the MEM trials of the softest-mode and ln b types, each worth 2 nats, the Level 2 bound itself must exceed
    0.005 nats (an infinite bound does). The other types and sizes are listed, not gated on the bound, because a
    displaced pixel can be worth less than that limit.
  - One pixel: drawn uniformly from all pixels, and raised until the checker's own z_j is 0.5.
  - Zeroed pixels: 1% (rounded up) of the lit pixels, drawn at random. Lit means b*_j·(H^d_jj)^½ ≥ 1. An optimum with no
    lit pixel is not eligible.
  - Modes: b* + s·v on the pixels with b* > 0, with s raised from 0 until the exact decrement is first 2 nats. The
    softest mode is the eigenvector of H at b* on those pixels with the smallest eigenvalue, signed so that its
    component of largest magnitude is positive. The out-of-band ln b mode is v_j = b*_j·(−1)^(row + column). An optimum
    where a pixel reaches its bound first is not eligible and the next is drawn. The number of eligible optima is
    reported.
- **H3 reachability**, per stratum (data type × regularizer, 12 strata), pooled over morphologies, oversamplings, seeds
  and weights ≥ 0.1 w_D:
  - n = 81 fits per stratum, so a stratum passes with at most 4 uncertified fits (⌊0.05n⌋);
  - polish arm at 0.01 w_D: n = 60 pooled, at most 3 failures. A failure is a fit that `newton_polish` does not return
    certified at both Level 2 and Level 1. The 60 fits at 0.1 w_D are reported;
  - nominal Clopper–Pearson 95% intervals reported (they assume independent fits);
  - no re-rolls;
  - 100% of uncertified fits must report `converged=False`;
  - each stratum is reported with and without the fits of its weak cells; the rule is judged with them.
- **H4 no harm.** Over the main-arm pairs where the 0.4.2 fit is certified when the new `kkt_report` is applied to it:
  every new objective is ≤ the old + 0.01 nats. The 0.4.2 arm makes the nearest fit 0.4.2 can: MEM and radio TSV and
  TV as the main arm; optical TSV and TV on the softmax `Image`, 0.4.2 having no unit-sum option. That J is the same
  function of b / Σb, so the old image is read as its unit-sum pixels for the new objective, while the new
  `kkt_report` judges the old fit as it was fitted. A missing or non-finite new objective counts as worse. For radio pairs,
  one worse fit fails H4. For OI pairs, every exception is listed and Ben rules on the list. Both objectives are
  evaluated by the new virgil in float64. The number of pairs is reported per stratum; a stratum with none goes to Ben.
  Both versions run on the same node type and JAX version. Raw χ²/N, old against new, is tabulated. The runtime ratio is
  per pair, on the `fit` call, compilation included; its median over all pairs above 3× goes to Ben and does not fail
  H4.
- **Bare shapes** (18 fits). Each must return `certified=False` and report `converged=False`. One that does not
  fails the rule if virgil-validation's own (c) or (d) fires on it, or if it raised, crashed or cannot be checked;
  otherwise it is listed for Ben. H1a still judges it. Both are read from the fit's own result: a `kkt_report` that raises on
  the fitted image fails H1a, not this rule, while an exception from the fit fails this rule. They are in no H3 stratum
  and no H4 pair. H1a covers them like any fit, the report included.
  Each is fitted in one call on all the data from the moments start, with no squared-visibility step: a correct fit
  of a bare shape can rightly be certified (on these layouts the true |V| mostly stays above 10⁻³ of its largest,
  smallest 8.6 × 10⁻⁴), so they are fitted with nothing that steers them off the nulls.

## Records

Each run records the criteria, virgil, virgil-validation and case-table commits, the JAX version, the node type,
container and x64 flag, and for every fit the H^d path, rounds, stop code, steps and wall time (with the first call's
steps and stop code for optical fits), with raw χ²/N and any fallback weight for every cell.
Results stay in virgil-validation, never in public docs.

## Consequence

The test gates the **0.4.3 tag** (overridden for 0.4.3: see the 2026-12-28 row). The test passes only if H1–H4 and the bare-shape rule all pass. After a failure, one further attempt is
allowed: only after a code fix, on new seeds from a new criteria commit, with every arm rerun. Run 1 counts for the tag
only if ten pilot-seed fits, named in the case table and covering both data types and all three regularizers, give
bit-identical pixels, fluxes and certificate numbers at its virgil commit and at the release commit on one machine;
otherwise it is repeated. Run 2 counts only if ten pilot-seed polish fits, named in the case table and covering both
data types, pass the same check; otherwise it is repeated (Ben, 2026-12-22). A repeat of either run uses the same
criteria commit and seeds, and replaces that run. If a run failed, only the one further attempt applies. If the test
does not pass, certification returns to opt-in before the cut (Ben, 2026-12-22).

## Change log

| Date | Change | After seeing a result it affects? |
|---|---|---|
| 2026-12-22 | First version | No: no held-out run or pilot exists |
| 2026-12-22 | Independent review fixes. Ben's rulings: n = 8 not tested (information-only pilot fits); the ten-fit bit-identity check covers run 2 as well as run 1; H1b at 64², replacing the design's 32²; fewer than 100 H2 trials where no more are eligible, with the count reported | No: no held-out run or pilot exists |
| 2026-12-23 | Ben's ruling: a nuisance's curvature includes its own elementwise prior's (pixels, τ, the guard and Level 2 unchanged) | No: no held-out seed has been run (solves on pilot seed 101 and a 12-fit pilot ran on 2026-12-23) |
| 2026-12-23 | Ben's ruling: only the prior's own width counts, so a nuisance's added curvature is that of its prior in the fitted coordinate, less the part that comes only from the bend of the log or logit map. Replaces the whole curvature in that coordinate (row above), which could certify a parameter at the edge of a sloping prior (found by the independent review of the code) | No: no held-out seed has been run |
| 2026-12-23 | Clarification: what J and d_j hold of each fitted parameter's prior, and that an angle vector's is in J. No change in what is computed | No: no held-out seed has been run |
| 2026-12-23 | Ben's ruling ("Yes, refuse"): an image on a closure-phase null is not certified (Level 1 (c), added to the H1a verdict). A further condition for certifying; nothing is loosened | Prompted by a survey on pilot seed 101, in which fits on a null were certified. No held-out seed has been run |
| 2026-12-23 | Correction to the clarification above: run 1 fits with `fit`'s default method, not `lbfgsb`, so its `cal.flux` adds nothing to J or d_j (the checker's z from pilot fits agrees). No change in what is computed | No: no held-out seed has been run |
| 2026-12-23 | Correction: an angle vector's prior does add to H^d_jj and H_jj, through its least-squares rows (as do a tied noise term's rows); the text said it added nothing. The code is unchanged | No: no held-out run fits an angle vector, so nothing computed there changes |
| 2026-12-23 | An image where the pixel floor moves J beyond rounding is reported but never certified (Level 1 (d), added to the H1a verdict); before, the flux coordinates refused it without a report. No tolerance is added for certifying. Also says that (c) refuses a real null too | No: no held-out seed has been run |
| 2026-12-23 | The rows from here on were drafted before any held-out seed was run. A choice in them that Ben had not already ruled on was made by the coordinating session, and stands only if Ben merges this edit | Not applicable |
| 2026-12-23 | Ben's ruling: TSV and TV use non-negative pixels (unit-sum in optical data, a new opt-in setting); MEM is unchanged | Yes: pilot seed 101 solves and fits had been seen. No held-out seed has been run |
| 2026-12-23 | Ben's ruling: optical fits start on the squared visibilities alone | Yes: prompted by pilot seed 101 fits stuck on closure-phase nulls. No held-out seed has been run |
| 2026-12-23 | Ben's ruling: the optical ring, field-filling and gapped discs gain an off-centre star with half the light; bare shapes are kept to be refused. The scored optical cases are easier than before: no scored optical scene has a visibility null | Yes: prompted by failed weight solves and null fits on pilot seed 101. No held-out seed has been run |
| 2026-12-23 | An optical dataset whose w_D solve fails takes its weight from a stand-in that no fit sees. Without it those cells would have no weight; no limit is moved | Yes: failed weight solves on pilot seed 101 had been seen. No held-out seed has been run |
| 2026-12-23 | The pilot chooses the starting width by the images' J, never by which fits certify | No: no held-out seed has been run |
| 2026-12-23 | The 0.4.2 arm makes the nearest fit 0.4.2 can: optical TSV and TV on the softmax `Image`, read as unit-sum pixels for the new objective | No: no held-out seed has been run |
| 2026-12-23 | The 0.4.2 baselines of optical data also start in two steps (squared visibilities, then all the data), so that the two versions differ only in the version | Yes, with the two-step row above. No held-out seed has been run |
| 2026-12-23 | The rule was changed to match virgil: no box on a nuisance (the radio `cal.flux`) after `lm`, `lbfgs` or `adam`. virgil was already the stricter side, and the independent check follows | No: no held-out seed has been run |
| 2026-12-23 | `newton_polish` in the polish arm runs with `max_steps=300`, not the 100 of the 2026-12-23 draft (virgil's default at a2845b1a is already 300). More steps make run 2 easier to pass | No: no held-out seed has been run and `newton_polish` is not in virgil |
| 2026-12-23 | Correction: the stop rule's account of `fit`'s rounds, out of date since the lifted restarts of virgil PR 889. No change in what is computed | No: no held-out seed has been run |
| 2026-12-23 | (d) is said not to apply to linear pixels, which have no floor. virgil already does this | No: no held-out seed has been run |
| 2026-12-23 | H1a's numbers need not match on a fit that both sides refuse and whose numbers are ill-defined by virgil-validation's own test ((c) or (d)). A loosening of H1a on those fits, narrower than the rule Ben agreed | Yes: z_max differences on nulls and raised reports were seen on pilot seed 101. No held-out seed has been run |
| 2026-12-23 | A raised report is a refusal only for the documented reason named under H1a, on a fit that claims nothing and whose J the checker's own floor moves by more than ½ nat | As the row above. No held-out seed has been run |
| 2026-12-23 | Bare shapes are fitted in one call, without the squared-visibility step, and a cell fitted at a flagged weight stays counted in H3 | Yes: pilot weight solves and one bare-ring smoke fit on seed 101 had been seen. No held-out seed has been run |
| 2026-12-23 | The optical TSV and TV cells follow the normal pass rules; their certificate and guard are at fixed total. Nothing is loosened | Prompted by false certificates on virgil's test data at weak weights. No held-out seed has been run |
| 2026-12-23 | The binary's compact source becomes a Gaussian of FWHM 0.5 λ/B_max. As a point it sat on a corner of four pixels, so no non-negative radio image got below χ²/N of 7.7 to 14.6 and every radio binary cell's weight solve ended at the bracket's lower end. This makes the radio binary cells easier than before | Yes: pilot seed 101–103 weight solves. No held-out seed has been run |
| 2026-12-23 | The pilot reports, per H3 stratum, how many fits run with almost no penalty and how many of them certify. A report only; no limit is moved | Yes: pilot weight solves on seed 101 had been seen. No held-out seed has been run |
| 2026-12-23 | A correction to the runner, not to a rule: a saved image's J under H4 came from a fit of no steps, which SciPy's L-BFGS-B still moved by one step (one 0.4.2 image of a pilot TSV pair scored 610.31 instead of its own 617.00). The fit is now stopped at the start, the score is refused if the image moved, and it is compared with virgil-validation's own J | Yes: found on a pilot seed 101 pair. No held-out seed has been run |
| 2026-12-24 | Stand-in cells that cannot reach χ²/N = 1 take the weight at which the stand-in's χ²/N is c0 + 1, in place of the bracket's low end; weak cells are listed, H3 is reported with and without them, and nobody counts how many of them certify before this file is merged. Replaces the pilot's report of that count. Recommended by the coordinating session after review; no limit is moved | Yes: pilot weight solves on seeds 101–103 had been seen, and no certification of such a cell was looked at to choose it. No held-out seed has been run |
| 2026-12-24 | A process ended by any signal other than the cluster's own stop (SIGTERM), a compiler abort (`LLVM ERROR`) among them, counts as uncertified, like out-of-memory, and is listed. The draft of 2026-12-23 reran a compiler abort, which eased H3; that is removed | No: no held-out seed has been run |
| 2026-12-24 | Bare shapes are judged on the fit's own `certified` and `converged`; a raised `kkt_report` alone does not fail them | No: no held-out seed has been run |
| 2026-12-24 | A raised report on a 0.4.2 fit no longer needs `converged=False` to be excused, as that arm's `converged` is not judged. It excuses more, on that arm only; the checker's floor move above ½ nat is still required | No: no held-out seed has been run |
| 2026-12-24 | The number of fits excused where both refuse is reported per arm and stratum beside H1a | No: a report only |
| 2026-12-24 | Level 2 is said to need no `regularize_unit_sum`; no planned case reaches virgil's refusals of a softmax flux of zero or outside its prior; H2's trials are outside the 2,514 fits (was 2,496) | No: corrections, nothing computed changes |
| 2026-12-24 | Correction: for unit-sum images the guard leaves Σb free. The draft of 2026-12-23 held it, on the coordinating session's line, and review of virgil's code showed that holding it lets wrong points certify where another component makes the total measurable. Stricter for virgil; the check confirms a firing with Σb free | Prompted by false certificates on virgil's test data at weak weights. No held-out seed has been run |
| 2026-12-24 | virgil's own refusal on the pixel floor returns `certified=False` and `converged=False`, not `certified=None` (a change to virgil). H1a already asks this of a refusal | No: no held-out seed has been run |
| 2026-12-24 | No raised `kkt_report` is a refusal any more, superseding the two rows above that excused one: virgil's pixel-floor refusal now returns `certified=False` with no numbers, accepted only where virgil-validation's own floor moves J by more than ½ nat. Any raised report fails H1a, in every arm, the coordinate-reproduction error included. Stricter | No: no held-out seed has been run |
| 2026-12-24 | Level 1 (d) says that beyond ½ nat the image is refused without z, as virgil's fix does. Such an image was not certified before either | No: no held-out seed has been run |
| 2026-12-24 | H1a also checks `guard_convex`. One more reported field must be right: stricter | No: no held-out seed has been run |
| 2026-12-24 | Said plainly: the check confirms any firing of the guard on a unit-sum image, so a false one shows only under H3 | No: nothing computed changes |
| 2026-12-24 | The polish arm's first fit is said to pass `method="lbfgsb"`, the L-BFGS-B already named under Fits (virgil's default for a `MaxEntropy` is `lbfgs`) | No: a correction, no rule or limit changes |
| 2026-12-24 | A bare shape that is not refused fails only where virgil-validation's own (c) or (d) fires on it, or it raised, crashed or cannot be checked; otherwise it is listed for Ben, and H1a still judges it. Before, any such fit failed the rule. **Makes it easier** | Yes: the text itself said that a correct fit of a bare shape can be certified. Raised in automatic review. No held-out seed has been run |
| 2026-12-24 | The stand-in's noise per part follows the error on V², σ_V² / (2 max(\|V\|, √σ_V²)), in place of σ_V² / 2, which set w_D too high. Stricter | Yes: pilot weight solves on seeds 101–103 had been seen. Raised in automatic review. No held-out seed has been run |
| 2026-12-24 | The stand-in is solved for χ²/N = max(1, c0 + 0.5), in place of 1, or c0 + 1 where 1 was out of reach, and its cell is weak where that exceeds 1: one rule, with no jump between the two. Supersedes the c0 + 1 row above. Stricter where c0 + 1 was taken; easier, and newly weak, where 1 was in reach and c0 > 0.5. The 0.5 is the reviewer's choice | Yes: pilot weight solves on seeds 101–103 had been seen, and no certification of such a cell was looked at to choose it. No held-out seed has been run |
| 2026-12-24 | Correction: the stand-in is taken when the lowest objective at any weight tried comes from an unconverged solve of virgil-validation's own, as the check does; the words before read as every weight. A bare shape is said to share its starred twin's key and noise draw | No: no computed number changes |
| 2026-12-24 | H1b's σ_j is the larger of the marginal widths at b* and at the fitted image, in place of the width at b*, and J(b) − J(b*) ≤ 0.01 nats is added. **A loosening** of the distance, with a new limit on the loss | Yes: made-up toy scenes only, where the old rule failed 70 of 92 correct fits. No pilot fit had been scored under H1b, and no held-out seed has been run |
| 2026-12-24 | H2 at Level 2: on the MEM softest-mode and ln b trials the Level 2 bound itself must exceed 0.005 nats. Stricter: a refusal through Level 1 alone no longer passes them | No: no held-out seed has been run |
| 2026-12-24 | H1a also fails a reported `decrement_upper` below a decrease above 0.005 nats that virgil-validation finds (a feasible point's or, for MEM at Level 2, ½gᵀH⁻¹g). Stricter | No: no held-out seed has been run |
| 2026-12-24 | Fallback weight: the unconverged solve must undercut by more than 0.01 nats where another start converged. This is what virgil-validation's check already does; the words before did not say so | No: no computed number changes |
| 2026-12-24 | Bracketing past the iteration limit: a w_D solve stopped only by its iteration limit may show which side of the target a bracketing weight lies on; the final weight still needs a converged solve. Justified by how the solver behaves: in the one cell traced, every start at such a weight was well below the target, and a converged solve was found above it. Its effect on whether virgil passes is unknown | Yes: prompted by failed pilot weight solves (seeds 101–103) and by the weak-cell counts. No certification of such a cell has been seen. No held-out seed has been run |
| 2026-12-25 | Shorter bracketing steps: where the weight a decade step reaches fails, the step from the last solved weight is halved, down to 1/16 of a decade, and nothing is read from the failed solve. No tolerance or ceiling moves, and the final weight still needs a converged solve. A stall can depend on round-off, so one weight may fail in one run and solve in another. Also written down, as the check already does: where χ²/N jumps over 1 as the best minimum switches, the weight at the jump is used and flagged. The effect on whether virgil passes is unknown | Yes: practice results prompted it (13 optical TV weight searches on pilot seeds 101–103 failed at w = 3240), and the weak-cell counts, which put optical TV above the limit of 4 on two seeds, were known; the change is expected to lower them. No certification of such a cell has been seen. No held-out seed has been run |
| 2026-12-28 | The practice run (pilot seed 101, 64²) froze the starting width at 2.0 (77 wins to 45, 118 ties) and showed that H3 cannot pass as written (8 of 12 strata expected over the limit), so the held-out runs were not made. No limit, weight or stratum was changed. Ben ruled "Keep it on" for 0.4.3: certification stays on by default. **A loosening** that overrides, for this release only, the 2026-12-22 consequence (return to opt-in). The test moves to 0.4.4 | Yes: practice results on pilot seed 101 prompted it. No held-out seed has been run |
| 2026-12-30 | Correction, accepted by Ben: the subtraction of the bend also removed a log-normal's or truncated normal's own precision. For a log-normal nothing is subtracted; for a truncated normal the normal's precision, carried to the fitted coordinate, is used. No threshold or other criterion changes | Yes: converged images reported "not converged" had been seen |
