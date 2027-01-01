# Orbit census criteria (committed before any census run)

Pre-registration for `scripts/orbit_population.py` (the paired, complete census of the position-level cell fit). The
code assigns the classes below exactly as written. Thresholds come only from existing constants: `W`, `ESS_FAIL` and
the §14 assertion 4 tolerance `4·sd + 0.01` (`design/orbit_alias_cycles.md`). A change after a run is a recorded
decision in git, never a loosening after a failure.

Source: the plan of 2026-11-04 ("critical review and a measure-first plan"), taxonomy section, reproduced verbatim.

## Two-level taxonomy (precedence error > search miss > proposal miss > sentinel false positive > support)

- **Per system:** retrieved / missed / failed / error. A truth that loses to an alias is a *miss*, and the binomial
  99% rule absorbs it. There is no "correct behaviour" class.
- **Per flagged cell, true or other cell:**
  - *search miss*: the oracle-augmented ln Ẑ exceeds the unaided ln Ẑ by more than 4·sd + 0.01, the §14 assertion 4
    tolerance;
  - *proposal miss*: a found mode is in the truth's basin, meaning LM from it converges to the truth-started optimum,
    yet the IS ESS is below ESS_FAIL;
  - *sentinel false positive*: the Laplace exceeds ln Ẑ by more than W while the oracle-augmented ln Ẑ agrees with the
    unaided one (§6.10 kind 2);
  - *support*: a non-finite b_k or target.

## Strata (§14)

B″ (every night an outlier); ≤ m inliers left; the rest (informative). Report-only: "≤ 2 outlier nights".

## Gating

§14 assertions 1–8 stand as committed, assertion 2 included (no cell-at-floor failures), except as amended on
2026-11-16 below: assertions 1, 2, 5 and 7 gate in the detectable stratum only (assertion 5 outside it is report-only),
and assertions 1 and 3 are scored in the sky plane. Rows of failed systems carry `pit_diagnostic=1` and never enter a gated SBC. The oracle columns are diagnostics:
they never touch `p_pos` or the status.

## Persistence and the matched sample (added 2026-11-04, before the baseline run)

Paired seeds reproduce each system's data, not the search, which changes as fixes merge. With `--persist` the driver
writes, per system, one npz next to the CSV holding, for each persisted cell: every mode (chart `x`, Laplace
covariance, `log_target`, inlier count, the night labels and the inlier set at `x`), the importance-sampling draws `x`
and their `ln w`, the cell's JAX key and the git hash.

**Persisted cells (rule fixed here, from the plan, not from data):** every flagged cell; the true cell; and the
unflagged cell of largest p̂. The last is the matched sample: same data, same `K`, same `two_seasons` by construction.

## Block variance of ln w (diagnostic columns, per persisted cell)

Take the highest-weight draw `x*` of the cell's IS and its mixture component `m*` (largest responsibility). With a
fixed 200 redraws each: **z block** freeze θ = (w_P, y_ζ, w_f, w_s) at `x*` and redraw (y_z, w_a) from the conditional
of component `m*`; **θ block** freeze z and redraw θ. Columns `var_lnw_z`, `var_lnw_theta` (`ln w = ln target − ln q`,
the full mixture). Diagnostics only: they never enter `p_pos`, the status or the verdict.

## Decision rule for the collapsed Thiele–Innes plan (approved by Ben 2026-11-04)

Build the collapsed-TI′ proposal only if the TI′ (z) block carries ≥ 50% of Var(ln w) in a failure class with ≥ ~5%
of informative systems, or the banana measure (‖μ(ρ) − linear fit‖ in conditional-sd units along a flagged mode's ρ
extent) exceeds 1 there; otherwise the fix belongs to the θ-chart and ridge work (§6.10, §6.12).

**Inputs fixed 2026-12, before any run scored with them.** `scripts/orbit_census_compare.py --ti-rule` evaluates the
rule once, in aggregate, on the first v2 baseline.

- **Informative systems** are the detectable stratum below. (§6.13's "true cell has p ≥ δ" is undefined for a failed
  system.)
- **The failure class** is *proposal failure*: the system failed, and among its flagged cells that matter the one with
  the largest upper bound `ln mass + ln sup L` has a found mode and ESS below `ESS_FAIL`, and is not a `search_miss`.
  It need not be the true cell. Search misses, sentinel false positives and support failures are tabled but do not count:
  a better proposal cannot repair them. The class counts from 5% of the detectable systems. A flagged cell other than the
  true cell has no oracle and so is never a `search_miss`; it counts.
- **TI′ share of that cell:** take 256 of its importance draws, equally spaced in stored order. For each, redraw z = (y_z,
  w_a) 64 times from the conditional given θ of the cell's importance mixture without its defensive prior share: every
  component of it (the cell's modes, the neighbour modes shared across its edges, and the images of all of these under
  the target's symmetries), each drawn with its probability given θ, then its conditional t. `ln w = ln target − ln q`,
  with q the full mixture of the cell's importance sampling, prior share included. With W the mean over θ of the within-θ variance of ln w, and B the
  variance of the within-θ means less W/64 (not below 0), the share is W / (W + B). Non-finite ln w are dropped and
  counted; with more than half dropped the cell has no share. `var_lnw_z` and `var_lnw_theta` stay as diagnostics.
- **Banana measure of that cell's best mode:** nine equally spaced values of the chart's period coordinate over ±2 Laplace
  sd. At each, θ's other coordinates sit at their Laplace conditional means, and μ maximizes the search objective over z, the
  target plus 3 ln|y_z| (`orbit_cells._objective`), which places the modes and their Laplace covariances, by damped
  Newton steps, started from the mode at the centre and from the neighbouring solution going outwards. The measure is the
  largest Mahalanobis distance, under the Laplace conditional covariance of z, between μ and its least-squares line.
  The likelihood depends on y_z through its direction only, so the target has no maximum in |y_z|. Its radial factor
  e^{−|y_z|²/2} peaks at y_z = 0, where the direction is undefined. The objective is the target in polar coordinates of
  y_z: its maximizer in |y_z| is √3 whatever θ, and its maximizer in the direction of y_z and in w_a is the target's.
  "The mode" and "Laplace" are the objective's.
- **Decision:** the medians over the class, against 50% and 1. Systems without a value are counted and left out.

## Quadrature references

Any quadrature reference must show its integrand at the box edge ≤ e⁻¹⁰ of its peak, a deterministic inner integral,
and tolerance 4·√(sd² + sd_ref²) + 0.01.

## Platform drift (added 2026-11-05)

Mode counts drift across platforms (macOS 9 vs Linux runner 10, seed 0 system 13); census arms are paired only within
one platform (OzSTAR), never across.

## Detectable stratum and sky-plane scoring (added 2026-11-16, before any run on it)

Signed off by Ben with amendments (a)–(d), 2026-11-16: (a) the signal test is at 90 % power, not the expected data;
(b) the sky test quantity is the plain, sign-aware track; (c) assertion 5 gates in the detectable stratum only;
(d) `SEASON_GAP` is derived from the simulator's season constants. All four are incorporated below.

Direction (Ben, 2026-11-16): some orbits should not be detectable and the census should not worry about them: those
whose time sampling does not Nyquist-sample the true period, or with many outliers or poor SNR. Comparison is made in
the sky plane only. This section is the pre-registration: it is committed before any census run that scores with it. No
threshold below was chosen or adjusted from a census CSV, and held-out systems (200–399) are reported in aggregate
only.

### The detectable stratum (columns `nyquist_ok`, `dchi2_true`, `dchi2_thresh`, `detectable`)

Defined from the truth and the night times only, never from a fit. A system is detectable iff (a) and (b) hold.

**(a) Sampling.** `P_true >= 2 · median(gaps)`, the gaps being those between consecutive nights of the same season
(consecutive nights further apart than `SEASON_GAP` are in different seasons). `SEASON_GAP` is derived from the
simulator's own constants, `SEASON_LEN` = 30 d (a season's span) and `SEASON_SPACING` = 365.25 d (the second season
starts this long after the first): the longest in-season gap is at most `SEASON_LEN` and the shortest between-season
gap is at least `SEASON_SPACING − SEASON_LEN` = 335.25 d, and `SEASON_GAP` is their midpoint,
`(SEASON_LEN + (SEASON_SPACING − SEASON_LEN)) / 2` = `SEASON_SPACING / 2` ≈ 182.6 d. Any value strictly between the two
separates the simulator's seasons exactly; the midpoint is the neutral one. The inter-season gap is never a sampling
gap. A system with no within-season gap fails.
Irregular sampling has no sharp Nyquist limit; the median gap is the typical cadence, so (a) removes the systems whose
cadence plainly cannot resolve the period and nothing finer. The smallest gap was considered and rejected: the usable
Nyquist frequency of irregular sampling can far exceed that of the mean gap (Eyer & Bartholdi 1999), so the smallest
gap would call detectable a period sampled only by a few close pairs. The domain rule already excludes truths below
2·Δt_min (stratum B′, `P_cut`); (a) is the stricter, typical-cadence version of it.

**(b) Signal.** The static model is a constant sky position (fitted by weighted least squares) and zero velocity, on the
`m` true inlier nights. Each inlier night's summary is `(p̂, v̂)` = the true night state plus noise, as the simulator
draws it: each position coordinate with standard deviation `σ_eff = s σ` (`s = e^{ln s}` the true error scale, `σ` the
quoted error) and each velocity coordinate with `σ_eff / √T_SS` (the least-squares slope over the six frames). The flux
coordinate is the same in both models and is left out. With the true states `μ_k, u_k` (position, velocity) at the
inlier nights,

- `χ²_static = Σ_k |x_k − x̄|² / σ_eff² + T_SS Σ_k |v_k|² / σ_eff²`, where `x̄` is the weighted-least-squares position
  (the mean, as the weights are equal);
- degrees of freedom `ν = 4m − 2`: 4 numbers a night (2 position, 2 velocity), minus the 2 fitted position
  coordinates; the velocity has no free parameter;
- under the true orbit `χ²_static` is noncentral χ² with `ν` degrees of freedom and noncentrality
  `λ = [Σ_k |μ_k − μ̄|² + T_SS Σ_k |u_k|²] / σ_eff²`, the noise-free Δχ² of the static model against the true orbit
  (the true orbit fits the noise-free data with χ² = 0). This is `dchi2_true`;
- under a static truth `χ²_static` is central χ²_ν, and the 1 % false-alarm threshold is `c = χ²_ν,0.99`
  (`α = 0.01` matches the plan's no-orbit verdict);
- the **power** of that test against the true orbit is `P(χ²'_ν(λ) > c)`, the noncentral χ² survival function
  (`scipy.stats.ncx2.sf(c, ν, λ)`), increasing in `λ`. `dchi2_thresh` is the `λ*` at which the power is 0.9, the root
  of `ncx2.sf(c, ν, λ*) = 0.9` found by Brent's method (`required_excess`). A system is detectable iff
  `dchi2_true >= dchi2_thresh`, i.e. iff the 1 % test of a static model has power ≥ 0.9 against the true orbit.

This one number covers SNR, the number of inlier nights and the outlier fraction (through `m`, hence `ν` and `c`), so
there are no hand-set cuts on any of them. A system with no inlier night (B″) has no signal: not detectable. A Monte
Carlo test (`tests/test_orbit_population.py`) checks the derivation: mean `χ²_static` is `ν + λ`, the false-alarm rate
under a static truth is 1 %, and the power at `λ = λ*` is 0.9.

### What gates in the stratum

Assertion 2 (no flagged or failed cell), the retrieval-miss rule and assertion 5 (e > 0.3: the true cell's best mode
within χ²_d(0.99) of the truth; otherwise unchanged) gate in the detectable stratum only. Everything outside it (not
Nyquist-sampled; Nyquist-sampled with the signal below the threshold) is counted and tabled by stratum, never gated;
assertion 5 outside the stratum is reported. Assertion 7 (CMH on failure vs ln s) uses the detectable stratum, where
failure gates. Errors (a crash) still fail the run wherever they occur. Assertion 6 is unchanged.

### Sky-plane retrieval (columns `pit_sky`, `sky_miss`, `sky_f`, `sky_q99`)

**Test quantity.** `f` is the time-averaged squared sky-plane distance between a *physical* relative-position track
and the posterior-weighted mean physical track, on `SKY_GRID` = 64 uniform times over `[first night, last night]` (a
declared budget, not tuned). SBC is valid for any test quantity, so the choice only sets the sensitivity.

*The label.* The target sums out the brighter/fainter label `σ = ±1` (`½ Σ_σ`, with `σ` flipping `(p, v)`), so the
posterior over the orbit `θ` is exactly symmetric under `TI′ → −TI′` (`z → iz`), which negates the orbit's track, for
every system. The physical label is `σ`, not the sign of `TI′`. Each draw `θ_i` is therefore given `σ_i` from its exact
conditional, `P(σ = +1 | θ_i, D) ∝ L_{+1}(θ_i)` with `L_σ(θ) = ∫ dε Π_k [(1−ε) e^{ℓ̃_k(σ·state)} + ε e^{b_k}]` (the two
terms of the target's label sum, exposed as `sign_log_likelihood`; the target value is unchanged), so that `(θ_i, σ_i)`
are exact draws of the joint posterior. The physical track of draw `i` is `σ_i · track(θ_i)`. The truth's is the
simulator's, `sign · track(θ_true)` (`σ = +1` is the simulator's convention, companion relative to primary with `ln f ≤ 0`).
The `σ_i` are drawn from a new child stream of the system's `SeedSequence`, so the simulation, PIT and tie-break draws
are unchanged. The image `θ → θ′` has `P(σ = +1 | θ′) = P(σ = −1 | θ)`, so `σ · track` is invariant under it.

- For a non-twin the catalogue's peaks sit at one sign of `(p, v)` with that `ln f`, so one `σ` fits the data and
  dominates: the posterior is one physical track, the test has full power and flags a wrong-label fit;
- for twins (peaks at both signs) `σ` is about 50/50, the posterior is bimodal and the mean track shrinks towards zero:
  power is lost, validity is not. That is the accepted twin degeneracy.

*Correction.* The first version of amendment (b) said that the per-night flux fixes the TI′ sign. That was wrong: the
target is symmetric in TI′ and the label is carried by `σ`, which the target sums out. The mechanism above is the
correction. It keeps the intent of (b) (a sign-aware test quantity that catches a wrong label for non-twins) and was
decided by the coordinator within Ben's sign-off, with Ben informed.

Cells are weighted by `p` and each cell's resample-move draws equally, as for the other PITs.

**SBC.** `pit_sky` is the randomized rank of `f(θ_true)` among the weighted draws (ties broken by a uniform drawn after
the existing PIT's uniform in the system's PIT stream, so the paired draws are unchanged), tested for uniformity with
the existing chi-square over 10 bins (gate `p < P_FAIL`). **Sky miss:** `f(θ_true)` above the posterior 99 % quantile of
`f`, counted in the detectable stratum with the existing `Binomial(n, 0.01)` rule (gate `P_MISS`).
Test quantities may depend on the data and still give a valid SBC (Modrák et al. 2023, arXiv:2211.02383).

**Statistics caveat.** The SBC rank guarantee holds over the joint prior, so the gated uniformity test runs on all fitted
in-domain systems, with no selection on a truth-based quantity. (Rows of failed systems are already excluded from the gate
by the existing rule; that selection on a fit outcome is not new.) The truth-based detectable stratum is used only for the
failure gate and the sky-miss count. There the coverage is approximate: the stratum keeps the data-dominated systems,
where the posterior is close to the likelihood and its calibration under selection is close to the unselected case,
but the 1 % miss rate is not exact. The SBC uniformity of the stratum itself is reported, not gated.

**Report only.** `in_99` on N, the SBC of N and ln P, the invariants' ranks and the element-space miss counts stay as
columns and report lines, so arms stay comparable with earlier runs.

### Sentinel

`at_floor` (`virgil.mode_search.importance_evidence`) fired when the weighted mean inlier count was below `m_min`; a
healthy mode with exactly `m_min` inliers fired it whenever a draw lost one. It now fires only when more than half of
the importance weight is on draws with fewer than `m_min` inliers (the count rounded to an integer), and the found-mode
Laplace `ln Z > floor + W` condition is unchanged.

## Paired merge rule (census protocol v2, added 2026-12, before any run scored with it)

Decides whether an orbit-search change may merge. It replaces the arm-specific rules written on pull requests, except
the one registered for #741 on seed 1, which stands as committed at 3db35fd. The rungs, their commits and classes, and the
seeds are kept in `design/orbit_census_runs.md`, so that filling them in does not change this file.

### Scope

Decided from the change's diff, not from its issue. In scope: any change to code the census executes, at present
`orbit_cells`, `mode_search`, `_orbit_coordinates`, `night_summaries`, `orbits`, `_precision.run_in`, and `alias_bands`
and `position_profile` of `aliases`. Three kinds of change do not get a census verdict:

- **Out of scope.** The census would equal its baseline whatever the merit. Merges on a test that fails on main and an
  independent review.
- **Bit-identical.** Every result column and persisted array is equal on ten retired systems, same machine. Merges on an
  independent equivalence review.
- **Changes the simulated systems** (the priors, `period_domain`, or the simulator). The runs cannot be paired. Merges on
  the exact-reference and calibration tests and Ben's decision, and the next batch starts from a new baseline. A change to
  how the census script scores a system is a change of this file.

### Classes (set when the fix is chosen, before submission; never changed after it)

- **C, correctness or performance.** It corrects a result against a derivation or a documented contract, with a test that
  fails on main, or it changes speed or memory only. A change to what counts as failed is class C only with a derivation
  that the omitted mass stays at most δ. Merges on **no harm**.
- **M, method.** Everything else. Merges on **superiority**.

### Runs

- One seed per batch, 800 systems: 0–399 without jitter, 400–799 with `--jitter`.
- A ladder: B0 is the baseline, and rung j is rung j−1 plus one change. The change most likely to be dropped goes last.
- One image and one GPU model, `--oracle --persist --aggregate-only`. A task that reaches its time limit is rerun at the
  same commit. A system with status `error` is rerun once at the same commit, in both runs, and the rerun counts.
- Nothing is scored until both runs are complete. No interim score and no added systems.

### Outcome

A detectable system is **good** if its status is `ok`, `sky_miss` is 0, and it is **resolved**: `sky_q99 ≤ sky_motion`.
`sky_motion` is the time average, on `SKY_GRID`, of the squared distance of the true track from its own mean position. An
unresolved posterior places the companion no better than a fixed position would, which is the static model that the
detectable stratum is defined against. Any other detectable system is **bad**.

`b` counts the systems bad only in the new run, `c` those bad only in the old run, `n` the detectable systems.

### Tests

*No-harm test at margin δ:* reject `p_new − p_old ≥ δ` at one-sided 0.05, by Tango's (1998) score statistic with the exact
p-value (Hsueh, Liu & Chen 2001), maximized over P(bad only in old) = 0 and 80 log-spaced values from 1e-5 to 0.25. If
b + c > 0.4 n the result is `NOT SHOWN`.

| Test | Compared with | Rule |
|---|---|---|
| No harm (class C) | rung below | No-harm test at δ = 0.025, and exact one-sided McNemar towards harm has p ≥ 0.05 |
| Superiority (class M) | rung below | Exact one-sided McNemar towards improvement has p ≤ 0.01; at most five class-M tests per seed, those of rebuilt rungs included |
| Batch cap | B0 | No-harm test at δ = 0.05, on all systems and on the jitter half alone |
| Width | rung below | Among systems good in both runs: no-harm test at δ = 0.025, with b and c the systems whose `sky_q99` grew or shrank by more than a factor 1.5 |
| Newly answered | rung below | Of the m detectable systems that were not ok, or ok but unresolved without a miss, in the old run, and are ok and either resolved or missed in the new run: `P(Binomial(m, 0.01) ≥ misses) ≥ P_MISS` |
| Misses | rung below | For sky misses, and separately for assertion-5 violations, both in the detectable stratum: exact one-sided McNemar towards harm, on the systems that miss in one run only, has p ≥ 0.05 (a system with no fit has no miss); and the new run fails neither gate (`P_MISS`) that the old run passes |
| Sky SBC | rung below | `p_sky ≥ P_FAIL` in the new run. Failed in the new run only: `HARM`. Failed in both: `NOT SHOWN`, and Ben decides; the two p-values are not compared |
| Errors | rung below | No system in any stratum is an `error` in the new run only, after the rerun |

Misses row, clarified 2027-01-01, before any run on unseen seeds (Ben approves by merging): a system is cured only
if it has a fit in both runs; in the assertion-5 row a failed system is still judged by its true cell's distance, as the
script has always done (a violation if over the bar, as when that cell has no mode), which is stricter than the words
"a system with no fit has no miss".

Every rung passes all rows that apply to its class.

**The margins are judgements, accepted by Ben.** 0.05 is the size from which this file calls a failure class worth work; it
was set as a budget for effort, not as a tolerance for harm, and is borrowed for lack of a better reference. 0.025 is half
of it. The factor 1.5 is what discarding a third of the data would do. None was fitted to a census result.

The error rates are per comparison: 0.05 for no harm, 0.01 for superiority. A change harmful only in a rebuilt position passes
at most 0.05 times its number of positions.

A fix that restores a missing period alias turns resolved systems into unresolved ones and counts as harm. The tool prints
their number. The verdict stands, and such a fix goes to Ben with its derivation.

### Verdicts

- `MERGE`: every row passes.
- `NOT SHOWN`: evidence is lacking, or the sky SBC fails in both runs.
- `HARM`: McNemar towards harm is below 0.05, or the newly-answered, misses or errors row fails, or the sky SBC fails in
  the new run only. It takes precedence over `NOT SHOWN`.
- `INERT`: no system changes outcome and no cell persisted in both runs moves by more than 0.01 in ln Ẑ. The run is no
  evidence, and the change needs one of the routes under Scope.
- `REFUSED`: incomplete or mismatched input.

Precedence: HARM, then INERT, then NOT SHOWN, then MERGE.

Only `MERGE` merges, except that Ben may merge a change whose only failing row is a sky SBC that fails in both runs.

A rung without `MERGE` is dropped for the batch. Each rung above it is rebuilt on the rung below the gap, rerun on the same
seed, and must pass all its tests again; its first verdict no longer counts, except that a rung which had failed stays
dropped. A rebuild belongs to the same attempt.

**Attempts.** A change that was dropped may be tried again only on a new seed, and only if its diff has changed in code the
census executes (a rebase does not count) or Ben decides so. The runs file records the attempt number and the reason, and the
tool prints them.

**Across batches.** The tool also prints the bad fraction of the new head minus that of the first v2 baseline, with its
standard error (different systems, so unpaired). Above 0.05, nothing more merges until Ben decides.

### Reading

Systems outside the detectable stratum are tabled and never gate, errors excepted. A decision seed is read only through the
comparison tool, in aggregate: not its tables, its arrays, or per-system lines of its logs. Diagnosis per system uses
retired seeds.

### Change log

| Date | Change | After seeing a result it affects? |
|---|---|---|
| 2026-12 | Paired merge rule; inputs of the TI′ rule, including "informative" | No run scored with it exists; census results on seed 0 were known |
| 2026-12-22 | TI′ rule inputs made exact: banana μ maximizes the search objective (target + 3 ln\|y_z\|), as the target has no mode in \|y_z\|; the share redraws z from every component of the cell's IS mixture (modes, shared neighbour modes, symmetry images), defensive prior left out; a flagged cell without an oracle is not a search miss. Verdict precedence HARM > INERT > NOT SHOWN > MERGE stated. Ben's ruling, 2026-12-22: "Approve as drafted" | No: no run scored with the TI′ rule or the merge rule exists; B0 of batch 1 has not run |
| 2027-01-01 | Ben's ruling of 2027-01-01: the four orbit fixes that change results (outlier error scale, repeat of an unreliable cell, prior bound of a flagged cell, shared modes in `sup L`) share one comparison. They form one rung of class C with one verdict; if it is not `MERGE`, none of them merges and it returns to Ben. No margin, test or seed rule changes | No: no run of these changes has been scored |
