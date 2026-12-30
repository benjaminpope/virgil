# Imaging

Read this before working on image reconstruction, CLEAN or error scales.

## Routes

- A scene of an `Image` (plus any point or disk components), priors from
  `imaging.image_priors`, a start from `imaging.starting_image`, a regularizer,
  and `fitting.fit`. `pipeline.ImagingPipeline` does this with a
  Gaussian-process prior.
- `imaging.clean` builds an image from components on `OIData`.
  `radio_clean.clean` is Clark and Cotton–Schwab CLEAN on radio visibilities.
  Neither reproduces the other.
- `imaging.diagnose` checks a fit; `imaging.kkt_report` certifies convergence.

## Error scales

| You want | Use |
| --- | --- |
| The scale the data ask for, from a Gaussian-field image fit | `imaging.error_scale` |
| To rescale so a scene without a companion has χ²_r = 1, before a detection test | `detection.rescale_errors` |
| To apply given error terms inside a likelihood | `likelihood.inflated_errors` |
| A copy of the data with scaled errors | `OIData.with_error_scale` |

Report χ² on the quoted errors whichever you use. In the pipelines, a scale
above 2 is a warning and one above 5 a failed fit
([checks](../../docs/pipeline.md#checks)). Both estimators are experimental
on data with calibration gains, closure-phase offsets or extra observables.

## Read further

- Tutorials: [regularized imaging](../../docs/imaging_rml.md),
  [Gaussian-process imaging](../../docs/imaging_gp.md),
  [CLEAN](../../docs/imaging_clean.md).
- Convergence criteria, committed before any held-out run:
  [imaging_convergence_criteria.md](../imaging_convergence_criteria.md).
- Choosing a regularizer weight:
  [regulariser_weight_selection.md](../regulariser_weight_selection.md).
- Staged plan and open items: [imaging_plan.md](../imaging_plan.md) and
  [sparse_imaging.md](../sparse_imaging.md).
- Images obey the sky [conventions](conventions.md). Pixel Fourier transforms
  are described under
  [precision](../../docs/conventions.md#precision).
