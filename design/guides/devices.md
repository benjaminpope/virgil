# CPU or GPU

Read this before running anything on a GPU. See also
[`docs/conventions.md`](../../docs/conventions.md#precision).

Use the CPU unless the job is in a "GPU" row below and its calls would take the CPU
more than about 10 seconds in total (a rule of thumb); shorter jobs lose the gain to
compilation. `fit` runs in float64 by default, but grids and searches run in float32
on every device: for numbers you report, load the data and make the call inside
`with jax.enable_x64(True):` on the CPU.

| Work | Device | Speed against float64 on 4 CPU threads |
| --- | --- | --- |
| `likelihood_grid`, 10⁵ grid points or more, called repeatedly | GPU | 4.6–30× once compiled (on JWST data 5–6×, or about 3× against the default float32); a single 10⁶-point grid of 56 observables only breaks even |
| `injection_recovery`, about 250 draws or more, with `draw_batch=64` (the default on an Apple GPU; pass it on CUDA) | GPU | about 7× once compiled; 1–2.5× for one run of 256 draws including compilation; slower for one run of 64 |
| The same with `draw_batch=1` (the default elsewhere) | CPU | the GPU is slower |
| `fit`, small images, radio imaging | CPU | small image fits started on the GPU took 1.3–3× longer |
| `newton_cg(cg_device=)`, images about 128 pixels across with 10⁵ visibilities | GPU, worth trying | 5–7× against `cg_precision="float32"` on 2 CPU threads (not float64), once compiled |
| NUTS | CPU | at 100 observables the GPU was 5–37× slower |
| Pipelines, SMC, orbits | CPU | not tested on an Apple GPU |

These are Apple GPU timings (jax-graft, jax 0.11.2, December 2026) on simulated
and JWST masking data, some on a busy machine. With an idle CPU expect as little as
2.6× for warm searches and 3.7× for warm grids of 10⁵ grid points. NVIDIA GPUs follow the same
pattern (against a laptop CPU, an A100 gained 8–30× on grids and was 4× slower on a small NUTS fit) but
also run float64, so keep float64 there.

`newton_cg(..., cg_precision="float32", cg_device=jax.devices("mtl")[0])` is
experimental and tested on one Mac (M4, jax 0.11.2), on two simulated images with a
Fourier-transform operator. Its `"converged"` still rests on float64 results from the
CPU. For small images use `cg_precision="float32"` alone: at 32 pixels and 400
visibilities where both converged, the GPU was up to 2× slower. A stored dense matrix
at 128 pixels was not timed with the final code (an earlier version that moved less to
the GPU was slower than the CPU option).

**Apple GPUs run float32 only**, and jax-graft is experimental, so:

1. Never report a best fit, uncertainty or detection from one; recompute them in
   float64 on the CPU. The one exception is a detection threshold taken from a
   simulated null distribution of `injection_recovery` (its 3σ value moved by
   0.0014 in Δχ²); state that it came from a float32 GPU run.
2. From a GPU `injection_recovery` read only `delta_chi2` (within 0.09 of float64 on
   JWST data). Convergence flags, `flux_peak_steps` and the positions of
   non-detections differ from the CPU's. A GPU grid's log-likelihood was within 0.06
   of float64 near the peak, so do not choose between grid points closer than that.
3. Ask the maintainer before moving a float64 analysis to float32.
4. Use a separate environment with `jax-graft` and `jax>=0.11,<0.12`; the lock
   file's JAX is too new. These timings used 0.11.2; with 0.12.1,
   `jax.random` draws fail on Metal. In 0.11, `np.max` and `np.min` on the CPU can drop a
   NaN, so test with `np.isfinite(x).all()`.
5. Start Python with `JAX_PLATFORMS=cpu,mtl` and scope the GPU to the one call
   that needs it; run one GPU job at a time.
   Inside the scope `fit`, `laplace_cov`, `rescale_errors`, `error_scale`,
   `log_evidence`, `laplace_samples`, `kkt_report`, `newton_polish` and radio
   `clean` move their float64 work to the CPU by themselves (other float64 steps
   are untested there); without `cpu` in `JAX_PLATFORMS` it raises.

   ```python
   with jax.default_device(jax.devices("mtl")[0]):
       result = injection_recovery(
           model, null_scene, data, grid, key, n_null=1000
       )
   ```

6. Pass data to your own jitted functions as arguments. Captured arrays become
   constants and ran up to 18× slower on an Apple GPU.
7. State the device, dtype and JAX version with any result. Before adding a GPU
   row to the table, compare with float64 on the CPU, on data not used for tuning,
   against an accuracy limit fixed beforehand.

