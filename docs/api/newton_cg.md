# `virgil.newton_cg`

!!! warning "Provisional"
    May change in any 0.4.x release without a deprecation cycle.

Truncated Newton-CG for entropy-regularized positive-image fits: Eisenstat–Walker forcing, on-device CG, optional FFT-free line search and float32 inner products. Built from JAX functions for the data term's value-and-gradient and Hessian-vector product.

::: virgil.newton_cg
    options:
      members:
        - newton_cg
        - NewtonCGResult
        - newton_certificate
        - cg_solve_scaled
        - ForcingTerm

## Refitting without recompiling

The jitted kernels are cached on the identity of the callables. To refit with changing nuisances (phase-centre offsets, flux scales, weights), define the callables once with a second `context` argument and pass the nuisances as the traced pytree `context`; a fresh closure per call recompiles every time. Shapes and dtypes of `context` must stay fixed. `NewtonCGResult.forcing_state` can be passed back as `forcing_state` to continue the Eisenstat–Walker history.

```python
vg = lambda f, ctx: (0.5 * f @ ctx.T @ f - ctx.r @ f, ctx.T @ f - ctx.r)
hvp = lambda v, ctx: ctx.T @ v
state = None
for ctx in contexts:                      # same shapes, new values: one compile
    res = newton_cg(vg, hvp, f0, weight=0.1, flux=F, context=ctx, forcing_state=state)
    state = res.forcing_state
```
