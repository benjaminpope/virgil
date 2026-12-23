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
        - decrement_bounds
        - ForcingTerm
