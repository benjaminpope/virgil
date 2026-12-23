`newton_certificate` now needs `dtol` (it defaulted to 1e-8) and is not `converged` unless the decrement itself is below it; without `hessian_diag` it finds the pixel curvatures it needs.
