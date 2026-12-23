A model function that multiplies linear image pixels by a beam or taper can now end `converged=False`: the pixels may go negative, which is never certified (use `parametrization="sqrt"`)
