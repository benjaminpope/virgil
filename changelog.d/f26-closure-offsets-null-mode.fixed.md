`ClosureOffsets(scale_penalty=True)` took the penalty scale σ_off from offset modes before projecting them onto the observable closure-phase space, so on four or more telescopes the unobservable null mode shifted `model_loglike`. σ_off is now computed from the projected modes (F26). The orbit-search scorer keeps the unprojected form.

Known issue: the orbit-search scorer (`orbit_search.py`) still computes σ_off from the unprojected modes, as before this fix. Fix planned for 0.4.3 (#796).
