`LCurve.discrepancy` and `LCurve.dof_discrepancy` leave out fits that did not converge, as `LCurve.corner` does, and raise `ValueError` if fewer than two remain.
