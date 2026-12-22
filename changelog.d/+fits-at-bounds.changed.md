Some fits that 0.4.2 called converged now say `stop="bound"`: the bound check also sees a step that saturated a prior's transform (slope exactly 0), and runs after Adam's `ftol_abs` stop
