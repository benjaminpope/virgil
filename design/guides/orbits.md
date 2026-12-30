# Orbits

Read this before working on orbits, or before reporting an orbit-fitting
symptom.

## Route

`pipeline.OrbitPipeline` is the one route from several nights of data to an
orbit. It runs on `aliases.fit_orbit_aliases`, which weighs the period aliases
of sparsely sampled orbits. For the tools underneath, see
[which orbit tool](../../docs/which_orbit_tool.md). `orbit_cells` is a second,
provisional engine that no pipeline uses; it replaces the first only if it
passes the committed test.

## Solved problems

Read [orbit_solved_problems.md](../orbit_solved_problems.md) before working on
`aliases`, `arcs`, `epochs`, `tempering`, `orbit_search`, `pipeline/orbit` or the
orbit checks in `pipeline/_checks`. Never re-derive a listed problem or report
its symptom as open. A new fix gets a comment at the code, a docstring
paragraph, a test and a row in that table.

## Changing an engine

A change to code that the simulated-orbit census runs needs a **paired
comparison**: the old and new code on the same simulated systems, scored
together, on seeds not yet looked at. The class of the change is set before the
runs, nothing is scored until both are complete, and the thresholds are never
loosened afterwards. The rule, its scope and its exemptions are in
[orbit_census_criteria.md](../orbit_census_criteria.md); the tool is
`scripts/orbit_census_compare.py`.

Do not tune the orbit code to a named star. A result on a target used during
development is not evidence that the code works.
