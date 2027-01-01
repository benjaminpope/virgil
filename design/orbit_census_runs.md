# Orbit census runs: rungs and seeds

Bookkeeping for `design/orbit_census_criteria.md`, which holds every rule. `scripts/orbit_census_compare.py` reads the
commits and classes from this file, refuses if it has uncommitted changes, and prints its last commit. A rung's class and
position are committed before its run is submitted.

## Batch 1 (seed 20)

| Rung | Change | Class | Attempt | Reason for a further attempt | Commit | Verdict |
|---|---|---|---|---|---|---|
| B0 | main after #942 and #943 | baseline | | | 1edb249af5ecab3b9131621503da5aa6c53dd4b2 | |
| B1 | #945, the four orbit fixes (O1, O2, O3, O6) | C | 1 | | e3558a58d6e75ca76faa57a512f471d71a18e0d4 | |
| B2 | #745, if its diagnosis yields a change | set when the fix is chosen | 1 | | | |
| B3 | #744, bucketed C-step batches | C | 1 | | | |

A rebuilt rung gets a new row, named for the rung it replaces (B2r replaces B2), with the same attempt number. A further
attempt gets the next number, with the new diff or Ben's decision as its reason.

## After the criteria are committed

The share of unresolved systems among good fits is read on retired seed 0, systems 400–599, at 8dd7264, and the discordance
and width crossings against c40e6fa on the same systems. Use, fixed in advance: it is reported to Ben with the power it
implies, and the rule does not change for batch 1. Seed 1 may add the jitter half after the #741 verdict, for the same use.

## Seeds

Each batch uses the lowest integer never given to the simulator. A seed is retired, and open to reading per system, once its
verdicts are recorded here.

| Seed | Systems | State |
|---|---|---|
| 0 | 0–999 | retired |
| 0 | 1000–1199 | withdrawn (assigned to #744, no run on record) |
| 0–19 | 0–9 of the first harness | retired (another random stream); tests also draw from 3, 5 and 7 |
| 1 | 0–399 (jitter) | decision seed of #741 |
| 20 | 0–799 | batch 1, unread |
| 21 | 0–799 | batch 2, reserved |
