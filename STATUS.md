# STATUS

Branch `rba4-audit`. Analysis plan fixed at `docs/analysis_plan.md` v1.0 (2026-12-30), amendments in `docs/amendments.md`.

## Where the project stands

| Stage | State |
|---|---|
| Environment, evaluation library, leakage tests | done (`scripts/rba4/`, 12 tests in `tests/test_core.py`) |
| Seed ledger of the 112 candidate DOIs | done (`literature/seed_candidates.tsv`, metadata resolved for all) |
| Literature search, 12 queries x 6 periods | done: 18,509 records after duplicate removal, 17,454 after type exclusion |
| Full text retrieved | 17,327 JATS documents |
| Full-text scan for the order of operations | done: 13,027 with at least one qualifying sentence, 3,271 priority candidates, 309 papers that study leakage rather than contain it |
| Reanalysis | P1291 complete; P1221 running; ten further papers with study agents |

## Counts to carry into the manuscript
Numbers come from `literature/search_log.tsv` (per query: hits, retrieved, not retrieved) and
`literature/candidates.tsv`. Two queries hit the retrieval cap of 1,500 per period; the shortfall is recorded
per query and period and must be reported as a limit of the search, not hidden.

## Next
1. Finish the agent-run studies, aggregate, and extend the reanalysis towards the targets of the plan.
2. Simulation experiments (`simulation/`).
3. Prior-work comparison: done (`docs/prior_work.md`, `results/tables/prior_work.tsv`); the novelty claim is the design, not the scale (see `docs/amendments.md`).
