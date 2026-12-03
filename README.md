# Nonogram solver v2 — cavity-BP decimation

Entry for make.fun bounty `nonogram-solver-01-run-20261202`.

## Algorithm

1. **Line propagation** — exact forward/backward DP per row/column to a
   fixpoint (sound and complete per line).
2. **Cavity belief propagation + decimation** — the key insight. Plain BP
   double-counts (a row marginal already includes the cell's own column
   message, and the belief multiplies it in again), so plain BP is
   confidently wrong on the 60–70 tier (~70% accurate at >0.999
   confidence). Cavity BP divides the cell's own incoming message out of
   each factor message; on self-generated 61×66 puzzles it is 97–99%
   accurate overall and **99.8–100% accurate at >0.999 confidence**.
   Decimation fixes the highest-confidence cells in batches of 256, with a
   batch stack for repair on contradiction. Confidence thresholds descend
   0.999 → 0.99 → 0.95 → 0.9.
3. **Probing** whenever decimation stalls.
4. **Exact cell DFS** on the small residual (typically 25–165 cells), then a
   BP-guided DFS (branch on the most-confident unknown cell, BP value
   first) if the first fails.
5. Anything still unsolved is written as a valid-format grid (known cells
   kept, unknowns as `.`).

## Determinism and budgets

No wall clock, no `Math.random`, no network. Every decision is a fixed
function of the puzzle plus deterministic work counts: a global cap on
line solves (400,000), a global cap on DFS nodes (30,000), per-puzzle
caps on decimation iterations (150) and probe work per call (60,000).

## Results (official `grade-local`, `--driver process`)

Practice set: **1,000,000 (10/10)**. Wall time 12.4 s / 13.8 s on this VM
(2 CPU) for all 10 puzzles, 23% of the 60 s budget, inside a third of it.
L1 regrade reproduced byte for byte. Eligible: ranked yes, prize yes.

Fresh generated sets (kit generator, new seeds): **1,000,000 (10/10)** in
5.6 s and **900,000 (9/10)** in 10.5 s.

v1 scored 600,000 practice / 500,000 fresh (it could not solve the 60–70
tier at all). v2 solves all four 60–70 puzzles in 1.0–2.9 s each.

Known limitation: on about 1 puzzle per 3 fresh sets the decimation can
converge to a wrong basin — a silent wrong fix (no propagation
contradiction) that makes the grid unsatisfiable, yet is a strict local
minimum for 1- and 2-cell moves. Batch repair, surgical revert of the
lowest-confidence cells, and min-flips local search + pair escape all
failed to escape it (see `../exp/proto16`–`proto19`). That puzzle scores 0
(the rest still solve), so a fresh set with one such puzzle scores 900,000.

## Files

- `main.ts` — the whole solver (Node 22 type stripping, erasable syntax).
- `LICENSE` — MIT.
