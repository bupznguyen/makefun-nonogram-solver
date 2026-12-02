# Nonogram Solver — exact search + heat-bath annealing

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/bupznguyen/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/bupznguyen/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for make.fun's [“Build the best nonogram solver, 2 December 2026”](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty ($150 in USDC). One self-contained Node program (`main.ts`, no dependencies) answers a full set of 10 drawn nonogram instances in a single run, writing `/output/<id>/solution.txt` per instance.

## How it works

Two engines, chosen per puzzle by size, after a shared exact propagation pass that proves the cells every later phase must respect:

1. **Exact engine** (small and mid tiers) — line solving by an O(blocks × length) prefix/suffix DP iterated to a fixed point, then *probing* (every unknown cell tried both ways with propagation; contradictions and agreements are merged), then depth-first search over whatever probing leaves open. The search is complete inside its budget.
2. **Annealing engine** (large dense tiers, where propagation fixes almost nothing and exact search drowns) — heat-bath sampling over whole-line placements: each line is resampled from its exact conditional distribution given the other lines, with weights computed from exact per-cell perpendicular distance deltas. A cool-down plus one reheat phase, incumbent-restart cycles, and a greedy descent polish. Any grid is accepted only after an independent check of every row and column clue.

Every budget is a deterministic work count (line deductions, search nodes, annealing sweeps) — never a wall-clock reading — and the annealer's PRNG is seeded from the puzzle itself, so two runs on the same input write byte-identical output.

## Validation

Measured with the kit's practice set and fresh sets drawn by the kit's own generator (same tiers as the scored set), all outputs checked with an independent clue verifier:

| Set | Solved | Wall time (dev machine) |
| --- | --- | --- |
| Kit practice set | 6 / 10 (score 600,000) | ~36 s |
| Generated set “beta” | 6 / 10 | ~33 s |
| Generated set “gamma” | 6 / 10 | ~39 s |
| Generated set “alpha” | 4 / 10 | ~45 s |

The house baseline (line-guess 1.0.0) solves 2 / 10 on the practice set. Degenerate inputs (1×1, empty clues, full clues, a raw planted 70×70) run without crashing and stay inside the time budget.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

Node 22, no packages to install.

## License

MIT — see `LICENSE`.
