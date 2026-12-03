# Nonogram solver

Solves all ten puzzles in one deterministic run.

Approach:
- Exact line solver: bit-parallel DP over (block, progress) states computing, for every cell, whether 0/1 occur in some placement consistent with the line's current assignments (generalized arc consistency), with memoization per line.
- Belief propagation on the row/column factor graph (weighted line DP for factor-to-variable messages, several damping/noise variants, consensus beliefs, plus a reinforcement-BP variant).
- CDCL search with the line propagator as a theory propagator: explanations are trimmed to small cores, VSIDS branching with BP-informed activity/polarity, Luby restarts, assumption stacks ordered by belief confidence.
- Fallbacks for hard instances: local search on the min-flips line cost from the BP rounding, then CDCL seeded from the local-search grid, then a row-guided CDCL mode.
- All budgets are counted in work units (line solves, BP iterations, conflicts), never wall-clock time, so output is byte-identical across runs.

Run: `node main.ts` reads puzzles from `$MAKEFUN_INPUT_DIR` (default `/input`) and writes solutions to `$MAKEFUN_OUTPUT_DIR` (default `/output`).

MIT licensed.
