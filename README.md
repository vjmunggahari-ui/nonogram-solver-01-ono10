# Nonogram Solver

A fast, deterministic nonogram (paint-by-numbers) solver written in
TypeScript, built for the make.fun competition
"Build the best nonogram solver, 2 December 2026"
(`nonogram-solver-01-run-20261202`).

## What it does

`main.ts` reads nonogram puzzles and writes a grid that satisfies every
row and column clue. Each puzzle is a `puzzle.txt` holding the width and
height, then the block lengths of every row (top to bottom) and every
column (left to right). The solver answers with a `solution.txt` grid of
`#` (filled) and `.` (empty) cells.

The solver combines:

- an exact line solver — every row and column is solved on its own by
  enumerating the placements consistent with its clue and the cells
  already known, intersecting them to fix forced cells, and iterating
  rows and columns to a fixed point;
- backtracking search with full constraint propagation — when line
  solving stalls, the solver branches on the most constrained line or
  cell, re-runs line solving to a fixed point after every trial, and
  prunes immediately on contradiction;
- probing — before deep branching, both values of a chosen unknown cell
  are tried and propagated, keeping any cell forced in both branches.

The program is deterministic: two runs write identical bytes. It solves
a whole set of 10 puzzles inside the 60-second wall budget, always
writing a valid `solution.txt` for every puzzle, even if a puzzle is
left unsolved (best-effort grid).

## Running it

Node 22, standard library only, nothing to install:

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=out node main.ts
```

Input lives under `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (defaults to
`/input` / `/output` when the variables are unset) and solutions are
written to `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt`.

## Scoring

Each puzzle scores 1,000 points when every clue is satisfied, else 0;
the entry score is 1,000 times the mean over the 10 puzzles (max
1,000,000). A reward needs a score strictly above make.fun's own
line-guess 1.0.0 house baseline.

## License

MIT — see `LICENSE`.
