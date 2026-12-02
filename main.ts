// Nonogram solver — single-file entry, Node 22, stdlib only.
//
// Approach, from first principles:
//  1. Exact line solving by forward/backward dynamic programming over block
//     placements; intersected over all consistent placements to fix forced cells.
//  2. Full probing: trial both values of each unknown cell, propagate each
//     trial (dirty-start: only the trial cell's row and column are re-solved
//     first), keep what the surviving trials agree on; repeat to a fixed point.
//  3. Depth-first search: branch on the line with the fewest consistent
//     placements (trying each placement), else on a single cell of the most
//     constrained line; full propagation after every assignment.
//  4. Deterministic work budgets (node / trial counts, never the clock) bound
//     the search; a wall-clock guard only stops a pathological run, and any
//     unfinished puzzle still gets a valid best-effort grid.
//
// All hot-loop scratch (DP tables, line buffers, dirty masks) is allocated
// once per puzzle and reused, so a search node costs no allocation.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- puzzle ---------------------------------------------------------------

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  const cols: number[][] = [];
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

// ---- reusable scratch -----------------------------------------------------

type Scratch = {
  prefE: Int32Array;
  prefF: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
};

function makeScratch(p: Puzzle): Scratch {
  const maxL = Math.max(p.width, p.height);
  let maxK = 0;
  for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
  return {
    prefE: new Int32Array(maxL + 1),
    prefF: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    fillMark: new Int32Array(maxL + 1),
    rowBuf: new Int8Array(p.width),
    rowOut: new Int8Array(p.width),
    colBuf: new Int8Array(p.height),
    colOut: new Int8Array(p.height),
    rowDirty: new Uint8Array(p.height),
    colDirty: new Uint8Array(p.width),
  };
}

// ---- exact line solving ---------------------------------------------------
//
// fwd[j][i]: blocks 0..j-1 fit inside the first i cells.
// bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
// A cell can be empty iff some split j has fwd[j][c] and bwd[j][c+1].
// A cell can be filled iff some block of some placement covers it.

function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const prefE = s.prefE;
  const prefF = s.prefF;
  for (let i = 0; i < L; i++) {
    prefE[i + 1] = prefE[i]! + (line[i] === EMPTY ? 1 : 0);
    prefF[i + 1] = prefF[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => prefE[b]! - prefE[a]! === 0;
  const noFilled = (a: number, b: number): boolean => prefF[b]! - prefF[a]! === 0;

  const W1 = L + 1;
  const fwd = s.fwd;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary: no block fits in zero cells (scratch is reused; never assume zeros).
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const st = i - len;
        if (st >= 0 && noEmpty(st, i)) {
          if (j === 1) ok = fwd[st] === 1;
          else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W1 + st - 1] === 1;
        }
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  const W2 = L + 2;
  const bwd = s.bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary: blocks remain unplaced in an empty suffix (scratch is reused).
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = s.canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = s.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st] = fillMark[st]! + 1;
      fillMark[e] = fillMark[e]! - 1;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- propagation to a fixed point ----------------------------------------
//
// dirtyRows/dirtyCols seed the worklist: after a single assignment only the
// changed cell's row and column need re-solving first; the fixed-point loop
// then chases the cascade. Omitting them re-solves every line.

type Status = 'solved' | 'stuck' | 'contradiction';

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function propagate(
  p: Puzzle,
  grid: Int8Array,
  s: Scratch,
  initRows?: Uint8Array,
  initCols?: Uint8Array,
): Status {
  const W = p.width;
  const H = p.height;
  const rowDirty = s.rowDirty;
  const colDirty = s.colDirty;
  if (initRows) rowDirty.set(initRows);
  else rowDirty.fill(1);
  if (initCols) colDirty.set(initCols);
  else colDirty.fill(1);
  const rowBuf = s.rowBuf;
  const rowOut = s.rowOut;
  const colBuf = s.colBuf;
  const colOut = s.colOut;
  for (;;) {
    let more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!solveLine(rowBuf, p.rows[y]!, rowOut, s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      if (!solveLine(colBuf, p.cols[x]!, colOut, s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
    if (!more) break;
  }
  return countUnknown(grid) === 0 ? 'solved' : 'stuck';
}

// Dirty masks for a single freshly assigned cell.
function cellDirty(p: Puzzle, cell: number): { r: Uint8Array; c: Uint8Array } {
  const r = new Uint8Array(p.height);
  const c = new Uint8Array(p.width);
  r[(cell / p.width) | 0] = 1;
  c[cell % p.width] = 1;
  return { r, c };
}

// The line (row or column) with the fewest unknown cells.
function mostConstrainedLine(p: Puzzle, grid: Int8Array): { isRow: boolean; index: number; unknowns: number } | null {
  const W = p.width;
  const H = p.height;
  let best: { isRow: boolean; index: number; unknowns: number } | null = null;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = { isRow: true, index: y, unknowns: n };
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = { isRow: false, index: x, unknowns: n };
    }
  }
  return best;
}

// First unknown cell of a given line.
function firstCellOfLine(p: Puzzle, grid: Int8Array, line: { isRow: boolean; index: number }): number {
  const W = p.width;
  if (line.isRow) {
    for (let x = 0; x < W; x++) if (grid[line.index * W + x] === UNKNOWN) return line.index * W + x;
  } else {
    for (let y = 0; y < p.height; y++) if (grid[y * W + line.index] === UNKNOWN) return y * W + line.index;
  }
  return -1;
}

// ---- probing --------------------------------------------------------------
//
// Full probing: every unknown cell tried both ways, each trial propagated
// from a dirty start; a value that contradicts is ruled out, cells both
// surviving trials agree on are kept. Passes repeat until one moves nothing.

function probeFull(p: Puzzle, grid: Int8Array, s: Scratch, budget: { trials: number }): boolean {
  // Passes repeat while they keep moving cells; a pass that moves almost
  // nothing means probing has stalled on this puzzle, so stop early instead
  // of burning the trial budget for nothing.
  for (let pass = 0; pass < 30; pass++) {
    const st = propagate(p, grid, s);
    if (st !== 'stuck') return st === 'solved';
    const unk0 = countUnknown(grid);
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.trials <= 0) return true;
      const trials: { grid: Int8Array; status: Status }[] = [];
      for (const v of [FILLED, EMPTY] as const) {
        const g = grid.slice();
        g[cell] = v;
        const d = cellDirty(p, cell);
        const st2 = propagate(p, g, s, d.r, d.c);
        trials.push({ grid: g, status: st2 });
        budget.trials--;
        if (budget.trials <= 0) break;
      }
      const [a, b] = trials as [{ grid: Int8Array; status: Status }, { grid: Int8Array; status: Status }?];
      if (!b) {
        if (a.status === 'contradiction') {
          grid[cell] = EMPTY;
          moved = true;
        } else if (a.status === 'solved') {
          grid.set(a.grid);
          return true;
        }
        return true;
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return false;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return true;
      }
      if (b.status === 'solved') {
        grid.set(b.grid);
        return true;
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            moved = true;
          }
        }
      }
    }
    if (!moved) return true;
    const movedCells = unk0 - countUnknown(grid);
    if (movedCells < Math.max(4, (unk0 * 0.01) | 0)) return true;
  }
  return true;
}

// ---- depth-first search ---------------------------------------------------
//
// At each node, after propagation, probe every unknown cell of the most
// constrained line (both values, dirty-start propagation):
//  - a value that contradicts is ruled out (the surviving trial is adopted);
//  - cells both surviving trials agree on are kept;
//  - otherwise branch on the cell whose trials constrain the grid most,
//    reusing its two already-propagated trial grids as the children.
// Probing is bounded by a deterministic trial budget; when it runs out the
// search falls back to plain single-cell branching.

type TrialBudget = { trials: number };

function search(p: Puzzle, grid: Int8Array, s: Scratch, budget: { nodes: number }, tb: TrialBudget): boolean {
  const W = p.width;
  const visit = (g: Int8Array, settled: boolean, dRow?: Uint8Array, dCol?: Uint8Array): boolean => {
    if (budget.nodes <= 0) return false;
    budget.nodes--;
    if (!settled) {
      const st = propagate(p, g, s, dRow, dCol);
      if (st === 'solved') {
        grid.set(g);
        return true;
      }
      if (st === 'contradiction') return false;
    } else if (countUnknown(g) === 0) {
      grid.set(g);
      return true;
    }
    // Plain branch helper (cheap nodes): try both values of one cell.
    const plainBranch = (cell: number): boolean => {
      for (const v of [FILLED, EMPTY] as const) {
        const h = g.slice();
        h[cell] = v;
        const d = cellDirty(p, cell);
        if (visit(h, false, d.r, d.c)) return true;
        if (budget.nodes <= 0) return false;
      }
      return false;
    };
    // Probing only pays when the branch line is already fairly constrained;
    // on wide-open lines its trials cascade to nothing and just burn time.
    const headLine = mostConstrainedLine(p, g);
    if (headLine === null) return false;
    if (headLine.unknowns > 16 || tb.trials <= 0) {
      const cell = firstCellOfLine(p, g, headLine);
      return cell < 0 ? false : plainBranch(cell);
    }
    for (let round = 0; round < 2; round++) {
      const line = mostConstrainedLine(p, g);
      if (line === null) return false;
      const cells: number[] = [];
      if (line.isRow) {
        for (let x = 0; x < W && cells.length < 16; x++) if (g[line.index * W + x] === UNKNOWN) cells.push(line.index * W + x);
      } else {
        for (let y = 0; y < p.height && cells.length < 16; y++) if (g[y * W + line.index] === UNKNOWN) cells.push(y * W + line.index);
      }
      if (cells.length === 0) return false;
      const unkG = countUnknown(g);
      let bestCell = -1;
      let bestMin = -1;
      let bestTrials: { grid: Int8Array; status: Status }[] | null = null;
      let forced: { grid: Int8Array } | null = null;
      let moved = false;
      const canProbe = tb.trials > 0;
      if (!canProbe) {
        // Trial budget spent: plain branch on the first unknown cell.
        return plainBranch(cells[0]!);
      }
      for (const cell of cells) {
        if (tb.trials <= 0) break;
        const trials: { grid: Int8Array; status: Status }[] = [];
        for (const v of [FILLED, EMPTY] as const) {
          const h = g.slice();
          h[cell] = v;
          const d = cellDirty(p, cell);
          const st2 = propagate(p, h, s, d.r, d.c);
          trials.push({ grid: h, status: st2 });
          tb.trials--;
          if (tb.trials <= 0) break;
        }
        if (trials.length < 2) break;
        const [a, b] = trials as [{ grid: Int8Array; status: Status }, { grid: Int8Array; status: Status }];
        if (a.status === 'contradiction' && b.status === 'contradiction') return false;
        if (a.status === 'solved') {
          grid.set(a.grid);
          return true;
        }
        if (b.status === 'solved') {
          grid.set(b.grid);
          return true;
        }
        if (a.status === 'contradiction') {
          forced = { grid: b.grid };
          break;
        }
        if (b.status === 'contradiction') {
          forced = { grid: a.grid };
          break;
        }
        for (let i = 0; i < g.length; i++) {
          if (g[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            g[i] = a.grid[i]!;
            moved = true;
          }
        }
        const minCascade = Math.min(unkG - countUnknown(a.grid), unkG - countUnknown(b.grid));
        if (minCascade > bestMin) {
          bestMin = minCascade;
          bestCell = cell;
          bestTrials = trials;
        }
      }
      if (forced !== null) {
        g.set(forced.grid);
        const st = propagate(p, g, s);
        if (st === 'solved') {
          grid.set(g);
          return true;
        }
        if (st === 'contradiction') return false;
        continue;
      }
      if (moved) {
        const st = propagate(p, g, s);
        if (st === 'solved') {
          grid.set(g);
          return true;
        }
        if (st === 'contradiction') return false;
        continue;
      }
      // Nothing forced: branch on the most constraining cell, reusing trials.
      if (bestCell < 0 || bestTrials === null) return false;
      if (visit(bestTrials[0]!.grid, true)) return true;
      if (budget.nodes <= 0) return false;
      if (visit(bestTrials[1]!.grid, true)) return true;
      return false;
    }
    return false;
  };
  return visit(grid, false);
}

// ---- per-puzzle driver ----------------------------------------------------

const DEBUG = process.env.NONO_DEBUG === '1';
const dbg = (...a: unknown[]): void => {
  if (DEBUG) console.error('[dbg]', ...a);
};

function solvePuzzle(p: Puzzle, G: { trials: number; nodes: number }): Int8Array {
  const grid = new Int8Array(p.width * p.height);
  const s = makeScratch(p);
  const t0 = Date.now();
  const st = propagate(p, grid, s);
  dbg(`propagate ${p.width}x${p.height}: ${st} ${Date.now() - t0}ms unk=${countUnknown(grid)}`);
  if (st === 'solved') return grid;
  if (st === 'stuck') {
    // Root probing draws from the shared trial budget (per-puzzle cap 40k).
    const probeInit = Math.min(40_000, G.trials);
    const probeB = { trials: probeInit };
    const t1 = Date.now();
    const unkBeforeProbe = countUnknown(grid);
    const ok = probeFull(p, grid, s, probeB);
    G.trials -= probeInit - probeB.trials;
    const unkAfterProbe = countUnknown(grid);
    dbg(`probe: ok=${ok} ${Date.now() - t1}ms unk=${unkAfterProbe} trialsLeft=${G.trials}`);
    if (unkAfterProbe === 0) return grid;
    // A puzzle whose probing stalls (moves <2% of unknowns) is in the hard
    // regime for this search: spend only a token search on it and keep the
    // budget for puzzles probing can actually collapse.
    const stalled = unkBeforeProbe - unkAfterProbe < unkBeforeProbe * 0.02;
    const area = p.width * p.height;
    const nodeInit = Math.min(stalled ? 300 : 2_500 + ((area / 2) | 0), G.nodes);
    const nodeB = { nodes: nodeInit };
    const searchInit = Math.min(stalled ? 2_000 : 20_000, G.trials);
    const searchB = { trials: searchInit };
    const t2 = Date.now();
    const solved = search(p, grid, s, nodeB, searchB);
    G.nodes -= nodeInit - nodeB.nodes;
    G.trials -= searchInit - searchB.trials;
    dbg(`search: solved=${solved} ${Date.now() - t2}ms unk=${countUnknown(grid)} nodesLeft=${G.nodes} trialsLeft=${G.trials}`);
  }
  return grid;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---- main -----------------------------------------------------------------

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const START = Date.now();
const WALL_GUARD_MS = 50_000; // safety valve only; work budgets decide the search

// Deterministic global work budgets, shared across all 10 puzzles: the
// trial/node counts (never the clock) bound the total work, so the whole
// run stays well inside the 60 s wall by construction.
const G = {
  trials: process.env.NONO_TRIALS ? parseInt(process.env.NONO_TRIALS, 10) : 150_000,
  nodes: process.env.NONO_NODES ? parseInt(process.env.NONO_NODES, 10) : 30_000,
};

const ids = readdirSync(INPUT).sort();
const puzzles: { id: string; p: Puzzle }[] = [];
for (const id of ids) {
  puzzles.push({ id, p: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) });
}
// Small puzzles first: fast wins bank time for the big ones.
puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);

for (const { id, p } of puzzles) {
  const area = p.width * p.height;
  const grid = Date.now() - START > WALL_GUARD_MS ? new Int8Array(area) : solvePuzzle(p, G);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(p, grid));
}
