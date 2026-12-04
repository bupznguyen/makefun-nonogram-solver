// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Three engines, chosen per instance by size and by what the cheaper ones
// leave unsolved:
//
//  1. Exact: line solving by an O(blocks x length) prefix/suffix DP,
//     iterated to a fixed point, then probing (every unknown cell tried
//     both ways with propagation; contradictions and agreements merged),
//     then depth-first search over what probing leaves open. This
//     finishes the small and mid tiers outright.
//  2. Belief propagation for the large dense tiers, where propagation
//     alone fixes almost nothing and exact search drowns: loopy BP over
//     the line constraints, each line's posterior marginals computed by
//     an exact weighted forward/backward pass over its block automaton.
//     The argmax grid is then polished by coordinate descent over whole
//     line placements, biased toward the BP beliefs.
//  3. An exact completion search over row placements: rows are chosen
//     top to bottom (bad rows may move within a Hamming budget of the
//     polished grid, BP-uncertain rows within a smaller one, the rest
//     stay fixed) while every column's automaton state set is tracked
//     exactly, so a branch dies the moment some column can no longer be
//     completed. A grid is only ever accepted after an independent check
//     of every row and column clue.
//  4. A deep finish when the completion stalls: placement domains are
//     widened (bad lines Hamming 8, all other lines Hamming 5, every
//     line free) and pruned by an arc-consistency filter (a placement
//     survives only where every column's forward/backward automaton
//     state sets, computed from the values the other lines' domains
//     still allow, support its cells), then searched by a restart DFS
//     whose domain orders are seeded shuffles. The whole phase runs a
//     second time on the transposed puzzle, where the placement lines
//     are the columns and a fresh BP(50) supplies the beliefs.
//  5. A last-resort phase (round 4) when all of the above fail: window-
//     exact ruin-and-recreate — the incumbent outside a window built
//     from its bad lines is fixed and the exact engine re-solves just
//     the window under the full clues — plus one longer BP(60) run
//     whose better basin gets the same window treatment. It runs only
//     on the failure path, so instances the earlier phases solve keep
//     byte-identical output; its budgets are ledgered per set with a
//     reserve for the instances still to come (see the phase-5 block).
//
// Every budget below is a deterministic work count (line deductions,
// search nodes, BP iterations, completion nodes), never a wall-clock
// reading, and BP is run for a fixed number of iterations, so two runs
// of this program on the same input write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Exact line deduction. Given a line's current cells and its clue, compute
// every cell's forced value into `out` (UNKNOWN when both values survive).
// Returns false when no placement of the blocks fits the known cells.
// Scratch arrays are provided by the caller (see makePuzzle).
// ---------------------------------------------------------------------------
function solveLineDP(clue, cells, n, S, out) {
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = S;
  for (let i = 0; i < n; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (cells[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = n + 1;
  const W2 = n + 2;
  // The scratch tables are shared across lines and calls: clear the regions
  // this call indexes, including the boundary entries (fwd[j][0], bwd[j][n])
  // the recurrences read but never write.
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      let ok = fwd[base + i - 1] === 1 && cells[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + n] !== 1) return false;
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = noFilled(i, n) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = n - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= n && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < n && cells[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  canEmpty.fill(0);
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < n && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Puzzle context.
// ---------------------------------------------------------------------------
function makePuzzle(W, H, rowClues, colClues) {
  const maxN = Math.max(W, H);
  let maxK = 0;
  for (const c of rowClues) if (c.length > maxK) maxK = c.length;
  for (const c of colClues) if (c.length > maxK) maxK = c.length;
  const S = {
    emptyBefore: new Int32Array(maxN + 1),
    filledBefore: new Int32Array(maxN + 1),
    fwd: new Uint8Array((maxK + 1) * (maxN + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxN + 2)),
    canEmpty: new Uint8Array(maxN),
    fillMark: new Int32Array(maxN + 1),
  };
  return {
    W, H, rowClues, colClues, S,
    lineIn: new Int8Array(maxN),
    lineOut: new Int8Array(maxN),
  };
}

// Work accounting: one unit per line deduction, the deterministic budget.
let workUsed = 0;
let workCap = 0;

// Propagate line deductions to a fixed point from the seeded dirty lines
// (null seeds = all lines). Returns 'solved' | 'stuck' | 'contradiction' |
// 'out' (work budget exhausted; grid keeps the deductions made so far).
function propagate(P, grid, seedRows, seedCols) {
  const { W, H } = P;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const stack = [];
  if (seedRows === null) {
    rowDirty.fill(1);
    colDirty.fill(1);
    for (let r = 0; r < H; r++) stack.push(r);
    for (let c = 0; c < W; c++) stack.push(H + c);
  } else {
    for (const r of seedRows) { rowDirty[r] = 1; stack.push(r); }
    for (const c of seedCols) { colDirty[c] = 1; stack.push(H + c); }
  }
  const cells = P.lineIn;
  const out = P.lineOut;
  while (stack.length > 0) {
    const code = stack.pop();
    if (code < H) {
      const r = code;
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      let unknown = 0;
      for (let c = 0; c < W; c++) {
        cells[c] = grid[r * W + c];
        if (cells[c] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++workUsed > workCap) return 'out';
      if (!solveLineDP(P.rowClues[r], cells, W, P.S, out)) return 'contradiction';
      for (let c = 0; c < W; c++) {
        if (out[c] !== cells[c]) {
          grid[r * W + c] = out[c];
          if (!colDirty[c]) { colDirty[c] = 1; stack.push(H + c); }
        }
      }
    } else {
      const c = code - H;
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      let unknown = 0;
      for (let r = 0; r < H; r++) {
        cells[r] = grid[r * W + c];
        if (cells[r] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++workUsed > workCap) return 'out';
      if (!solveLineDP(P.colClues[c], cells, H, P.S, out)) return 'contradiction';
      for (let r = 0; r < H; r++) {
        if (out[r] !== cells[r]) {
          grid[r * W + c] = out[r];
          if (!rowDirty[r]) { rowDirty[r] = 1; stack.push(r); }
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(P, grid) ? 'solved' : 'contradiction';
}

function verifyGrid(P, grid) {
  const { W, H } = P;
  const line = [];
  const check = (clue) => {
    const runs = [];
    let run = 0;
    for (const v of line) {
      if (v === FILLED) run++;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
    return true;
  };
  for (let r = 0; r < H; r++) {
    line.length = 0;
    for (let c = 0; c < W; c++) line.push(grid[r * W + c]);
    if (!check(P.rowClues[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    line.length = 0;
    for (let r = 0; r < H; r++) line.push(grid[r * W + c]);
    if (!check(P.colClues[c])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

// One probing trial: grid copy with `cell` set, propagated from its lines.
function trial(P, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const r = Math.floor(cell / P.W);
  const c = cell % P.W;
  const status = propagate(P, g, [r], [c]);
  return { grid: g, status };
}

// Probing to a fixed point (see the header). Same return values as propagate.
function probe(P, grid) {
  let status = propagate(P, grid, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(P, grid, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (a.status === 'out') return 'out';
      const b = trial(P, grid, cell, EMPTY);
      if (b.status === 'out') return 'out';
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(P, grid, null, null);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
      if (workUsed > workCap) return 'out';
    }
  }
  return countUnknown(grid) === 0 ? (verifyGrid(P, grid) ? 'solved' : 'contradiction') : 'stuck';
}

// The branch cell: the first unknown cell of the line with the fewest
// unknown cells (rows first, then columns).
function branchCell(P, grid) {
  const { W, H } = P;
  let best = -1;
  let bestCount = Infinity;
  for (let r = 0; r < H; r++) {
    let n = 0;
    let first = -1;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        n++;
        if (first < 0) first = r * W + c;
      }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let c = 0; c < W; c++) {
    let n = 0;
    let first = -1;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === UNKNOWN) {
        n++;
        if (first < 0) first = r * W + c;
      }
    }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

let nodesUsed = 0;
let nodeCap = 0;

function search(P, grid) {
  nodesUsed++;
  if (nodesUsed > nodeCap) return null;
  const status = probe(P, grid);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null; // contradiction, or work budget out
  const cell = branchCell(P, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    g2[cell] = v;
    const out = search(P, g2);
    if (out) return out;
    if (nodesUsed > nodeCap || workUsed > workCap) return null;
  }
  return null;
}

function solvePuzzle(W, H, rowClues, colClues, wCap, nCap) {
  const P = makePuzzle(W, H, rowClues, colClues);
  workUsed = 0;
  workCap = wCap;
  nodesUsed = 0;
  nodeCap = nCap;
  const grid = new Int8Array(W * H);
  const solved = search(P, grid);
  if (solved) return solved;
  const partial = new Int8Array(W * H);
  workCap = Infinity; // one plain propagation for the fallback grid
  propagate(P, partial, null, null);
  for (let i = 0; i < partial.length; i++) {
    if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  }
  return partial;
}
function parseClue(line) {
  const t = line.trim();
  if (t === '' || t === '0') return [];
  return t.split(/\s+/).map(Number);
}
// ---------------------------------------------------------------------------
// Coordinate descent machinery (line machines, exact best/sampled placements).
// ---------------------------------------------------------------------------
function buildMachine(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) off[j + 1] = off[j] + clue[j] + 1;
  const done = off[k];
  const S = done + 1;
  const fN = new Int32Array(S).fill(-1);
  const eN = new Int32Array(S).fill(-1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let r = 0; r <= b; r++) {
      const s = off[j] + r;
      if (r < b) fN[s] = s + 1;
      if (r === 0) eN[s] = s;
      else if (r === b) eN[s] = j + 1 < k ? off[j + 1] : done;
    }
  }
  eN[done] = done;
  const accept = new Uint8Array(S);
  accept[done] = 1;
  if (k > 0) accept[off[k - 1] + clue[k - 1]] = 1;
  return { S, fN, eN, accept };
}

const INF = 1e9;
// A Solver instance works on an oriented grid: NL lines (rows) of length LL,
// PL perpendicular lines. grid is NL*LL row-major.
class Descent {
  constructor(NL, LL, lineClues, perpClues, locked, pool) {
    this.NL = NL; this.LL = LL;
    this.lm = lineClues.map(buildMachine);
    this.pm = perpClues.map(buildMachine);
    this.grid = new Int8Array(NL * LL);
    this.locked = locked; // Int8Array NL*LL: 0 / FILLED / EMPTY
    // perpendicular tables: for each perp line p: fwd rows and bwd rows.
    this.maxS = Math.max(...this.pm.map(m => m.S), ...this.lm.map(m => m.S), 2);
    if (pool) {
      this.fwd = pool.fwd; this.bwd = pool.bwd; this.pool = pool;
    } else {
      const poolSize = Math.max(PL0(this) * (NL + 1), NL * (PL0(this) + 1)) * this.maxS;
      this.pool = { fwd: new Float64Array(poolSize), bwd: new Float64Array(poolSize) };
      this.fwd = this.pool.fwd; this.bwd = this.pool.bwd;
    }
    this.dpT = new Float64Array((LL + 1) * this.maxS);
    this.parT = new Int32Array((LL + 1) * this.maxS);
    function PL0(self) { return self.pm.length; }
    this.PL = this.pm.length;
    this.perpDist = new Float64Array(this.PL);
    this.total = 0;
  }
  // (re)build all perpendicular fwd/bwd tables from the current grid.
  buildTables() {
    const { NL, LL, PL, maxS } = this;
    for (let p = 0; p < PL; p++) {
      const m = this.pm[p], S = m.S;
      const fb = p * (NL + 1) * maxS, bb = fb;
      const F = this.fwd, B = this.bwd;
      for (let i = 0; i < (NL + 1) * S; i++) { F[fb + i] = INF; B[bb + i] = INF; }
      F[fb] = 0;
      for (let i = 0; i < NL; i++) {
        const pv = this.grid[i * LL + p], ib = fb + i * S, nb = fb + (i + 1) * S;
        for (let s = 0; s < S; s++) {
          const base = F[ib + s];
          if (base >= INF) continue;
          const f = m.fN[s], e = m.eN[s];
          if (f >= 0) { const w = base + (pv === FILLED ? 0 : 1); if (w < F[nb + f]) F[nb + f] = w; }
          if (e >= 0) { const w = base + (pv === EMPTY ? 0 : 1); if (w < F[nb + e]) F[nb + e] = w; }
        }
      }
      for (let s = 0; s < S; s++) if (m.accept[s]) B[bb + NL * S + s] = 0;
      for (let i = NL - 1; i >= 0; i--) {
        const pv = this.grid[i * LL + p], ib = bb + i * S, nb = bb + (i + 1) * S;
        for (let s = 0; s < S; s++) {
          let best = INF;
          const f = m.fN[s], e = m.eN[s];
          if (f >= 0) { const w = (pv === FILLED ? 0 : 1) + B[nb + f]; if (w < best) best = w; }
          if (e >= 0) { const w = (pv === EMPTY ? 0 : 1) + B[nb + e]; if (w < best) best = w; }
          B[ib + s] = best;
        }
      }
      let cost = INF;
      for (let s = 0; s < S; s++) if (m.accept[s] && F[fb + NL * S + s] < cost) cost = F[fb + NL * S + s];
      this.perpDist[p] = cost;
    }
    this.total = 0;
    for (let p = 0; p < PL; p++) this.total += this.perpDist[p];
    this.lineDist = new Float64Array(NL);
    for (let r = 0; r < NL; r++) {
      const d = this.lineCostOnly(this.lm[r], r);
      this.lineDist[r] = d;
      this.total += d;
    }
  }
  // min flips to satisfy line r's clue given its current grid pattern.
  lineCostOnly(m, r) {
    const { LL } = this;
    const S = m.S;
    const dp = this.dpT;
    for (let s = 0; s < S; s++) dp[s] = s === 0 ? 0 : INF;
    for (let i = 0; i < LL; i++) {
      const pv = this.grid[r * LL + i];
      const nb = (i + 1) * S, ib = i * S;
      for (let s = 0; s < S; s++) dp[nb + s] = INF;
      for (let s = 0; s < S; s++) {
        const base = dp[ib + s];
        if (base >= INF) continue;
        const f = m.fN[s], e = m.eN[s];
        if (f >= 0) { const w = base + (pv === FILLED ? 0 : 1); if (w < dp[nb + f]) dp[nb + f] = w; }
        if (e >= 0) { const w = base + (pv === EMPTY ? 0 : 1); if (w < dp[nb + e]) dp[nb + e] = w; }
      }
    }
    let cost = INF;
    for (let s = 0; s < S; s++) if (m.accept[s] && dp[LL * S + s] < cost) cost = dp[LL * S + s];
    return cost;
  }
  // One sweep: place lines 0..NL-1 optimally in order. Returns moves made.
  sweep() {
    const { NL, LL, PL, maxS } = this;
    let moves = 0, sideways = 0;
    const wF = new Float64Array(LL), wE = new Float64Array(LL);
    const cells = new Int8Array(LL);
    for (let r = 0; r < NL; r++) {
      // weights: exact post-move perp dist for each cell value.
      for (let p = 0; p < PL; p++) {
        const cur = this.grid[r * LL + p];
        const dCur = this.perpDist[p];
        // dist with cell set to v: from fwd/bwd tables (they reflect the
        // current grid: rows < r already updated this sweep via extendFwd,
        // rows > r untouched). force values from tables count flips vs the
        // CURRENT pattern; convert: keep -> distCur; flip -> min(force_v - 1, force_cur + 1).
        const m = this.pm[p], S = m.S;
        const fb = p * (NL + 1) * maxS;
        const F = this.fwd, B = this.bwd;
        const ib = fb + r * S, nb = fb + (r + 1) * S;
        let bf = INF, be = INF;
        for (let s = 0; s < S; s++) {
          const base = F[ib + s];
          if (base >= INF) continue;
          const f = m.fN[s], e = m.eN[s];
          if (f >= 0) { const w = base + (cur === FILLED ? 0 : 1) + B[nb + f]; if (w < bf) bf = w; }
          if (e >= 0) { const w = base + (cur === EMPTY ? 0 : 1) + B[nb + e]; if (w < be) be = w; }
        }
        if (cur === FILLED) { wF[p] = 0; wE[p] = Math.min(be - 1, bf + 1) - dCur; }
        else { wE[p] = 0; wF[p] = Math.min(bf - 1, be + 1) - dCur; }
      }
      if (this.bias) {
        for (let p = 0; p < PL; p++) {
          const bv = this.bias[r * LL + p];
          if (bv === FILLED) wE[p] += this.biasL;
          else if (bv === EMPTY) wF[p] += this.biasL;
        }
      }
      const w = this.bestPlacement(r, wF, wE, cells);
      if (w === null) { this.extendFwd(r); continue; }
      let differs = false;
      for (let p = 0; p < PL; p++) if (cells[p] !== this.grid[r * LL + p]) { differs = true; break; }
      const delta = w - this.lineDist[r];
      if (delta < 0 || (delta === 0 && differs && sideways < NL)) {
        if (delta === 0) sideways++;
        for (let p = 0; p < PL; p++) {
          const nv = cells[p];
          const dNew = this.perpDist[p] + (nv === FILLED ? wF[p] : wE[p]);
          this.perpDist[p] = dNew;
          this.grid[r * LL + p] = nv;
        }
        this.total += delta;
        this.lineDist[r] = 0;
        moves++;
        this.extendFwd(r);
        if (this.total === 0) break;
      } else {
        this.extendFwd(r);
      }
    }
    return moves;
  }
  // After row r's values are final, set fwd row r+1 for every perp line.
  extendFwd(r) {
    const { NL, LL, PL, maxS } = this;
    const F = this.fwd;
    for (let p = 0; p < PL; p++) {
      const m = this.pm[p], S = m.S;
      const fb = p * (NL + 1) * maxS;
      const ib = fb + r * S, nb = fb + (r + 1) * S;
      for (let s = 0; s < S; s++) F[nb + s] = INF;
      const pv = (pp) => this.grid[r * LL + pp];
      const cur = this.grid[r * LL + p];
      for (let s = 0; s < S; s++) {
        const base = F[ib + s];
        if (base >= INF) continue;
        const f = m.fN[s], e = m.eN[s];
        if (f >= 0) { const w = base + (cur === FILLED ? 0 : 1); if (w < F[nb + f]) F[nb + f] = w; }
        if (e >= 0) { const w = base + (cur === EMPTY ? 0 : 1); if (w < F[nb + e]) F[nb + e] = w; }
      }
    }
  }
  bestPlacement(r, wF, wE, outCells) {
    const { LL, maxS } = this;
    const m = this.lm[r], S = m.S;
    const dp = this.dpT, par = this.parT;
    for (let i = 0; i < (LL + 1) * S; i++) { dp[i] = INF; par[i] = -1; }
    dp[0] = 0;
    for (let i = 0; i < LL; i++) {
      const ib = i * S, nb = (i + 1) * S;
      const lk = this.locked[r * LL + i];
      for (let s = 0; s < S; s++) {
        const base = dp[ib + s];
        if (base >= INF) continue;
        const f = m.fN[s], e = m.eN[s];
        if (f >= 0 && lk !== EMPTY) { const w = base + wF[i]; if (w < dp[nb + f]) { dp[nb + f] = w; par[nb + f] = s * 2 + 1; } }
        if (e >= 0 && lk !== FILLED) { const w = base + wE[i]; if (w < dp[nb + e]) { dp[nb + e] = w; par[nb + e] = s * 2; } }
      }
    }
    let bestS = -1, bestW = INF;
    for (let s = 0; s < S; s++) if (m.accept[s] && dp[LL * S + s] < bestW) { bestW = dp[LL * S + s]; bestS = s; }
    if (bestS < 0) return null;
    let s = bestS;
    for (let i = LL; i >= 1; i--) {
      const p = par[i * S + s];
      outCells[i - 1] = p % 2 === 1 ? FILLED : EMPTY;
      s = Math.floor(p / 2);
    }
    return bestW;
  }
  transpose() {
    const { NL, LL } = this;
    const g2 = new Int8Array(NL * LL), l2 = new Int8Array(NL * LL);
    for (let r = 0; r < NL; r++) for (let c = 0; c < LL; c++) {
      g2[c * NL + r] = this.grid[r * LL + c];
      l2[c * NL + r] = this.locked[r * LL + c];
    }
    const d = new Descent(LL, NL, this.perpCluesRef, this.lineCluesRef, l2);
    d.grid.set(g2);
    return d;
  }
}
// Greedy descent polish from a complete grid: exact best placements only.
// Returns { grid, total } with the best grid seen (original orientation).
function polish(W, H, rowClues, colClues, locked, grid0, maxRounds, biasGrid, biasL) {
  let solver = new Descent(H, W, rowClues, colClues, locked);
  solver.lineCluesRef = rowClues;
  solver.perpCluesRef = colClues;
  solver.grid.set(grid0);
  if (biasGrid) { solver.bias = Int8Array.from(biasGrid); solver.biasL = biasL; }
  solver.buildTables();
  let best = solver.total;
  let bestGrid = Int8Array.from(solver.grid);
  let transposed = false;
  const snap = () => {
    if (!transposed) { bestGrid = Int8Array.from(solver.grid); return; }
    const g = new Int8Array(W * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) g[r * W + c] = solver.grid[c * H + r];
    bestGrid = g;
  };
  const flip = () => {
    const t = solver.transpose();
    t.lineCluesRef = solver.perpCluesRef;
    t.perpCluesRef = solver.lineCluesRef;
    if (solver.bias) {
      const b2 = new Int8Array(W * H);
      for (let r = 0; r < solver.NL; r++) for (let c = 0; c < solver.LL; c++) b2[c * solver.NL + r] = solver.bias[r * solver.LL + c];
      t.bias = b2;
      t.biasL = solver.biasL;
    }
    t.buildTables();
    solver = t;
    transposed = !transposed;
  };
  for (let round = 0; round < maxRounds && best > 0; round++) {
    const before = best;
    solver.sweep();
    if (solver.total < best) { best = solver.total; snap(); if (best === 0) break; }
    flip();
    solver.sweep();
    if (solver.total < best) { best = solver.total; snap(); if (best === 0) break; }
    flip();
    if (best === before) break;
  }
  return { grid: bestGrid, total: best };
}


// ---------------------------------------------------------------------------
// Belief propagation over the line constraints. For one line, the exact
// posterior marginal of every cell over all placements of its clue, with
// per-cell log-odds weights, by a log-space forward/backward pass over the
// block automaton. Locked cells forbid the other value outright.
// ---------------------------------------------------------------------------
const NEG = -1e100;
function logaddexp(a, b) { if (a < b) { const t = a; a = b; b = t; } return a + Math.log1p(Math.exp(b - a)); }
function lineMarginals(clue, lo, lockedLine, n) {
  const m = buildMachine(clue);
  const S = m.S;
  const F = new Float64Array((n + 1) * S).fill(NEG);
  const B = new Float64Array((n + 1) * S).fill(NEG);
  F[0] = 0;
  for (let i = 0; i < n; i++) {
    const lk = lockedLine[i];
    const wf = lk === EMPTY ? NEG : lo[i];
    const we = lk === FILLED ? NEG : 0;
    for (let s = 0; s < S; s++) {
      const base = F[i * S + s];
      if (base === NEG) continue;
      const f = m.fN[s], e = m.eN[s];
      if (f >= 0 && wf !== NEG) F[(i + 1) * S + f] = logaddexp(F[(i + 1) * S + f], base + wf);
      if (e >= 0 && we !== NEG) F[(i + 1) * S + e] = logaddexp(F[(i + 1) * S + e], base + we);
    }
  }
  let logZ = NEG;
  for (let s = 0; s < S; s++) if (m.accept[s]) logZ = logaddexp(logZ, F[n * S + s]);
  if (logZ === NEG) return null; // no placement fits: contradiction
  for (let s = 0; s < S; s++) if (m.accept[s]) B[n * S + s] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const lk = lockedLine[i];
    const wf = lk === EMPTY ? NEG : lo[i];
    const we = lk === FILLED ? NEG : 0;
    for (let s = 0; s < S; s++) {
      const f = m.fN[s], e = m.eN[s];
      let best = NEG;
      if (f >= 0 && wf !== NEG && B[(i + 1) * S + f] !== NEG) best = logaddexp(best, wf + B[(i + 1) * S + f]);
      if (e >= 0 && we !== NEG && B[(i + 1) * S + e] !== NEG) best = logaddexp(best, we + B[(i + 1) * S + e]);
      B[i * S + s] = best;
    }
  }
  const post = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const lk = lockedLine[i];
    if (lk === FILLED) { post[i] = 40; continue; }
    if (lk === EMPTY) { post[i] = -40; continue; }
    let lf = NEG;
    for (let s = 0; s < S; s++) {
      const base = F[i * S + s];
      if (base === NEG) continue;
      const f = m.fN[s];
      if (f >= 0 && B[(i + 1) * S + f] !== NEG) lf = logaddexp(lf, base + lo[i] + B[(i + 1) * S + f]);
    }
    if (lf === NEG) { post[i] = -40; continue; }
    const lp = lf - logZ; // log P(filled), in [-inf, 0]
    if (lp >= 0) { post[i] = 40; continue; }
    const p = Math.exp(lp);
    post[i] = Math.log(p / (1 - p + 1e-300) + 1e-300);
    if (!isFinite(post[i])) post[i] = post[i] > 0 ? 40 : -40;
  }
  return post;
}

// Loopy BP: row and column factors exchange extrinsic log-odds messages
// (each cell has exactly two factors, so a factor's input is the other
// factor's message). Damped updates, fixed iteration count. Returns the
// belief (summed log-odds) per cell, or null on contradiction.
function runBP(W, H, rowClues, colClues, locked, iters, damp) {
  const R = new Float64Array(W * H);
  const C = new Float64Array(W * H);
  const lo = new Float64Array(Math.max(W, H));
  const lk = new Int8Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) { lo[c] = C[r * W + c]; lk[c] = locked[r * W + c]; }
      const post = lineMarginals(rowClues[r], lo, lk, W);
      if (!post) return null;
      for (let c = 0; c < W; c++) {
        const ext = post[c] - C[r * W + c];
        R[r * W + c] = damp * R[r * W + c] + (1 - damp) * Math.max(-30, Math.min(30, ext));
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) { lo[r] = R[r * W + c]; lk[r] = locked[r * W + c]; }
      const post = lineMarginals(colClues[c], lo, lk, H);
      if (!post) return null;
      for (let r = 0; r < H; r++) {
        const ext = post[r] - R[r * W + c];
        C[r * W + c] = damp * C[r * W + c] + (1 - damp) * Math.max(-30, Math.min(30, ext));
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) belief[i] = R[i] + C[i];
  return belief;
}

// Exact per-line distances of a complete grid (min flips per line to a
// valid placement, summed), via the Descent tables.
function gridTotals(W, H, rowClues, colClues, locked, grid) {
  const d = new Descent(H, W, rowClues, colClues, locked);
  d.grid.set(grid);
  d.buildTables();
  return { total: d.total, line: d.lineDist, perp: d.perpDist };
}

// ---------------------------------------------------------------------------
// Exact completion over row placements. Placements of a line within a
// Hamming budget of a reference pattern are enumerated cheapest-first,
// guided by a budget-indexed DP count table that prunes dead branches
// exactly. The search then fixes rows top to bottom; for every column it
// tracks the exact set of automaton states the chosen prefix can be in,
// and a branch dies as soon as some column's set holds no state that can
// still complete (reachability precomputed against the locked cells).
// ---------------------------------------------------------------------------
function placementsWithin2(clue, cur, lockedLine, n, hMax, cap) {
  const m = buildMachine(clue);
  const S = m.S;
  const dp = new Float64Array((n + 1) * S * (hMax + 1));
  const idx = (i, s, b) => (i * S + s) * (hMax + 1) + b;
  for (let s = 0; s < S; s++) {
    const acc = m.accept[s] ? 1 : 0;
    for (let b = 0; b <= hMax; b++) dp[idx(n, s, b)] = acc;
  }
  for (let i = n - 1; i >= 0; i--) {
    const lk = lockedLine[i];
    const cf = cur[i] === FILLED ? 0 : 1;
    const ce = cur[i] === EMPTY ? 0 : 1;
    for (let s = 0; s < S; s++) {
      const f = m.fN[s], e = m.eN[s];
      for (let b = 0; b <= hMax; b++) {
        let tot = 0;
        if (f >= 0 && lk !== EMPTY && b - cf >= 0) tot += dp[idx(i + 1, f, b - cf)];
        if (e >= 0 && lk !== FILLED && b - ce >= 0) tot += dp[idx(i + 1, e, b - ce)];
        dp[idx(i, s, b)] = Math.min(tot, 1e9);
      }
    }
  }
  const out = [];
  const cells = new Int8Array(n);
  function gen(i, s, costUsed, exactCost) {
    if (out.length >= cap) return;
    if (i === n) {
      if (m.accept[s] && costUsed === exactCost) out.push({ cells: Int8Array.from(cells), cost: costUsed });
      return;
    }
    const lk = lockedLine[i];
    const order = cur[i] === FILLED ? [1, 0] : [0, 1];
    for (const v of order) {
      const cc = v === 1 ? (cur[i] === FILLED ? 0 : 1) : (cur[i] === EMPTY ? 0 : 1);
      const ns = v === 1 ? m.fN[s] : m.eN[s];
      if (ns < 0) continue;
      if (v === 1 && lk === EMPTY) continue;
      if (v === 0 && lk === FILLED) continue;
      if (costUsed + cc > exactCost) continue;
      if (dp[idx(i + 1, ns, exactCost - costUsed - cc)] === 0) continue;
      cells[i] = v === 1 ? FILLED : EMPTY;
      gen(i + 1, ns, costUsed + cc, exactCost);
      if (out.length >= cap) return;
    }
  }
  for (let ec = 0; ec <= hMax && out.length < cap; ec++) {
    if (dp[idx(0, 0, ec)] > 0) gen(0, 0, 0, ec);
  }
  return { placements: out, countWithin: dp[idx(0, 0, hMax)] };
}

// Row modes for the completion search: 2 = bad line (may move far),
// 1 = BP-uncertain (may move a little), 0 = fixed to the polished grid.
function rowModes(W, H, totals, belief, K) {
  const unc = [];
  for (let r = 0; r < H; r++) {
    let u = 0;
    for (let c = 0; c < W; c++) u += Math.exp(-Math.abs(belief[r * W + c]));
    unc.push([u, r]);
  }
  unc.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
  const mode = new Int8Array(H);
  for (let r = 0; r < H; r++) if (totals.line[r] > 0) mode[r] = 2;
  let added = 0;
  for (const [, r] of unc) {
    if (mode[r] === 2) continue;
    if (added >= K) break;
    mode[r] = 1;
    added++;
  }
  return mode;
}

function subsetFinish(W, H, rowClues, colClues, locked, grid0, opt) {
  const { hBad, hNear, domainCap, nodeCap, budgets, rowMode } = opt;
  const P = makePuzzle(W, H, rowClues, colClues);
  const colM = colClues.map(buildMachine);
  const reach = [];
  for (let c = 0; c < W; c++) {
    const m = colM[c], S = m.S;
    const rc = new Uint8Array((H + 1) * S);
    for (let s = 0; s < S; s++) rc[H * S + s] = m.accept[s] ? 1 : 0;
    for (let j = H - 1; j >= 0; j--) {
      const lk = locked[j * W + c];
      for (let s = 0; s < S; s++) {
        let ok = 0;
        if (lk !== EMPTY && m.fN[s] >= 0 && rc[(j + 1) * S + m.fN[s]]) ok = 1;
        if (!ok && lk !== FILLED && m.eN[s] >= 0 && rc[(j + 1) * S + m.eN[s]]) ok = 1;
        rc[j * S + s] = ok;
      }
    }
    reach.push(rc);
  }
  const domains = [];
  for (let r = 0; r < H; r++) {
    const cur = new Int8Array(W), lk = new Int8Array(W);
    for (let c = 0; c < W; c++) { cur[c] = grid0[r * W + c]; lk[c] = locked[r * W + c]; }
    let placements;
    if (rowMode && rowMode[r] === 0) {
      placements = [{ cells: Int8Array.from(cur), cost: 0 }];
    } else {
      const h = rowMode && rowMode[r] === 2 ? hBad : hNear;
      placements = placementsWithin2(rowClues[r], cur, lk, W, h, domainCap).placements;
    }
    if (placements.length === 0) return { grid: null, nodes: 0 };
    domains.push(placements);
  }
  const subBuf = [], subCnt = [], stamps = [];
  for (let c = 0; c < W; c++) {
    const S = colM[c].S;
    const buf = new Int32Array((H + 1) * S);
    buf[0] = 0;
    subBuf.push(buf);
    const cnt = new Int32Array(H + 1);
    cnt[0] = 1;
    subCnt.push(cnt);
    stamps.push(new Int32Array(S));
  }
  let stampGen = 0;
  const chosen = new Array(H);
  let nodes = 0;
  function dfs(r, hamLeft) {
    nodes++;
    if (nodes > nodeCap) return null;
    if (r === H) {
      const g = new Int8Array(W * H);
      for (let rr = 0; rr < H; rr++) for (let c = 0; c < W; c++) g[rr * W + c] = chosen[rr][c];
      return verifyGrid(P, g) ? g : null;
    }
    const dom = domains[r];
    for (let di = 0; di < dom.length; di++) {
      const cand = dom[di];
      if (cand.cost > hamLeft) break;
      let ok = true;
      for (let c = 0; c < W; c++) {
        const m = colM[c], S = m.S;
        const buf = subBuf[c];
        const prevOff = r * S, nextOff = (r + 1) * S;
        const cntPrev = subCnt[c][r];
        const v = cand.cells[c];
        const trans = v === FILLED ? m.fN : m.eN;
        const stamp = stamps[c];
        stampGen++;
        let cnt = 0, any = false;
        const rc = reach[c];
        for (let t = 0; t < cntPrev; t++) {
          const ns = trans[buf[prevOff + t]];
          if (ns < 0 || stamp[ns] === stampGen) continue;
          stamp[ns] = stampGen;
          buf[nextOff + cnt++] = ns;
          if (!any && rc[(r + 1) * S + ns]) any = true;
        }
        subCnt[c][r + 1] = cnt;
        if (!any) { ok = false; break; }
      }
      if (!ok) continue;
      chosen[r] = cand.cells;
      const res = dfs(r + 1, hamLeft - cand.cost);
      if (res) return res;
      chosen[r] = undefined;
      if (nodes > nodeCap) return null;
    }
    return null;
  }
  let totalNodes = 0;
  for (const B of budgets) {
    nodes = 0;
    const grid = dfs(0, B);
    totalNodes += nodes;
    if (grid) return { grid, nodes: totalNodes };
    if (nodes > nodeCap) break;
  }
  return { grid: null, nodes: totalNodes };
}

// ---------------------------------------------------------------------------
// Deep finish: arc-consistency filtering + restart DFS over placement
// domains. Where the plain completion above stalls, this phase first
// filters every row's placement domain by column support: a placement
// survives only if, in every column, some forward automaton state can
// take its cell value into some backward-completable state, where the
// forward/backward sets are computed from the values the OTHER rows'
// current domains still allow. Filtering iterates to a fixed point (it
// is sound: a solution's placements are always supported, by the
// solution itself). The DFS then runs over the filtered domains, first
// in cost order, then under seeded shuffles of each domain (fixed
// mulberry32 seeds, so the run stays deterministic); on hard instances
// the plain order wanders for millions of nodes where a shuffle walks
// almost straight to a solution. The search is budgeted in state-
// transition steps (the inner loop's trip count), not just nodes: with
// permissive domains the per-node cost varies by orders of magnitude,
// and only the step count tracks real work. All caps are deterministic
// work counts drawn from set-level and per-instance ledgers, never
// wall-clock readings.
// ---------------------------------------------------------------------------
let deepStepsLeft = 500000000; // set-level deep-finish step ledger
let deepInstanceLeft = 0; // per-instance share, armed by bpSolve

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function filterPlacements(W, H, colClues, domainsIn) {
  const colM = colClues.map(buildMachine);
  let domains = domainsIn.map(d => d.slice());
  for (let sweep = 0; sweep < 30; sweep++) {
    const allowF = new Uint8Array(W * H), allowE = new Uint8Array(W * H);
    for (let r = 0; r < H; r++) {
      for (const p of domains[r]) {
        for (let c = 0; c < W; c++) {
          if (p.cells[c] === FILLED) allowF[r * W + c] = 1; else allowE[r * W + c] = 1;
        }
      }
    }
    const sup = new Uint8Array(W * H * 2);
    for (let c = 0; c < W; c++) {
      const m = colM[c], Sc = m.S;
      const F = new Uint8Array((H + 1) * Sc);
      const B = new Uint8Array((H + 1) * Sc);
      F[0] = 1;
      for (let r = 0; r < H; r++) {
        const aF = allowF[r * W + c] === 1, aE = allowE[r * W + c] === 1;
        for (let s = 0; s < Sc; s++) {
          if (!F[r * Sc + s]) continue;
          if (aF && m.fN[s] >= 0) F[(r + 1) * Sc + m.fN[s]] = 1;
          if (aE && m.eN[s] >= 0) F[(r + 1) * Sc + m.eN[s]] = 1;
        }
      }
      for (let s = 0; s < Sc; s++) if (m.accept[s]) B[H * Sc + s] = 1;
      for (let r = H - 1; r >= 0; r--) {
        const aF = allowF[r * W + c] === 1, aE = allowE[r * W + c] === 1;
        for (let s = 0; s < Sc; s++) {
          let ok = 0;
          if (aF && m.fN[s] >= 0 && B[(r + 1) * Sc + m.fN[s]]) ok = 1;
          if (!ok && aE && m.eN[s] >= 0 && B[(r + 1) * Sc + m.eN[s]]) ok = 1;
          B[r * Sc + s] = ok;
        }
      }
      for (let r = 0; r < H; r++) {
        let supF = 0, supE = 0;
        for (let s = 0; s < Sc; s++) {
          if (!F[r * Sc + s]) continue;
          if (!supF && m.fN[s] >= 0 && B[(r + 1) * Sc + m.fN[s]]) supF = 1;
          if (!supE && m.eN[s] >= 0 && B[(r + 1) * Sc + m.eN[s]]) supE = 1;
          if (supF && supE) break;
        }
        sup[(r * W + c) * 2 + 1] = supF;
        sup[(r * W + c) * 2 + 0] = supE;
      }
    }
    let removed = 0;
    for (let r = 0; r < H; r++) {
      const before = domains[r].length;
      domains[r] = domains[r].filter(p => {
        for (let c = 0; c < W; c++) {
          if (!sup[(r * W + c) * 2 + (p.cells[c] === FILLED ? 1 : 0)]) return false;
        }
        return true;
      });
      removed += before - domains[r].length;
      if (domains[r].length === 0) return null;
    }
    if (removed === 0) break;
  }
  return domains;
}

// DFS over prebuilt placement domains with exact column state sets (the
// subsetFinish pruning, without the Hamming budget: the filtered domains
// are the search space, and shuffled orders must not be cut by a cost
// break). Work is counted in steps: one step per state transition the
// inner loop examines. Returns { grid, nodes, steps }; grid is verified
// by the caller.
function dfsDomains(W, H, rowClues, colClues, locked, domains, nodeCap, stepCap) {
  const P = makePuzzle(W, H, rowClues, colClues);
  const colM = colClues.map(buildMachine);
  const reach = [];
  for (let c = 0; c < W; c++) {
    const m = colM[c], Sc = m.S;
    const rc = new Uint8Array((H + 1) * Sc);
    for (let s = 0; s < Sc; s++) rc[H * Sc + s] = m.accept[s] ? 1 : 0;
    for (let j = H - 1; j >= 0; j--) {
      const lk = locked[j * W + c];
      for (let s = 0; s < Sc; s++) {
        let ok = 0;
        if (lk !== EMPTY && m.fN[s] >= 0 && rc[(j + 1) * Sc + m.fN[s]]) ok = 1;
        if (!ok && lk !== FILLED && m.eN[s] >= 0 && rc[(j + 1) * Sc + m.eN[s]]) ok = 1;
        rc[j * Sc + s] = ok;
      }
    }
    reach.push(rc);
  }
  const subBuf = [], subCnt = [], stamps = [];
  for (let c = 0; c < W; c++) {
    const Sc = colM[c].S;
    const buf = new Int32Array((H + 1) * Sc);
    buf[0] = 0;
    subBuf.push(buf);
    const cnt = new Int32Array(H + 1);
    cnt[0] = 1;
    subCnt.push(cnt);
    stamps.push(new Int32Array(Sc));
  }
  let stampGen = 0;
  const chosen = new Array(H);
  let nodes = 0;
  let steps = 0;
  let aborted = false;
  function dfs(r) {
    nodes++;
    if (nodes > nodeCap) return null;
    if (r === H) {
      const g = new Int8Array(W * H);
      for (let rr = 0; rr < H; rr++) for (let c = 0; c < W; c++) g[rr * W + c] = chosen[rr][c];
      return verifyGrid(P, g) ? g : null;
    }
    const dom = domains[r];
    for (let di = 0; di < dom.length; di++) {
      const cand = dom[di];
      let ok = true;
      for (let c = 0; c < W; c++) {
        const m = colM[c], Sc = m.S;
        const buf = subBuf[c];
        const prevOff = r * Sc, nextOff = (r + 1) * Sc;
        const cntPrev = subCnt[c][r];
        steps += cntPrev;
        if (steps > stepCap) { aborted = true; return null; }
        const v = cand.cells[c];
        const trans = v === FILLED ? m.fN : m.eN;
        const stamp = stamps[c];
        stampGen++;
        let cnt = 0, any = false;
        const rc = reach[c];
        for (let t = 0; t < cntPrev; t++) {
          const ns = trans[buf[prevOff + t]];
          if (ns < 0 || stamp[ns] === stampGen) continue;
          stamp[ns] = stampGen;
          buf[nextOff + cnt++] = ns;
          if (!any && rc[(r + 1) * Sc + ns]) any = true;
        }
        subCnt[c][r + 1] = cnt;
        if (!any) { ok = false; break; }
      }
      if (!ok) continue;
      chosen[r] = cand.cells;
      const res = dfs(r + 1);
      if (res) return res;
      chosen[r] = undefined;
      if (aborted || nodes > nodeCap) return null;
    }
    return null;
  }
  const grid = dfs(0);
  return { grid, nodes, steps };
}

// One orientation of the deep finish around a polished grid: domains are
// the bad lines' placements within Hamming 8 and every other line's
// within Hamming 5 (all lines free), filtered, then searched in cost
// order and under seeded shuffles. Node caps come from the set ledger.
function deepFinishOrientation(W, H, rowClues, colClues, locked, belief, grid0, totals) {
  const mode = rowModes(W, H, totals, belief, 100000);
  const domains = [];
  let totalDom = 0;
  for (let r = 0; r < H; r++) {
    const cur = new Int8Array(W), lk = new Int8Array(W);
    for (let c = 0; c < W; c++) { cur[c] = grid0[r * W + c]; lk[c] = locked[r * W + c]; }
    if (mode[r] === 0) {
      domains.push([{ cells: Int8Array.from(cur), cost: 0 }]);
      totalDom += 1;
    } else {
      const pl = placementsWithin2(rowClues[r], cur, lk, W, mode[r] === 2 ? 8 : 5, 100000).placements;
      if (pl.length === 0) return null;
      domains.push(pl);
      totalDom += pl.length;
    }
  }
  if (totalDom > 2000000) return null; // keep the filter's cost bounded
  const filtered = filterPlacements(W, H, colClues, domains);
  if (!filtered) return null;
  for (let attempt = 0; attempt < 6; attempt++) {
    const budget = Math.min(deepStepsLeft, deepInstanceLeft);
    if (budget < 1000000) return null;
    let doms = filtered;
    if (attempt > 0) {
      const rnd = mulberry32((attempt * 2654435761) % 2147483647);
      doms = filtered.map(d => {
        const arr = d.slice();
        for (let k = arr.length - 1; k > 0; k--) {
          const t = Math.floor(rnd() * (k + 1));
          const tmp = arr[k]; arr[k] = arr[t]; arr[t] = tmp;
        }
        return arr;
      });
    }
    const res = dfsDomains(W, H, rowClues, colClues, locked, doms, 500000, Math.min(130000000, budget));
    deepStepsLeft -= res.steps;
    deepInstanceLeft -= res.steps;
    if (res.grid) return res.grid;
  }
  return null;
}

function transposeGrid(g, W, H) {
  const t = new Int8Array(W * H);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) t[c * H + r] = g[r * W + c];
  return t;
}

// ---------------------------------------------------------------------------
// Per-instance strategy (see header). Returns a complete grid; it is a
// solution whenever any phase found one (callers verify before trusting).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Phase 5 (round 4): basin diversity + window-exact ruin-and-recreate.
//
// Round-4 failure analysis (see the fight log) split the instances the
// phases above cannot solve into two classes:
//   * localized defects — the polished grid is wrong in a compact set of
//     lines (totals 2..36, defects clustered in a few bad rows/columns),
//     yet every completion above fails: the subset completion's radii
//     exclude the repair, and the deep finish's Hamming balls are either
//     arc-inconsistent around the incumbent (filtered empty — no local
//     repair exists) or so fat that its DFS drowns (130M steps in a few
//     hundred nodes at radii 12/8).
//   * far basins — BP(30) converges to a grid 50..130 line-errors from
//     any solution; no completion around it can help.
// Phase 5 attacks both, and runs ONLY on the failure path of bpSolve, so
// every instance the earlier phases solve keeps its byte-identical
// output. For the localized class it uses window-exact ruin-and-
// recreate: fix the incumbent outside a window built from its bad lines
// (bad columns/rows +- margin, their box, and their union — the cross),
// leave the window unknown, and let the exact engine (propagation +
// probing + DFS) re-solve just the window under the full line clues.
// That repairs defects whose fix is diffuse across many lines but
// spatially compact — exactly the shape placement search cannot reach.
// For the far class it first tries one longer BP run (60 iterations):
// measured on the round-4 failures, BP(60) lands in genuinely better
// basins (totals 84 -> 18, 78 -> 22, 44 -> 8), and windows then run on
// whichever incumbent is at hand. (Seeded-noise BP restarts, transposed
// noise BP, consensus beliefs and belief perturbation were also tried;
// they produced no additional solves and are not shipped.)
//
// Round 5 adds three more failure-path stages, all measured offline on
// the round-4 failures before shipping:
//   * BP(120) variants (damping 0.2 first, 0.4 as a rescue when 0.2
//     regresses): 120 iterations land in closer basins than BP(60) on
//     the far class (totals 116 -> 14, 40 -> 0, 24 -> 10, 8 -> 4), and
//     the polish of a BP(120) field can itself be the solution.
//   * a subsetFinish attempt on near-band candidates (total <= 24):
//     one BP(120) incumbent at total 4 is closed by the placement-
//     subset DFS in ~16k nodes although every window contradicts at
//     its root around it.
//   * a "hero" window tier: one attempt per set at a 560k-work cap on
//     the best candidate, gated to the last two instances and totals
//     <= 24. Both measured hero solves cost ~500k work (cols+-2 at
//     507k, cross+-4 at 498k) — beyond the tier-1 and grind caps, which
//     is why those tiers never landed them. When the hero is poised
//     for a candidate the grind tier is skipped: its 380k cap only
//     re-runs the hero's shapes at insufficient depth.
//
// CPU discipline: the phases above already spend ~40 s of CPU on the
// hardest sets against a 60 s set wall, so phase 5 is budgeted tightly
// by the ledgers below — an 850k-work set ledger for window search (~25k
// work/s on this class of hardware), per-instance and per-attempt caps,
// a separate two-per-set "grind" allowance for the expensive margin-4
// windows (only for incumbents whose defect is already small), and at
// most two BP(60) variants per set. Outputs are written per instance
// in order, so phase 5 also reserves 100k of window work for every
// instance still to come: an early hard instance can never starve the
// tail of the set (or eat the wall and truncate it). A hopeless
// instance therefore degrades gracefully instead of costing the set.
// ---------------------------------------------------------------------------
let p5WinWorkLeft = 850000; // set-level window-search work ledger
let p5GrindLeft = 2; // set-level margin-4 window allowances
let p5VariantLeft = 2; // set-level BP(60) variant allowances
let p5DeepLeft = 3; // set-level BP(120) variant runs (round 5)
let p5SubsetLeft = 120000; // set-level subsetFinish nodes for phase 5 (round 5)
let p5HeroLeft = 1; // set-level hero window allowance (round 5)
let p5InstancesLeft = 0; // instances after the current one (set by I/O)

// Argmax + biased polish + true totals for one belief field.
function p5Candidate(W, H, rowClues, colClues, locked, belief) {
  const bp = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) bp[i] = belief[i] >= 0 ? FILLED : EMPTY;
  const p = polish(W, H, rowClues, colClues, locked, bp, 6, bp, 0.5);
  return { grid: p.grid, totals: gridTotals(W, H, rowClues, colClues, locked, p.grid), belief };
}

// Subset-completion attempt around one phase-5 candidate (round 5):
// the same placement-subset DFS bpSolve runs on its own incumbent,
// here gated to near-band candidates (total <= 24) and debited against
// a small set ledger. Returns a verified grid or null.
function p5Subset(P, W, H, rowClues, colClues, locked, cand) {
  if (!cand || !cand.belief || cand.totals.total === 0 || cand.totals.total > 24) return null;
  if (p5SubsetLeft < 25000) return null;
  const mode = rowModes(W, H, cand.totals, cand.belief, H);
  const fin = subsetFinish(W, H, rowClues, colClues, locked, cand.grid, {
    hBad: 8, hNear: 3, domainCap: 2500, nodeCap: Math.min(25000, p5SubsetLeft), budgets: [36, 60], rowMode: mode,
  });
  p5SubsetLeft -= fin.nodes;
  if (p5SubsetLeft < 0) p5SubsetLeft = 0;
  return fin.grid && verifyGrid(P, fin.grid) ? fin.grid : null;
}

// Window-exact attempts around one incumbent, smallest windows first,
// duplicates once. `budget` caps the window work spent in this call and
// every attempt is capped at `attemptCap` work; the set ledger is
// debited by what is actually spent. Returns { grid, spent }.
function p5Windows(P, W, H, grid0, totals, margins, attemptCap, budget) {
  const badR = [], badC = [];
  for (let r = 0; r < H; r++) if (totals.line[r] > 0) badR.push(r);
  for (let c = 0; c < W; c++) if (totals.perp[c] > 0) badC.push(c);
  if (badR.length + badC.length === 0) return { grid: null, spent: 0 };
  const wins = [];
  const seen = new Set();
  for (const m of margins) {
    const defs = [
      (r, c) => badC.some((bc) => Math.abs(c - bc) <= m),
      (r, c) => badR.some((br) => Math.abs(r - br) <= m),
      (r, c) => badR.some((br) => Math.abs(r - br) <= m) && badC.some((bc) => Math.abs(c - bc) <= m),
      (r, c) => badR.some((br) => Math.abs(r - br) <= m) || badC.some((bc) => Math.abs(c - bc) <= m),
    ];
    for (const def of defs) {
      const mask = new Uint8Array(W * H);
      let cells = 0;
      for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (def(r, c)) { mask[r * W + c] = 1; cells++; }
      if (cells === 0 || cells > 4200 || cells > (W * H * 19) / 20) continue;
      let h = cells;
      for (let i = 0; i < W * H; i += 7) h = (h * 31 + mask[i]) | 0;
      const key = cells + ':' + h;
      if (seen.has(key)) continue;
      seen.add(key);
      wins.push({ mask, cells });
    }
  }
  wins.sort((a, b) => a.cells - b.cells);
  let spent = 0;
  for (const w of wins) {
    const cap = Math.min(attemptCap, budget - spent, p5WinWorkLeft);
    if (cap <= 0) break;
    const g = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) g[i] = w.mask[i] ? UNKNOWN : grid0[i];
    workUsed = 0; workCap = cap;
    nodesUsed = 0; nodeCap = 2000;
    const out = search(P, g);
    spent += workUsed;
    p5WinWorkLeft -= workUsed;
    if (p5WinWorkLeft < 0) p5WinWorkLeft = 0;
    if (out && verifyGrid(P, out)) return { grid: out, spent };
  }
  return { grid: null, spent };
}

function phase5(P, W, H, rowClues, colClues, locked, grid, totals, belief) {
  if (W * H < 900) return null;
  // Window work this instance may spend without touching the reserve
  // held back for the instances still to come.
  const avail = () => Math.max(0, p5WinWorkLeft - 100000 * p5InstancesLeft);
  // The hero window tier is poised for a candidate when the set still
  // has its one hero allowance, at most one instance follows this one,
  // and the candidate is in the near band the hero was measured on.
  const heroPoised = (cand) => p5HeroLeft > 0 && p5InstancesLeft <= 1 && cand.totals.total <= 24;
  // Tier 1: every window shape at a modest per-attempt cap — most
  // failures contradict within a few thousand work units, and the cheap
  // wins (up to ~160k work) land here. Then (round 5) a subset-completion
  // attempt on near-band candidates. Tier 2 ("grind"): the margin-4
  // windows at a large cap, at most two per set, and only around an
  // incumbent whose defect is already small (total <= 40) — on far
  // incumbents those windows never solved anything and only grind; it
  // is skipped when the hero is poised, since the hero re-runs those
  // shapes at a deeper cap on the best candidate.
  const attempt = (cand, tier1Budget) => {
    if (!cand) return null;
    if (cand.totals.total === 0) return cand.grid;
    const t1 = p5Windows(P, W, H, cand.grid, cand.totals, cand.totals.total <= 64 ? [0, 2, 4] : [0, 2], 160000, Math.min(tier1Budget, avail()));
    if (t1.grid) return t1.grid;
    const sub = p5Subset(P, W, H, rowClues, colClues, locked, cand);
    if (sub) return sub;
    if (cand.totals.total <= 40 && p5GrindLeft > 0 && avail() > 0 && !heroPoised(cand)) {
      p5GrindLeft--;
      const t2 = p5Windows(P, W, H, cand.grid, cand.totals, [4], 380000, Math.min(380000, avail()));
      if (t2.grid) return t2.grid;
    }
    return null;
  };
  let best = { grid, totals, belief };
  let out = attempt(best, 260000);
  if (out) return out;
  // One longer-BP variant for basin-class failures, at most twice a set.
  if (p5VariantLeft > 0 && totals.total >= 16 && totals.total <= 90) {
    p5VariantLeft--;
    const belief60 = runBP(W, H, rowClues, colClues, locked, 60, 0.4);
    if (belief60) {
      const cand60 = p5Candidate(W, H, rowClues, colClues, locked, belief60);
      out = attempt(cand60, 200000);
      if (out) return out;
      if (cand60.totals.total < best.totals.total) best = cand60;
    }
  }
  // BP(120) stage (round 5), big tier only: damping 0.2 first; damping
  // 0.4 only as a rescue when 0.2 lands worse than the best incumbent
  // already at hand. At most p5DeepLeft runs per set across instances.
  if (W * H > 2600) {
    const bestBefore = best.totals.total;
    for (const damp of [0.2, 0.4]) {
      if (p5DeepLeft <= 0) break;
      p5DeepLeft--;
      const belief120 = runBP(W, H, rowClues, colClues, locked, 120, damp);
      if (!belief120) continue;
      const cand = p5Candidate(W, H, rowClues, colClues, locked, belief120);
      if (cand.totals.total === 0) return cand.grid;
      const winBefore = p5WinWorkLeft;
      const grindBefore = p5GrindLeft;
      out = attempt(cand, 200000);
      if (out) return out;
      // A failed BP(120) attempt must not starve later instances: the
      // shared window ledger and grind allowance are restored to what
      // the round-4 stages left, so this stage's exploration is free
      // to the rest of the set (its subset spend keeps its own ledger
      // and the BP run itself is bounded by p5DeepLeft). Otherwise an
      // early failure could eat the window budget a later instance's
      // tier-1 solve depends on — the starvation the reserve rule in
      // the header exists to prevent.
      p5WinWorkLeft = winBefore;
      p5GrindLeft = grindBefore;
      if (cand.totals.total < best.totals.total) best = cand;
      if (damp === 0.2 && cand.totals.total <= bestBefore) break;
    }
  }
  // Hero tier (round 5): one deep window attempt per set on the best
  // candidate, funded by a one-time ledger top-up so it never competes
  // with the tier-1/grind accounting; gated to the last two instances
  // so a failed hero can endanger at most the final instance's own
  // (already failing) phases.
  if (p5HeroLeft > 0 && p5InstancesLeft <= 1 && best.totals.total > 0 && best.totals.total <= 24) {
    p5HeroLeft--;
    p5WinWorkLeft += 560000;
    const hz = p5Windows(P, W, H, best.grid, best.totals, [0, 2, 4], 560000, 560000);
    if (hz.grid) return hz.grid;
  }
  return null;
}

let finishNodesLeft = 80000; // deterministic set-level completion ledger
let exactWorkLeft = 400000; // deterministic set-level exact-search ledger

// The BP pipeline: beliefs -> biased polish -> exact completion.
// Returns { grid, solved } (grid is the polished grid when unsolved).
function bpSolve(W, H, rowClues, colClues, locked, iters, plan) {
  const P = makePuzzle(W, H, rowClues, colClues);
  const belief = runBP(W, H, rowClues, colClues, locked, iters, 0.4);
  if (!belief) return null;
  const bp = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) bp[i] = belief[i] >= 0 ? FILLED : EMPTY;
  if (verifyGrid(P, bp)) return { grid: bp, solved: true };
  const p = polish(W, H, rowClues, colClues, locked, bp, 6, bp, 0.5);
  const totals = gridTotals(W, H, rowClues, colClues, locked, p.grid);
  if (totals.total === 0 && verifyGrid(P, p.grid)) return { grid: p.grid, solved: true };
  for (const [K, planned] of plan) {
    const cap = Math.min(planned, finishNodesLeft);
    if (cap <= 0) break;
    const mode = rowModes(W, H, totals, belief, K);
    const fin = subsetFinish(W, H, rowClues, colClues, locked, p.grid, {
      hBad: 8, hNear: 3, domainCap: 2500, nodeCap: cap, budgets: [36, 60], rowMode: mode,
    });
    finishNodesLeft -= fin.nodes;
    if (fin.grid && verifyGrid(P, fin.grid)) return { grid: fin.grid, solved: true };
  }
  // Deep finish (see the section above): filtered wider domains, restart
  // DFS, in this orientation and — with its own BP(50) beliefs — in the
  // transposed one, where the placement lines are the columns. The
  // per-instance step share is armed here so one hopeless instance cannot
  // starve the rest of the set.
  deepInstanceLeft = 260000000;
  const deep = deepFinishOrientation(W, H, rowClues, colClues, locked, belief, p.grid, totals);
  if (deep && verifyGrid(P, deep)) return { grid: deep, solved: true };
  if (deepStepsLeft >= 60000000 && deepInstanceLeft >= 60000000) {
    const PT = makePuzzle(H, W, colClues, rowClues);
    const lockedT = transposeGrid(locked, W, H);
    const beliefT = runBP(H, W, colClues, rowClues, lockedT, 50, 0.4);
    if (beliefT) {
      const bpT = new Int8Array(W * H);
      for (let i = 0; i < W * H; i++) bpT[i] = beliefT[i] >= 0 ? FILLED : EMPTY;
      if (verifyGrid(PT, bpT)) return { grid: transposeGrid(bpT, H, W), solved: true };
      const pT = polish(H, W, colClues, rowClues, lockedT, bpT, 6, bpT, 0.5);
      const totalsT = gridTotals(H, W, colClues, rowClues, lockedT, pT.grid);
      if (totalsT.total === 0 && verifyGrid(PT, pT.grid)) return { grid: transposeGrid(pT.grid, H, W), solved: true };
      const deepT = deepFinishOrientation(H, W, colClues, rowClues, lockedT, beliefT, pT.grid, totalsT);
      if (deepT && verifyGrid(PT, deepT)) return { grid: transposeGrid(deepT, H, W), solved: true };
    }
  }
  // Phase 5 (round 4): only reached when every phase above failed, so
  // solved instances keep byte-identical outputs. See the phase-5 block.
  const p5 = phase5(P, W, H, rowClues, colClues, locked, p.grid, totals, belief);
  if (p5 && verifyGrid(P, p5)) return { grid: p5, solved: true };
  return { grid: p.grid, solved: false };
}

function solveInstance(W, H, rowClues, colClues) {
  const area = W * H;
  const P = makePuzzle(W, H, rowClues, colClues);
  // Root propagation on an unbounded work budget: proves the locked cells
  // every later phase must respect, and solves easy instances outright.
  workUsed = 0;
  workCap = Infinity;
  nodesUsed = 0;
  nodeCap = Infinity;
  const fixed = new Int8Array(W * H);
  const st = propagate(P, fixed, null, null);
  if (st === 'solved') return fixed;
  const locked = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) locked[i] = fixed[i] === UNKNOWN ? 0 : fixed[i];

  if (area <= 2600) {
    // Exact search first (its caps are far below what a thrashing search
    // would burn), then the BP pipeline for whatever it cannot finish.
    const wCap = Math.min(exactWorkLeft, 40000 + area * 60);
    const g = solvePuzzle(W, H, rowClues, colClues, wCap, 20000);
    exactWorkLeft -= workUsed;
    if (exactWorkLeft < 0) exactWorkLeft = 0;
    if (verifyGrid(P, g)) return g;
    const b = bpSolve(W, H, rowClues, colClues, locked, 24, [[14, 6000], [100000, 10000]]);
    if (b && b.solved) return b.grid;
    return b ? b.grid : g;
  }

  // Large dense tiers: the BP pipeline first, then a small exact ticket,
  // then fall back to the best grid seen.
  const b = bpSolve(W, H, rowClues, colClues, locked, 30, [[14, 9000], [28, 9000], [100000, 14000]]);
  if (b && b.solved) return b.grid;
  const g = solvePuzzle(W, H, rowClues, colClues, 12000, 150);
  if (verifyGrid(P, g)) return g;
  return b ? b.grid : g;
}

// ---------------------------------------------------------------------------
// I/O: read every instance under the input dir, write solution.txt per id.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const p5Ids = readdirSync(I).sort();
p5InstancesLeft = p5Ids.length;
for (const id of p5Ids) {
  p5InstancesLeft--;
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const lines = text.split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const rowClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  const grid = solveInstance(W, H, rowClues, colClues);
  const out = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) line += grid[r * W + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
