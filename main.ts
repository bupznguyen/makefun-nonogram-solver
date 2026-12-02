// Nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Hybrid of the two engines that testing on the kit's practice set and on
// fresh sets from the kit's own generator showed to be complementary:
//
//  1. Exact: line solving by an O(blocks x length) prefix/suffix DP,
//     iterated to a fixed point, then probing (every unknown cell tried
//     both ways with propagation; contradictions and agreements are
//     merged), then depth-first search over what probing leaves open.
//     This finishes the small and mid tiers outright.
//  2. Annealing for the large dense tiers, where propagation alone fixes
//     almost nothing and exact search drowns: heat-bath sampling over
//     whole-line placements, each sampled from its exact conditional
//     distribution given the other lines (weights are exact per-cell
//     perpendicular distance deltas), with a deterministic seeded PRNG,
//     a cool-down plus one reheat phase, and a greedy descent polish.
//     A grid is only ever accepted after an independent check of every
//     row and column clue.
//
// Every budget below is a deterministic work count (line deductions,
// search nodes, annealing sweeps), never a wall-clock reading, and the
// PRNG is seeded from the puzzle itself, so two runs of this program on
// the same input write byte-identical output.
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
const INF_G = 1e9;
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Annealer extends Descent {
  // Sample a placement of line r with weights wF/wE at temperature T.
  samplePlacement(r, wF, wE, T, rng, outCells) {
    const { LL } = this;
    const m = this.lm[r], S = m.S;
    const dp = this.dpT, par = this.parT;
    // per-cell shifted weights (shift by min of the two: distribution invariant)
    for (let i = 0; i < (LL + 1) * S; i++) dp[i] = 0;
    dp[0] = 1;
    const shift = new Float64Array(LL);
    for (let i = 0; i < LL; i++) shift[i] = Math.min(wF[i], wE[i]);
    for (let i = 0; i < LL; i++) {
      const ib = i * S, nb = (i + 1) * S;
      const lk = this.locked[r * LL + i];
      const eF = Math.exp(-(wF[i] - shift[i]) / T);
      const eE = Math.exp(-(wE[i] - shift[i]) / T);
      let mx = 0;
      for (let s = 0; s < S; s++) {
        const base = dp[ib + s];
        if (base === 0) continue;
        const f = m.fN[s], e = m.eN[s];
        if (f >= 0 && lk !== EMPTY) { dp[nb + f] += base * eF; if (dp[nb + f] > mx) mx = dp[nb + f]; }
        if (e >= 0 && lk !== FILLED) { dp[nb + e] += base * eE; if (dp[nb + e] > mx) mx = dp[nb + e]; }
      }
      if (mx > 0) for (let s = 0; s < S; s++) dp[nb + s] /= mx;
    }
    // choose end state
    let tot = 0;
    for (let s = 0; s < S; s++) if (m.accept[s]) tot += dp[LL * S + s];
    let x = rng() * tot, s = -1;
    for (let q = 0; q < S; q++) {
      if (!m.accept[q]) continue;
      x -= dp[LL * S + q];
      if (x <= 0) { s = q; break; }
    }
    if (s < 0) { // numerical fallback: argmax accept state
      let bw = -1;
      for (let q = 0; q < S; q++) if (m.accept[q] && dp[LL * S + q] > bw) { bw = dp[LL * S + q]; s = q; }
    }
    // backward sampling
    for (let i = LL; i >= 1; i--) {
      const ib = (i - 1) * S;
      const lk = this.locked[r * LL + i - 1];
      const eF = Math.exp(-(wF[i - 1] - shift[i - 1]) / T);
      const eE = Math.exp(-(wE[i - 1] - shift[i - 1]) / T);
      let sum = 0;
      for (let ps = 0; ps < S; ps++) {
        const base = dp[ib + ps];
        if (base === 0) continue;
        if (m.fN[ps] === s && lk !== EMPTY) sum += base * eF;
        if (m.eN[ps] === s && lk !== FILLED) sum += base * eE;
      }
      let y = rng() * sum, chosen = -1, chosenV = EMPTY;
      for (let ps = 0; ps < S; ps++) {
        const base = dp[ib + ps];
        if (base === 0) continue;
        if (m.fN[ps] === s && lk !== EMPTY) { y -= base * eF; if (y <= 0) { chosen = ps; chosenV = FILLED; break; } }
        if (m.eN[ps] === s && lk !== FILLED) { y -= base * eE; if (y <= 0) { chosen = ps; chosenV = EMPTY; break; } }
      }
      if (chosen < 0) { // fallback: any predecessor
        for (let ps = 0; ps < S; ps++) {
          if (m.fN[ps] === s && lk !== EMPTY) { chosen = ps; chosenV = FILLED; break; }
          if (m.eN[ps] === s && lk !== FILLED) { chosen = ps; chosenV = EMPTY; break; }
        }
      }
      outCells[i - 1] = chosenV;
      s = chosen;
    }
  }
  // weights for line r (exact perp-dist deltas), same as Descent.sweep
  weightsFor(r, wF, wE) {
    const { NL, LL, PL, maxS } = this;
    for (let p = 0; p < PL; p++) {
      const cur = this.grid[r * LL + p];
      const dCur = this.perpDist[p];
      const m = this.pm[p], S = m.S;
      const fb = p * (NL + 1) * maxS;
      const F = this.fwd, B = this.bwd;
      const ib = fb + r * S, nb = fb + (r + 1) * S;
      let bf = Infinity, be = Infinity;
      for (let s = 0; s < S; s++) {
        const base = F[ib + s];
        if (base >= INF_G) continue;
        const f = m.fN[s], e = m.eN[s];
        if (f >= 0) { const w = base + (cur === FILLED ? 0 : 1) + B[nb + f]; if (w < bf) bf = w; }
        if (e >= 0) { const w = base + (cur === EMPTY ? 0 : 1) + B[nb + e]; if (w < be) be = w; }
      }
      if (cur === FILLED) { wF[p] = 0; wE[p] = Math.min(be - 1, bf + 1) - dCur; }
      else { wE[p] = 0; wF[p] = Math.min(bf - 1, be + 1) - dCur; }
    }
  }
  annealSweep(T, rng) {
    const { NL, LL, PL } = this;
    const wF = new Float64Array(LL), wE = new Float64Array(LL);
    const cells = new Int8Array(LL);
    for (let r = 0; r < NL; r++) {
      this.weightsFor(r, wF, wE);
      this.samplePlacement(r, wF, wE, T, rng, cells);
      let delta = -this.lineDist[r];
      for (let p = 0; p < PL; p++) {
        const nv = cells[p];
        delta += nv === FILLED ? wF[p] : wE[p];
        this.perpDist[p] += nv === FILLED ? wF[p] : wE[p];
        this.grid[r * LL + p] = nv;
      }
      this.total += delta;
      this.lineDist[r] = 0;
      this.extendFwd(r);
    }
  }
}
// ---------------------------------------------------------------------------
// Annealing phase: heat-bath sweeps over line placements (see header).
// `locked` holds the cells propagation has already proven (0 = free).
// Returns { grid, total } with the best grid seen, in the original
// orientation; total is the summed line-distance of that grid (0 = solved).
// ---------------------------------------------------------------------------
function annealSolve(W, H, rowClues, colClues, locked, sweepBudget, seedSalt) {
  let solver = new Annealer(H, W, rowClues, colClues, locked);
  solver.lineCluesRef = rowClues;
  solver.perpCluesRef = colClues;
  // Greedy seed: place each row to best cover the columns still in deficit.
  {
    const need = new Float64Array(W);
    for (let c = 0; c < W; c++) {
      need[c] = colClues[c].reduce((a, b) => a + b, 0);
      for (let r = 0; r < H; r++) if (locked[r * W + c] === FILLED) need[c]--;
    }
    const cells = new Int8Array(W);
    const wF = new Float64Array(W);
    const wE = new Float64Array(W);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) { wF[c] = -need[c]; wE[c] = 0; }
      if (solver.bestPlacement(r, wF, wE, cells) === null) return null;
      for (let c = 0; c < W; c++) {
        solver.grid[r * W + c] = cells[c];
        if (cells[c] === FILLED) need[c]--;
      }
    }
  }
  solver.buildTables();
  let clueSum = 0;
  for (const cl of rowClues) for (const b of cl) clueSum += b;
  const seed = ((W * 1000003) ^ (H * 9176) ^ clueSum ^ (seedSalt * 2654435761)) >>> 0;
  const rng = mulberry32(seed);
  let bestTotal = solver.total;
  let bestGrid = Int8Array.from(solver.grid);
  let transposed = false;
  const snap = () => {
    if (!transposed) { bestGrid = Int8Array.from(solver.grid); return; }
    const g = new Int8Array(W * H);
    for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) g[r * W + c] = solver.grid[c * H + r];
    bestGrid = g;
  };
  const flip = () => {
    const l2 = new Int8Array(W * H);
    for (let r = 0; r < solver.NL; r++) for (let c = 0; c < solver.LL; c++) l2[c * solver.NL + r] = solver.locked[r * solver.LL + c];
    const t = new Annealer(solver.LL, solver.NL, solver.perpCluesRef, solver.lineCluesRef, l2, solver.pool);
    t.lineCluesRef = solver.perpCluesRef;
    t.perpCluesRef = solver.lineCluesRef;
    for (let r = 0; r < solver.NL; r++) for (let c = 0; c < solver.LL; c++) t.grid[c * solver.NL + r] = solver.grid[r * solver.LL + c];
    t.buildTables();
    solver = t;
    transposed = !transposed;
  };
  const B = sweepBudget;
  const B1 = Math.ceil(B * 0.55);
  let sw = 0;
  while (sw < B && bestTotal > 0) {
    let T;
    if (sw < B1) {
      T = 3.0 * Math.pow(0.3 / 3.0, B1 === 0 ? 1 : sw / B1);
    } else {
      const s2 = sw - B1;
      const span = Math.max(1, B - B1);
      const ramp = span * 0.15;
      T = s2 < ramp
        ? 0.3 + (1.25 - 0.3) * (s2 / ramp)
        : 1.25 * Math.pow(0.08 / 1.25, (s2 - ramp) / (span - ramp));
    }
    solver.annealSweep(T, rng);
    sw++;
    if (solver.total < bestTotal) {
      bestTotal = solver.total;
      snap();
      if (bestTotal === 0) break;
    }
    if (sw % 2 === 0 && sw < B) flip();
  }
  return { grid: bestGrid, total: bestTotal };
}

// Greedy descent polish from a complete grid: exact best placements only.
// Returns { grid, total } with the best grid seen (original orientation).
function polish(W, H, rowClues, colClues, locked, grid0, maxRounds) {
  let solver = new Descent(H, W, rowClues, colClues, locked);
  solver.lineCluesRef = rowClues;
  solver.perpCluesRef = colClues;
  solver.grid.set(grid0);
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
// Per-instance strategy (see header). Returns a complete grid; it is a
// solution whenever any phase found one (callers verify before trusting).
// ---------------------------------------------------------------------------
let annealSweepsLeft = 1000; // deterministic set-level annealing ledger
let exactWorkLeft = 400000; // deterministic set-level exact-search ledger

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
    // The per-puzzle cap is deliberately far below the work a thrashing
    // search would burn: measured solves of these tiers need <= ~90k, and
    // the set-level ledger keeps one bad puzzle from eating the run.
    const wCap = Math.min(exactWorkLeft, 40000 + area * 60);
    const g = solvePuzzle(W, H, rowClues, colClues, wCap, 20000);
    exactWorkLeft -= workUsed;
    if (exactWorkLeft < 0) exactWorkLeft = 0;
    if (verifyGrid(P, g)) return g;
    // Insurance: a short anneal for any mid-size puzzle the exact engine
    // could not finish inside its budget.
    const budget = Math.min(annealSweepsLeft, 120);
    if (budget > 0) {
      annealSweepsLeft -= budget;
      const a = annealSolve(W, H, rowClues, colClues, locked, budget, 1);
      if (a && a.total === 0 && verifyGrid(P, a.grid)) return a.grid;
      if (a && a.total > 0) {
        const p = polish(W, H, rowClues, colClues, locked, a.grid, 4);
        if (p.total === 0 && verifyGrid(P, p.grid)) return p.grid;
      }
    }
    return g;
  }

  // Large dense tiers: annealing first (the only phase that has finished
  // such puzzles in testing), then a small exact ticket, then fall back to
  // the best grid seen.
  let bestGrid = null;
  let bestTotal = Infinity;
  const budget = Math.min(annealSweepsLeft, Math.max(130, Math.min(260, Math.round(850000 / area))));
  if (budget > 0) {
    annealSweepsLeft -= budget;
    const a = annealSolve(W, H, rowClues, colClues, locked, budget, 1);
    if (a) {
      if (a.total === 0 && verifyGrid(P, a.grid)) return a.grid;
      bestGrid = a.grid;
      bestTotal = a.total;
      // polish() first recomputes the exact total of the annealed grid,
      // so it doubles as an exact acceptance check at any reported total.
      const p = polish(W, H, rowClues, colClues, locked, a.grid, 4);
      if (p.total === 0 && verifyGrid(P, p.grid)) return p.grid;
      if (p.total < bestTotal) { bestGrid = p.grid; bestTotal = p.total; }
    }
  }
  const g = solvePuzzle(W, H, rowClues, colClues, 12000, 150);
  if (verifyGrid(P, g)) return g;
  return bestGrid !== null ? bestGrid : g;
}

// ---------------------------------------------------------------------------
// I/O: read every instance under the input dir, write solution.txt per id.
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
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
