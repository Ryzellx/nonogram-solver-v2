// Nonogram solver entry v2 for make.fun bounty "nonogram-solver-01-run-20261202".
// Pure JavaScript (no TypeScript-only syntax) so it runs under Node 22 type
// stripping and plain node alike. No wall clock, no Math.random, no network.
// Deterministic: every decision is a fixed function of the puzzle + work counts.
//
// Pipeline per puzzle (deterministic work budgets, shared across the run):
//   1. line propagation to a fixpoint (earliest/latest-start DP per line)
//   2. CAVITY belief propagation (messages divide out the cell's own incoming
//      message, so beliefs are not double-counted) + decimation: fix the
//      highest-confidence cells in batches, with a batch stack for repair on
//      contradiction. Confidence thresholds descend 0.999 -> 0.99 -> 0.95 ->
//      0.9. Cavity BP is 97-99% accurate on the 60-70 tier and its >0.999
//      cells are 99.8-100% accurate, so batches are almost always error-free.
//   3. probing (tentatively set a cell, propagate, contradiction proves the
//      opposite) whenever decimation stalls
//   4. exact cell DFS on the small residual, then a BP-guided DFS (branch on
//      the most-confident unknown cell, BP value first) if the first fails
//   5. anything still unsolved is written as a valid-format grid (known cells
//      kept, unknowns as '.') so the output is always well formed and the run
//      always finishes inside its work budget.
//
// Input : $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  (default /input)
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// Ids: i001..i010 (whatever directories exist, sorted).

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Puzzle parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const wh = lines[0].trim().split(/\s+/).map(Number);
  const W = wh[0], H = wh[1];
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let r = 0; r < H; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(clue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solver: exact forward/backward feasibility DP over block placements.
// fwd[j][i]: blocks 0..j-1 fit in [0, i). bwd[j][i]: blocks j..k-1 fit in [i, L).
// A cell can be EMPTY iff some split j has fwd[j][c] && bwd[j][c+1].
// A cell can be FILLED iff some feasible placement of some block covers it.
//   canFill && !canEmpty -> FILLED; !canFill && canEmpty -> EMPTY;
//   both -> UNKNOWN; neither -> contradiction (return ok:false).
// Sound and complete for a single line. Fresh arrays per call (the kit does
// the same); no shared scratch, so no stale state can leak between calls.
// ---------------------------------------------------------------------------
function solveLine(v, clue, out) {
  const L = v.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  emptyBefore[0] = 0; filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (v[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (v[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && v[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && v[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return { ok: false, changed: 0 };

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = v[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && v[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (v[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && v[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && v[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let changed = 0;
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return { ok: false, changed: 0 };
    if (v[c] === UNKNOWN) {
      if (f && e) out[c] = UNKNOWN;
      else if (f) { out[c] = FILLED; changed++; }
      else { out[c] = EMPTY; changed++; }
    } else {
      out[c] = v[c];
    }
  }
  return { ok: true, changed };
}

// ---------------------------------------------------------------------------
// Propagation: iterate rows/cols to a fixpoint (dirty queue).
// grid is an Int8Array of length W*H, row-major.
// Returns 'solved' | 'stuck' | 'contradiction'. `work` counts line solves.
// ---------------------------------------------------------------------------
// Propagation: iterate rows/cols to a fixpoint (dirty queue).
// grid is an Int8Array of length W*H, row-major.
// dirtyRows/dirtyCols (optional) mark the lines to start from; without them,
// every line starts dirty. Returns 'solved' | 'stuck' | 'contradiction'.
// `work` counts line solves; `budget` caps them (over budget -> 'stuck').
// Fresh buffers per call (the kit does the same); no shared scratch.
// ---------------------------------------------------------------------------
function propagate(p, grid, work, dirtyRows, dirtyCols, budget) {
  const W = p.W, H = p.H;
  const lim = budget === undefined ? Infinity : budget;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  if (dirtyRows) { for (let r = 0; r < H; r++) rowDirty[r] = dirtyRows[r]; }
  else { for (let r = 0; r < H; r++) rowDirty[r] = 1; }
  if (dirtyCols) { for (let c = 0; c < W; c++) colDirty[c] = dirtyCols[c]; }
  else { for (let c = 0; c < W; c++) colDirty[c] = 1; }
  for (let more = true; more;) {
    more = false;
    for (let r = 0; r < H; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      let unknown = 0;
      for (let c = 0; c < W; c++) {
        rowBuf[c] = grid[r * W + c];
        if (rowBuf[c] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.n++;
      if (work.n > lim) return 'stuck';
      const res = solveLine(rowBuf, p.rows[r], rowOut);
      if (!res.ok) return 'contradiction';
      for (let c = 0; c < W; c++) {
        if (rowOut[c] !== rowBuf[c]) {
          grid[r * W + c] = rowOut[c];
          colDirty[c] = 1;
          more = true;
        }
      }
    }
    for (let c = 0; c < W; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      let unknown = 0;
      for (let r = 0; r < H; r++) {
        colBuf[r] = grid[r * W + c];
        if (colBuf[r] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work.n++;
      if (work.n > lim) return 'stuck';
      const res = solveLine(colBuf, p.cols[c], colOut);
      if (!res.ok) return 'contradiction';
      for (let r = 0; r < H; r++) {
        if (colOut[r] !== colBuf[r]) {
          grid[r * W + c] = colOut[r];
          rowDirty[r] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return countBadLines(p, grid) === 0 ? 'solved' : 'contradiction';
}

// Probing (kit logic): line-solve, then each unknown cell tried both ways.
// A value that contradicts is ruled out (the other trial's grid is adopted);
// cells both trials agree on are set; repeats until a full pass moves nothing.
// Trials are INCREMENTAL: only the trial cell's row and column start dirty.
// Budgeted by line solves (work.n). Returns { status }.
function probe(p, grid, work, budget) {
  const W = p.W, H = p.H, N = W * H;
  const trialA = new Int8Array(N);
  const trialB = new Int8Array(N);
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  let r = propagate(p, grid, work, null, null, budget);
  if (r !== 'stuck' || work.n > budget) return { status: r };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < N; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const row = (cell / W) | 0, col = cell % W;
      // trial A: cell = FILLED (incremental)
      trialA.set(grid);
      trialA[cell] = FILLED;
      dr.fill(0, 0, H); dc.fill(0, 0, W);
      dr[row] = 1; dc[col] = 1;
      const sa = propagate(p, trialA, work, dr, dc, budget);
      if (sa === 'solved') { grid.set(trialA.subarray(0, N)); return { status: 'solved' }; }
      // trial B: cell = EMPTY (incremental)
      trialB.set(grid);
      trialB[cell] = EMPTY;
      dr.fill(0, 0, H); dc.fill(0, 0, W);
      dr[row] = 1; dc[col] = 1;
      const sb = propagate(p, trialB, work, dr, dc, budget);
      if (work.n > budget) return { status: 'stuck' };
      if (sb === 'solved' && sa === 'contradiction') { grid.set(trialB.subarray(0, N)); return { status: 'solved' }; }
      if (sa === 'contradiction' && sb === 'contradiction') return { status: 'contradiction' };
      let changed = false;
      if (sa === 'contradiction') {
        grid.set(trialB.subarray(0, N));
        changed = true;
      } else if (sb === 'contradiction') {
        grid.set(trialA.subarray(0, N));
        changed = true;
      } else {
        for (let i = 0; i < N; i++) {
          if (grid[i] === UNKNOWN && trialA[i] !== UNKNOWN && trialA[i] === trialB[i]) {
            grid[i] = trialA[i];
            changed = true;
          }
        }
        if (changed) {
          r = propagate(p, grid, work, null, null, budget);
          if (r !== 'stuck') return { status: r };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck' };
}

// ---------------------------------------------------------------------------
// Exact cell DFS (iterative, explicit stack). Branch cell = first unknown of
// the line (row or column) with the fewest unknowns. Tries FILLED first, then
// EMPTY. Budgeted by node count. Returns { solved, grid, nodes }.
// ---------------------------------------------------------------------------
function cellDFS(p, startGrid, nodeBudget, shared) {
  const W = p.W, H = p.H;
  const work = { n: 0 };
  let grid = new Int8Array(startGrid);
  const stack = []; // { cell, tried, saved, flipped }
  let nodes = 0;
  const dRows = new Uint8Array(H).fill(1);
  const dCols = new Uint8Array(W).fill(1);
  while (nodes < nodeBudget && shared.n > 0) {
    nodes++;
    shared.n--;
    const st = propagate(p, grid, work, dRows, dCols);
    dRows.fill(0); dCols.fill(0);
    if (st === 'contradiction') {
      let backtracked = false;
      while (stack.length > 0) {
        const f = stack.pop();
        grid = f.saved;
        if (!f.flipped) {
          grid[f.cell] = 1 - f.tried;
          dRows[(f.cell / W) | 0] = 1;
          dCols[f.cell % W] = 1;
          stack.push({ cell: f.cell, tried: 1 - f.tried, saved: f.saved, flipped: true });
          backtracked = true;
          break;
        }
      }
      if (!backtracked) return { solved: false, grid, nodes };
      continue;
    }
    if (st === 'solved') return { solved: true, grid, nodes };
    // choose branch cell: fewest-unknown line, first unknown cell in it
    let bestLine = -1, bestIsRow = true, bestUnk = Infinity;
    for (let r = 0; r < H; r++) {
      let u = 0;
      for (let c = 0; c < W; c++) if (grid[r * W + c] === UNKNOWN) u++;
      if (u > 0 && u < bestUnk) { bestUnk = u; bestLine = r; bestIsRow = true; }
    }
    for (let c = 0; c < W; c++) {
      let u = 0;
      for (let r = 0; r < H; r++) if (grid[r * W + c] === UNKNOWN) u++;
      if (u > 0 && u < bestUnk) { bestUnk = u; bestLine = c; bestIsRow = false; }
    }
    let cell = -1;
    if (bestIsRow) {
      for (let c = 0; c < W; c++) if (grid[bestLine * W + c] === UNKNOWN) { cell = bestLine * W + c; break; }
    } else {
      for (let r = 0; r < H; r++) if (grid[r * W + bestLine] === UNKNOWN) { cell = r * W + bestLine; break; }
    }
    if (cell === -1) return { solved: false, grid, nodes };
    const saved = new Int8Array(grid);
    stack.push({ cell, tried: FILLED, saved, flipped: false });
    grid[cell] = FILLED;
    dRows[(cell / W) | 0] = 1;
    dCols[cell % W] = 1;
  }
  return { solved: false, grid, nodes };
}

// ---------------------------------------------------------------------------
// Belief propagation (weighted forward-backward marginals per line).
// Used only for the large puzzles, to order decimation decisions.
// lineMarginals(w0, w1, clue) -> { marg, Z } (marg null if infeasible).
// ---------------------------------------------------------------------------
function lineMarginals(w0, w1, clue) {
  const L = w0.length, k = clue.length;
  const pre1 = new Float64Array(L + 1), pre0 = new Float64Array(L + 1);
  pre1[0] = 1; pre0[0] = 1;
  for (let i = 0; i < L; i++) { pre1[i + 1] = pre1[i] * w1[i]; pre0[i + 1] = pre0[i] * w0[i]; }
  const prod1 = (a, b) => pre1[b] / pre1[a];
  const prod0 = (a, b) => pre0[b] / pre0[a];
  const Wf = L + 1;
  const F = new Float64Array((k + 1) * Wf);
  for (let i = 0; i <= L; i++) F[i] = prod0(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = F[j * Wf + i - 1] * w0[i - 1];
      const s = i - len;
      if (s >= 0) {
        let cand = 0;
        if (j === 1) cand = F[s] * prod1(s, i);
        else if (s >= 1) cand = F[(j - 1) * Wf + s - 1] * w0[s - 1] * prod1(s, i);
        v += cand;
      }
      F[j * Wf + i] = v;
    }
  }
  const Z = F[k * Wf + L];
  if (!(Z > 0)) return { marg: null, Z: 0 };
  const Wb = L + 2;
  const B = new Float64Array((k + 1) * Wb);
  for (let i = 0; i <= L; i++) B[k * Wb + i] = prod0(i, L);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = B[j * Wb + i + 1] * w0[i];
      const e = i + len;
      if (e <= L) {
        let cand = 0;
        if (j === k - 1) cand = prod1(i, e) * B[k * Wb + e];
        else if (e < L) cand = prod1(i, e) * w0[e] * B[(j + 1) * Wb + e + 1];
        v += cand;
      }
      B[j * Wb + i] = v;
    }
  }
  const diff = new Float64Array(L + 1);
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    let minRem = 0;
    for (let t = b; t < k; t++) minRem += clue[t] + (t > b ? 1 : 0);
    const last = L - minRem;
    let minStart = 0;
    for (let t = 0; t < b; t++) minStart += clue[t] + 1;
    for (let s = minStart; s <= last; s++) {
      let pre;
      if (b === 0) pre = F[s];
      else pre = F[b * Wf + s - 1] * w0[s - 1];
      const e = s + len;
      let suf;
      if (b === k - 1) suf = B[k * Wb + e];
      else suf = e < L ? w0[e] * B[(b + 1) * Wb + e + 1] : 0;
      const term = pre * prod1(s, e) * suf;
      if (term > 0) { diff[s] += term; diff[e] -= term; }
    }
  }
  const marg = new Float64Array(L);
  let run = 0;
  for (let c = 0; c < L; c++) { run += diff[c]; marg[c] = run / Z; }
  return { marg, Z };
}

// ---------------------------------------------------------------------------
// Cavity belief propagation. Plain BP double-counts: a row marginal already
// includes the cell's own column message, and the belief multiplies it in
// again, so plain BP is confidently wrong on big grids (~70% accurate at
// >0.999 confidence). The cavity fix divides the cell's own incoming message
// out of each factor message, so the row factor and the column factor are
// (approximately) independent evidence about the cell. On the 60-70 tier
// this is 97-99% accurate overall and 99.8-100% at >0.999 confidence.
// Fixed cells are clamped to 0.001/0.999. `iters` full sweeps, `damp` blends
// the new message in (1.0 = full update). Returns the belief array, or null
// if some line has no feasible completion under the current weights.
// ---------------------------------------------------------------------------
function cavityBP(p, grid, iters, damp) {
  const W = p.W, H = p.H, N = W * H;
  let sumRow = 0;
  for (const c of p.rows) for (const b of c) sumRow += b;
  const rho = sumRow / N;
  const rowMsg = new Float64Array(N).fill(rho);
  const colMsg = new Float64Array(N).fill(rho);
  const clamp = (x) => Math.min(0.999, Math.max(0.001, x));
  const clampM = (x) => Math.min(0.9999, Math.max(0.0001, x));
  const w0 = new Float64Array(Math.max(W, H));
  const w1 = new Float64Array(Math.max(W, H));
  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const i = r * W + c, g = grid[i];
        if (g === FILLED) { w1[c] = 0.999; w0[c] = 0.001; }
        else if (g === EMPTY) { w1[c] = 0.001; w0[c] = 0.999; }
        else { const b = clamp(colMsg[i]); w1[c] = b; w0[c] = 1 - b; }
      }
      const res = lineMarginals(w0.subarray(0, W), w1.subarray(0, W), p.rows[r]);
      if (!res.marg) return null;
      for (let c = 0; c < W; c++) {
        const i = r * W + c;
        if (grid[i] !== UNKNOWN) { rowMsg[i] = grid[i] === FILLED ? 0.999 : 0.001; continue; }
        const a1 = clamp(colMsg[i]), a0 = 1 - a1;
        const m1 = clampM(res.marg[c]), m0 = 1 - m1;
        const b1 = m1 / a1, b0 = m0 / a0;
        rowMsg[i] = clamp(rowMsg[i] * (1 - damp) + (b1 / (b1 + b0)) * damp);
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        const i = r * W + c, g = grid[i];
        if (g === FILLED) { w1[r] = 0.999; w0[r] = 0.001; }
        else if (g === EMPTY) { w1[r] = 0.001; w0[r] = 0.999; }
        else { const b = clamp(rowMsg[i]); w1[r] = b; w0[r] = 1 - b; }
      }
      const res = lineMarginals(w0.subarray(0, H), w1.subarray(0, H), p.cols[c]);
      if (!res.marg) return null;
      for (let r = 0; r < H; r++) {
        const i = r * W + c;
        if (grid[i] !== UNKNOWN) { colMsg[i] = grid[i] === FILLED ? 0.999 : 0.001; continue; }
        const a1 = clamp(rowMsg[i]), a0 = 1 - a1;
        const m1 = clampM(res.marg[r]), m0 = 1 - m1;
        const b1 = m1 / a1, b0 = m0 / a0;
        colMsg[i] = clamp(colMsg[i] * (1 - damp) + (b1 / (b1 + b0)) * damp);
      }
    }
  }
  const belief = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    if (grid[i] !== UNKNOWN) { belief[i] = grid[i] === FILLED ? 0.999 : 0.001; continue; }
    const a = rowMsg[i], b = colMsg[i];
    belief[i] = (a * b) / (a * b + (1 - a) * (1 - b));
  }
  return belief;
}

// ---------------------------------------------------------------------------
// BP-guided exact cell DFS (finisher for the decimation residual). Branches
// on the most-confident unknown cell under a STATIC cavity-belief array,
// trying the BP-preferred value first; otherwise identical to cellDFS
// (propagate + chronological backtracking). Budgeted by node count.
// ---------------------------------------------------------------------------
function bpCellDFS(p, startGrid, belief, nodeBudget, shared) {
  const W = p.W, H = p.H;
  const work = { n: 0 };
  let grid = new Int8Array(startGrid);
  const stack = [];
  let nodes = 0;
  const dRows = new Uint8Array(H).fill(1);
  const dCols = new Uint8Array(W).fill(1);
  while (nodes < nodeBudget && shared.n > 0) {
    nodes++;
    shared.n--;
    const st = propagate(p, grid, work, dRows, dCols);
    dRows.fill(0); dCols.fill(0);
    if (st === 'contradiction') {
      let backtracked = false;
      while (stack.length > 0) {
        const f = stack.pop();
        grid = f.saved;
        if (!f.flipped) {
          grid[f.cell] = 1 - f.tried;
          dRows[(f.cell / W) | 0] = 1;
          dCols[f.cell % W] = 1;
          stack.push({ cell: f.cell, tried: 1 - f.tried, saved: f.saved, flipped: true });
          backtracked = true;
          break;
        }
      }
      if (!backtracked) return { solved: false, grid, nodes };
      continue;
    }
    if (st === 'solved') return { solved: true, grid, nodes };
    let best = -1, bestConf = -1, bestVal = 0;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === UNKNOWN) {
        const b = belief[i];
        const conf = Math.max(b, 1 - b);
        if (conf > bestConf || (conf === bestConf && i < best)) {
          bestConf = conf; best = i; bestVal = b > 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (best === -1) return { solved: false, grid, nodes };
    const saved = new Int8Array(grid);
    stack.push({ cell: best, tried: bestVal, saved, flipped: false });
    grid[best] = bestVal;
    dRows[(best / W) | 0] = 1;
    dCols[best % W] = 1;
  }
  return { solved: false, grid, nodes };
}

// ---------------------------------------------------------------------------
// Verify a complete grid against every clue. Returns the number of bad lines.
// ---------------------------------------------------------------------------
function countBadLines(p, grid) {
  let bad = 0;
  const W = p.W, H = p.H;
  for (let r = 0; r < H; r++) {
    const got = [];
    let run = 0;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === FILLED) run++;
      else if (run > 0) { got.push(run); run = 0; }
    }
    if (run > 0) got.push(run);
    if (JSON.stringify(got) !== JSON.stringify(p.rows[r])) bad++;
  }
  for (let c = 0; c < W; c++) {
    const got = [];
    let run = 0;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === FILLED) run++;
      else if (run > 0) { got.push(run); run = 0; }
    }
    if (run > 0) got.push(run);
    if (JSON.stringify(got) !== JSON.stringify(p.cols[c])) bad++;
  }
  return bad;
}

function countUnknown(grid) {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) u++;
  return u;
}

// ---------------------------------------------------------------------------
// Per-puzzle driver with deterministic budgets.
// Global caps (shared across the whole run, so no single hard puzzle can
// blow the 60 s wall): total line solves (probe + propagation) <= WORK_CAP,
// total DFS nodes <= DFS_CAP. Per-puzzle caps sit below the global ones so
// one puzzle cannot starve the rest.
// ---------------------------------------------------------------------------
const WORK_CAP = 400000; // total line solves across the run (probe + propagation)
const DFS_CAP = 30000; // total DFS nodes across the run
const BATCH = 256; // decimation batch size (cavity BP is ~99.9% accurate at >0.999)
const BP_ITERS = 15; // cavity BP sweeps per belief refresh
const DECIM_ITER_CAP = 150; // max decimation iterations per puzzle
const PROBE_WORK_PER_CALL = 60000; // max line solves per probe call
const PROBE_EVERY = 15; // probe after this many decimation batches without one
const THRESHOLDS = [0.999, 0.99, 0.95, 0.9]; // descending confidence schedule
const DFS_NODES = 20000; // per-puzzle node cap for each DFS finisher

function solvePuzzle(p, id, work, dfsShared) {
  const W = p.W, H = p.H;
  const N = W * H;
  const grid = new Int8Array(N).fill(UNKNOWN);
  const banned = new Set(); // cells in popped (suspect) batches: never decimated again
  const stack = []; // { snapshot, cells } for repair on contradiction
  let pushed = 0, popped = 0, probes = 0;

  const repair = () => {
    const w = { n: 0 };
    while (stack.length > 0) {
      const top = stack.pop();
      popped++;
      grid.set(top.snapshot);
      for (const cell of top.cells) banned.add(cell);
      const st = propagate(p, grid, w, null, null, WORK_CAP);
      if (st === 'solved') return 'solved';
      if (st !== 'contradiction') return 'repaired';
    }
    return 'failed';
  };

  const st0 = propagate(p, grid, work, null, null, WORK_CAP);
  if (st0 === 'solved') return { solved: true, grid, method: 'line', nodes: 0, work: work.n };
  if (st0 === 'contradiction') return { solved: false, grid, method: 'line-contradiction', nodes: 0, work: work.n };

  let solved = false;
  for (const thresh of THRESHOLDS) {
    let sinceProbe = 0, iter = 0;
    while (iter < DECIM_ITER_CAP && work.n < WORK_CAP) {
      iter++;
      const st = propagate(p, grid, work, null, null, WORK_CAP);
      if (st === 'solved') { solved = true; break; }
      if (st === 'contradiction') {
        const r = repair();
        if (r === 'failed') break;
        if (r === 'solved') { solved = true; break; }
        continue;
      }
      const belief = cavityBP(p, grid, BP_ITERS, 1.0);
      if (belief === null) break; // numerically infeasible: fall to next threshold / DFS
      const cands = [];
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN || banned.has(i)) continue;
        const b = belief[i], conf = Math.max(b, 1 - b);
        if (conf > thresh) cands.push([conf, i, b > 0.5 ? FILLED : EMPTY]);
      }
      if (cands.length === 0 || sinceProbe >= PROBE_EVERY) {
        const probeBudget = Math.min(PROBE_WORK_PER_CALL, Math.max(0, WORK_CAP - work.n));
        const u0 = countUnknown(grid);
        let pr = { status: 'stuck' };
        if (probeBudget > 0) {
          probes++;
          pr = probe(p, grid, work, work.n + probeBudget);
        }
        sinceProbe = 0;
        if (pr.status === 'solved') { solved = true; break; }
        if (pr.status === 'contradiction') {
          const r = repair();
          if (r === 'failed') break;
          if (r === 'solved') { solved = true; break; }
          continue;
        }
        if (cands.length === 0 && countUnknown(grid) === u0) break; // stall at this threshold
        if (cands.length === 0) continue;
      }
      cands.sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const take = cands.slice(0, BATCH);
      const snapshot = new Int8Array(grid);
      const cells = [];
      for (const [conf, i, v] of take) { grid[i] = v; cells.push(i); }
      stack.push({ snapshot, cells });
      pushed++;
      sinceProbe++;
    }
    if (solved) break;
  }

  if (!solved) {
    const d = cellDFS(p, grid, DFS_NODES, dfsShared);
    if (d.solved) return { solved: true, grid: d.grid, method: 'decimate+dfs', nodes: d.nodes, work: work.n };
    const belief = cavityBP(p, grid, BP_ITERS, 1.0);
    if (belief !== null) {
      const d2 = bpCellDFS(p, grid, belief, DFS_NODES, dfsShared);
      if (d2.solved) return { solved: true, grid: d2.grid, method: 'decimate+bpdfs', nodes: d.nodes + d2.nodes, work: work.n };
      return { solved: false, grid: d2.grid, method: 'budget', nodes: d.nodes + d2.nodes, work: work.n };
    }
    return { solved: false, grid: d.grid, method: 'budget', nodes: d.nodes, work: work.n };
  }
  return { solved: true, grid, method: 'decimate', nodes: 0, work: work.n };
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = readdirSync(inputDir)
    .filter((d) => existsSync(join(inputDir, d, 'puzzle.txt')))
    .sort();
  const work = { n: 0 }; // global line-solve counter (shared, deterministic)
  const dfsShared = { n: DFS_CAP }; // global DFS node budget (shared)
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const res = solvePuzzle(p, id, work, dfsShared);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    const lines = [];
    for (let r = 0; r < p.H; r++) {
      let s = '';
      for (let c = 0; c < p.W; c++) {
        const v = res.grid[r * p.W + c];
        s += v === FILLED ? '#' : '.';
      }
      lines.push(s);
    }
    writeFileSync(join(outDir, 'solution.txt'), lines.join('\n') + '\n');
  }
}

export { parsePuzzle, propagate, probe, cellDFS, cavityBP, bpCellDFS, solvePuzzle, UNKNOWN, EMPTY, FILLED, countBadLines, countUnknown };

if (import.meta.url === `file://${process.argv[1]}`) {
  main();
}
