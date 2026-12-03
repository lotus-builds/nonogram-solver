// Nonogram solver: exact line DP (GAC propagation) + belief propagation with
// consensus assumptions + CDCL search with GAC explanations. Deterministic:
// all budgets are counted in work units (line solves / BP iterations /
// conflicts), never in wall-clock time; randomness comes from fixed seeds.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const BITS = [];
for (let i = 0; i < 80; i++) BITS.push(1n << BigInt(i));
const BITIDX = new Map(BITS.map((b, i) => [b, i]));
const MASK72 = (1n << 72n) - 1n;

function parsePuzzle(text) {
  const L = text.trim().split('\n');
  const [w, h] = L[0].split(' ').map(Number);
  const c = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { w, h, rows: L.slice(1, 1 + h).map(c), cols: L.slice(1 + h, 1 + h + w).map(c) };
}

// One line (row or column) with its clue. State machine over (block, run)
// states; forward/backward reachable-state bitsets give exact GAC forcing.
class Line {
  constructor(clue, L) {
    this.clue = clue; this.L = L;
    const k = clue.length; this.k = k;
    this.base = []; let s = 0;
    for (let j = 0; j < k; j++) { this.base.push(s); s += clue[j] + 1; }
    this.base.push(s); const S = s + 1; this.S = S;
    let Mstay = 0n, Mend = 0n, M1 = 0n, src1 = 0n;
    for (let j = 0; j < k; j++) {
      Mstay |= BITS[this.base[j]];
      Mend |= BITS[this.base[j] + clue[j]];
      for (let r = 1; r <= clue[j]; r++) M1 |= BITS[this.base[j] + r];
      for (let r = 0; r < clue[j]; r++) src1 |= BITS[this.base[j] + r];
    }
    Mstay |= BITS[this.base[k]];
    this.Mstay = Mstay; this.Mend = Mend; this.M1 = M1; this.src1 = src1;
    this.accept = BITS[this.base[k]] | (k > 0 ? BITS[this.base[k - 1] + clue[k - 1]] : 0n);
    this.fwd = new Array(L + 1); this.bwd = new Array(L + 1);
    this.cache = new Map(); this.cacheCap = 8000;
    this.fc = new Float64Array((L + 1) * S); this.bc = new Float64Array((L + 1) * S);
    this.countCache = new Map();
  }
  // Exact line solve given filled mask F and empty mask E.
  // Returns [forcedFilled, forcedEmpty] masks, or null on contradiction.
  solve(F, E) {
    const key = F | (E << 72n);
    const v = this.cache.get(key);
    if (v !== undefined) {
      if (v < 0n) return null;
      return [v & MASK72, v >> 72n];
    }
    const { L, fwd, bwd, Mstay, Mend, M1, src1, accept } = this;
    fwd[0] = 1n;
    let contra = false;
    for (let i = 0; i < L; i++) {
      const m = fwd[i]; let nx = 0n;
      if (!(F & BITS[i])) nx |= (m & Mstay) | ((m & Mend) << 1n);
      if (!(E & BITS[i])) nx |= (m << 1n) & M1;
      fwd[i + 1] = nx;
      if (nx === 0n) { contra = true; break; }
    }
    let res = null;
    if (!contra && (fwd[L] & accept) !== 0n) {
      bwd[L] = accept;
      for (let i = L - 1; i >= 0; i--) {
        const X = bwd[i + 1]; let b = 0n;
        if (!(F & BITS[i])) b |= (X & Mstay) | ((X >> 1n) & Mend);
        if (!(E & BITS[i])) b |= (X >> 1n) & src1;
        bwd[i] = b;
      }
      let fF = 0n, fE = 0n;
      for (let i = 0; i < L; i++) {
        const X = bwd[i + 1]; const m = fwd[i];
        const can0 = (!(F & BITS[i])) && ((((m & Mstay) | ((m & Mend) << 1n)) & X) !== 0n);
        const can1 = (!(E & BITS[i])) && ((((m << 1n) & M1) & X) !== 0n);
        if (!can0 && !can1) { contra = true; break; }
        if (can1 && !can0) fF |= BITS[i];
        else if (can0 && !can1) fE |= BITS[i];
      }
      if (!contra) res = [fF, fE];
    }
    if (this.cache.size < this.cacheCap) this.cache.set(key, res ? (res[0] | (res[1] << 72n)) : -1n);
    return res;
  }
  // Placement count and per-cell filled marginals under uniform placements.
  count(F, E) {
    const key = F | (E << 72n);
    let v = this.countCache.get(key);
    if (v) return v;
    const { L, S, fc, bc, clue, k, base } = this;
    fc.fill(0); bc.fill(0); fc[0] = 1;
    for (let i = 0; i < L; i++) {
      const can0 = !(F & BITS[i]), can1 = !(E & BITS[i]);
      const o = i * S, o2 = (i + 1) * S;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        if (can0) {
          fc[o2 + b] += fc[o + b];
          if (j < k) fc[o2 + base[j + 1]] += fc[o + b + clue[j]];
        }
        if (can1 && j < k) for (let r = 0; r < clue[j]; r++) fc[o2 + b + r + 1] += fc[o + b + r];
      }
    }
    const total = fc[L * S + base[k]] + (k > 0 ? fc[L * S + base[k - 1] + clue[k - 1]] : 0);
    bc[L * S + base[k]] = 1; if (k > 0) bc[L * S + base[k - 1] + clue[k - 1]] = 1;
    for (let i = L - 1; i >= 0; i--) {
      const can0 = !(F & BITS[i]), can1 = !(E & BITS[i]);
      const o = i * S, o2 = (i + 1) * S;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        if (can0) {
          bc[o + b] += bc[o2 + b];
          if (j < k) bc[o + b + clue[j]] += bc[o2 + base[j + 1]];
        }
        if (can1 && j < k) for (let r = 0; r < clue[j]; r++) bc[o + b + r] += bc[o2 + b + r + 1];
      }
    }
    const marg = new Float64Array(L);
    if (total > 0) {
      for (let i = 0; i < L; i++) {
        if (F & BITS[i]) { marg[i] = 1; continue; }
        if (E & BITS[i]) { marg[i] = 0; continue; }
        let s = 0; const o = i * S, o2 = (i + 1) * S;
        for (let j = 0; j < k; j++) { const b = base[j]; for (let r = 0; r < clue[j]; r++) s += fc[o + b + r] * bc[o2 + b + r + 1]; }
        marg[i] = s / total;
      }
    }
    v = { total, marg };
    if (this.countCache.size < 2000) this.countCache.set(key, v);
    return v;
  }
  // Minimum flips to satisfy the clue against a 0/1 grid line; fills
  // this.A0/A1 with per-cell minima over placements with that cell 0/1.
  minFlips(grid, off, stride) {
    const { L, S, clue, k, base } = this;
    const INF = 1e9;
    const fc = this._mf || (this._mf = new Float64Array((L + 1) * S));
    const bc = this._mb || (this._mb = new Float64Array((L + 1) * S));
    const A0 = this.A0 || (this.A0 = new Float64Array(L));
    const A1 = this.A1 || (this.A1 = new Float64Array(L));
    fc.fill(INF); bc.fill(INF); fc[0] = 0;
    for (let i = 0; i < L; i++) {
      const g = grid[off + i * stride]; const o = i * S, o2 = (i + 1) * S;
      const c0 = g ? 1 : 0, c1 = g ? 0 : 1;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        let v = fc[o + b] + c0; if (v < fc[o2 + b]) fc[o2 + b] = v;
        if (j < k) {
          v = fc[o + b + clue[j]] + c0; if (v < fc[o2 + base[j + 1]]) fc[o2 + base[j + 1]] = v;
          for (let r = 0; r < clue[j]; r++) { v = fc[o + b + r] + c1; if (v < fc[o2 + b + r + 1]) fc[o2 + b + r + 1] = v; }
        }
      }
    }
    bc[L * S + base[k]] = 0; if (k > 0) bc[L * S + base[k - 1] + clue[k - 1]] = 0;
    for (let i = L - 1; i >= 0; i--) {
      const g = grid[off + i * stride]; const o = i * S, o2 = (i + 1) * S;
      const c0 = g ? 1 : 0, c1 = g ? 0 : 1;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        let v = bc[o2 + b] + c0; if (v < bc[o + b]) bc[o + b] = v;
        if (j < k) {
          v = bc[o2 + base[j + 1]] + c0; if (v < bc[o + b + clue[j]]) bc[o + b + clue[j]] = v;
          for (let r = 0; r < clue[j]; r++) { v = bc[o2 + b + r + 1] + c1; if (v < bc[o + b + r]) bc[o + b + r] = v; }
        }
      }
    }
    const total = Math.min(fc[L * S + base[k]], k > 0 ? fc[L * S + base[k - 1] + clue[k - 1]] : INF);
    for (let i = 0; i < L; i++) {
      const g = grid[off + i * stride]; const o = i * S, o2 = (i + 1) * S;
      const c0 = g ? 1 : 0, c1 = g ? 0 : 1;
      let a0 = INF, a1 = INF;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        const v0 = fc[o + b] + c0 + bc[o2 + b]; if (v0 < a0) a0 = v0;
        if (j < k) {
          const v0b = fc[o + b + clue[j]] + c0 + bc[o2 + base[j + 1]]; if (v0b < a0) a0 = v0b;
          for (let r = 0; r < clue[j]; r++) { const v1 = fc[o + b + r] + c1 + bc[o2 + b + r + 1]; if (v1 < a1) a1 = v1; }
        }
      }
      A0[i] = a0; A1[i] = a1;
    }
    return total;
  }
}

// CDCL solver whose propagator is the line GAC above. GAC-forced literals
// carry explanation clauses (the line's current assignments), so conflict
// analysis and clause learning work over both learned clauses and lines.
class Solver {
  constructor(p) {
    this.p = p; this.w = p.w; this.h = p.h; this.N = p.w * p.h;
    this.rowLines = p.rows.map((c) => new Line(c, p.w));
    this.colLines = p.cols.map((c) => new Line(c, p.h));
    this.val = new Int8Array(this.N).fill(-1); // 1 filled, 0 empty
    this.rowF = new Array(p.h).fill(0n); this.rowE = new Array(p.h).fill(0n);
    this.colF = new Array(p.w).fill(0n); this.colE = new Array(p.w).fill(0n);
    this.trail = []; this.trailLim = [];
    this.level = new Int32Array(this.N);
    this.reason = new Int32Array(this.N).fill(-1); // clause id >=0; GAC reason -(id+2); -1 decision
    this.polarity = new Uint8Array(this.N).fill(1);
    this.activity = new Float64Array(this.N);
    this.varInc = 1; this.clauseInc = 1;
    this.qhead = 0;
    this.lineQueue = []; this.inQ = new Uint8Array(p.h + p.w);
    this.clauses = [];
    this.watchers = new Array(2 * this.N); for (let i = 0; i < 2 * this.N; i++) this.watchers[i] = [];
    this.gacReasons = []; this.gacFree = [];
    this.conflicts = 0; this.decisions = 0; this.lineSolves = 0; this.bpWork = 0; this.bpIters = 0;
    this.seen = new Uint8Array(this.N);
    this.heap = []; this.heapPos = new Int32Array(this.N).fill(-1);
    for (let v = 0; v < this.N; v++) this.heapPush(v);
    this.learntLimit = 2000;
    this.assumptions = null; this.assumpPtr = 0;
    this.guideMode = false; this.guide = [];
    this.belief = null;
  }
  work() { return this.lineSolves + this.bpWork + this.conflicts * 10; }
  heapPush(v) { if (this.heapPos[v] >= 0) return; const h = this.heap; h.push(v); this.heapPos[v] = h.length - 1; this.heapUp(h.length - 1); }
  heapUp(i) { const h = this.heap; const v = h[i]; while (i > 0) { const par = (i - 1) >> 1; if (this.activity[h[par]] >= this.activity[v]) break; h[i] = h[par]; this.heapPos[h[i]] = i; i = par; } h[i] = v; this.heapPos[v] = i; }
  heapDown(i) { const h = this.heap; const v = h[i]; const n = h.length; for (;;) { let l = 2 * i + 1, r = l + 1, m = i; if (l < n && this.activity[h[l]] > this.activity[v]) m = l; if (r < n && this.activity[h[r]] > this.activity[h[m]]) m = r; if (m === i) break; h[i] = h[m]; this.heapPos[h[i]] = i; i = m; } h[i] = v; this.heapPos[v] = i; }
  heapPopMax() { const h = this.heap; if (!h.length) return -1; const top = h[0]; const last = h.pop(); this.heapPos[top] = -1; if (h.length) { h[0] = last; this.heapPos[last] = 0; this.heapDown(0); } return top; }
  bumpVar(v) { this.activity[v] += this.varInc; if (this.activity[v] > 1e100) { for (let i = 0; i < this.N; i++) this.activity[i] *= 1e-100; this.varInc *= 1e-100; } if (this.heapPos[v] >= 0) this.heapUp(this.heapPos[v]); }
  decisionLevel() { return this.trailLim.length; }
  enqueueLine(li) { if (!this.inQ[li]) { this.inQ[li] = 1; this.lineQueue.push(li); } }
  assign(v, value, reason) {
    const cur = this.val[v];
    if (cur >= 0) return cur === value;
    this.val[v] = value;
    this.level[v] = this.decisionLevel(); this.reason[v] = reason;
    this.trail.push(v);
    const x = v % this.w, y = (v / this.w) | 0;
    if (value) { this.rowF[y] |= BITS[x]; this.colF[x] |= BITS[y]; } else { this.rowE[y] |= BITS[x]; this.colE[x] |= BITS[y]; }
    this.enqueueLine(y); this.enqueueLine(this.h + x);
    return true;
  }
  litValue(lit) { const v = lit >> 1; const val = this.val[v]; if (val < 0) return -1; return ((lit & 1) === 0 ? val === 1 : val === 0) ? 1 : 0; }
  addClause(lits, learnt, lbd) {
    const id = this.clauses.length;
    this.clauses.push({ lits: Int32Array.from(lits), learnt, lbd: lbd || 0, act: 0, deleted: false });
    if (lits.length > 1) { this.watchers[lits[0] ^ 1].push(id); this.watchers[lits[1] ^ 1].push(id); }
    return id;
  }
  propagate() {
    for (;;) {
      while (this.qhead < this.trail.length) {
        const v = this.trail[this.qhead++];
        const falseLit = this.val[v] === 1 ? (2 * v + 1) : (2 * v);
        const ws = this.watchers[falseLit ^ 1];
        let i = 0, j = 0;
        while (i < ws.length) {
          const cid = ws[i++];
          const c = this.clauses[cid];
          if (c.deleted) continue;
          const lits = c.lits;
          if (lits[0] === falseLit) { lits[0] = lits[1]; lits[1] = falseLit; }
          if (this.litValue(lits[0]) === 1) { ws[j++] = cid; continue; }
          let found = false;
          for (let k = 2; k < lits.length; k++) {
            if (this.litValue(lits[k]) !== 0) { const t = lits[1]; lits[1] = lits[k]; lits[k] = t; this.watchers[lits[1] ^ 1].push(cid); found = true; break; }
          }
          if (found) continue;
          ws[j++] = cid;
          if (this.litValue(lits[0]) === 0) {
            while (i < ws.length) ws[j++] = ws[i++];
            ws.length = j;
            return { lits: Array.from(lits), cid };
          }
          this.assign(lits[0] >> 1, (lits[0] & 1) === 0 ? 1 : 0, cid);
        }
        ws.length = j;
      }
      if (this.lineQueue.length === 0) return null;
      const li = this.lineQueue.pop(); this.inQ[li] = 0;
      this.lineSolves++;
      const isRow = li < this.h, idx = isRow ? li : li - this.h;
      const line = isRow ? this.rowLines[idx] : this.colLines[idx];
      const res = isRow ? line.solve(this.rowF[idx], this.rowE[idx]) : line.solve(this.colF[idx], this.colE[idx]);
      if (!res) {
        const lits = [];
        if (isRow) { for (let x = 0; x < this.w; x++) { const cell = idx * this.w + x; if (this.val[cell] >= 0) lits.push(this.val[cell] === 1 ? 2 * cell + 1 : 2 * cell); } }
        else { for (let y = 0; y < this.h; y++) { const cell = y * this.w + idx; if (this.val[cell] >= 0) lits.push(this.val[cell] === 1 ? 2 * cell + 1 : 2 * cell); } }
        return { lits, cid: -1, lineIdx: li };
      }
      const [fF, fE] = res;
      const news = [];
      if (isRow) {
        let nf = fF & ~this.rowF[idx], ne = fE & ~this.rowE[idx];
        while (nf) { const l = nf & -nf; news.push([idx * this.w + BITIDX.get(l), 1]); nf ^= l; }
        while (ne) { const l = ne & -ne; news.push([idx * this.w + BITIDX.get(l), 0]); ne ^= l; }
      } else {
        let nf = fF & ~this.colF[idx], ne = fE & ~this.colE[idx];
        while (nf) { const l = nf & -nf; news.push([BITIDX.get(l) * this.w + idx, 1]); nf ^= l; }
        while (ne) { const l = ne & -ne; news.push([BITIDX.get(l) * this.w + idx, 0]); ne ^= l; }
      }
      if (news.length) {
        const tail = [];
        if (isRow) { for (let x = 0; x < this.w; x++) { const cell = idx * this.w + x; if (this.val[cell] >= 0 && this.level[cell] > 0) tail.push(this.val[cell] === 1 ? 2 * cell + 1 : 2 * cell); } }
        else { for (let y = 0; y < this.h; y++) { const cell = y * this.w + idx; if (this.val[cell] >= 0 && this.level[cell] > 0) tail.push(this.val[cell] === 1 ? 2 * cell + 1 : 2 * cell); } }
        const tailArr = Int32Array.from(tail);
        for (const [cell, value] of news) {
          const head = value ? 2 * cell : 2 * cell + 1;
          let rid;
          if (this.gacFree.length) { rid = this.gacFree.pop(); const g = this.gacReasons[rid]; g.head = head; g.tail = tailArr; g.lineIdx = li; g.cell = cell; g.value = value; g.trimmed = false; }
          else { rid = this.gacReasons.length; this.gacReasons.push({ head, tail: tailArr, lineIdx: li, cell, value, trimmed: false }); }
          this.assign(cell, value, -(rid + 2));
        }
      }
    }
  }
  cancelUntil(level) {
    if (this.decisionLevel() <= level) return;
    const target = this.trailLim[level];
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i];
      this.polarity[v] = this.val[v];
      const x = v % this.w, y = (v / this.w) | 0;
      if (this.val[v] === 1) { this.rowF[y] &= ~BITS[x]; this.colF[x] &= ~BITS[y]; } else { this.rowE[y] &= ~BITS[x]; this.colE[x] &= ~BITS[y]; }
      if (this.reason[v] <= -2) this.gacFree.push(-this.reason[v] - 2);
      this.val[v] = -1; this.reason[v] = -1;
      this.enqueueLine(y); this.enqueueLine(this.h + x);
      this.heapPush(v);
    }
    this.trail.length = target;
    this.trailLim.length = level;
    this.qhead = Math.min(this.qhead, this.trail.length);
    this.assumpPtr = 0;
  }
  // Line assignments split into level-0 base masks and level>0 assignments.
  lineAssigns(li) {
    const isRow = li < this.h, idx = isRow ? li : li - this.h;
    const L = isRow ? this.w : this.h;
    let baseF = 0n, baseE = 0n;
    const assigns = [];
    for (let i = 0; i < L; i++) {
      const cell = isRow ? idx * this.w + i : i * this.w + idx;
      if (this.val[cell] < 0) continue;
      if (this.level[cell] === 0) { if (this.val[cell] === 1) baseF |= BITS[i]; else baseE |= BITS[i]; }
      else assigns.push({ cell, pos: i, value: this.val[cell], lit: this.val[cell] === 1 ? 2 * cell + 1 : 2 * cell });
    }
    return { baseF, baseE, assigns, line: isRow ? this.rowLines[idx] : this.colLines[idx] };
  }
  forceTest(la, subset, cellPos, value) {
    this.lineSolves++;
    let F = la.baseF, E = la.baseE;
    for (const a of subset) { if (a.value === 1) F |= BITS[a.pos]; else E |= BITS[a.pos]; }
    const res = la.line.solve(F, E);
    if (!res) return true;
    return value === 1 ? (res[0] & BITS[cellPos]) !== 0n : (res[1] & BITS[cellPos]) !== 0n;
  }
  contraTest(la, subset) {
    this.lineSolves++;
    let F = la.baseF, E = la.baseE;
    for (const a of subset) { if (a.value === 1) F |= BITS[a.pos]; else E |= BITS[a.pos]; }
    return la.line.solve(F, E) === null;
  }
  // Shrink a GAC explanation to a small core that still forces the cell.
  trimReason(gr) {
    if (gr.trimmed) return;
    gr.trimmed = true;
    if (gr.tail.length <= 8) return;
    const la = this.lineAssigns(gr.lineIdx);
    const isRow = gr.lineIdx < this.h;
    const cellPos = isRow ? gr.cell % this.w : (gr.cell / this.w) | 0;
    // Assignments in the stored tail (they are a subset of la.assigns).
    const tailSet = new Set(gr.tail);
    let subset = la.assigns.filter((a) => tailSet.has(a.lit));
    if (!this.forceTest(la, subset, cellPos, gr.value)) return; // keep original tail
    for (const D of [8, 20]) {
      const win = subset.filter((a) => Math.abs(a.pos - cellPos) <= D);
      if (win.length < subset.length && this.forceTest(la, win, cellPos, gr.value)) { subset = win; break; }
    }
    if (subset.length <= 8) {
      for (let i = subset.length - 1; i >= 0; i--) {
        const trial = subset.filter((_, j) => j !== i);
        if (this.forceTest(la, trial, cellPos, gr.value)) subset = trial;
      }
    }
    gr.tail = Int32Array.from(subset.map((a) => a.lit));
  }
  trimConflict(conflict) {
    if (conflict.lineIdx === undefined) return conflict;
    const la = this.lineAssigns(conflict.lineIdx);
    let subset = la.assigns.slice();
    if (subset.length <= 4) return conflict;
    if (!this.contraTest(la, subset)) return conflict;
    // ddmin-lite: remove chunks while the remainder still contradicts.
    let tests = 0;
    let chunk = Math.ceil(subset.length / 2);
    while (chunk >= 1 && tests < 24) {
      let i = 0;
      while (i < subset.length && tests < 24) {
        const trial = subset.filter((_, j) => j < i || j >= i + chunk);
        tests++;
        if (trial.length && this.contraTest(la, trial)) subset = trial;
        else i += chunk;
      }
      chunk = Math.floor(chunk / 2);
    }
    return { lits: subset.map((a) => a.lit), cid: -1, lineIdx: conflict.lineIdx };
  }
  analyze(conflict) {
    conflict = this.trimConflict(conflict);
    const learnt = [0];
    let pathC = 0;
    let p = -1;
    let idx = this.trail.length - 1;
    const seen = this.seen;
    let lits = conflict.lits;
    const levelsSeen = new Set();
    do {
      if (conflict.cid >= 0) {
        const c = this.clauses[conflict.cid];
        c.act += this.clauseInc;
        if (c.act > 1e20) { for (const cc of this.clauses) cc.act *= 1e-20; this.clauseInc *= 1e-20; }
      }
      for (let j = (p === -1 ? 0 : 1); j < lits.length; j++) {
        const lit = lits[j]; const v = lit >> 1;
        if (!seen[v] && this.level[v] > 0) {
          this.bumpVar(v);
          seen[v] = 1;
          if (this.level[v] >= this.decisionLevel()) pathC++;
          else { learnt.push(lit); levelsSeen.add(this.level[v]); }
        }
      }
      while (idx >= 0 && !seen[this.trail[idx]]) idx--;
      if (idx < 0) break;
      p = this.trail[idx]; idx--;
      seen[p] = 0; pathC--;
      const r = this.reason[p];
      if (r >= 0) { conflict = { lits: this.clauses[r].lits, cid: r }; lits = conflict.lits; }
      else if (r <= -2) { const gr = this.gacReasons[-r - 2]; this.trimReason(gr); lits = [gr.head, ...gr.tail]; conflict = { lits, cid: -1 }; }
      else { lits = []; conflict = { lits, cid: -1 }; }
    } while (pathC > 0);
    learnt[0] = this.val[p] === 1 ? 2 * p + 1 : 2 * p;
    const lbd = levelsSeen.size + 1;
    let backLevel = 0;
    for (let i = 1; i < learnt.length; i++) { const lv = this.level[learnt[i] >> 1]; if (lv > backLevel) backLevel = lv; }
    if (learnt.length > 1) {
      let mi = 1; for (let i = 2; i < learnt.length; i++) if (this.level[learnt[i] >> 1] > this.level[learnt[mi] >> 1]) mi = i;
      const t = learnt[1]; learnt[1] = learnt[mi]; learnt[mi] = t;
    }
    for (let i = 1; i < learnt.length; i++) seen[learnt[i] >> 1] = 0;
    return { learnt, lbd, backLevel };
  }
  reduceDB() {
    const locked = new Set();
    for (const v of this.trail) if (this.reason[v] >= 0) locked.add(this.reason[v]);
    const cand = [];
    for (let i = 0; i < this.clauses.length; i++) { const c = this.clauses[i]; if (c.learnt && !c.deleted && c.lbd > 2 && !locked.has(i)) cand.push(i); }
    cand.sort((a, b) => this.clauses[a].act - this.clauses[b].act);
    const del = Math.floor(cand.length / 2);
    for (let i = 0; i < del; i++) { this.clauses[cand[i]].deleted = true; this.clauses[cand[i]].lits = null; }
    for (let wI = 0; wI < this.watchers.length; wI++) { const ws = this.watchers[wI]; let j = 0; for (let i = 0; i < ws.length; i++) if (!this.clauses[ws[i]].deleted) ws[j++] = ws[i]; ws.length = j; }
    this.learntLimit = Math.floor(this.learntLimit * 1.1) + 100;
  }
  pickBranch() {
    for (;;) {
      const v = this.heapPopMax();
      if (v < 0) return -1;
      if (this.val[v] < 0) return v;
    }
  }
  bestPlacement(line, F, E, weights) {
    const { L, S, clue, k, base } = line;
    const NEG = -1e100;
    const dp = new Float64Array((L + 1) * S).fill(NEG);
    const bp = new Int8Array((L + 1) * S);
    dp[0] = 0;
    for (let i = 0; i < L; i++) {
      const can0 = !(F & BITS[i]), can1 = !(E & BITS[i]);
      const o = i * S, o2 = (i + 1) * S; const wgt = weights[i];
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        if (can0) {
          let v = dp[o + b]; if (v > dp[o2 + b]) { dp[o2 + b] = v; bp[o2 + b] = 0; }
          if (j < k) { v = dp[o + b + clue[j]]; if (v > dp[o2 + base[j + 1]]) { dp[o2 + base[j + 1]] = v; bp[o2 + base[j + 1]] = 0; } }
        }
        if (can1 && j < k) for (let r = 0; r < clue[j]; r++) { const v = dp[o + b + r] + wgt; if (v > dp[o2 + b + r + 1]) { dp[o2 + b + r + 1] = v; bp[o2 + b + r + 1] = 1; } }
      }
    }
    let s = base[k]; let best = dp[L * S + s];
    if (k > 0) { const s2 = base[k - 1] + clue[k - 1]; if (dp[L * S + s2] > best) { best = dp[L * S + s2]; s = s2; } }
    const place = new Int8Array(L);
    for (let i = L; i > 0; i--) {
      const choice = bp[i * S + s]; place[i - 1] = choice;
      if (choice === 1) s = s - 1;
      else {
        let pred = s;
        let isBase = false; for (let j = 1; j <= k; j++) if (base[j] === s) isBase = true;
        if (isBase) { const p2 = s - 1; if (dp[(i - 1) * S + p2] > dp[(i - 1) * S + pred]) pred = p2; }
        s = pred;
      }
    }
    return place;
  }
  computeGuide() {
    const rowC = [], colC = [];
    let bestLine = null, bestTotal = Infinity;
    for (let y = 0; y < this.h; y++) { const c = this.rowLines[y].count(this.rowF[y], this.rowE[y]); rowC.push(c); let u = 0; for (let x = 0; x < this.w; x++) if (this.val[y * this.w + x] < 0) u++; if (u && c.total < bestTotal) { bestTotal = c.total; bestLine = { isRow: true, idx: y }; } }
    for (let x = 0; x < this.w; x++) { const c = this.colLines[x].count(this.colF[x], this.colE[x]); colC.push(c); let u = 0; for (let y = 0; y < this.h; y++) if (this.val[y * this.w + x] < 0) u++; if (u && c.total < bestTotal) { bestTotal = c.total; bestLine = { isRow: false, idx: x }; } }
    if (!bestLine) return [];
    const guide = [];
    const logit = (m) => { m = Math.min(0.999, Math.max(0.001, m)); return Math.log(m / (1 - m)); };
    if (bestLine.isRow) {
      const y = bestLine.idx; const weights = new Float64Array(this.w);
      for (let x = 0; x < this.w; x++) weights[x] = logit(colC[x].marg[y]);
      const place = this.bestPlacement(this.rowLines[y], this.rowF[y], this.rowE[y], weights);
      const cells = [];
      for (let x = 0; x < this.w; x++) { const cell = y * this.w + x; if (this.val[cell] < 0) cells.push({ cell, value: place[x], unc: Math.abs(colC[x].marg[y] - 0.5) }); }
      cells.sort((a, b) => a.unc - b.unc);
      for (const c of cells) guide.push(c);
    } else {
      const x = bestLine.idx; const weights = new Float64Array(this.h);
      for (let y = 0; y < this.h; y++) weights[y] = logit(rowC[y].marg[x]);
      const place = this.bestPlacement(this.colLines[x], this.colF[x], this.colE[x], weights);
      const cells = [];
      for (let y = 0; y < this.h; y++) { const cell = y * this.w + x; if (this.val[cell] < 0) cells.push({ cell, value: place[y], unc: Math.abs(rowC[y].marg[x] - 0.5) }); }
      cells.sort((a, b) => a.unc - b.unc);
      for (const c of cells) guide.push(c);
    }
    return guide;
  }
  pickDecision() {
    if (this.assumptions) {
      while (this.assumpPtr < this.assumptions.length && this.val[this.assumptions[this.assumpPtr][0]] >= 0) this.assumpPtr++;
      if (this.assumpPtr < this.assumptions.length) {
        const [v, value] = this.assumptions[this.assumpPtr];
        return { cell: v, value };
      }
    }
    if (this.guideMode) {
      while (this.guide && this.guide.length) {
        const g = this.guide.shift();
        if (this.val[g.cell] < 0) return g;
      }
      this.guide = this.computeGuide();
      while (this.guide.length) {
        const g = this.guide.shift();
        if (this.val[g.cell] < 0) return g;
      }
    }
    const v = this.pickBranch();
    if (v < 0) return null;
    return { cell: v, value: this.polarity[v] };
  }
  luby(i) {
    let k = 1; while ((1 << k) - 1 < i) k++;
    if (i === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - (1 << (k - 1)) + 1);
  }
  solve(maxWork, maxConflicts) {
    for (let i = 0; i < this.h + this.w; i++) this.enqueueLine(i);
    { const c = this.propagate(); if (c) return 'unsat'; if (this.trail.length === this.N) return 'solved'; }
    this.assumpPtr = 0;
    let restarts = 0, conflictsAtRestart = 0, learntCount = 0;
    for (;;) {
      const conflict = this.propagate();
      if (conflict) {
        this.conflicts++;
        if (this.work() > maxWork || this.conflicts > maxConflicts) return 'budget';
        if (this.decisionLevel() === 0) return 'unsat';
        const { learnt, lbd, backLevel } = this.analyze(conflict);
        this.cancelUntil(backLevel);
        this.guide = [];
        if (learnt.length === 1) this.assign(learnt[0] >> 1, (learnt[0] & 1) === 0 ? 1 : 0, -1);
        else {
          const cid = this.addClause(learnt, true, lbd); learntCount++;
          this.assign(learnt[0] >> 1, (learnt[0] & 1) === 0 ? 1 : 0, cid);
        }
        this.varInc *= 1 / 0.95; this.clauseInc *= 1 / 0.999;
        if (learntCount > this.learntLimit) { this.reduceDB(); learntCount = this.clauses.filter((c) => c.learnt && !c.deleted).length; }
        if (this.conflicts - conflictsAtRestart >= 100 * this.luby(restarts + 1)) {
          restarts++; conflictsAtRestart = this.conflicts;
          this.cancelUntil(0);
        }
      } else {
        if (this.trail.length === this.N) return 'solved';
        const d = this.pickDecision();
        if (!d) return 'solved';
        this.trailLim.push(this.trail.length);
        this.decisions++;
        this.assign(d.cell, d.value, -1);
      }
    }
  }
  // Root probing: try cells both ways, apply failed literals and common
  // consequences at level 0. Candidates come from the lowest-placement lines.
  rootProbe(maxWork, maxRounds, linesPerRound) {
    for (let i = 0; i < this.h + this.w; i++) this.enqueueLine(i);
    const c0 = this.propagate();
    if (c0) return 'unsat';
    if (this.trail.length === this.N) return 'solved';
    for (let round = 0; round < maxRounds; round++) {
      if (this.work() > maxWork) return 'budget';
      const lc = [];
      for (let y = 0; y < this.h; y++) { const cc = this.rowLines[y].count(this.rowF[y], this.rowE[y]); let u = 0; for (let x = 0; x < this.w; x++) if (this.val[y * this.w + x] < 0) u++; if (u) lc.push({ isRow: true, idx: y, total: cc.total }); }
      for (let x = 0; x < this.w; x++) { const cc = this.colLines[x].count(this.colF[x], this.colE[x]); let u = 0; for (let y = 0; y < this.h; y++) if (this.val[y * this.w + x] < 0) u++; if (u) lc.push({ isRow: false, idx: x, total: cc.total }); }
      lc.sort((a, b) => a.total - b.total);
      const cells = []; const seenC = new Set();
      for (const l of lc.slice(0, linesPerRound)) {
        if (l.isRow) { for (let x = 0; x < this.w; x++) { const cell = l.idx * this.w + x; if (this.val[cell] < 0 && !seenC.has(cell)) { seenC.add(cell); cells.push(cell); } } }
        else { for (let y = 0; y < this.h; y++) { const cell = y * this.w + l.idx; if (this.val[cell] < 0 && !seenC.has(cell)) { seenC.add(cell); cells.push(cell); } } }
      }
      let moved = false;
      for (const cell of cells) {
        if (this.val[cell] >= 0) continue;
        if (this.work() > maxWork) return 'budget';
        this.trailLim.push(this.trail.length);
        this.assign(cell, 1, -1);
        const c1 = this.propagate();
        const snap1 = c1 ? null : this.val.slice();
        const solved1 = !c1 && this.trail.length === this.N;
        this.cancelUntil(0);
        if (solved1) { for (let v = 0; v < this.N; v++) if (snap1[v] >= 0 && this.val[v] < 0) this.assign(v, snap1[v], -1); return 'solved'; }
        this.trailLim.push(this.trail.length);
        this.assign(cell, 0, -1);
        const c2 = this.propagate();
        const snap2 = c2 ? null : this.val.slice();
        const solved2 = !c2 && this.trail.length === this.N;
        this.cancelUntil(0);
        if (solved2) { for (let v = 0; v < this.N; v++) if (snap2[v] >= 0 && this.val[v] < 0) this.assign(v, snap2[v], -1); return 'solved'; }
        if (c1 && c2) return 'unsat';
        if (c1) { for (let v = 0; v < this.N; v++) if (snap2[v] >= 0 && this.val[v] < 0) { this.assign(v, snap2[v], -1); moved = true; } }
        else if (c2) { for (let v = 0; v < this.N; v++) if (snap1[v] >= 0 && this.val[v] < 0) { this.assign(v, snap1[v], -1); moved = true; } }
        else { for (let v = 0; v < this.N; v++) if (this.val[v] < 0 && snap1[v] >= 0 && snap1[v] === snap2[v]) { this.assign(v, snap1[v], -1); moved = true; } }
        if (moved) {
          const cc = this.propagate();
          if (cc) return 'unsat';
          if (this.trail.length === this.N) return 'solved';
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }
  lineMessages(line, w1) {
    const { L, S, clue, k, base } = line;
    const fc = line._bf || (line._bf = new Float64Array((L + 1) * S));
    const bc = line._bb || (line._bb = new Float64Array((L + 1) * S));
    fc.fill(0); bc.fill(0); fc[0] = 1;
    for (let i = 0; i < L; i++) {
      const o = i * S, o2 = (i + 1) * S; const a1 = w1[i], a0 = 1 - w1[i];
      let sum = 0;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        fc[o2 + b] += fc[o + b] * a0;
        if (j < k) {
          fc[o2 + base[j + 1]] += fc[o + b + clue[j]] * a0;
          for (let r = 0; r < clue[j]; r++) fc[o2 + b + r + 1] += fc[o + b + r] * a1;
        }
      }
      for (let s = 0; s < S; s++) sum += fc[o2 + s];
      if (sum > 0) for (let s = 0; s < S; s++) fc[o2 + s] /= sum;
    }
    bc[L * S + base[k]] = 1; if (k > 0) bc[L * S + base[k - 1] + clue[k - 1]] = 1;
    for (let i = L - 1; i >= 0; i--) {
      const o = i * S, o2 = (i + 1) * S; const a1 = w1[i], a0 = 1 - w1[i];
      let sum = 0;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        bc[o + b] += bc[o2 + b] * a0;
        if (j < k) {
          bc[o + b + clue[j]] += bc[o2 + base[j + 1]] * a0;
          for (let r = 0; r < clue[j]; r++) bc[o + b + r] += bc[o2 + b + r + 1] * a1;
        }
      }
      for (let s = 0; s < S; s++) sum += bc[o + s];
      if (sum > 0) for (let s = 0; s < S; s++) bc[o + s] /= sum;
    }
    const msg = new Float64Array(L);
    for (let i = 0; i < L; i++) {
      const o = i * S, o2 = (i + 1) * S;
      let m0 = 0, m1 = 0;
      for (let j = 0; j <= k; j++) {
        const b = base[j];
        m0 += fc[o + b] * bc[o2 + b];
        if (j < k) {
          m0 += fc[o + b + clue[j]] * bc[o2 + base[j + 1]];
          for (let r = 0; r < clue[j]; r++) m1 += fc[o + b + r] * bc[o2 + b + r + 1];
        }
      }
      const s = m0 + m1; msg[i] = s > 0 ? m1 / s : 0.5;
    }
    return msg;
  }
  // Belief propagation over the row/column factor graph. Assigned cells are
  // held fixed. Optional reinforcement (gamma growing per iteration) biases
  // messages toward current beliefs, escaping wrong BP fixed points.
  runBP(iters, damping, seed, noise, gammaInc = 0) {
    const { w, h } = this;
    const rMsg = new Float64Array(this.N).fill(0.5), cMsg = new Float64Array(this.N).fill(0.5);
    if (noise > 0) {
      let a = seed >>> 0;
      const rand = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
      for (let i = 0; i < this.N; i++) { rMsg[i] = 0.5 + (rand() - 0.5) * noise; cMsg[i] = 0.5 + (rand() - 0.5) * noise; }
    }
    const belief = new Float64Array(this.N).fill(0.5);
    let gamma = 0;
    for (let it = 0; it < iters; it++) {
      this.bpWork += (w + h) * 12; this.bpIters++;
      for (let y = 0; y < h; y++) {
        const w1 = new Float64Array(w);
        for (let x = 0; x < w; x++) { const cell = y * w + x; w1[x] = this.val[cell] >= 0 ? this.val[cell] : cMsg[cell]; }
        const m = this.lineMessages(this.rowLines[y], w1);
        for (let x = 0; x < w; x++) { const cell = y * w + x; if (this.val[cell] < 0) rMsg[cell] = damping * rMsg[cell] + (1 - damping) * m[x]; }
      }
      for (let x = 0; x < w; x++) {
        const w1 = new Float64Array(h);
        for (let y = 0; y < h; y++) { const cell = y * w + x; w1[y] = this.val[cell] >= 0 ? this.val[cell] : rMsg[cell]; }
        const m = this.lineMessages(this.colLines[x], w1);
        for (let y = 0; y < h; y++) { const cell = y * w + x; if (this.val[cell] < 0) cMsg[cell] = damping * cMsg[cell] + (1 - damping) * m[y]; }
      }
      let maxChange = 0;
      for (let i = 0; i < this.N; i++) {
        if (this.val[i] >= 0) { belief[i] = this.val[i]; continue; }
        const a = rMsg[i] * cMsg[i], b = (1 - rMsg[i]) * (1 - cMsg[i]); const nb = a / (a + b);
        const ch = Math.abs(nb - belief[i]); if (ch > maxChange) maxChange = ch;
        belief[i] = nb;
      }
      if (gamma > 0) {
        for (let i = 0; i < this.N; i++) {
          if (this.val[i] >= 0) continue;
          const b = belief[i];
          const f1 = Math.pow(b, gamma), f0 = Math.pow(1 - b, gamma);
          let v = rMsg[i] * f1, u = (1 - rMsg[i]) * f0; rMsg[i] = v / (v + u);
          v = cMsg[i] * f1; u = (1 - cMsg[i]) * f0; cMsg[i] = v / (v + u);
        }
      }
      gamma += gammaInc;
      if (maxChange < 1e-6 && gammaInc === 0) break;
    }
    return belief;
  }
  applyBP(belief) {
    for (let v = 0; v < this.N; v++) {
      this.polarity[v] = belief[v] >= 0.5 ? 1 : 0;
      this.activity[v] = (1 - Math.abs(2 * belief[v] - 1)) * 100 + 0.001;
      if (this.heapPos[v] >= 0) this.heapUp(this.heapPos[v]);
    }
    this.belief = belief;
  }
  gridText() {
    const rows = [];
    for (let y = 0; y < this.h; y++) { let s = ''; for (let x = 0; x < this.w; x++) s += this.val[y * this.w + x] === 1 ? '#' : '.'; rows.push(s); }
    return rows.join('\n') + '\n';
  }
}

function verify(p, val) {
  const clue = (a) => { const o = []; let r = 0; for (const c of a) { if (c) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.h; y++) { const row = []; for (let x = 0; x < p.w; x++) row.push(val[y * p.w + x] === 1 ? 1 : 0); if (!eq(clue(row), p.rows[y])) return false; }
  for (let x = 0; x < p.w; x++) { const col = []; for (let y = 0; y < p.h; y++) col.push(val[y * p.w + x] === 1 ? 1 : 0); if (!eq(clue(col), p.cols[x])) return false; }
  return true;
}

const GLOBAL_BUDGET = 2400000;
let globalWork = 0;

function tierCap(cells) {
  if (cells <= 800) return 180000;
  if (cells <= 2500) return 500000;
  return 1000000;
}

// Attempt 1: GAC + probing (small/medium) + BP consensus assumptions + CDCL.
function attempt1(p, cap) {
  const S = new Solver(p);
  const startWork = globalWork;
  const budget = () => cap - (globalWork - startWork);
  const sync = () => { /* work is read from S directly below */ };
  const workLeft = () => cap - S.work();
  for (let i = 0; i < S.h + S.w; i++) S.enqueueLine(i);
  const c = S.propagate();
  if (c) { globalWork += S.work(); return null; }
  if (S.trail.length === S.N) { globalWork += S.work(); return verify(p, S.val) ? S.gridText() : null; }
  if (S.N <= 2500) {
    const pr = S.rootProbe(Math.min(S.work() + 180000, cap * 0.4), 4, 24);
    if (pr === 'solved') { globalWork += S.work(); return verify(p, S.val) ? S.gridText() : null; }
    if (pr === 'unsat') { globalWork += S.work(); return null; }
  }
  const runs = [[0.3, 1, 0], [0.15, 2, 0.25], [0.5, 3, 0.25]];
  const beliefs = runs.map(([d, s, n]) => S.runBP(50, d, s, n));
  const assumptions = [];
  for (let v = 0; v < S.N; v++) {
    if (S.val[v] >= 0) continue;
    let mn = 1, mx = 0;
    for (const b of beliefs) { if (b[v] < mn) mn = b[v]; if (b[v] > mx) mx = b[v]; }
    if (mn >= 0.99) assumptions.push([v, 1]);
    else if (mx <= 0.01) assumptions.push([v, 0]);
  }
  const conf = (v) => { let mn = 1, mx = 0; for (const b of beliefs) { if (b[v] < mn) mn = b[v]; if (b[v] > mx) mx = b[v]; } return Math.max(mn, 1 - mx); };
  assumptions.sort((a, b) => conf(b[0]) - conf(a[0]));
  S.applyBP(beliefs[0]);
  S.assumptions = assumptions;
  S.guideMode = false;
  const r = S.solve(cap, 60000);
  globalWork += S.work();
  if (r === 'solved' && verify(p, S.val)) return S.gridText();
  return null;
}

// Local search on the min-flips cost (sum over lines of the edit distance
// to the clue). Starts from the BP-rounded grid; returns the best grid and
// its cost. Deterministic (seeded RNG, iteration budget).
function localSearch(p, initGrid, maxIters, seed) {
  const { w, h } = p;
  const rowLines = p.rows.map((c) => new Line(c, w));
  const colLines = p.cols.map((c) => new Line(c, h));
  let a = seed >>> 0;
  const rand = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const grid = initGrid.slice();
  const rowCost = new Float64Array(h), colCost = new Float64Array(w);
  let total = 0;
  for (let y = 0; y < h; y++) { rowCost[y] = rowLines[y].minFlips(grid, y * w, 1); total += rowCost[y]; }
  for (let x = 0; x < w; x++) { colCost[x] = colLines[x].minFlips(grid, x, w); total += colCost[x]; }
  let best = grid.slice(), bestCost = total;
  const tabu = new Int32Array(w * h).fill(-1000000000);
  const candCell = new Int32Array(Math.max(w, h));
  const candDelta = new Float64Array(Math.max(w, h));
  let sinceBest = 0;
  const flip = (cell) => {
    const x = cell % w, y = (cell / w) | 0;
    grid[cell] ^= 1;
    total -= rowCost[y] + colCost[x];
    rowCost[y] = rowLines[y].minFlips(grid, y * w, 1);
    colCost[x] = colLines[x].minFlips(grid, x, w);
    total += rowCost[y] + colCost[x];
  };
  for (let it = 0; it < maxIters; it++) {
    if (total === 0) return { grid, cost: 0, iters: it };
    if (total < bestCost) { bestCost = total; best = grid.slice(); sinceBest = 0; } else sinceBest++;
    // pick a violated line weighted by cost
    let sum = 0;
    for (let y = 0; y < h; y++) sum += rowCost[y];
    for (let x = 0; x < w; x++) sum += colCost[x];
    let r = rand() * sum, isRow = true, idx = 0;
    for (let y = 0; y < h; y++) { r -= rowCost[y]; if (r <= 0) { isRow = true; idx = y; break; } }
    if (r > 0) for (let x = 0; x < w; x++) { r -= colCost[x]; if (r <= 0) { isRow = false; idx = x; break; } }
    const L = isRow ? w : h;
    let bestDelta = Infinity, nCand = 0;
    for (let i = 0; i < L; i++) {
      const cell = isRow ? idx * w + i : i * w + idx;
      const x = cell % w, y = (cell / w) | 0, v = grid[cell];
      const rA0 = rowLines[y].A0[x], rA1 = rowLines[y].A1[x];
      const newR = v === 0 ? Math.min(rA1 - 1, rA0 + 1) : Math.min(rA0 - 1, rA1 + 1);
      const cA0 = colLines[x].A0[y], cA1 = colLines[x].A1[y];
      const newC = v === 0 ? Math.min(cA1 - 1, cA0 + 1) : Math.min(cA0 - 1, cA1 + 1);
      const delta = (newR - rowCost[y]) + (newC - colCost[x]);
      candCell[nCand] = cell; candDelta[nCand] = delta; nCand++;
      if (delta < bestDelta) bestDelta = delta;
    }
    let cell;
    if (rand() < 0.12) {
      cell = candCell[(rand() * nCand) | 0];
    } else {
      let ties = 0;
      for (let i = 0; i < nCand; i++) if (candDelta[i] === bestDelta) ties++;
      let pick = (rand() * ties) | 0; cell = candCell[0];
      for (let i = 0; i < nCand; i++) if (candDelta[i] === bestDelta) { if (pick === 0) { cell = candCell[i]; break; } pick--; }
      if (it - tabu[cell] < 12 && total + bestDelta >= bestCost) {
        let bd2 = Infinity, c2 = -1;
        for (let i = 0; i < nCand; i++) if (it - tabu[candCell[i]] >= 12 && candDelta[i] < bd2) { bd2 = candDelta[i]; c2 = candCell[i]; }
        if (c2 >= 0) cell = c2;
      }
    }
    tabu[cell] = it;
    flip(cell);
    if (sinceBest > 3000) {
      grid.set(best);
      total = 0;
      for (let y = 0; y < h; y++) { rowCost[y] = rowLines[y].minFlips(grid, y * w, 1); total += rowCost[y]; }
      for (let x = 0; x < w; x++) { colCost[x] = colLines[x].minFlips(grid, x, w); total += colCost[x]; }
      const kicks = 8 + Math.min(40, bestCost);
      for (let k2 = 0; k2 < kicks; k2++) flip((rand() * w * h) | 0);
      sinceBest = 0;
    }
  }
  return { grid: best, cost: bestCost, iters: maxIters };
}

// Attempt 2: local search from the BP grid, CDCL on LS/BP consensus
// assumptions, then line-guided CDCL.
function attempt2(p, cap) {
  const startGlobal = globalWork;
  const used = () => globalWork - startGlobal;
  // Slice A: reinforcement BP assumptions + CDCL
  {
    const S = new Solver(p);
    for (let i = 0; i < S.h + S.w; i++) S.enqueueLine(i);
    const c = S.propagate();
    if (!c && S.trail.length < S.N) {
      const b = S.runBP(140, 0.3, 5, 0.2, 0.02);
      const assumptions = [];
      for (let v = 0; v < S.N; v++) {
        if (S.val[v] >= 0) continue;
        if (b[v] >= 0.99) assumptions.push([v, 1]);
        else if (b[v] <= 0.01) assumptions.push([v, 0]);
      }
      const conf = (v) => Math.abs(b[v] - 0.5);
      assumptions.sort((a2, b2) => conf(b2[0]) - conf(a2[0]));
      S.applyBP(b);
      S.assumptions = assumptions;
      S.guideMode = false;
      const r = S.solve(cap * 0.35, 80000);
      globalWork += S.work();
      if (r === 'solved' && verify(p, S.val)) return S.gridText();
    } else {
      globalWork += S.work();
      if (!c && S.trail.length === S.N && verify(p, S.val)) return S.gridText();
    }
  }
  // BP beliefs + local search
  let belief = null, lsGrid = null;
  {
    const S = new Solver(p);
    for (let i = 0; i < S.h + S.w; i++) S.enqueueLine(i);
    const c = S.propagate();
    if (!c && S.trail.length < S.N) {
      belief = S.runBP(60, 0.25, 11, 0.1);
      globalWork += S.work();
      const init = new Int8Array(p.w * p.h);
      for (let i = 0; i < init.length; i++) init[i] = S.val[i] >= 0 ? S.val[i] : (belief[i] >= 0.5 ? 1 : 0);
      const lsIters = Math.max(15000, Math.floor(Math.max(0, cap * 0.6 - used()) / 4));
      const ls = localSearch(p, init, lsIters, 4242);
      globalWork += ls.iters * 4;
      lsGrid = ls.grid;
      if (ls.cost === 0) {
        const val = new Int8Array(p.w * p.h);
        for (let i = 0; i < val.length; i++) val[i] = ls.grid[i];
        if (verify(p, val)) {
          const rows = [];
          for (let y = 0; y < p.h; y++) { let s = ''; for (let x = 0; x < p.w; x++) s += ls.grid[y * p.w + x] ? '#' : '.'; rows.push(s); }
          return rows.join('\n') + '\n';
        }
      }
    } else {
      globalWork += S.work();
      if (!c && S.trail.length === S.N && verify(p, S.val)) return S.gridText();
    }
  }
  // CDCL with assumptions where LS grid and BP belief agree confidently
  if (belief && lsGrid && used() < cap * 0.9) {
    const S = new Solver(p);
    for (let i = 0; i < S.h + S.w; i++) S.enqueueLine(i);
    const c = S.propagate();
    if (!c) {
      const assumptions = [];
      for (let v = 0; v < S.N; v++) {
        if (S.val[v] >= 0) continue;
        const bv = belief[v] >= 0.5 ? 1 : 0;
        if (lsGrid[v] === bv && (belief[v] > 0.9 || belief[v] < 0.1)) assumptions.push([v, bv]);
      }
      const conf = (v) => Math.abs(belief[v] - 0.5);
      assumptions.sort((a2, b2) => conf(b2[0]) - conf(a2[0]));
      // polarity from LS grid
      for (let v = 0; v < S.N; v++) { S.polarity[v] = lsGrid[v]; S.activity[v] = (1 - Math.abs(2 * belief[v] - 1)) * 100 + 0.001; if (S.heapPos[v] >= 0) S.heapUp(S.heapPos[v]); }
      S.assumptions = assumptions;
      S.guideMode = false;
      const r = S.solve(Math.max(50000, cap * 0.85 - used()), 80000);
      globalWork += S.work();
      if (r === 'solved' && verify(p, S.val)) return S.gridText();
    } else globalWork += S.work();
  }
  // Line-guided CDCL
  if (used() < cap) {
    const S = new Solver(p);
    for (let i = 0; i < S.h + S.w; i++) S.enqueueLine(i);
    const c = S.propagate();
    if (!c && S.trail.length < S.N) {
      const b2 = S.runBP(60, 0.3, 7, 0.1);
      S.applyBP(b2);
      S.assumptions = null;
      S.guideMode = true;
      const r = S.solve(Math.max(50000, cap - used()), 120000);
      globalWork += S.work();
      if (r === 'solved' && verify(p, S.val)) return S.gridText();
    } else {
      globalWork += S.work();
      if (!c && S.trail.length === S.N && verify(p, S.val)) return S.gridText();
    }
  }
  return null;
}

function solvePuzzle(p) {
  const cells = p.w * p.h;
  const cap1 = Math.min(tierCap(cells), Math.max(50000, GLOBAL_BUDGET - globalWork));
  const r1 = attempt1(p, cap1);
  if (r1) return r1;
  return null; // second pass handled by caller via solvePuzzle2
}

function solvePuzzle2(p, cap) {
  if (cap <= 20000) return null;
  return attempt2(p, cap);
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
const results = new Map();
// Pass 1 in ascending size order so easy instances bank their points first.
const order = [...puzzles].sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
for (const { id, p } of order) {
  const r = solvePuzzle(p);
  if (r) results.set(id, r);
}
// Pass 2 for anything unsolved, splitting the remaining work.
{
  const unsolved = order.filter(({ id }) => !results.has(id));
  unsolved.forEach(({ id, p }, i) => {
    const remaining = GLOBAL_BUDGET - globalWork;
    const cap = Math.floor(remaining / (unsolved.length - i));
    const r = solvePuzzle2(p, cap);
    if (r) results.set(id, r);
  });
}
for (const { id, p } of puzzles) {
  mkdirSync(join(O, id), { recursive: true });
  const text = results.get(id) ?? Array.from({ length: p.h }, () => '.'.repeat(p.w)).join('\n') + '\n';
  writeFileSync(join(O, id, 'solution.txt'), text);
}
