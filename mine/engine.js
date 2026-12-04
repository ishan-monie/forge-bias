/* Browser version of the bias-removal pipeline in forge_bias.py, for the "Your word lists" tab.
 *
 * Same maths as the Python (see the matching functions there): bias score = mean cosine to the positive words minus
 * to the negative words; category gap = highest minus lowest group score; the eight ways of removing a category's bias.
 * Differences from the Python run behind the other tabs, all small:
 *   - vectors are stored as 16-bit floats and only for the 50,000 most frequent words (plus every built-in group word);
 *   - INLP's 3 cross-validation folds and the random control's directions come from a different random number generator
 *     (numpy's is not available here), so those two can differ in the last digits;
 * Works in the browser (window.ForgeEngine) and in node (module.exports) so it can be tested against the Python results.
 */
(function (root) {
  "use strict";

  // ---- small linear algebra on Float64Array rows -------------------------------------------------------------
  const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
  const norm = a => Math.sqrt(dot(a, a));
  const unit = a => { const n = norm(a) || 1, o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] / n; return o; };
  const meanOf = rows => { const o = new Float64Array(rows[0].length); for (const r of rows) for (let i = 0; i < o.length; i++) o[i] += r[i]; for (let i = 0; i < o.length; i++) o[i] /= rows.length; return o; };
  const sub = (a, b) => { const o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] - b[i]; return o; };
  const add = (a, b) => { const o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] + b[i]; return o; };
  const scale = (a, s) => { const o = new Float64Array(a.length); for (let i = 0; i < a.length; i++) o[i] = a[i] * s; return o; };
  const zeros = (r, c) => Array.from({ length: r }, () => new Float64Array(c));
  const transpose = A => { const r = A.length, c = A[0].length, T = zeros(c, r); for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) T[j][i] = A[i][j]; return T; };
  const matmul = (A, B) => { const n = A.length, m = B.length, p = B[0].length, C = zeros(n, p); for (let i = 0; i < n; i++) for (let k = 0; k < m; k++) { const a = A[i][k]; if (a === 0) continue; const Bk = B[k], Ci = C[i]; for (let j = 0; j < p; j++) Ci[j] += a * Bk[j]; } return C; };
  const matvec = (A, v) => { const o = new Float64Array(A.length); for (let i = 0; i < A.length; i++) o[i] = dot(A[i], v); return o; };

  // Symmetric eigendecomposition by cyclic Jacobi. Returns {values (descending), vectors: array of eigenvectors (rows)}.
  function eigh(S) {
    const n = S.length, A = S.map(r => Float64Array.from(r)), V = zeros(n, n);
    for (let i = 0; i < n; i++) V[i][i] = 1;
    for (let sweep = 0; sweep < 60; sweep++) {
      let off = 0, tot = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const x = A[i][j] * A[i][j]; tot += x; if (i !== j) off += x; }
      if (off <= 1e-22 * (tot || 1)) break;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq), t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => A[b][b] - A[a][a]);
    return { values: order.map(i => A[i][i]), vectors: order.map(i => Float64Array.from({ length: n }, (_, k) => V[k][i])) };
  }

  // SVD of a short, wide matrix M (n x d, n small): returns {s, vt} with vt rows = right singular vectors, s descending.
  function svdWide(M) {
    const n = M.length, G = zeros(n, n);
    for (let i = 0; i < n; i++) for (let j = i; j < n; j++) G[i][j] = G[j][i] = dot(M[i], M[j]);
    const { values, vectors } = eigh(G), s = values.map(v => Math.sqrt(Math.max(v, 0))), vt = [];
    for (let i = 0; i < n; i++) {
      const v = new Float64Array(M[0].length);
      if (s[i] > 0) for (let r = 0; r < n; r++) { const u = vectors[i][r]; if (u !== 0) for (let k = 0; k < v.length; k++) v[k] += u * M[r][k]; }
      if (s[i] > 0) for (let k = 0; k < v.length; k++) v[k] /= s[i];
      vt.push(v);
    }
    return { s, vt };
  }
  const rankOf = s => s.filter(x => x > s[0] * 1e-6).length;

  // Solve A X = B for X (A: n x n, B: n x m) by Gaussian elimination with partial pivoting.
  function solve(A, B) {
    const n = A.length, m = B[0].length, M = A.map((r, i) => { const o = new Float64Array(n + m); o.set(r); o.set(B[i], n); return o; });
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      const d = M[c][c];
      for (let r = c + 1; r < n; r++) { const f = M[r][c] / d; if (f !== 0) for (let k = c; k < n + m; k++) M[r][k] -= f * M[c][k]; }
    }
    const X = zeros(n, m);
    for (let j = 0; j < m; j++) for (let i = n - 1; i >= 0; i--) { let s = M[i][n + j]; for (let k = i + 1; k < n; k++) s -= M[i][k] * X[k][j]; X[i][j] = s / M[i][i]; }
    return X;
  }

  // deterministic random numbers (numpy's generator is not available in the browser)
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());
  function crc32(str) { let c, crc = 0xFFFFFFFF; for (let i = 0; i < str.length; i++) { c = (crc ^ str.charCodeAt(i)) & 0xFF; for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0xEDB88320 : c >>> 1; crc = (crc >>> 8) ^ c; } return (crc ^ 0xFFFFFFFF) >>> 0; }

  // Gram-Schmidt: orthonormal rows spanning the given rows (rows that add nothing are dropped)
  function orthonormalize(rows, tol = 1e-9) {
    const out = [];
    for (const r of rows) { let v = Float64Array.from(r); for (let pass = 0; pass < 2; pass++) for (const b of out) { const c = dot(v, b); for (let i = 0; i < v.length; i++) v[i] -= c * b[i]; } const n = norm(v); if (n > tol) out.push(scale(v, 1 / n)); }
    return out;
  }
  const removeSpan = (v, basis) => { const o = Float64Array.from(v); for (const b of basis) { const c = dot(v, b); for (let i = 0; i < o.length; i++) o[i] -= c * b[i]; } return o; };
  const project = (v, basis) => { const o = new Float64Array(v.length); for (const b of basis) { const c = dot(v, b); for (let i = 0; i < o.length; i++) o[i] += c * b[i]; } return o; };

  // ---- the pipeline -----------------------------------------------------------------------------------------
  const PARTIAL_STRENGTH = 0.5, RANDOM_DRAWS = 10;
  const METRICS = ["valence", "competence"];

  function decodeF16(u16) {
    const out = new Float32Array(u16.length), mant = new Float32Array(1024);
    for (let i = 0; i < 1024; i++) mant[i] = i / 1024;
    for (let i = 0; i < u16.length; i++) {
      const h = u16[i], e = (h >> 10) & 31, m = h & 1023, sgn = h & 0x8000 ? -1 : 1;
      out[i] = e === 0 ? sgn * Math.pow(2, -14) * mant[m] : e === 31 ? (m ? NaN : sgn * Infinity) : sgn * Math.pow(2, e - 15) * (1 + mant[m]);
    }
    return out;
  }

  class Engine {
    // buf: ArrayBuffer of float16 vectors, meta: the json written by make_vocab.py
    constructor(buf, meta) {
      this.dim = meta.dim; this.words = meta.words; this.meta = meta;
      this.data = decodeF16(new Uint16Array(buf));
      this.index = new Map(meta.words.map((w, i) => [w, i]));
      this.toppc = { mu: Float64Array.from(meta.toppc.mu), B: meta.toppc.B.map(r => Float64Array.from(r)) };
    }
    has(w) { return this.index.has(w); }
    vec(w) { const i = this.index.get(w), d = this.dim, o = new Float64Array(d); for (let k = 0; k < d; k++) o[k] = this.data[i * d + k]; return o; }

    // spec: [{cat, group, words}] in display order. Returns the usable groups (words found in the vocabulary, sorted, unique) and the words dropped.
    prepare(spec, concepts) {
      const groups = [], dropped = {};
      for (const s of spec) {
        const ok = [], bad = [];
        for (const w of s.words) (this.has(w) ? ok : bad).push(w);        // duplicates are kept, as in the Python pipeline
        if (bad.length) dropped[s.cat + " / " + s.group] = bad;
        groups.push({ cat: s.cat, group: s.group, words: ok.sort() });
      }
      const con = {}, cdrop = {};
      for (const k of Object.keys(concepts)) { con[k] = concepts[k].filter(w => this.has(w)); cdrop[k] = concepts[k].filter(w => !this.has(w)); }
      const empty = groups.filter(g => !g.words.length).map(g => g.cat + " / " + g.group);
      return { groups: groups.filter(g => g.words.length), concepts: con, dropped, conceptDropped: cdrop, empty };
    }

    // sets: {g: [rows per group], c: {name: rows}} -> transform every row with fn
    vectors(P, dropIndex) {
      const g = P.groups.map(x => {
        let w = x.words; if (dropIndex != null && w.length >= 2) { const j = dropIndex % w.length; w = w.filter((_, i) => i !== j); }
        return w.map(t => this.vec(t));
      });
      const c = {}; for (const k of Object.keys(P.concepts)) c[k] = P.concepts[k].map(t => this.vec(t));
      return { g, c };
    }
  }

  const mapAll = (V, fn) => ({ g: V.g.map(rows => rows.map(fn)), c: Object.fromEntries(Object.entries(V.c).map(([k, rows]) => [k, rows.map(fn)])) });
  const meanUnit = rows => meanOf(rows.map(unit));
  function scores(V) {
    const cm = {}; for (const k of Object.keys(V.c)) cm[k] = meanUnit(V.c[k]);
    const out = { valence: [], competence: [] };
    for (const rows of V.g) {
      const m = meanUnit(rows);
      out.valence.push(dot(m, cm.good) - dot(m, cm.bad));
      out.competence.push(dot(m, cm.competent) - dot(m, cm.incompetent));
    }
    return out;
  }

  function distinctCentroids(V, idx) {           // idx: indices of the category's groups
    const seen = new Set(), keep = [], cents = [];
    for (const gi of idx) {
      const c = meanUnit(V.g[gi]), key = Array.from(c, x => Math.round(x * 1e6)).join(",");
      if (seen.has(key)) continue; seen.add(key); keep.push(gi); cents.push(c);
    }
    return { keep, cents };
  }
  function categorySubspace(V, idx, k) {
    const { cents } = distinctCentroids(V, idx);
    if (cents.length < 2) return null;
    const mu = meanOf(cents), C = cents.map(c => sub(c, mu)), { s, vt } = svdWide(C), rank = rankOf(s), use = k == null ? rank : Math.min(k, rank);
    return vt.slice(0, use);
  }

  function ridgeW(X, y, C, lam) {                 // d x C weights; X rows are samples
    const n = X.length, d = X[0].length, XtX = zeros(d, d), Y = zeros(n, C), colMean = new Float64Array(C);
    for (let i = 0; i < n; i++) { Y[i][y[i]] = 1; colMean[y[i]] += 1 / n; }
    for (let i = 0; i < n; i++) for (let j = 0; j < C; j++) Y[i][j] -= colMean[j];
    for (const x of X) for (let a = 0; a < d; a++) { const xa = x[a]; if (xa === 0) continue; const row = XtX[a]; for (let b = 0; b < d; b++) row[b] += xa * x[b]; }
    for (let a = 0; a < d; a++) XtX[a][a] += lam;
    const XtY = zeros(d, C);
    for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) { const xa = X[i][a]; for (let j = 0; j < C; j++) XtY[a][j] += xa * Y[i][j]; }
    return solve(XtX, XtY);
  }
  function cvAccuracy(X, y, C, folds = 3) {
    const n = X.length, r = rng(0), idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    let ok = 0;
    for (let f = 0; f < folds; f++) {
      const te = idx.filter((_, i) => i % folds === f), tr = idx.filter((_, i) => i % folds !== f);
      const W = ridgeW(tr.map(i => X[i]), tr.map(i => y[i]), C, 0.5), d = X[0].length;
      for (const i of te) { let best = 0, bv = -Infinity; for (let j = 0; j < C; j++) { let s = 0; for (let a = 0; a < d; a++) s += X[i][a] * W[a][j]; if (s > bv) { bv = s; best = j; } } if (best === y[i]) ok++; }
    }
    return ok / n;
  }
  function inlpBasis(V, idx) {
    const { keep } = distinctCentroids(V, idx), C = keep.length, X = [], y = [];
    keep.forEach((gi, i) => { for (const r of V.g[gi]) { X.push(unit(r)); y.push(i); } });
    const counts = new Array(C).fill(0); y.forEach(v => counts[v]++);
    const base = Math.max(...counts) / y.length; let basis = [];
    for (let it = 0; it < 10; it++) {
      const Xp = basis.length ? X.map(x => removeSpan(x, basis)) : X;
      if (it > 0 && cvAccuracy(Xp, y, C) <= base + 0.05) break;
      const W = ridgeW(Xp, y, C, 0.5), { s, vt } = svdWide(transpose(W)), r = rankOf(s);
      const added = vt.slice(0, r).map(v => removeSpan(v, basis));
      basis = orthonormalize([...basis, ...added]);
    }
    return basis;
  }
  function leaceEraser(V, idx, ridge = 0.1) {
    const { keep } = distinctCentroids(V, idx), C = keep.length, X = [], y = [];
    keep.forEach((gi, i) => { for (const r of V.g[gi]) { X.push(r); y.push(i); } });
    const n = X.length, d = X[0].length, mu = meanOf(X), Xc = X.map(x => sub(x, mu)), Z = zeros(n, C), cm = new Float64Array(C);
    for (let i = 0; i < n; i++) { Z[i][y[i]] = 1; cm[y[i]] += 1 / n; }
    for (let i = 0; i < n; i++) for (let j = 0; j < C; j++) Z[i][j] -= cm[j];
    const Sxx = zeros(d, d), Sxz = zeros(d, C);
    for (let i = 0; i < n; i++) { const x = Xc[i]; for (let a = 0; a < d; a++) { const xa = x[a]; for (let b = 0; b < d; b++) Sxx[a][b] += xa * x[b] / n; for (let j = 0; j < C; j++) Sxz[a][j] += xa * Z[i][j] / n; } }
    let tr = 0; for (let a = 0; a < d; a++) tr += Sxx[a][a];
    for (let a = 0; a < d; a++) Sxx[a][a] += ridge * tr / d;
    const { values, vectors } = eigh(Sxx), U = vectors;   // U[k] = k-th eigenvector (row)
    const build = pw => { const M = zeros(d, d); for (let k = 0; k < d; k++) { const f = Math.pow(values[k], pw), u = U[k]; for (let a = 0; a < d; a++) { const ua = u[a] * f; for (let b = 0; b < d; b++) M[a][b] += ua * u[b]; } } return M; };
    const Wh = build(-0.5), Whi = build(0.5), A = matmul(Wh, Sxz);   // d x C
    const { s, vt } = svdWide(transpose(A)), rank = rankOf(s);       // vt rows = left singular vectors of A
    const Q = vt.slice(0, rank), QtWh = matmul(Q, Wh), QQtWh = matmul(transpose(Q), QtWh);
    return { E: matmul(Whi, QQtWh), mu, rank };
  }

  function hardDebias(V, basis, idx) {
    const out = mapAll(V, v => removeSpan(v, basis));
    const cents = idx.map(gi => meanOf(V.g[gi])), seen = new Set(), uniq = [];
    for (const c of cents) { const key = Array.from(c, x => Math.round(x * 1e6)).join(","); if (!seen.has(key)) { seen.add(key); uniq.push(c); } }
    const mu = meanOf(uniq), nu = sub(mu, project(mu, basis)), pm = project(mu, basis);
    idx.forEach((gi, i) => {
      const c = cents[i], dev = sub(project(c, basis), pm), nd = norm(dev), a = Math.sqrt(Math.max(dot(c, c) - dot(nu, nu), 0));
      const newC = nd > 1e-9 ? add(nu, scale(dev, a / nd)) : nu, shift = sub(newC, c);
      out.g[gi] = V.g[gi].map(v => add(v, shift));
    });
    return out;
  }

  // Disparate Impact Remover (AIF360-style feature repair): per dimension, a value's quantile within its own group is mapped
  // to the same quantile of the median of the groups' distributions. Mirrors disparate_impact_remover() in forge_bias.py
  // (level = 1). Words of the category's own groups use their group's map; every other word uses the pooled map.
  const DIR_N = 100;
  function colSorted(rows) {
    const m = rows.length, d = rows[0].length, out = [];
    for (let j = 0; j < d; j++) { const c = new Float64Array(m); for (let i = 0; i < m; i++) c[i] = rows[i][j]; c.sort(); out.push(c); }
    return out;
  }
  function quantileAt(c, q) { const m = c.length, pos = q * (m - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, m - 1), f = pos - lo; return c[lo] * (1 - f) + c[hi] * f; }
  function dirMap(x, srt, med) {                     // srt: sorted sample of this dimension, med: its target quantile function (DIR_N + 1 points)
    const m = srt.length;
    if (x < srt[0]) return med[0] + (x - srt[0]);
    if (x > srt[m - 1]) return med[DIR_N] + (x - srt[m - 1]);
    let p = 0.5;
    if (m > 1) {
      let lo = 0, hi = m;                            // largest j with srt[j] <= x
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (srt[mid] <= x) lo = mid; else hi = mid; }
      p = lo >= m - 1 ? 1 : (lo + (x - srt[lo]) / (srt[lo + 1] - srt[lo])) / (m - 1);
    }
    const t = p * DIR_N, i = Math.min(Math.floor(t), DIR_N - 1), f = t - i;
    return med[i] * (1 - f) + med[i + 1] * f;
  }
  function dirRepair(V, idx) {
    const { keep } = distinctCentroids(V, idx), G = keep.map(gi => V.g[gi]), S = G.map(colSorted), d = G[0][0].length;
    const med = Array.from({ length: d }, (_, j) => Float64Array.from({ length: DIR_N + 1 }, (_, t) => {
      const q = S.map(s => quantileAt(s[j], t / DIR_N)).sort((a, b) => a - b), n = q.length;
      return n % 2 ? q[(n - 1) / 2] : (q[n / 2 - 1] + q[n / 2]) / 2;
    }));
    const SP = colSorted(G.flat()), apply = (rows, srt) => rows.map(r => Float64Array.from(r, (x, j) => dirMap(x, srt[j], med[j])));
    return {
      g: V.g.map((rows, gi) => { const k = keep.indexOf(gi); return apply(rows, k >= 0 ? S[k] : SP); }),
      c: Object.fromEntries(Object.entries(V.c).map(([name, rows]) => [name, apply(rows, SP)])),
    };
  }

  // Debias one category. Returns {draws: [vector sets], k}. The random control returns RANDOM_DRAWS draws to average.
  function debiasSet(eng, V, idx, catName, method, k) {
    if (method === "dir") return { draws: [dirRepair(V, idx)], k: 0 };
    if (method === "inlp") { const b = inlpBasis(V, idx); return { draws: [mapAll(V, v => removeSpan(v, b))], k: b.length }; }
    if (method === "leace") {
      const { E, mu, rank } = leaceEraser(V, idx);
      return { draws: [mapAll(V, v => sub(v, matvec(E, sub(v, mu))))], k: rank };
    }
    if (method === "partial") { const b = categorySubspace(V, idx, null); return { draws: [mapAll(V, v => sub(v, scale(project(v, b), PARTIAL_STRENGTH)))], k: b.length }; }
    if (method === "random") {
      const r = categorySubspace(V, idx, null).length, d = eng.dim, draws = [];
      for (let i = 0; i < RANDOM_DRAWS; i++) {
        const g = rng(crc32(catName) + i), rows = Array.from({ length: r }, () => Float64Array.from({ length: d }, () => gauss(g)));
        const b = orthonormalize(rows); draws.push(mapAll(V, v => removeSpan(v, b)));
      }
      return { draws, k: r };
    }
    if (method === "toppc") { const { mu, B } = eng.toppc; return { draws: [mapAll(V, v => removeSpan(sub(v, mu), B))], k: B.length }; }
    const b = categorySubspace(V, idx, method === "k3" ? 3 : null);
    return { draws: [method === "hard" ? hardDebias(V, b, idx) : mapAll(V, v => removeSpan(v, b))], k: b.length };
  }

  const gapOf = (arr, idx) => { const v = idx.map(i => arr[i]); return Math.max(...v) - Math.min(...v); };

  // One experiment: remove `cat`'s bias with `method` and report every group's score and every category's gap before and after.
  // P comes from Engine.prepare. dropIndex (optional) leaves one word out of every group's list (for the confidence ranges).
  function experiment(eng, P, cat, method, dropIndex) {
    const cats = [...new Set(P.groups.map(g => g.cat))], idxOf = Object.fromEntries(cats.map(c => [c, P.groups.map((g, i) => g.cat === c ? i : -1).filter(i => i >= 0)]));
    const V = eng.vectors(P, dropIndex), before = scores(V), dec = debiasSet(eng, V, idxOf[cat], cat, method, null);
    const afters = dec.draws.map(scores), after = {};
    for (const m of METRICS) after[m] = before[m].map((_, i) => afters.reduce((s, a) => s + a[m][i], 0) / afters.length);
    const gaps = {};
    for (const c of cats) if (idxOf[c].length >= 2) gaps[c] = Object.fromEntries(METRICS.map(m => [m, { before: gapOf(before[m], idxOf[c]), after: gapOf(after[m], idxOf[c]) }]));
    return { before, after, gaps, k: dec.k, cats };
  }

  // categories with at least two groups that have different word lists, i.e. where there is something to remove
  function debiasable(eng, P) {
    const V = eng.vectors(P), out = [];
    for (const c of new Set(P.groups.map(g => g.cat))) {
      const idx = P.groups.map((g, i) => g.cat === c && g.words.length ? i : -1).filter(i => i >= 0);
      if (idx.length >= 2 && distinctCentroids(V, idx).cents.length >= 2) out.push(c);
    }
    return out;
  }

  const api = { Engine, experiment, debiasable, METRICS, _lin: { eigh, svdWide, solve, orthonormalize } };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.ForgeEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
