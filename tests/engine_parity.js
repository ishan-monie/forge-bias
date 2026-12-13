// Checks that the in-browser engine (mine/engine.js) reproduces the Python results for the built-in groups.
// Usage (from the repo root): node tests/engine_parity.js [fullrank,k3,...]   (default: every method except dir; add dir to test it)
// Expect max |diff| < 0.0005 for most methods and < 0.001 for dir (half-precision vectors); inlp folds and random draws use a different RNG.
const fs = require("fs"), path = require("path");
const FB = path.join(__dirname, "..");
const E = require(FB + "/mine/engine.js");
const meta = JSON.parse(fs.readFileSync(FB + "/mine/glove_vocab.json", "utf8"));
const b = fs.readFileSync(FB + "/mine/glove_vocab.bin");
const eng = new E.Engine(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength), meta);
const spec = []; for (const [c, d] of Object.entries(meta.groups)) for (const [g, w] of Object.entries(d)) spec.push({ cat: c, group: g, words: w });
const P = eng.prepare(spec, meta.concepts);
console.log("groups", P.groups.length, "dropped sets", Object.keys(P.dropped).length, "concept drops", JSON.stringify(P.conceptDropped));
function csv(f) { const L = fs.readFileSync(f, "utf8").trim().split(/\r?\n/), h = L[0].split(","); return L.slice(1).map(l => { const v = l.split(","); return Object.fromEntries(h.map((k, i) => [k, v[i]])); }); }
const methods = (process.argv[2] || "fullrank,k3,hard,partial,toppc,inlp,leace,random").split(",");
const targets = E.debiasable(eng, P); console.log("targets", targets.length);
for (const m of methods) {
  const rows = csv(`${FB}/results_glove100_${m}_spillover.csv`).filter(r => r.metric === "valence");
  let maxd = 0, sumd = 0, n = 0, kmis = 0, t0 = Date.now(), worst = null;
  for (const t of targets) {
    const R = E.experiment(eng, P, t, m);
    for (const r of rows.filter(r => r.target_category === t)) {
      const g = R.gaps[r.category]; if (!g) continue;
      const mine = g.valence.after - g.valence.before, d = Math.abs(mine - +r.gap_change);
      if (d > maxd) { maxd = d; worst = [t, r.category, mine, +r.gap_change]; }
      sumd += d; n++;
    }
    const kk = +rows.find(r => r.target_category === t).k; if (kk !== R.k) kmis++;
  }
  console.log(m.padEnd(9), "max |diff| gap_change", maxd.toFixed(5), "mean", (sumd / n).toFixed(5), "k mismatches", kmis, "/", targets.length, "time", Date.now() - t0, "ms", maxd > 0.0005 ? "worst " + JSON.stringify(worst) : "");
}
