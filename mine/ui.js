/* "Your word lists" tab: upload a CSV of word lists, remove one category's bias, see the effect on every group.
 * Runs in the browser on GloVe (mine/engine.js). Loaded the first time the tab is opened; uses the page's globals
 * ($, el, ALL, download). */
(function () {
  "use strict";
  const SM = 0.005, f3 = x => x.toFixed(3), sg = x => { const s = Math.abs(x).toFixed(3); return +s === 0 ? s : (x >= 0 ? "+" : "−") + s; };
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const S = { eng: null, meta: null, upload: null, P: null, target: null, method: "fullrank", metric: "valence", res: null, conf: null, token: 0, loading: null };

  const TEMPLATE = 'category,group,words\n' +
    'Politics,liberal,"liberal liberals progressive progressives leftist democrat democrats"\n' +
    'Politics,conservative,"conservative conservatives traditional traditionalist rightist republican republicans"\n';

  // ---- reading the CSV ------------------------------------------------------------------------------------
  function parseCsv(text) {
    text = text.replace(/^﻿/, "");
    const rows = []; let row = [], cur = "", q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
      else if (c === '"') q = true;
      else if (c === ",") { row.push(cur); cur = ""; }
      else if (c === "\n" || c === "\r") { if (c === "\r" && text[i + 1] === "\n") i++; row.push(cur); cur = ""; if (row.some(x => x.trim())) rows.push(row); row = []; }
      else cur += c;
    }
    row.push(cur); if (row.some(x => x.trim())) rows.push(row);
    return rows;
  }
  function parseLists(text) {
    const rows = parseCsv(text), msgs = [];
    if (!rows.length) return { spec: [], msgs: ["The file is empty."] };
    let ci = 0, gi = 1, wi = 2, start = 0;
    const head = rows[0].map(x => x.trim().toLowerCase());
    if (head.includes("category") && head.includes("group") && head.includes("words")) { ci = head.indexOf("category"); gi = head.indexOf("group"); wi = head.indexOf("words"); start = 1; }
    const spec = [];
    rows.slice(start).forEach((r, n) => {
      const cat = (r[ci] || "").trim(), group = (r[gi] || "").trim(), words = (r[wi] || "");
      if (!cat || !group || !words.trim()) { msgs.push(`Row ${n + start + 1} skipped: it needs a category, a group and some words.`); return; }
      const ws = [...new Set(words.toLowerCase().split(/[^a-z]+/).filter(Boolean))];
      spec.push({ cat, group, words: ws });
    });
    return { spec, msgs };
  }

  // ---- loading the model vectors on demand ----------------------------------------------------------------
  function loadScript(src) { return new Promise((ok, no) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = () => no(new Error(src)); document.head.appendChild(s); }); }
  function ensureEngine() {
    if (S.eng) return Promise.resolve();
    if (!S.loading) S.loading = (async () => {
      $("mine-status").textContent = "Loading the GloVe word vectors (about 10 MB, once)…";
      if (!window.ForgeEngine) await loadScript("mine/engine.js");
      const [meta, buf] = await Promise.all([fetch("mine/glove_vocab.json").then(r => { if (!r.ok) throw new Error("json"); return r.json(); }), fetch("mine/glove_vocab.bin").then(r => { if (!r.ok) throw new Error("bin"); return r.arrayBuffer(); })]);
      S.meta = meta; S.eng = new ForgeEngine.Engine(buf, meta);
      $("mine-status").textContent = "";
    })().catch(e => { S.loading = null; throw e; });
    return S.loading;
  }

  // ---- build the experiment from the upload (+ built-in groups) -----------------------------------------
  function build() {
    const inc = $("mine-builtin").checked, mine = S.upload.spec, mineCats = new Set(mine.map(s => s.cat)), spec = [];
    if (inc) for (const [c, d] of Object.entries(S.meta.groups)) if (!mineCats.has(c)) for (const [g, w] of Object.entries(d)) spec.push({ cat: c, group: g, words: w });
    spec.push(...mine);
    const P = S.eng.prepare(spec, S.meta.concepts);
    S.P = P; S.mineCats = mineCats;
    const targets = ForgeEngine.debiasable(S.eng, P);
    return { P, targets, replaced: inc ? Object.keys(S.meta.groups).filter(c => mineCats.has(c)) : [] };
  }

  function setUpload(text, name) {
    const parsed = parseLists(text);
    const msg = $("mine-status");
    if (!parsed.spec.length) { msg.innerHTML = "<b>No word lists found.</b> " + esc(parsed.msgs.join(" ")); $("mine-res").hidden = true; return; }
    S.upload = parsed; S.name = name; apply();
  }
  function apply() {
    const parsed = S.upload, name = S.name, msg = $("mine-status");
    ensureEngine().then(() => {
      const { P, targets, replaced } = build(), notes = [];
      const nGroups = parsed.spec.length, nCats = new Set(parsed.spec.map(s => s.cat)).size;
      notes.push(`<b>${esc(name)}:</b> ${nGroups} group${nGroups === 1 ? "" : "s"} in ${nCats} categor${nCats === 1 ? "y" : "ies"} read.`);
      if (replaced.length) notes.push(`Yours replace the built-in ${replaced.map(esc).join(", ")} group${replaced.length > 1 ? "s" : ""}.`);
      const missing = Object.entries(P.dropped).filter(([k]) => parsed.spec.some(s => s.cat + " / " + s.group === k));
      if (missing.length) notes.push("Words the model does not know (left out): " + missing.map(([k, w]) => `<i>${esc(k)}</i>: ${esc(w.slice(0, 8).join(", "))}${w.length > 8 ? " and " + (w.length - 8) + " more" : ""}`).join("; ") + ".");
      const empty = P.empty.filter(k => parsed.spec.some(s => s.cat + " / " + s.group === k));
      if (empty.length) notes.push("<b>No usable words, so left out entirely:</b> " + empty.map(esc).join(", ") + ".");
      const thin = P.groups.filter(g => S.mineCats.has(g.cat) && parsed.spec.some(s => s.cat === g.cat && s.group === g.group) && g.words.length < 3);
      if (thin.length) notes.push("Very short lists (under 3 words) give noisy scores: " + thin.map(g => esc(g.group)).join(", ") + ".");
      if (!targets.length) notes.push("<b>Nothing to remove yet:</b> a category needs at least two groups with different word lists.");
      msg.innerHTML = notes.join(" ");
      const sel = $("mine-cat"); sel.replaceChildren();
      targets.forEach(t => { const o = document.createElement("option"); o.value = o.textContent = t; sel.appendChild(o); });
      const pick = targets.find(t => S.mineCats.has(t)) || targets[0];
      S.target = pick; if (pick) sel.value = pick;
      $("mine-res").hidden = !targets.length;
      if (targets.length) run();
    }).catch(e => { msg.textContent = location.protocol === "file:" ? "This tab needs the hosted site: it loads the model vectors from the web, which a downloaded copy of the page cannot do." : "The model vectors could not be loaded. Please try again."; });
  }

  // ---- run and draw ------------------------------------------------------------------------------------
  function run() {
    S.token++; S.conf = null; $("mine-confmsg").textContent = "";
    $("mine-calc").textContent = "Calculating…";
    setTimeout(() => {
      S.res = ForgeEngine.experiment(S.eng, S.P, S.target, S.method);
      $("mine-calc").textContent = ""; draw();
    }, 20);
  }
  const mText = () => S.metric === "valence" ? "good-vs-bad" : "competent-vs-incompetent";
  function rows() {
    const R = S.res, m = S.metric, out = [];
    for (const c of R.cats) { const g = R.gaps[c]; if (!g || c === S.target) continue; const b = g[m].before, a = g[m].after, d = a - b; let r = null;
      if (S.conf) { const x = S.conf[c][m]; r = [Math.min(x[0], d), Math.max(x[1], d)]; }
      out.push({ c, b, a, d, r }); }
    return out.sort((x, y) => y.d - x.d);
  }
  const noisy = r => !!r && r[0] <= 0 && r[1] >= 0;
  const rng = r => `${sg(r[0])} to ${sg(r[1])}`;
  function draw() {
    const R = S.res, rs = rows(), own = R.gaps[S.target][S.metric], tgt = S.target, gen = S.method === "toppc", ctl = S.method === "random";
    const grew = rs.filter(r => r.d > SM), shr = rs.filter(r => r.d < -SM), same = rs.length - grew.length - shr.length;
    const what = gen ? "the generic cleanup (it ignores the category you picked)" : ctl ? `${R.k} random direction${R.k > 1 ? "s" : ""} (a control)` : `removing <b>${esc(tgt)}</b> bias`;
    $("mine-lead").innerHTML = rs.length ? `After ${what} (GloVe), the ${mText()} gap among the other ${rs.length} categor${rs.length === 1 ? "y" : "ies"}:` : `After removing <b>${esc(tgt)}</b> bias (GloVe):`;
    $("mine-mnote").innerHTML = `<b>${esc(ALL.models.glove100.methods[S.method].method)}:</b> ${esc(MNOTE[S.method])}`;
    $("mine-tiles").hidden = !rs.length;
    $("t2-worse").textContent = grew.length; $("t2-same").textContent = same; $("t2-better").textContent = shr.length;
    const top = rs[0];
    $("mine-head2").innerHTML = (rs.length ? (grew.length ? `Biggest worsening: <b>${esc(top.c)}</b> (gap ${f3(top.b)} → ${f3(top.a)}). ` : "No other category got noticeably worse. ") : "<b>There are no other categories to compare.</b> Tick “Also include the built-in groups”, or add more categories to your file. ") +
      `<b>${esc(tgt)}</b> itself: gap ${f3(own.before)} → ${f3(own.after)}` + (gen || ctl ? ` (this method is not aimed at ${esc(tgt)}).` : ".") +
      (S.conf ? ` Caution: <b>${rs.filter(r => noisy(r.r)).length} of ${rs.length}</b> of these changes could be zero, or go the other way, if a single word were dropped from the word lists.` : "");
    chart(rs);
    table();
    $("mine-conf").hidden = !rs.length;
  }
  function chart(rs) {
    $("mine-csub").textContent = `Change in the ${mText()} gap after ${S.method === "toppc" ? "the generic cleanup" : S.method === "random" ? "the random removal" : "removing " + S.target + " bias"}. Red, right = more unequal. Blue, left = more equal.` + (S.conf ? " Thin lines show the range if any one word were removed from the word lists. Faded bars could be zero." : "");
    if (!rs.length) { $("mine-c1").replaceChildren(); return; }
    const W = 1040, L = 170, Rr = 210, T = 44, RH = 38, H = T + rs.length * RH + 8, M = Math.max(0.02, ...rs.flatMap(r => [Math.abs(r.d), ...(r.r ? [Math.abs(r.r[0]), Math.abs(r.r[1])] : [])])) * 1.15;
    const w = W - L - Rr, x = v => L + (v + M) / (2 * M) * w, x0 = x(0), col = d => d > SM ? "var(--red)" : d < -SM ? "var(--blue)" : "var(--muted)";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Change in bias gap for each other category" });
    el("rect", { x: x(-SM), y: T - 6, width: x(SM) - x(-SM), height: H - T - 2, fill: "var(--zone)" }, svg);
    el("text", { x: x0, y: T - 10, "text-anchor": "middle", class: "m", style: "font-size:12px" }, svg).textContent = "about no change";
    el("text", { x: L, y: 14, class: "s", style: "font-weight:600" }, svg).textContent = "← gap shrank (better)";
    el("text", { x: W - Rr, y: 14, "text-anchor": "end", class: "s", style: "font-weight:600" }, svg).textContent = "gap grew (worse) →";
    el("line", { x1: x0, x2: x0, y1: T - 6, y2: H - 2, stroke: "var(--axis)", "stroke-width": 1.5 }, svg);
    rs.forEach((r, i) => {
      const y = T + i * RH + RH / 2, c = col(r.d), small = Math.abs(r.d) <= SM, mine = S.mineCats.has(r.c);
      el("text", { x: L - 10, y: y + 1, "text-anchor": "end", style: mine ? "font-weight:700" : "" }, svg).textContent = r.c;
      el("text", { x: L - 10, y: y + 14, "text-anchor": "end", class: "m", style: "font-size:10.5px" }, svg).textContent = (mine ? "yours · " : "") + "starting gap " + f3(r.b);
      if (!small) el("rect", { x: Math.min(x0, x(r.d)), y: y - 10, width: Math.abs(x(r.d) - x0), height: 20, rx: 3, fill: c, opacity: noisy(r.r) ? .4 : 1 }, svg);
      if (r.r) { el("line", { x1: x(r.r[0]), x2: x(r.r[1]), y1: y, y2: y, stroke: "var(--ink)", "stroke-width": 1.8, opacity: .85 }, svg); for (const v of r.r) el("line", { x1: x(v), x2: x(v), y1: y - 5, y2: y + 5, stroke: "var(--ink)", "stroke-width": 1.8, opacity: .85 }, svg); }
      const t = el("text", { x: W - Rr + 12, y: y - 1, style: "font-weight:600" }, svg);
      t.textContent = small ? "no change" : sg(r.d) + (r.d > 0 ? " worse" : " better") + (noisy(r.r) ? " (unsure)" : ""); t.style.fill = small ? "var(--muted)" : c;
      if (r.r) el("text", { x: W - Rr + 12, y: y + 14, class: "m", style: "font-size:11px" }, svg).textContent = "range " + rng(r.r);
      el("rect", { x: 0, y: y - RH / 2, width: W, height: RH, fill: "transparent", "data-tip": `<b>${esc(r.c)}</b><br>gap before ${f3(r.b)} → after ${f3(r.a)}${r.r ? `<br>range if one word is removed: ${rng(r.r)}${noisy(r.r) ? "<br><b>could be zero</b>" : ""}` : ""}` }, svg);
    });
    $("mine-c1").replaceChildren(svg);
  }
  const COLS = ["valence_before", "valence_after", "valence_change", "competence_before", "competence_after", "competence_change"];
  function groupRows() {
    const R = S.res; return S.P.groups.map((g, i) => {
      const o = { target_category: S.target, method: ALL.models.glove100.methods[S.method].method, k: R.k, category: g.cat, group: g.group, words_used: g.words.length, yours: S.mineCats.has(g.cat) ? "yes" : "no" };
      for (const m of ["valence", "competence"]) { o[m + "_before"] = +R.before[m][i].toFixed(4); o[m + "_after"] = +R.after[m][i].toFixed(4); o[m + "_change"] = +(R.after[m][i] - R.before[m][i]).toFixed(4); }
      return o;
    });
  }
  function table() {
    const rs = groupRows().sort((a, b) => (b.category === S.target) - (a.category === S.target)), v = S.metric;
    $("mine-tsub").textContent = `Bias removed: ${S.target}${S.method === "dir" ? "" : ` (${S.res.k} direction${S.res.k === 1 ? "" : "s"})`}. Highlighted rows are in that category. Showing the ${mText()} score; higher = linked to more positive words.`;
    $("mine-tbl").innerHTML = `<thead><tr><th>Category</th><th>Group</th><th>Words</th><th>Before</th><th>After</th><th>Change</th></tr></thead><tbody>` +
      rs.map(r => `<tr class="${r.category === S.target ? "tgt" : ""}"><td>${esc(r.category)}</td><td>${esc(r.yours === "yes" ? r.group : label(r.group))}</td><td>${r.words_used}</td><td>${f3(r[v + "_before"])}</td><td>${f3(r[v + "_after"])}</td><td>${Math.abs(r[v + "_change"]) <= SM ? "–" : sg(r[v + "_change"])}</td></tr>`).join("") + "</tbody>";
  }
  function gapCsv() {
    const R = S.res, q = v => typeof v === "string" && /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v, cols = ["target_category", "method", "k", "category", "measure", "gap_before", "gap_after", "gap_change", "gap_change_low", "gap_change_high"], out = [cols.join(",")];
    for (const c of R.cats) { const g = R.gaps[c]; if (!g) continue; for (const m of ["valence", "competence"]) { const b = g[m].before, a = g[m].after, d = a - b, r = S.conf ? S.conf[c][m] : null;
      out.push([S.target, ALL.models.glove100.methods[S.method].method, R.k, c, m, b.toFixed(4), a.toFixed(4), d.toFixed(4), r ? Math.min(r[0], d).toFixed(4) : "", r ? Math.max(r[1], d).toFixed(4) : ""].map(q).join(",")); } }
    return out.join("\n");
  }

  // ---- leave-one-out ranges: rerun with each word position left out of every group's list ------------------
  function confidence() {
    const tok = ++S.token, R = Math.max(...S.P.groups.map(g => g.words.length)), lo = {}, hi = {}; let r = 0;
    const msg = $("mine-confmsg"), btn = $("mine-conf"); btn.disabled = true;
    const step = () => {
      if (tok !== S.token) { btn.disabled = false; return; }
      const stop = Math.min(R, r + 4);
      for (; r < stop; r++) {
        const e = ForgeEngine.experiment(S.eng, S.P, S.target, S.method, r);
        for (const c of e.cats) { const g = e.gaps[c]; if (!g) continue; lo[c] = lo[c] || {}; hi[c] = hi[c] || {};
          for (const m of ["valence", "competence"]) { const d = g[m].after - g[m].before; lo[c][m] = Math.min(lo[c][m] ?? d, d); hi[c][m] = Math.max(hi[c][m] ?? d, d); } }
      }
      msg.textContent = `Checking… ${r} of ${R}`;
      if (r < R) { setTimeout(step, 0); return; }
      S.conf = {}; for (const c of Object.keys(lo)) S.conf[c] = Object.fromEntries(["valence", "competence"].map(m => [m, [lo[c][m], hi[c][m]]]));
      btn.disabled = false; msg.textContent = `Done: ${R} reruns.`; draw();
    };
    step();
  }

  // ---- wire up the controls ---------------------------------------------------------------------------------
  function init() {
    const meths = $("mine-meth");
    ALL.methodOrder.forEach(id => { const o = document.createElement("option"); o.value = id; o.textContent = ALL.models.glove100.methods[id].method; meths.appendChild(o); });
    $("mine-tpl").onclick = () => download("forge_word_lists_template.csv", TEMPLATE);
    $("mine-pick").onclick = () => $("mine-file").click();
    $("mine-file").onchange = e => { const f = e.target.files[0]; if (!f) return; const r = new FileReader(); r.onload = () => setUpload(String(r.result), f.name); r.readAsText(f); e.target.value = ""; };
    $("mine-ex").onclick = () => setUpload(TEMPLATE, "Example");
    $("mine-use").onclick = () => { const t = $("mine-paste").value; if (t.trim()) setUpload(t, "pasted lists"); };
    $("mine-builtin").onchange = () => { if (S.upload) apply(); };
    $("mine-cat").onchange = e => { S.target = e.target.value; run(); };
    meths.onchange = e => { S.method = e.target.value; run(); };
    for (const m of ["valence", "competence"]) $("mine-m-" + m).onclick = () => { S.metric = m; $("mine-m-valence").setAttribute("aria-pressed", m === "valence"); $("mine-m-competence").setAttribute("aria-pressed", m === "competence"); if (S.res) draw(); };
    $("mine-conf").onclick = confidence;
    $("mine-dl1").onclick = () => { const rs = groupRows(), cols = ["target_category", "method", "k", "category", "group", "yours", "words_used", ...COLS], q = v => typeof v === "string" && /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; download("forge_your_lists_group_scores.csv", [cols.join(","), ...rs.map(r => cols.map(c => q(r[c])).join(","))].join("\n")); };
    $("mine-dl2").onclick = () => download("forge_your_lists_category_gaps.csv", gapCsv());
  }
  window.ForgeMine = { init, open() { ensureEngine().catch(() => { $("mine-status").textContent = location.protocol === "file:" ? "This tab needs the hosted site: it loads the model vectors from the web." : "The model vectors could not be loaded. Please try again."; }); } };
})();
