"""Leave-one-out confidence ranges.

    python confidence.py              # all models in MODELS
    python confidence.py glove100     # just one (by slug)

For every replicate r = 0, 1, ..., (longest word list - 1) we drop the r-th word (alphabetical, wrapping around for
shorter lists) from EVERY group's word list and rerun the whole pipeline: scores before, then every debiasing method
for every category. So each word of each group is left out at least once. The range (min to max) of a result over
the replicates is its confidence range: "how much this number could change if any one word were removed".

Only the group word lists are perturbed. The attribute lists (good / bad, competent / incompetent) and the choice of
model are not, so the ranges understate the full uncertainty. build_dashboard.py adds the full-list value to every
range so a range always contains the value shown.

Writes, for every method tag:
  results_<slug>_<tag>_confidence_groups.csv  per target category and group: score ranges before and after
  results_<slug>_<tag>_confidence_gaps.csv    per target category and category: gap ranges before, after and change
"""
import logging; logging.disable(logging.CRITICAL)
import gc
import sys
import time
import gensim.downloader as api
import numpy as np
import pandas as pd
from forge_bias import *
from forge_bias import _filter_words

# keep in sync with run.py
MODELS = [
    ("glove100", "glove-wiki-gigaword-100", "GloVe wiki-gigaword 100d"),
    ("fasttext300", "fasttext-wiki-news-subwords-300", "fastText wiki-news 300d"),
    ("bert768", "embeddings/bert-base-uncased.kv", "BERT base (uncased)"),
    ("qwen1024", "embeddings/qwen3-embedding-0.6b.kv", "Qwen3-Embedding 0.6B"),
]
METHODS = [
    ("fullrank", dict(method="neutralize", k=None)),
    ("k3", dict(method="neutralize", k=3)),
    ("hard", dict(method="hard", k=None)),
    ("inlp", dict(method="inlp", k=None)),
    ("leace", dict(method="leace", k=None)),
    ("dir", dict(method="dir", k=None)),
    ("partial", dict(method="partial", k=None)),
    ("random", dict(method="random", k=None)),
    ("toppc", dict(method="toppc", k=None)),
]
import os
_ONLY = set(os.environ.get("ONLY", "").split(",")) - {""}      # e.g. ONLY=dir python confidence.py  -> just that method
if _ONLY:
    METHODS = [m for m in METHODS if m[0] in _ONLY]
METRICS = ("valence", "competence")


def scores_arr(vecs, groups):
    return bias_scores(vecs, groups)[list(METRICS)].to_numpy()          # (72, 2), rows in group_table order


def main():
    want = set(sys.argv[1:])
    for slug, name, display in MODELS:
        if want and slug not in want:
            continue
        print(f"\n===== {display} =====", flush=True)
        kv = load_embedding(name)
        tab = group_table()
        names = [g for _, g, _ in tab]
        cats = [c for c, _, _ in tab]
        cat_list = list(dict.fromkeys(cats))
        idx = {c: [i for i, x in enumerate(cats) if x == c] for c in cat_list}
        ok = {g: sorted(_filter_words(kv, w)) for _, g, w in tab}
        R = max(len(w) for w in ok.values())
        targets = []                                                     # categories run_experiment can debias
        v0, _ = build_vectors(kv)
        for c in cat_list:
            if len(distinct_centroids(v0, c)[0]) >= 2:
                targets.append(c)
        ctx = {"toppc": top_pc_context(kv)}
        before = np.zeros((R, len(names), 2))
        after = {t: np.zeros((R, len(targets), len(names), 2)) for t, _ in METHODS}
        t0 = time.time()
        for r in range(R):
            gr = {c: {g: (ok[g] if len(ok[g]) < 2 else [w for i, w in enumerate(ok[g]) if i != r % len(ok[g])])
                      for _, g, _ in tab if cats[names.index(g)] == c} for c in cat_list}
            vecs, _ = build_vectors(kv, gr)
            before[r] = scores_arr(vecs, gr)
            for tag, kw in METHODS:
                for ti, cat in enumerate(targets):
                    draws = debias_set(vecs, gr, cat, kw["method"], kw["k"], ctx)[0]      # >1 draw only for the random control
                    after[tag][r, ti] = np.mean([scores_arr(v, gr) for v in draws], axis=0)
            print(f"replicate {r + 1}/{R}  {time.time() - t0:.0f}s", flush=True)

        def gap(a, c):                                                    # a: (..., 72) -> (...)
            sub = a[..., idx[c]]
            return sub.max(-1) - sub.min(-1)

        for tag, _ in METHODS:
            grows, prow = [], []
            for ti, t in enumerate(targets):
                for gi, g in enumerate(names):
                    row = {"target_category": t, "category": cats[gi], "group": g}
                    for mi, m in enumerate(METRICS):
                        for lab, arr in (("before", before[:, gi, mi]), ("after", after[tag][:, ti, gi, mi])):
                            row[f"{m}_{lab}_lo"], row[f"{m}_{lab}_hi"] = arr.min(), arr.max()
                    grows.append(row)
                for c in cat_list:
                    if len(idx[c]) < 2:
                        continue
                    for mi, m in enumerate(METRICS):
                        gb, ga = gap(before[:, :, mi], c), gap(after[tag][:, ti, :, mi], c)
                        prow.append({"target_category": t, "category": c, "metric": m,
                                     "gap_before_lo": gb.min(), "gap_before_hi": gb.max(),
                                     "gap_after_lo": ga.min(), "gap_after_hi": ga.max(),
                                     "gap_change_lo": (ga - gb).min(), "gap_change_hi": (ga - gb).max()})
            pd.DataFrame(grows).round(5).to_csv(f"results_{slug}_{tag}_confidence_groups.csv", index=False)
            pd.DataFrame(prow).round(5).to_csv(f"results_{slug}_{tag}_confidence_gaps.csv", index=False)
            print(f"[{tag}] wrote {len(grows)} group rows, {len(prow)} gap rows", flush=True)
        del kv, vecs, after
        gc.collect()


if __name__ == "__main__":
    main()
