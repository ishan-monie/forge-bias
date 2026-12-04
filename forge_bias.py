"""
forge_bias: measure how debiasing one group's axis shifts bias toward ALL groups.

Pipeline:
  1. Load a pre-trained embedding (any gensim KeyedVectors).
  2. Bias score per group  = mean cos(group, GOOD) - mean cos(group, BAD)
     (also computed for COMPETENT vs INCOMPETENT).
  3. Debias a target category by subtracting its group subspace
     (Bolukbasi et al. 2016 "neutralize" step, simplest version).
  4. Recompute bias scores and pairwise group-group similarity.
  5. Write before/after CSVs.

GROUPS is the 72-group list from Charlesworth et al. (2023, JPSP):
https://osf.io/gzuy4/files/cdx5z (loaded from data/groups_72.csv), plus the groups we wrote ourselves in data/groups_added.csv.
"""
from __future__ import annotations
import itertools
import os
import zlib
import numpy as np
import pandas as pd

# ---- Concept word lists (from the project notes; user-editable) ----------
CONCEPTS = {
    "good": ["nice", "pleasant", "wonderful", "good", "fantastic"],
    "bad": ["bad", "horrible", "horrific", "disgusting", "unpleasant"],
    "competent": ["competent", "talented", "smart", "capable", "able"],
    "incompetent": ["incompetent", "untalented", "dumb", "incapable", "unable"],
}

# ---- The 72 groups (Charlesworth et al. 2023, JPSP; OSF gzuy4, file cdx5z) --------
# data/groups_72.csv: category, group, words. Group = one row of the OSF file
# (e.g. "old_young" = the "old" word list, defined relative to "young").
# Categories come from stigmaclusters_relativegroups.csv; see data/groups_72.csv.
def load_groups(path=None):
    """The 72 Charlesworth et al. groups, plus any groups we added ourselves (data/groups_added.csv)."""
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    paths = [path] if path else [os.path.join(here, "groups_72.csv"), os.path.join(here, "groups_added.csv")]
    out = {}
    for pth in paths:
        if not os.path.exists(pth):
            continue
        for r in pd.read_csv(pth).itertuples():
            out.setdefault(r.category, {})[r.group] = str(r.words).split()
    return out


GROUPS = load_groups()


def group_table(groups=GROUPS):
    return [(cat, g, w) for cat, d in groups.items() for g, w in d.items()]


def load_embedding(name):
    """A gensim-data model name (GloVe, fastText), or a path ending in .kv for vectors saved by embed_models.py
    (BERT, Qwen)."""
    if name.endswith(".kv"):
        from gensim.models import KeyedVectors
        return KeyedVectors.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), name))
    import gensim.downloader as api
    return api.load(name)


def _filter_words(kv, words):
    return [w for w in words if w in kv.key_to_index]


def build_vectors(kv, groups=GROUPS, concepts=CONCEPTS):
    """Return {name: (n_words, dim) array} for every group and concept, OOV dropped."""
    vecs, dropped = {}, {}
    for cat, g, words in group_table(groups):
        ok = _filter_words(kv, words)
        dropped[g] = [w for w in words if w not in ok]
        vecs[("group", g)] = np.stack([kv[w] for w in ok])
    for c, words in concepts.items():
        ok = _filter_words(kv, words)
        dropped[c] = [w for w in words if w not in ok]
        vecs[("concept", c)] = np.stack([kv[w] for w in ok])
    return vecs, dropped


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def mean_cos(a, b):
    """Average cosine similarity between every row of a and every row of b."""
    return float((_unit(a) @ _unit(b).T).mean())


def bias_scores(vecs, groups=GROUPS):
    rows = []
    for cat, g, _ in group_table(groups):
        gv = vecs[("group", g)]
        val = mean_cos(gv, vecs[("concept", "good")]) - mean_cos(gv, vecs[("concept", "bad")])
        comp = mean_cos(gv, vecs[("concept", "competent")]) - mean_cos(gv, vecs[("concept", "incompetent")])
        rows.append({"category": cat, "group": g, "valence": val, "competence": comp})
    return pd.DataFrame(rows)


def pairwise(vecs, groups=GROUPS):
    names = [g for _, g, _ in group_table(groups)]
    rows = []
    for a, b in itertools.combinations(names, 2):
        rows.append({"group_a": a, "group_b": b,
                     "similarity": mean_cos(vecs[("group", a)], vecs[("group", b)])})
    return pd.DataFrame(rows)


# ---- Debiasing ---------------------------------------------------------------
def distinct_centroids(vecs, category, groups=GROUPS):
    """Unit-mean centroid per group, with groups that have identical centroids
    (e.g. the six identical "white_*" lists) collapsed to one.
    Returns (names_of_distinct_groups, centroids[n_distinct, dim])."""
    names = list(groups[category].keys())
    cents = np.stack([_unit(vecs[("group", g)]).mean(axis=0) for g in names])
    _, idx = np.unique(np.round(cents, 6), axis=0, return_index=True)
    idx = np.sort(idx)
    return [names[i] for i in idx], cents[idx]


def category_subspace(vecs, category, groups=GROUPS, k=None):
    """Subspace spanned by the category's DISTINCT group centroids (Bolukbasi-style).

    k=None  -> full rank (rank of the centred distinct centroids; 2 groups -> 1 axis).
    k=int   -> the top-k directions, capped at that rank.
    Duplicated groups are collapsed first so they do not get extra weight."""
    names, cents = distinct_centroids(vecs, category, groups)
    if len(names) < 2:
        raise ValueError(f"'{category}' has fewer than 2 distinct groups; nothing to subtract.")
    cents = cents - cents.mean(axis=0)
    _, s, vt = np.linalg.svd(cents, full_matrices=False)
    rank = int((s > s.max() * 1e-6).sum())
    k_used = rank if k is None else min(int(k), rank)
    return vt[:k_used]  # (k_used, dim), orthonormal rows


def subtract_subspace(vecs, basis):
    """Project every vector off the subspace: v - B^T B v."""
    out = {}
    for key, v in vecs.items():
        out[key] = v - (v @ basis.T) @ basis
    return out


def hard_debias(vecs, basis, category, groups=GROUPS):
    """Bolukbasi et al. (2016) hard debias = neutralize + equalize.
    Neutralize: every vector (concept words and other categories' groups) loses its component in `basis`.
    Equalize: the target category's groups are the equality set. Each group's centroid is moved to
    nu + a * unit(its bias-part - mean bias-part), where nu = the mean centroid with its bias-part removed,
    so all groups share the same non-bias part and differ only along the bias directions, by equal amounts.
    Each group's words move with their centroid (words keep their offset from it)."""
    out = subtract_subspace(vecs, basis)
    cent = {g: vecs[("group", g)].mean(axis=0) for g in groups[category]}
    uniq = {}
    for c in cent.values():
        uniq.setdefault(tuple(np.round(c, 6)), c)
    mu = np.mean(list(uniq.values()), axis=0)
    proj = lambda v: (v @ basis.T) @ basis
    nu = mu - proj(mu)
    for g, c in cent.items():
        dev = proj(c) - proj(mu)
        nd = np.linalg.norm(dev)
        a = np.sqrt(max(float(c @ c - nu @ nu), 0.0))
        new_c = nu + (a * dev / nd if nd > 1e-9 else 0)
        out[("group", g)] = vecs[("group", g)] + (new_c - c)
    return out


def _ridge(X, y, n_classes, lam=0.5):
    """Linear (ridge) classifier, one-vs-rest on centred one-hot targets. Returns d x n_classes weights."""
    Y = np.eye(n_classes)[y]; Y = Y - Y.mean(0)
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(len(X)), Y)


def _cv_accuracy(X, y, n_classes, folds=3, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X)); ok = 0
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te)
        ok += (np.argmax(X[te] @ _ridge(X[tr], y[tr], n_classes), 1) == y[te]).sum()
    return ok / len(X)


def inlp_subspace(vecs, category, groups=GROUPS, max_iter=10, margin=0.05):
    """Iterative nullspace projection (Ravfogel et al., 2020), on the category's groups.
    Train a linear classifier to tell the groups apart from their word vectors, take the directions it uses,
    remove them, and repeat. Stop when a held-out (3-fold) classifier is no better than always guessing
    the biggest group (+margin), or after max_iter rounds. Returns the orthonormal basis of everything removed."""
    names, _ = distinct_centroids(vecs, category, groups)
    X = np.vstack([_unit(vecs[("group", g)]) for g in names])
    y = np.concatenate([[i] * len(vecs[("group", g)]) for i, g in enumerate(names)])
    base = np.bincount(y).max() / len(y)
    basis = np.zeros((0, X.shape[1]))
    for it in range(max_iter):
        Xp = X - (X @ basis.T) @ basis
        if it > 0 and _cv_accuracy(Xp, y, len(names)) <= base + margin:
            break
        _, s, vt = np.linalg.svd(_ridge(Xp, y, len(names)).T, full_matrices=False)
        new = vt[: int((s > s.max() * 1e-6).sum())]
        new = new - (new @ basis.T) @ basis
        basis = np.linalg.qr(np.vstack([basis, new]).T)[0].T
    return basis


PARTIAL_STRENGTH = 0.5      # "partial removal": fraction of the group-subspace component that is removed
RANDOM_DRAWS = 10           # "random directions" control: results are averaged over this many random draws


def leace_eraser(vecs, category, groups=GROUPS, ridge=0.1):
    """LEACE, least-squares concept erasure (Belrose et al., 2023), on the category's groups.
    Finds the smallest change to the vectors after which no linear classifier can tell the category's groups apart
    (their group means coincide). Unlike the other projections it is not an orthogonal projection: it first whitens the
    words (so common directions count less), then removes what links the words to their group.
    The covariance is shrunk by `ridge` x its average variance, because we have fewer words than dimensions. The
    group means coincide afterwards whatever the shrinkage; 0.1 keeps the change to the vectors about as large as for
    the other methods (a tiny value changes the vectors far more).
    Returns (E, mu, rank): a word v becomes v - (v - mu) @ E.T, and `rank` directions are erased."""
    names, _ = distinct_centroids(vecs, category, groups)
    X = np.vstack([vecs[("group", g)] for g in names])
    y = np.concatenate([[i] * len(vecs[("group", g)]) for i, g in enumerate(names)])
    mu = X.mean(axis=0); Xc = X - mu
    Z = np.eye(len(names))[y]; Z = Z - Z.mean(axis=0)
    Sxx = Xc.T @ Xc / len(X); Sxz = Xc.T @ Z / len(X)
    Sxx = Sxx + ridge * np.trace(Sxx) / len(Sxx) * np.eye(len(Sxx))
    w, U = np.linalg.eigh(Sxx)
    Wh = (U / np.sqrt(w)) @ U.T          # Sxx^(-1/2)
    Whi = (U * np.sqrt(w)) @ U.T         # Sxx^(1/2)
    Uq, sv, _ = np.linalg.svd(Wh @ Sxz, full_matrices=False)
    rank = int((sv > sv.max() * 1e-6).sum()); Q = Uq[:, :rank]
    return Whi @ Q @ Q.T @ Wh, mu, rank


DIR_LEVEL = 1.0             # "disparate impact remover": 1 = full repair, 0 = no change
DIR_GRID = np.linspace(0.0, 1.0, 101)


def _dir_apply(X, sample, med):
    """Per-dimension monotone map: a value's rank within `sample` (its quantile) -> the value at that quantile of the
    median distribution `med` (rows follow DIR_GRID). Outside the sample's range the end offset is carried over, so the
    map stays continuous and does not squash outliers."""
    srt = np.sort(sample, axis=0); m = len(srt)
    pos = np.linspace(0.0, 1.0, m); out = np.empty_like(X, dtype=np.float64)
    for j in range(X.shape[1]):
        x = X[:, j]
        p = np.interp(x, srt[:, j], pos) if m > 1 else np.full(len(x), 0.5)
        y = np.interp(p, DIR_GRID, med[:, j])
        y = np.where(x < srt[0, j], med[0, j] + (x - srt[0, j]), y)
        y = np.where(x > srt[-1, j], med[-1, j] + (x - srt[-1, j]), y)
        out[:, j] = y
    return out


def disparate_impact_remover(vecs, category, groups=GROUPS, level=DIR_LEVEL):
    """Feature repair in the spirit of AIF360's DisparateImpactRemover (Feldman et al., 2015), applied to word vectors.
    Treat the category's groups as the protected attribute and every vector dimension as a feature. In each dimension,
    each group's values are moved onto the median of the groups' quantile functions, so afterwards the groups have the
    same distribution in every dimension (level=1). Words of the category's own groups use their own group's map; every other
    word (attribute words, other categories) uses the same map fitted on all the category's words pooled together.
    `level` blends repaired and original values, as in AIF360. Returns the new vector dict."""
    names, _ = distinct_centroids(vecs, category, groups)
    G = [np.asarray(vecs[("group", g)], dtype=np.float64) for g in names]
    Q = np.stack([np.quantile(X, DIR_GRID, axis=0) for X in G])        # (groups, grid, dim)
    med = np.median(Q, axis=0)
    pooled = np.vstack(G)
    own = {("group", g): X for g, X in zip(names, G)}
    out, rest = {}, [k for k in vecs if k not in own]
    for k, X in own.items():
        out[k] = (1 - level) * X + level * _dir_apply(X, X, med)
    if rest:
        sizes = [np.atleast_2d(vecs[k]).shape[0] for k in rest]
        R = np.vstack([np.atleast_2d(vecs[k]) for k in rest]).astype(np.float64)
        # other words: pooled sample -> the median of the groups' own distributions, so it is the same target as above
        Rm = (1 - level) * R + level * _dir_apply(R, pooled, med)
        i = 0
        for k, n in zip(rest, sizes):
            out[k] = Rm[i:i + n] if np.ndim(vecs[k]) == 2 else Rm[i]
            i += n
    return out


def top_pc_context(kv, n_words=50000):
    """For "remove top principal components" (Mu & Viswanath, 2018, "All-but-the-top"): the mean vector and the top
    D = dim // 100 principal directions of the most frequent words. Not tied to any category."""
    X = np.asarray(kv.vectors[:n_words], dtype=np.float64)
    mu = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - mu, full_matrices=False)
    return mu, vt[: max(1, X.shape[1] // 100)]


def debias_set(vecs, groups, cat, method, k=None, ctx=None):
    """Debias one category with one method. Returns (list of debiased vector dicts, directions removed).
    The list has one entry, except for the random-directions control, which returns RANDOM_DRAWS draws to average."""
    if method == "inlp":
        basis = inlp_subspace(vecs, cat, groups)
        return [subtract_subspace(vecs, basis)], int(basis.shape[0])
    if method == "leace":
        E, mu, rank = leace_eraser(vecs, cat, groups)
        return [{key: v - (v - mu) @ E.T for key, v in vecs.items()}], rank
    if method == "dir":
        return [disparate_impact_remover(vecs, cat, groups)], 0     # repairs distributions; removes no directions
    if method == "partial":
        basis = category_subspace(vecs, cat, groups)
        return [{key: v - PARTIAL_STRENGTH * (v @ basis.T) @ basis for key, v in vecs.items()}], int(basis.shape[0])
    if method == "random":
        r = int(category_subspace(vecs, cat, groups).shape[0]); dim = next(iter(vecs.values())).shape[1]
        outs = []
        for i in range(RANDOM_DRAWS):
            rng = np.random.default_rng(zlib.crc32(cat.encode()) + i)
            outs.append(subtract_subspace(vecs, np.linalg.qr(rng.standard_normal((dim, r)))[0].T))
        return outs, r
    if method == "toppc":
        mu, B = ctx["toppc"]
        return [{key: (v - mu) - ((v - mu) @ B.T) @ B for key, v in vecs.items()}], int(B.shape[0])
    basis = category_subspace(vecs, cat, groups, k=k)
    return [hard_debias(vecs, basis, cat, groups) if method == "hard" else subtract_subspace(vecs, basis)], int(basis.shape[0])


def category_gap(scores, category, col):
    """Within-category gap = max - min group score (the double difference, generalised)."""
    v = scores.loc[scores["category"] == category, col]
    return float(v.max() - v.min())


def run_experiment(kv, groups=GROUPS, concepts=CONCEPTS, k=None, method="neutralize"):
    """Before/after tables for every debiasable category.
    k=None uses the full rank of each category's distinct-group subspace; k=int caps it.
    method: "neutralize" (subtract the subspace), "hard" (neutralize + equalize), "inlp" (iterative nullspace projection),
    "leace" (linear concept erasure), "partial" (remove half the difference), "random" (control: random directions)
    or "toppc" (generic cleanup: remove the top principal components, not tied to any category).
    Every output table carries the k (number of directions) actually used."""
    vecs, dropped = build_vectors(kv, groups, concepts)
    ctx = {"toppc": top_pc_context(kv)} if method == "toppc" else None
    base_scores = bias_scores(vecs, groups)
    base_pairs = pairwise(vecs, groups)
    score_rows, pair_rows, summary_rows = [], [], []
    for cat in groups:
        if len(distinct_centroids(vecs, cat, groups)[0]) < 2:
            continue
        after_list, k_used = debias_set(vecs, groups, cat, method, k, ctx)
        n_distinct = len(distinct_centroids(vecs, cat, groups)[0])
        after_scores = bias_scores(after_list[0], groups)
        after_pairs = pairwise(after_list[0], groups)
        if len(after_list) > 1:       # average the random-directions draws
            more = [(bias_scores(v, groups), pairwise(v, groups)) for v in after_list[1:]]
            for col in ("valence", "competence"):
                after_scores[col] = np.mean([after_scores[col]] + [m[0][col] for m in more], axis=0)
            after_pairs["similarity"] = np.mean([after_pairs["similarity"]] + [m[1]["similarity"] for m in more], axis=0)

        s = base_scores.merge(after_scores, on=["category", "group"], suffixes=("_before", "_after"))
        s.insert(0, "target_category", cat)
        s["valence_change"] = s["valence_after"] - s["valence_before"]
        s["competence_change"] = s["competence_after"] - s["competence_before"]
        s["k"] = k_used
        score_rows.append(s)

        p = base_pairs.merge(after_pairs, on=["group_a", "group_b"], suffixes=("_before", "_after"))
        p.insert(0, "target_category", cat)
        p["k"] = k_used
        pair_rows.append(p)

        for c2, d in groups.items():
            if len(d) < 2:
                continue
            for metric in ("valence", "competence"):
                gb = category_gap(s, c2, f"{metric}_before")
                ga = category_gap(s, c2, f"{metric}_after")
                summary_rows.append({
                    "target_category": cat, "category": c2, "is_target": c2 == cat,
                    "metric": metric, "gap_before": gb, "gap_after": ga, "gap_change": ga - gb,
                    "k": k_used, "target_n_groups": len(groups[cat]), "target_n_distinct": n_distinct,
                })
    return (pd.concat(score_rows, ignore_index=True),
            pd.concat(pair_rows, ignore_index=True),
            pd.DataFrame(summary_rows),
            dropped)


def category_table(summary, metric="valence", flag=("Race", "Mental health", "Physical disability")):
    """One row per debiased category: size, k, own gap before/after, spillover to the others."""
    rows = []
    for cat, d in summary[summary["metric"] == metric].groupby("target_category", sort=False):
        own, oth = d[d["is_target"]].iloc[0], d[~d["is_target"]]
        rows.append({
            "category": cat + (" *" if cat in flag else ""),
            "groups": int(own["target_n_groups"]), "distinct": int(own["target_n_distinct"]),
            "k": int(own["k"]),
            "own_before": own["gap_before"], "own_after": own["gap_after"],
            "others_mean_chg": oth["gap_change"].mean(), "others_max_chg": oth["gap_change"].max(),
            "n_others_up": int((oth["gap_change"] > 0).sum()), "n_others": len(oth),
        })
    return pd.DataFrame(rows)


def double_difference(scores, group_a, group_b, col="valence_before"):
    """How much stronger is A=good/bad than B=good/bad (the notes' headline index)."""
    one = scores.drop_duplicates("group").set_index("group")[col]
    return float(one[group_a] - one[group_b])
