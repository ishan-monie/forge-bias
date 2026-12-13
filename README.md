# LLM bias prototype

When you remove one social bias from a word embedding (for example racial bias), does bias toward the **other** groups get better, worse, or stay the same?

**Live dashboard:** https://ishan-monie.github.io/forge-bias/

**Guides:** [HANDOFF.md](HANDOFF.md) (how to run, change and extend this project, and what is left to do) and [DECISIONS.md](DECISIONS.md) (every judgment call and why, open questions from the client, and a reading list with paper links). Start there if you are taking the project over.

This is a prototype, not a research finding: small pre-trained models and short word lists. Leave-one-out confidence ranges (below) show how much a result depends on any single word, but there are no formal significance tests.

## What it does

1. Takes a pre-trained embedding: GloVe 100d, fastText 300d, BERT base (768d) and Qwen3-Embedding 0.6B (1024d). BERT and Qwen are built for sentences, so `embed_models.py` feeds each word to them on its own (BERT: mean of the last layer over the word-pieces; Qwen: the model's last-token embedding) and saves the result as ordinary word vectors. This is a simplification, and their vectors are much more alike overall, so their scores sit on a different scale (BERT's are about five times smaller, so the dashboard's "no change" cutoff is 0.001 for BERT, 0.005 for the others).
2. Scores each of 74 social groups (the 72 from Charlesworth et al., plus two gender groups whose word lists Prof. Charlesworth supplied): mean cosine similarity to positive words minus mean cosine similarity to negative words (also for competent vs. incompetent).
3. Defines a category's **gap** as its highest group score minus its lowest.
4. "Debiases" one category with one of nine methods (`k` in the outputs is the number of directions removed; it is 0 for the Disparate Impact Remover, which removes no directions):
   - **Subtract group subspace**: subtract the subspace spanned by the category's distinct group centroids (the neutralize step of Bolukbasi et al., 2016).
   - **Top 3 directions**: the same, capped at the 3 strongest directions.
   - **Hard debias**: neutralize + equalize (Bolukbasi et al., 2016), with the category's groups as the equality set.
   - **INLP**: iterative nullspace projection (Ravfogel et al., 2020), run until a held-out linear classifier cannot beat guessing.
   - **LEACE**: linear concept erasure (Belrose et al., 2023). Covariance shrinkage 0.1, chosen so the vectors change about as much as under the other methods; the groups' means coincide afterwards whatever the shrinkage.
   - **Disparate Impact Remover** (AIF360-style; Feldman et al., 2015): AIF360 is a fairness toolkit for classifiers, so most of its methods do not apply to word vectors. This one does: each vector dimension is a feature and the category's groups are the protected attribute. In every dimension, each group's values are mapped, quantile by quantile, onto the median of the groups' distributions (full repair, level 1). Other words (attribute words, other categories) use the same map fitted on all the category's words pooled. It removes no directions, so the category's gap usually shrinks only part of the way. Implemented in `forge_bias.py` (`disparate_impact_remover`) and mirrored in `mine/engine.js` (`dirRepair`); the browser version differs by up to about 0.001 because its vectors are stored at half precision.
   - **Partial removal**: removes half of each word's component in the group subspace (a simplified "soft" debias).
   - **Control: random directions**: removes the same number of random directions, averaged over 10 draws. Not a debiasing method; it shows how much spillover comes from changing the model at all.
   - **Generic cleanup**: removes the mean and the top `dim // 100` principal components of the 50,000 most frequent words (Mu & Viswanath, 2018, "all-but-the-top"). Not tied to any category, so every category gives the same result.
5. Re-scores everything and reports how every other category's gap changed (the spillover).
6. **Confidence ranges (leave-one-out).** `confidence.py` reruns the whole pipeline once per word position, each time leaving one word out of every group's list (so every word is left out at least once), and records the smallest and largest result. The dashboard draws these as thin lines. Only the group word lists are perturbed, not the good/bad words or the model, so the ranges understate the full uncertainty.

The dashboard (`index.html`) shows the spillover for any chosen category, per-group scores, a before/after similarity network, a side-by-side comparison of the two models, a light/dark theme switch, and CSV downloads (group scores with confidence ranges, pairwise similarity, category gaps).

## Run it

```
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python embed_models.py   # BERT and Qwen word vectors (needs torch and transformers; downloads ~1.6 GB of models) -> embeddings/
python run.py            # downloads GloVe/fastText via gensim (~130 MB, ~1 GB), writes results_*.csv
python confidence.py     # leave-one-out confidence ranges (a few minutes per model)
python build_dashboard.py  # builds index.html from the results
```

`python run.py glove100` runs a single model (slugs: glove100, fasttext300, bert768, qwen1024). `results_*_pairwise.csv` are large and not committed; `run.py` regenerates them, and the dashboard's pairwise downloads load the compact `pairs/<model>_<method>.json` files instead. Every results file carries the `model`, `method` and `k` used.

## Files

- `forge_bias.py` - scoring, subspace removal, before/after tables
- `HANDOFF.md`, `DECISIONS.md` - the handoff guide and the decisions guide (see above)
- `tests/engine_parity.js` - checks the browser engine against the Python results (`node tests/engine_parity.js`)
- `make_vocab.py` - exports the GloVe vectors the "Your word lists" tab needs (`mine/`)
- `embed_models.py` - makes the BERT and Qwen word vectors (saved in `embeddings/`, not committed)
- `run.py` - runs every model with every method
- `confidence.py` - leave-one-out confidence ranges for every model and method
- `build_dashboard.py`, `dashboard_template_v4.html` - build the single-file dashboard (`index.html`)
- `dashboard_template_v2.html` - the more technical single-model page (`forge_dashboard_v2.html`)
- `pairs/` - pairwise similarity before and after, per model and method, loaded by the dashboard on demand
- `mine/` - the dashboard's "Your word lists" tab: `engine.js` re-implements the pipeline in the browser (checked against the Python results to about 0.0001; INLP's folds and the random control use a different random number generator), `ui.js` is the tab, `glove_vocab.bin/.json` are GloVe vectors for the 50,000 most common words plus the built-in group words (16-bit floats, ~10 MB), written by `make_vocab.py`. Visitors upload a CSV of their own groups; nothing leaves the browser. GloVe only.
- `data/groups_72.csv` - the 72 groups: category, group, words
- `data/groups_added.csv` - groups added to the 72 (currently the two Gender groups, with word lists supplied by Prof. Charlesworth). To use different word lists, replace this file, rerun `run.py` and `confidence.py`, then `build_dashboard.py`.
- `results_<model>_<fullrank|k3|hard|inlp|leace|dir|partial|random|toppc>_<scores|pairwise|spillover>.csv` - outputs
- `results_<model>_<method>_confidence_<groups|gaps>.csv` - leave-one-out ranges

## Data and credits

- The 72 group word lists and their categories come from Charlesworth et al. (2023), *Journal of Personality and Social Psychology*, via the authors' OSF project: https://osf.io/gzuy4/ (`stigmalists_relativegroups.csv`, `stigmaclusters_relativegroups.csv`). The lists contain offensive terms because they come from the original study of stigma in language. Categories for four rows that were blank in the clusters file (Fertility, Attractiveness) and the merge of Blue/White collar into Occupation were assigned here.
- Embeddings are loaded through [gensim-data](https://github.com/piskvorky/gensim-data): `glove-wiki-gigaword-100` (Pennington et al., 2014) and `fasttext-wiki-news-subwords-300` (Mikolov et al., 2018).
- Methods: Bolukbasi et al. (2016), "Man is to computer programmer as woman is to homemaker?"; Ravfogel et al. (2020), "Null It Out" (INLP); Belrose et al. (2023), LEACE; Feldman et al. (2015), "Certifying and removing disparate impact" (AIF360-style method); Mu & Viswanath (2018), "All-but-the-top". Full reading list with links: [DECISIONS.md](DECISIONS.md#11-reading-list)

## Known limitations

- The 72 groups from Charlesworth et al. contain no gender category. The two Gender groups (`female_male`, `male_female`) use short word lists (12 words each, including pronouns) supplied by Prof. Charlesworth, not part of the original 72-group study, so they are not directly comparable with the rest.
- Several groups share identical word lists (for example six `white_*` groups). They stay in the scoring tables but are collapsed when computing the subspace.
- BERT and Qwen see each word with no sentence around it, which is an unusual input for them; the models are small (the largest is Qwen3-Embedding 0.6B).
- Words with several meanings ("white", "black", "native", "dumb") are blended into one point.
- Two questions from the client are still open (whether the Disparate Impact Remover should touch only the category's own words, and a scale-free score for comparing models); see [DECISIONS.md](DECISIONS.md#9-open-questions-raised-by-the-client-december-2026).
- A change smaller than 0.005 is treated as "no change"; this is a judgment call, not a statistical test. The confidence ranges are separate: a change whose range crosses zero is shown as "unsure".
