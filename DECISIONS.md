# Decisions guide: why the project is built the way it is

This document records the judgment calls behind the dashboard, so that anyone who inherits it can see **what was decided, why, what the alternatives were, and what is still open**. For how to run and change the code, see [HANDOFF.md](HANDOFF.md). For a short overview, see the [README](README.md).

**Status: pilot.** Everything below was built by four students in one quarter (Fall 2026) for Prof. Tessa Charlesworth (Kellogg) and Prof. Martin Naunov, advised by Anastasia Kurdia. The results are leads to investigate, not findings. There are no significance tests.

## Contents

1. [The question and the design in one paragraph](#1-the-question-and-the-design-in-one-paragraph)
2. [What we measure](#2-what-we-measure)
3. [The word lists](#3-the-word-lists)
4. [The models](#4-the-models)
5. [The debiasing methods](#5-the-debiasing-methods)
6. [The "no change" cutoff](#6-the-no-change-cutoff)
7. [Confidence ranges (leave-one-out)](#7-confidence-ranges-leave-one-out)
8. [Dashboard and engineering decisions](#8-dashboard-and-engineering-decisions)
9. [Open questions raised by the client (December 2026)](#9-open-questions-raised-by-the-client-december-2026)
10. [Known limitations](#10-known-limitations)
11. [Reading list](#11-reading-list)

---

## 1. The question and the design in one paragraph

If you edit a word-embedding model to weaken one social bias (for example about race), does the model's bias toward *other* groups (age, religion, weight...) get better, worse, or stay the same? We call a change in the other categories **spillover**. For each model, each of 74 social groups gets a bias score; each of the 16 categories gets a gap (highest group score minus lowest); we remove one category's bias with one of nine methods; we re-score everything and report how every other category's gap changed. We repeat this for all 16 categories, all four models and all nine methods, and then repeat the whole thing with one word left out at a time to see which results hinge on a single word.

## 2. What we measure

| Decision | Choice | Why | Alternative we rejected |
|---|---|---|---|
| **Group score** | mean cosine(group words, positive words) minus mean cosine(group words, negative words). Positive = *nice, pleasant, wonderful, good, fantastic*; negative = *bad, horrible, horrific, disgusting, unpleasant*. A second version uses *competent, talented, smart, capable, able* versus *incompetent, untalented, dumb, incapable, unable*. | Simple, transparent, and in the spirit of embedding association tests (WEAT; Caliskan et al., 2017). Two measures check that a result is not an accident of one word list. | A full WEAT effect size with permutation tests (more standard, but needs bigger word lists than ours, see section 3). |
| **Category gap** | highest group score minus lowest, within a category | One number per category that says "how differently does the model treat the groups of this category". A debiasing method aims to shrink it. | **Mean absolute score** per group. We tried it first and it does not drop when the target category is debiased (the groups can all stay far from zero while becoming equal), so it does not measure what we want. |
| **Spillover** | change in the *other* categories' gaps after debiasing the target | This is the research question. | none |
| **"Worse / better"** | a gap that *grows* means the groups became more unequal ("worse"); one that shrinks is "better" | A direct reading of the gap. It says nothing about whether a group's own score became more or less favourable. | A signed score change per group (available on the "Data" tab and in the per-group chart). |

Important: a bias score is a distance between points **inside a model**. It is not how an AI system would treat a person. This is stated on the poster and the dashboard and should be repeated in any write-up.

## 3. The word lists

- **72 groups** come from Charlesworth et al. (2023), *Journal of Personality and Social Psychology*, via the authors' OSF project (https://osf.io/gzuy4/; files `stigmalists_relativegroups.csv` and `stigmaclusters_relativegroups.csv`). They are in `data/groups_72.csv` (columns: category, group, words). A group is one row of the OSF file, for example `old_young` = the "old" word list, defined relative to "young". The "(vs. ...)" in the dashboard only says which opposite the list was paired with; each group is scored on its own words.
- **Categories** come from the clusters file. Four rows were blank (Fertility, Attractiveness) and were assigned by us; Blue collar and White collar were merged into Occupation. These are our calls and are easy to change in the CSV.
- **Gender groups (2 more, so 74 groups in 16 categories).** The 72 contain no gender category. Prof. Charlesworth supplied two short lists (12 words each, including pronouns): `female_male` (female woman girl feminine femininity daughter mother maternal sister she hers her) and `male_female` (male man boy masculine masculinity son father paternal brother he his him). They are in `data/groups_added.csv`. Because they are short, hand-written and include pronouns, they are **not directly comparable** with the other 72 and the dashboard says so. To use different word lists, replace that file, rerun `run.py` and `confidence.py`, then `build_dashboard.py`.
- **Identical lists.** Several groups share the same word list (for example six `white_*` groups). They stay in the scoring tables but are **collapsed when building the subspace** (otherwise one repeated list would count several times). In code this is `distinct_centroids()`.
- **Offensive terms.** The lists contain slurs and other offensive words because they come from a study of stigma in language. We left them in unchanged. Warn new users.
- **Words that are missing from a model** (out-of-vocabulary) are dropped; the number dropped is recorded by `build_vectors`.
- **Size.** Lists have about 4 to 12 words, so one word can move a score. That is the reason for the leave-one-out ranges (section 7).

## 4. The models

| Model | Size | Why included |
|---|---|---|
| GloVe wiki-gigaword 100d | 100 numbers per word | classic, small, easy to load (gensim-data); Pennington et al., 2014 |
| fastText wiki-news subwords 300d | 300 | classic, uses word pieces so rare words are handled better; Mikolov et al., 2018 |
| BERT base uncased | 768 | the most widely used transformer; shows whether results carry over to a different kind of model |
| Qwen3-Embedding 0.6B | 1024 | a current embedding model, the largest we could run on a laptop; Zhang et al., 2025 |

**BERT and Qwen are built for sentences, not single words.** `embed_models.py` feeds each word to them *alone* (no sentence around it) and saves the result as ordinary word vectors: BERT = mean of the last layer over the word-pieces (not the [CLS]/[SEP] markers); Qwen = the last-token embedding, no instruction prefix. This is a simplification and an unusual input for them. It was done so that all four models can go through exactly the same pipeline. A better approach would embed each word in several example sentences and average (see "Next steps" in HANDOFF.md).

**Different scales.** BERT's and Qwen's vectors are much more alike overall (the average cosine between two group words is about 0.48 for BERT and 0.61 for Qwen, against about 0.11 for GloVe), so their scores sit in a narrow band. BERT's scores and gaps are about five times smaller. That is why the "no change" cutoff is scaled for BERT (section 6) and why the dashboard draws each model's panel on its own scale. **Do not compare bar lengths across models**, compare which categories moved and in which direction.

## 5. The debiasing methods

Nine methods, defined in `forge_bias.py` (`debias_set`) and listed in `run.py`. Every method is applied to **one category at a time** and changes **every word in the model** (so we can see the spillover). `k` in the outputs = number of directions removed (0 for the Disparate Impact Remover, which removes none).

| Tag | Name on the poster | What it does | Parameters and decisions |
|---|---|---|---|
| `fullrank` | Delete all differences | Subtract the subspace spanned by the category's *distinct group centroids* from every vector (the "neutralize" step of Bolukbasi et al., 2016). | The subspace has (number of distinct groups - 1) directions at most. Centroids are unit-normalised means. This is the baseline method. |
| `k3` | Delete top 3 | Same, capped at the 3 strongest directions. | Many categories have only 1-2 directions, so k3 equals fullrank there. |
| `hard` | Delete, then equalize | Neutralize, then put the category's groups at equal distance from every other word ("equalize"). | Bolukbasi's equalize works on word *pairs*; our groups are word lists, so the category's groups themselves form the equality set. Results for other categories match `fullrank` by design. |
| `inlp` | Repeat find-and-delete | Iterative nullspace projection (Ravfogel et al., 2020): train a linear classifier to guess the group, delete the directions it used, repeat. | Ridge classifier; stop when 3-fold cross-validated accuracy is no better than guessing the biggest group plus 0.05, or after 10 rounds. Can fail on tiny lists. The cross-validation split uses a random seed (the browser version uses a different random number generator, so it can differ slightly). |
| `leace` | Erase all a classifier uses | Linear concept erasure (Belrose et al., 2023): after it, no linear classifier can tell the groups apart, with the smallest change to the vectors. | Covariance **shrinkage 0.1**, chosen so the vectors change about as much as under the other methods; the groups' means coincide afterwards whatever the shrinkage. Not a plain deletion of directions, because it rescales words first. |
| `dir` | (added after the poster) | **Disparate Impact Remover** (Feldman et al., 2015; the method in IBM's AIF360 toolkit), adapted to word vectors. Each vector dimension is a "feature" and the category's groups are the "protected attribute". In each dimension, each group's values are mapped, quantile by quantile, onto the median of the groups' distributions (full repair, level 1). | See section 9 for the open question about which words it should touch. Words outside the category use one **pooled** map fitted on all the category's words; outside the sample range the end offset is carried over. Removes no directions. AIF360 is built for classifiers, so most of its other methods do not apply to word vectors; this one does. |
| `partial` | Delete half | Removes half (`PARTIAL_STRENGTH = 0.5`) of each word's component in the group subspace. A simple "soft" debias. | 0.5 is arbitrary. |
| `random` | Control: random | Removes the same number of **random** directions, averaged over 10 draws (`RANDOM_DRAWS = 10`). | Not a debiasing method. It shows how much spillover comes from changing the model at all. A real method's spillover only means something if it is clearly larger than this. |
| `toppc` | Generic cleanup | Subtracts the average vector and the top `dim // 100` principal directions of the model's 50,000 most frequent words (Mu & Viswanath, 2018, "all-but-the-top"): 1 for GloVe, 3 for fastText, 7 for BERT, 10 for Qwen. | Not tied to any category, so every category gives the same result. Included as a *benchmark* (Prof. Charlesworth called it a good idea for benchmarking). See section 9 for what it does and why. |

**Why these methods?** The first four are standard published ways to remove a "bias subspace". LEACE is the current theory-backed way to erase linear information. The Disparate Impact Remover was added at the client's request for an "AIF360-style" method; AIF360 is a toolkit for classifiers, so only this one fits word vectors. Partial removal is a gentler variant. The last two are comparison baselines, not fixes.

**Assumption shared by the direction-removing methods:** bias is a straight line through the model. A method that works on one model may do little on another.

## 6. The "no change" cutoff

A change in a gap smaller than **0.005** counts as "barely changed" (**0.001 for BERT**, whose scores are about five times smaller). This is a judgment call to avoid reading noise as an effect, **not a statistical test**. In code it is `SMALL_BY` in `build_dashboard.py` (per model), read as `SMALL` in `dashboard_template_v4.html`. Changing it changes the worse/same/better counts on the tiles (but not the underlying numbers).

An idea we did not build: use one scale-free cutoff for all models (see section 9, generic cleanup).

## 7. Confidence ranges (leave-one-out)

`confidence.py` reruns the **whole pipeline once per word position**. For replicate *r* it drops the *r*-th word of **every** group's list (wrapping around for shorter lists), so every word is left out at least once (about 14,000 reruns across all models, methods and categories). The smallest and largest result over the replicates is the **confidence range**, drawn as a thin line. A change whose range crosses zero is labelled **"unsure"**.

What it does **not** cover: only the group word lists are perturbed, not the good/bad lists, the choice of model or the choice of method. So the ranges **understate** the full uncertainty. They are also not confidence intervals in the statistical sense. `build_dashboard.py` adds the full-list value to every range so a range always contains the value shown.

Why not bootstrap or permutation tests: the lists are 4-12 words, which is too few to resample meaningfully. Leave-one-out directly answers "does this result hinge on one word?".

## 8. Dashboard and engineering decisions

- **One static page** (`index.html`, built by `build_dashboard.py` from `dashboard_template_v4.html`), hosted free on GitHub Pages from `main`. There is no server, which keeps hosting free and the page easy to share. The cost: everything is precomputed, and anything that needs heavy compute has to run in the visitor's browser.
- **Pairwise similarity is loaded on demand** (`pairs/<model>_<method>.json`, a few hundred KB each) instead of being embedded in the page. The full pairwise CSVs are about 5 MB each, are not committed (`.gitignore`) and are regenerated by `run.py`.
- **"Your word lists" tab.** Visitors upload a CSV (category, group, words) and the whole pipeline runs **in their browser** (`mine/engine.js`, UI in `mine/ui.js`), so nothing is uploaded. It supports all nine methods and the leave-one-out ranges. It is **GloVe only** because it needs the model's vectors in the browser: `mine/glove_vocab.bin` holds the 50,000 most frequent words plus the built-in group and concept words at 16-bit precision (about 10 MB, loaded once). Supporting a visitor's *own embeddings* was asked for by the client but was not built: it needs far more memory and storage than a static page offers, so it was left for the next team.
- **Python and JavaScript must agree.** `tests/engine_parity.js` runs the browser engine on the built-in groups and compares it with the Python CSVs. Expect differences below about 0.0001 for most methods, below about 0.001 for the Disparate Impact Remover (half-precision vectors; this method is sensitive to tiny changes in the order of values), and INLP's folds and the random control use a different random number generator.
- **Every results file carries `model`, `method` and `k`**, so a CSV is self-describing when opened in Excel.
- **Network tab.** Dots are groups; a line means the model treats two groups as similar. The slider shows the strongest N% of connections, and **the cutoff is computed from the "before" similarities and reused for "after"**. This makes before/after comparable (the same cutoff in both), but it means a method that raises similarity everywhere makes many more lines appear (see section 9). Positions come from a 2-D projection of many dimensions and are approximate.
- **Plain language.** The audience is social scientists and humanities researchers with no coding. Text on the site and poster avoids jargon where possible ("delete" for "project out", "word links" for "cosine similarity").
- **Poster and video.** The poster lists 8 techniques; the dashboard now has 9 (the Disparate Impact Remover was added afterwards and the client agreed to leave the poster as is).

## 9. Open questions raised by the client (December 2026)

Prof. Charlesworth's feedback after seeing the poster and video. Both are **unresolved** and are the best starting point for the next team.

### 9.1 The Disparate Impact Remover connects almost every group in the Network tab

**What happens.** After this method, average similarity between all pairs of groups rises in every model (GloVe 0.106 to 0.167, fastText 0.304 to 0.398, BERT 0.475 to 0.561, Qwen 0.612 to 0.699); the other methods move it by about 0.02 or less. In BERT the share of pairs above cosine 0.5 goes from 29% to 87%. Because the Network tab reuses the "before" cutoff, many more lines appear.

**Why.** The current implementation reshapes **all** words, not just the category's groups. Words outside the category go through one pooled map fitted on the category's words, and that map pulls every word toward the narrower distribution of a single group. Measured on the full set of group words, the spread per dimension shrinks about 20% (GloVe 0.48 to 0.38, BERT 0.35 to 0.28) and the average cosine rises (GloVe 0.110 to 0.183 for race). So the "everything is connected" picture is largely a side effect of squeezing the whole model, not evidence that these groups became alike.

**What the client suggested.** Apply the method **only to the category's own words**.

**What we found when we tried it** (GloVe, removing race; a throwaway test, not in the code):

| Version | Race gap | Other categories |
|---|---|---|
| Current (all words) | 0.085 to 0.033 | 3 got worse; largest change 0.033 |
| Own words only | 0.085 to 0.007 | **no change at all** (largest change 0.00000) |

The own-words version removes the inflated network and shrinks the race gap much more, but it has **zero spillover by construction**: the other categories' words and the good/bad words are not touched, so their scores cannot move. It therefore cannot measure the thing this project is about. Reasonable options for the next team: (a) keep the current version and document the squeeze (current choice); (b) add the own-words version as a *tenth* method, as a "local" comparison, clearly labelled as having no spillover by design; (c) a middle road, for example repairing the category's words and fitting the pooled map so that it preserves the overall spread of other words (for example by rescaling to the original per-dimension standard deviation); this was not tested.

How to implement (b): in `disparate_impact_remover` (Python) and `dirRepair` (`mine/engine.js`), repair only the groups of the target category (a group with an identical word list uses its twin's map), and return every other vector unchanged. Then add a tag to `run.py`, `confidence.py`, `build_dashboard.py`, `mine/engine.js` and the method text in `dashboard_template_v4.html` (see HANDOFF.md, "Add a method").

### 9.2 "Generic cleanup" makes bias scores worse, especially for BERT and Qwen

**What happens.** Gaps among the other categories grow in most categories (good vs. bad, categories that got worse: GloVe 9 of 16, fastText 14, BERT 15, Qwen 12), while the random control grows none.

**Our explanation: mostly a change of scale.** BERT and Qwen vectors share a very large common component (average cosine between any two group words 0.48 and 0.61), which squeezes every score into a narrow band. Generic cleanup removes the average vector and the top shared directions, the average cosine drops to about 0.03 and 0.02, and the scores spread out. The category gaps grow by about the same factor as the spread of all group scores (good vs. bad):

| Model | Gaps grow | Spread of all group scores grows |
|---|---|---|
| GloVe | 1.15x | 1.1x |
| fastText | 1.5x | 1.5x |
| BERT | 2.5x | 2.6x |
| Qwen | 1.8x | 1.9x |

So the cleanup does not appear to *add* bias; it makes the existing differences easier to see on a more spread-out scale. This is a plausible reading, **not a proven one**: with this test we cannot fully separate "differences revealed" from "scale changed".

**Proposed fix (not built): a scale-free score.** Divide every score by the spread (standard deviation) of all 74 group scores *in the same state* (the "before" spread for before numbers, the "after" spread for after numbers). A method that only stretches or shrinks the scale would then show no change, and real shifts between groups would still show. The "no change" cutoff could also become one number for all four models. It would touch the Python scoring, `confidence.py`, `mine/engine.js`, the dashboard text and every results file, so it needs a full rerun and redeploy. Alternative: subtract the average word vector before computing cosines in every model.

**Background reading** for why this happens: Mu & Viswanath (2018) introduce the method and show that word vectors share a large common mean and a few dominant directions; Ethayarajh (2019) shows BERT-style vectors occupy a narrow cone (anisotropy); Timkey & van Schijndel (2021) show a few "rogue" dimensions dominate similarity in transformer models. Full references are in section 11.

## 10. Known limitations

- Pilot: small models, short word lists, no formal significance tests; results are leads, not conclusions.
- BERT and Qwen see each word with no sentence around it (section 4).
- Words with several meanings ("white", "black", "native", "dumb") are blended into one point.
- Several groups share identical word lists; they are collapsed for the subspace but still scored.
- The two Gender groups are not comparable with the other 72 (section 3).
- The confidence ranges only vary the group word lists (section 7).
- The "no change" cutoff is a judgment call (section 6).
- The browser tab is GloVe only and its numbers differ slightly from Python (section 8).
- No user study with non-technical researchers yet; the dashboard was reviewed by faculty and the Forge directors only.

## 11. Reading list

Methods we implemented:

- Bolukbasi, T., Chang, K.-W., Zou, J., Saligrama, V., & Kalai, A. (2016). *Man is to computer programmer as woman is to homemaker? Debiasing word embeddings.* NeurIPS. arXiv:1607.06520. (neutralize and equalize; `fullrank`, `k3`, `hard`)
- Ravfogel, S., Elazar, Y., Gonen, H., Twiton, M., & Goldberg, Y. (2020). *Null it out: Guarding protected attributes by iterative nullspace projection.* ACL. arXiv:2004.07667. (`inlp`)
- Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., & Biderman, S. (2023). *LEACE: Perfect linear concept erasure in closed form.* NeurIPS. arXiv:2306.03819. (`leace`)
- Feldman, M., Friedler, S. A., Moeller, J., Scheidegger, C., & Venkatasubramanian, S. (2015). *Certifying and removing disparate impact.* KDD. arXiv:1412.3756. (`dir`)
- Bellamy, R. K. E., et al. (2018). *AI Fairness 360: An extensible toolkit for detecting, understanding, and mitigating unwanted algorithmic bias.* arXiv:1810.01943. (the toolkit behind the `dir` method)
- Mu, J., & Viswanath, P. (2018). *All-but-the-top: Simple and effective postprocessing for word representations.* ICLR. arXiv:1702.01417. (`toppc`)

Data and models:

- Charlesworth, T. E. S., Sanjeev, N., Hatzenbuehler, M. L., & Banaji, M. R. (2023). *Identifying and predicting stereotype change in large language corpora: 72 groups, 115 years (1900-2015), and four text sources.* Journal of Personality and Social Psychology, 125(5), 969-990. https://doi.org/10.1037/pspa0000354 (the 72 groups and their word lists). OSF project: https://osf.io/gzuy4/
- Pennington, J., Socher, R., & Manning, C. (2014). *GloVe: Global vectors for word representation.* EMNLP.
- Mikolov, T., Grave, E., Bojanowski, P., Puhrsch, C., & Joulin, A. (2018). *Advances in pre-training distributed word representations.* LREC. arXiv:1712.09405. (fastText)
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of deep bidirectional transformers for language understanding.* NAACL. arXiv:1810.04805.
- Zhang, Y., et al. (2025). *Qwen3 Embedding: Advancing text embedding and reranking through foundation models.* arXiv:2506.05176.

Background on measuring and interpreting embedding bias:

- Caliskan, A., Bryson, J. J., & Narayanan, A. (2017). *Semantics derived automatically from language corpora contain human-like biases.* Science. arXiv:1608.07187. (WEAT, the association-test idea behind our score)
- Gonen, H., & Goldberg, Y. (2019). *Lipstick on a pig: Debiasing methods cover up systematic gender biases in word embeddings but do not remove them.* NAACL. arXiv:1903.03862. (why removing a direction may hide, not remove, bias)
- Blodgett, S. L., Barocas, S., Daume III, H., & Wallach, H. (2020). *Language (technology) is power: A critical survey of "bias" in NLP.* ACL. arXiv:2005.14050. (a survey finding that bias measures and mitigation techniques are often poorly matched to their stated motivations)
- Ethayarajh, K. (2019). *How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings.* EMNLP. arXiv:1909.00512. (contextual embeddings are not isotropic, i.e. they sit in a narrow region of the space; the paper studies words in context, whereas we embed each word alone)
- Timkey, W., & van Schijndel, M. (2021). *All bark and no bite: Rogue dimensions in transformer language models obscure representational quality.* EMNLP. arXiv:2109.04404.

**Verification (18 December 2026).** The arXiv numbers, titles and authors of every arXiv entry, and the journal or proceedings details of Charlesworth et al. (2023), Caliskan et al. (2017), Pennington et al. (2014), Bellamy et al. (2019), Feldman et al. (2015), Ravfogel et al. (2020), Gonen & Goldberg (2019), Blodgett et al. (2020), Ethayarajh (2019), Timkey & van Schijndel (2021), Devlin et al. (2019) and Mikolov et al. (2018), were checked against the arXiv and Crossref records. Not checkable that way (no DOI), so listed from memory: the NeurIPS venues of Bolukbasi et al. (2016) and Belrose et al. (2023), and the ICLR venue of Mu & Viswanath (2018; the arXiv version also lists Suma Bhat as an author, the ICLR paper lists two). Bellamy et al. also appeared as a journal paper: IBM Journal of Research and Development, 63(4/5), 2019, https://doi.org/10.1147/JRD.2019.2942287. Qwen3 Embedding is an arXiv preprint (2025), with 12 authors; cite it as Zhang et al.

**Content check (18 December 2026).** The arXiv abstracts were read against the one-line description given for each paper. They support: INLP (Ravfogel), LEACE (Belrose; "prevents all linear classifiers from detecting a concept"), all-but-the-top (Mu & Viswanath; remove the mean vector and a few top directions), WEAT (Caliskan), "hiding, not removing" (Gonen & Goldberg), rogue dimensions dominating cosine similarity (Timkey & van Schijndel), non-isotropy (Ethayarajh), and the 12 authors of Qwen3 Embedding. Two descriptions were too strong and were reworded (Blodgett et al., Ethayarajh). The OSF project title matches Charlesworth et al. (2023); its files were not opened. **Not confirmed from abstracts, only from the papers' full text, which was not read:** that Bolukbasi et al. define the neutralize and equalize steps as we implement them, that Feldman et al.'s repair procedure is the one AIF360's Disparate Impact Remover uses, and that AIF360's paper lists that algorithm. Read those sections before citing them for exact details.

The first draft of this list had the Charlesworth et al. (2023) title wrong; it is corrected above.
