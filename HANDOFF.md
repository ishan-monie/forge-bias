# Handoff guide

For whoever takes this project over (the PhD students, or anyone else). Read this first, then [DECISIONS.md](DECISIONS.md) for *why* things are the way they are, and the [README](README.md) for the method summary.

**Live site:** https://ishan-monie.github.io/forge-bias/  |  **Code:** https://github.com/ishan-monie/forge-bias
**Client:** Prof. Tessa Charlesworth (Kellogg). **Faculty:** Prof. Martin Naunov. **Advisor:** Anastasia Kurdia.
**Original team (Fall 2026):** Ishan Monie, Jatin Hooda, Kriti Sujeeth, Yihan Wang. The original team is no longer working on it, so questions go to the client first.

**Status:** a finished pilot. Four models, 74 groups, nine methods, leave-one-out ranges, and a public dashboard. It is **not** a research result: no significance tests, short word lists, small models.

## 1. What is here

```
forge_bias.py        the science: scores, gaps, every debiasing method (start reading here)
run.py               runs every model x every method, writes results_<model>_<method>_*.csv
confidence.py        leave-one-out ranges, writes results_<model>_<method>_confidence_*.csv
embed_models.py      makes BERT and Qwen word vectors (one word at a time) into embeddings/
make_vocab.py        exports the GloVe vectors the browser tab needs into mine/
build_dashboard.py   turns the results into the single page index.html
dashboard_template_v4.html   the page itself (HTML, CSS, JavaScript, all text)
dashboard_template_v2.html   an older, more technical single-model page (kept for reference)
mine/engine.js       the whole pipeline re-implemented in JavaScript for the "Your word lists" tab
mine/ui.js           that tab's interface
mine/glove_vocab.*   GloVe vectors for 50,000 common words + the built-in words (about 10 MB, half precision)
data/groups_72.csv   the 72 groups (category, group, words) from Charlesworth et al. 2023
data/groups_added.csv  the 2 Gender groups (word lists from Prof. Charlesworth); add more groups here
pairs/               pairwise similarity before/after, loaded by the page on demand
tests/engine_parity.js  checks the JavaScript engine against the Python results
results_*.csv        all outputs (committed, except the large *_pairwise.csv, which run.py regenerates)
index.html           the built page that GitHub Pages serves (do not edit by hand; it is generated)
```

Other documents: [README.md](README.md) (summary), [DECISIONS.md](DECISIONS.md) (every judgment call, open questions and a reading list).

## 2. Set up and run everything

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt   # torch + transformers only needed for embed_models.py

python embed_models.py            # BERT and Qwen vectors -> embeddings/ (downloads about 1.6 GB, not committed)
python run.py                     # GloVe/fastText download through gensim (about 130 MB and 1 GB); writes results_*.csv
python confidence.py              # leave-one-out ranges (the slowest step)
python make_vocab.py              # only if the group words changed (browser tab)
python build_dashboard.py         # builds index.html
```

Handy options:

- `python run.py glove100` runs one model (slugs: `glove100`, `fasttext300`, `bert768`, `qwen1024`); the same works for `confidence.py`.
- `ONLY=dir python run.py` (or `ONLY=dir python confidence.py bert768 qwen1024`) runs just one method (use the method tags from the table in DECISIONS.md). On Windows PowerShell: `$env:ONLY="dir"; python run.py`.
- `python -m http.server 8000` in the repo root, then open http://localhost:8000/index.html to test the page locally.
- `node tests/engine_parity.js fullrank,dir` checks the browser engine against Python (Node.js needed; see its header for what to expect).

## 3. How to change things

### Change or add word lists or groups
1. Edit `data/groups_72.csv` or `data/groups_added.csv` (columns: category, group, words; words separated by spaces; a new category name creates a new category).
2. Rerun `run.py`, `confidence.py` (`make_vocab.py` too, so the browser tab knows the new words), then `build_dashboard.py`.
3. The text on the page and poster says "74 groups in 16 categories"; search the template and README for those numbers.

### Change the positive/negative word lists
`CONCEPTS` at the top of `forge_bias.py` (good/bad and competent/incompetent). Rerun everything, then rebuild.

### Add a model
1. Anything gensim can load works. Add a line to `MODELS` in **both** `run.py` and `confidence.py` (keep them in sync): slug, gensim-data name or path to a `.kv` file in `embeddings/`, display name.
2. If its vectors need building first (like BERT/Qwen), add it to `embed_models.py`.
3. Add it to `MODELS` in `build_dashboard.py` too (a third copy of the list, keep it in sync). That file also has a per-model note (`NOTES`) and the "no change" cutoff (`SMALL_BY`); scale the cutoff if the model's scores are much smaller or larger than GloVe's.
4. Rerun, then rebuild.

### Add a debiasing method
The best worked example is `dir` (the most recent). Touch these:
1. `forge_bias.py`: write the function and add a branch to `debias_set` (it returns a list of debiased vector dictionaries and `k`, the number of directions removed; 0 if none).
2. `run.py` and `confidence.py`: add the tag to `METHODS`.
3. `build_dashboard.py`: add the tag to `TAGS`.
4. `mine/engine.js`: mirror the method in `debiasSet` so the "Your word lists" tab supports it; check with `tests/engine_parity.js`.
5. `dashboard_template_v4.html`: add the method description (`MNOTE`), the entry in the "debiasing methods you can choose" list, and any special wording (see how `dir` avoids printing "0 directions").
6. Add a line to the README and the table in DECISIONS.md.
7. Run it (`ONLY=<tag> python run.py` and `ONLY=<tag> python confidence.py`), rebuild, test locally, push.

### Change the "no change" cutoff
`SMALL_BY` in `build_dashboard.py` (0.005, and 0.001 for BERT). It only changes the worse/same/better counts and colours.

### Edit the page text
Everything the visitor reads is in `dashboard_template_v4.html`. Edit the template, then run `python build_dashboard.py` to regenerate `index.html`. Never edit `index.html` directly (it is overwritten).

## 4. Deploying

The site is GitHub Pages serving the `main` branch from the repository root. To publish a change: rebuild `index.html`, commit, and `git push` to `main`. The page updates in a minute or two. If you move the repository, enable Pages again in the repository settings (Settings, Pages, deploy from branch `main`, folder `/ (root)`) and update the links in `README.md` and `HANDOFF.md`.

The page is fully static (no server, no database, no cost). Large files are in the repository on purpose (`mine/glove_vocab.bin` about 10 MB; `pairs/*.json` a few hundred KB each). Do not commit `embeddings/` (about 1.6 GB) or `results_*_pairwise.csv` (about 5 MB each); both are in `.gitignore`.

## 5. Things that will trip you up

- **`run.py`, `confidence.py` and `build_dashboard.py` each have their own `MODELS` list (and `run.py`/`confidence.py` their own `METHODS`; `build_dashboard.py` has `TAGS`). Keep them in sync.**
- **The Python and JavaScript engines must agree.** If you change a method in `forge_bias.py`, mirror the change in `mine/engine.js` and rerun `tests/engine_parity.js`. Small expected differences are listed in DECISIONS.md section 8.
- **BERT and Qwen scores are on a different scale** (about five times smaller for BERT). Never compare bar lengths across models.
- **The browser tab is GloVe only.** It is not a bug.
- **The 2 Gender groups are not like the other 72** (short, hand-written, with pronouns).
- **`results_*` files are generated.** Edit the code and rerun instead of editing CSVs by hand.
- **The word lists contain offensive words** (they come from a study of stigma in language). That is intentional.
- **A score is a distance inside a model, not how an AI treats people.** Say this whenever results are shown.
- File paths in the scripts are relative to the repository folder; run them from there.

## 6. What is not done (suggested next steps)

From the client and the original team, roughly in order of value:

1. **Resolve the two open questions in DECISIONS.md section 9**: (a) whether the Disparate Impact Remover should reshape the whole model (current, inflates the network) or only the category's own words (zero spillover by construction, a measured result), and (b) whether to add a **scale-free score** so generic cleanup and models of different scale can be compared fairly.
2. **Upload your own embeddings.** Asked for by the client; not built because a static page cannot hold large models. Options: a small server or notebook, or a "bring your own vectors" file limited to the words needed (the group and concept words plus a frequent-word sample).
3. **User-selectable debiasing options** beyond picking a method (for example choose the strength, the shrinkage, or the number of directions).
4. **Better word embeddings for BERT/Qwen**: embed each word inside several example sentences and average, instead of one word alone.
5. **Formal statistics** (significance tests, bootstrap over words and over lists, effect sizes), with larger word lists. The leave-one-out ranges are only a first look.
6. **More and larger models**, and more word lists.
7. **User testing** with non-technical researchers; the tool has been reviewed only by faculty and the Forge directors.
8. **Hosting logistics** if the tool should live somewhere official (a university page or lab site).
9. Make the browser tab support models other than GloVe (needs smaller exported vocabularies).

## 7. Where the history lives

- The git log tells the story of what was added when. Each commit message says what changed.
- The poster, the user stories, press release and the walkthrough video were project deliverables and are not in this repository.
- The client's questions and our answers (the Disparate Impact Remover network effect and the generic cleanup) are written up in DECISIONS.md section 9.
