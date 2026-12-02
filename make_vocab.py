"""Export the GloVe vectors the dashboard's "Your word lists" tab needs, so it can run in the browser with no server.

    python make_vocab.py        # writes mine/glove_vocab.bin and mine/glove_vocab.json

Vocabulary = the 50,000 most frequent lowercase alphabetic GloVe words, plus every word of the built-in groups and the
good/bad/competent/incompetent lists. Vectors are stored as 16-bit floats (about 10 MB), words in the json, in the same order.
The json also carries what the browser cannot compute from this subset: the "generic cleanup" mean and top directions,
which the dashboard's other tabs get from the 50,000 most frequent words of the full model (see top_pc_context).
"""
import json, os
import numpy as np
from forge_bias import *

N_FREQUENT = 50000
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "mine")
os.makedirs(OUT, exist_ok=True)

kv = load_embedding("glove-wiki-gigaword-100")
words = []
for w in kv.index_to_key:
    if w.isalpha() and w.isascii() and w.islower():
        words.append(w)
        if len(words) >= N_FREQUENT:
            break
have = set(words)
groups = {c: {g: [w for w in ws if w in kv.key_to_index] for g, ws in d.items()} for c, d in GROUPS.items()}
extra = [w for d in groups.values() for ws in d.values() for w in ws] + [w for ws in CONCEPTS.values() for w in ws]
for w in extra:
    if w not in have and w in kv.key_to_index:
        words.append(w); have.add(w)
mat = np.stack([kv[w] for w in words]).astype(np.float16)
mat.tofile(os.path.join(OUT, "glove_vocab.bin"))
mu, B = top_pc_context(kv)
json.dump({"dim": int(mat.shape[1]), "words": words, "concepts": CONCEPTS, "groups": groups,
           "toppc": {"mu": mu.tolist(), "B": B.tolist()}},
          open(os.path.join(OUT, "glove_vocab.json"), "w"), separators=(",", ":"))
print(len(words), "words;", os.path.getsize(os.path.join(OUT, "glove_vocab.bin")) / 1e6, "MB;", os.path.getsize(os.path.join(OUT, "glove_vocab.json")) / 1e3, "KB json")
