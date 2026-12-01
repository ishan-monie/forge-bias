"""Turn transformer models (BERT, Qwen3-Embedding) into word vectors that the rest of the pipeline can use.

    python embed_models.py            # both models
    python embed_models.py bert       # just one: bert | qwen

The pipeline scores words one at a time, so each word is fed to the model on its own, with no sentence around it,
and the result is saved as a gensim KeyedVectors file in embeddings/ (like GloVe or fastText). Vocabulary: every word
in the 74 group lists and the concept lists, plus the 20,000 most frequent words of GloVe (alphabetic only), which the
"generic cleanup" method uses to find the model's main directions.

  bert : bert-base-uncased. The word is split into word-pieces; the vector is the mean of the last layer over those
         pieces (not the [CLS] / [SEP] markers). 768 numbers per word.
  qwen : Qwen/Qwen3-Embedding-0.6B, an embedding model. The vector is the last-token embedding, which is how the model
         is meant to be used, with no instruction prefix. 1024 numbers per word.

These "decontextualized" vectors are a simplification: the models were built for sentences, so single words are an
unusual input. Their cosine similarities are also much higher on average than GloVe's, so scores sit on a different scale.
"""
import os
import sys
import numpy as np
import torch
from gensim.models import KeyedVectors
import gensim.downloader as api
from transformers import AutoModel, AutoTokenizer
from forge_bias import CONCEPTS, group_table

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "embeddings")
N_FREQUENT = 20000
BATCH = 128


def vocabulary():
    need = []
    for _, _, words in group_table():
        need += words
    for words in CONCEPTS.values():
        need += words
    glove = api.load("glove-wiki-gigaword-100")
    frequent = [w for w in glove.index_to_key[: N_FREQUENT * 3] if w.isalpha()][:N_FREQUENT]
    seen, vocab = set(), []
    for w in frequent + sorted(set(need)):          # frequent words first, so the "top" words really are the frequent ones
        if w not in seen:
            seen.add(w); vocab.append(w)
    return vocab


@torch.no_grad()
def embed_bert(vocab, device):
    name = "bert-base-uncased"
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()
    out = []
    for i in range(0, len(vocab), BATCH):
        enc = tok(vocab[i:i + BATCH], return_tensors="pt", padding=True, truncation=True, max_length=16).to(device)
        h = model(**enc).last_hidden_state                                     # (batch, tokens, 768)
        keep = enc["attention_mask"].clone()
        keep[:, 0] = 0                                                          # [CLS]
        keep[torch.arange(len(keep)), enc["attention_mask"].sum(1) - 1] = 0      # [SEP]
        m = keep.unsqueeze(-1).to(h.dtype)
        out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy())
    return np.vstack(out)


@torch.no_grad()
def embed_qwen(vocab, device):
    name = "Qwen/Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModel.from_pretrained(name, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    probe = tok(["test"])["input_ids"][0]
    add_eos = probe[-1] != tok.eos_token_id and probe[-1] != tok.pad_token_id
    print("qwen: tokenizer already ends with eos:", not add_eos, "| ids for 'test':", probe, flush=True)
    out = []
    for i in range(0, len(vocab), BATCH):
        words = [w + tok.eos_token for w in vocab[i:i + BATCH]] if add_eos else vocab[i:i + BATCH]
        enc = tok(words, return_tensors="pt", padding=True, truncation=True, max_length=16).to(device)
        h = model(**enc).last_hidden_state[:, -1]                               # left padding: last position = last real token
        out.append(h.float().cpu().numpy())
    return np.vstack(out)


def main():
    want = set(sys.argv[1:]) or {"bert", "qwen"}
    os.makedirs(OUT, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = vocabulary()
    print(f"{len(vocab)} words, device {device}", flush=True)
    for key, fn, fname in [("bert", embed_bert, "bert-base-uncased.kv"), ("qwen", embed_qwen, "qwen3-embedding-0.6b.kv")]:
        if key not in want:
            continue
        vecs = fn(vocab, device)
        assert np.isfinite(vecs).all()
        kv = KeyedVectors(vector_size=vecs.shape[1])
        kv.add_vectors(vocab, vecs.astype(np.float32))
        kv.save(os.path.join(OUT, fname))
        print(f"{key}: saved {vecs.shape} to embeddings/{fname}", flush=True)
        unit = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        sample = unit[np.random.default_rng(0).choice(len(unit), 2000, replace=False)]
        print(f"{key}: mean cosine between random words = {float((sample @ sample.T).mean()):.3f}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
