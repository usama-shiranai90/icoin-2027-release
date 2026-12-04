"""
Sentence embeddings of the complaint text from a locally served pretrained encoder (Ollama `nomic-embed-text`,
768 dimensions). Text never leaves the machine. Drug brand names are masked before embedding, as for the word model.
Cached per unique text in the private directory.
"""
import re

import numpy as np
import pandas as pd
import requests

from . import features as F
from .config import PRIVATE

URL = "http://localhost:11434/api/embed"
MODEL = "nomic-embed-text"


def _mask_brands(text, brands):
    return re.sub(r"[A-Za-z]+", lambda m: "medicine" if m.group(0).lower() in brands else m.group(0), text)


def embed_texts(texts, batch=128):
    out = []
    for i in range(0, len(texts), batch):
        r = requests.post(URL, json={"model": MODEL, "input": ["clustering: " + t for t in texts[i:i + batch]]}, timeout=600)
        r.raise_for_status()
        out.append(np.asarray(r.json()["embeddings"], dtype=np.float32))
    return np.vstack(out)


def build(cons, lines):
    path = PRIVATE / "text_embeddings.pkl"
    if path.exists():
        return pd.read_pickle(path)
    brands = F.brand_tokens(lines)
    masked = cons["complaint_text"].map(lambda t: _mask_brands(t, brands))
    uniq = sorted(set(masked) - {""})
    emb = embed_texts(uniq)
    table = pd.DataFrame(emb, index=uniq)
    lookup = {"model": MODEL, "texts": table, "by_consultation": masked}
    pd.to_pickle(lookup, path)
    return lookup


def matrix(lookup, index):
    """[N, 768] embeddings for consultations in `index` (zeros where no complaint was recorded) + presence flag."""
    masked = lookup["by_consultation"].loc[index]
    table = lookup["texts"]
    emb = np.zeros((len(index), table.shape[1]), dtype=np.float32)
    has = masked.ne("").to_numpy()
    emb[has] = table.loc[masked[has]].to_numpy()
    return emb, has.astype(np.float32)
