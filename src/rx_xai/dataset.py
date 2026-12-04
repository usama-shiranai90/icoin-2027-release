"""Model-ready arrays for each period, with every learned transformation fitted on the training period."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from . import concepts, embed, features as F
from .cohort import label_matrix


@dataclass
class Split:
    index: pd.Index
    y: np.ndarray
    raw: pd.DataFrame          # unscaled tabular inputs, NaN = not recorded
    num: np.ndarray            # robust-scaled tabular inputs, 0 where missing
    mask: np.ndarray           # 1 = observed
    text: np.ndarray           # token ids, 0 = padding
    tfidf: sparse.csr_matrix
    dense: pd.DataFrame        # imputed + missing indicators (linear / MLP models)
    patient: np.ndarray
    doctor: np.ndarray
    docs: list = field(repr=False)
    sent: np.ndarray = None    # pretrained sentence embedding of the complaint text (zeros if none recorded)
    concepts: pd.DataFrame = None  # documented complaint concepts (cx_*), see concepts.py


@dataclass
class StudyData:
    labels: list
    tab_names: list
    tab_groups: list
    vocab: F.Vocabulary
    scaler: F.Scaler
    tfidf_vectorizer: TfidfVectorizer
    splits: dict

    def __getitem__(self, key) -> Split:
        return self.splits[key]

    @property
    def tfidf_names(self):
        return list(self.tfidf_vectorizer.get_feature_names_out())

    def sparse_inputs(self, key):
        """Raw tabular (NaN kept) + TF-IDF, for gradient boosting."""
        s = self.splits[key]
        return sparse.hstack([sparse.csr_matrix(s.raw.to_numpy(dtype=float)), s.tfidf]).tocsr()

    def linear_inputs(self, key):
        s = self.splits[key]
        return sparse.hstack([sparse.csr_matrix(s.dense.to_numpy(dtype=float)), s.tfidf]).tocsr()

    def concept_inputs(self, key):
        """Raw tabular inputs (NaN kept) + documented complaint concepts: the interpretable feature set."""
        s = self.splits[key]
        return pd.concat([s.raw, s.concepts], axis=1)

    def embedding_inputs(self, key, dense_tab=True):
        """Tabular inputs + standardised pretrained sentence embedding (no TF-IDF)."""
        s = self.splits[key]
        tab = s.dense.to_numpy(float) if dense_tab else s.raw.to_numpy(float)
        mu, sd = self.splits["train"].sent.mean(0), self.splits["train"].sent.std(0) + 1e-6
        return np.hstack([tab, (s.sent - mu) / sd])

    @property
    def sparse_names(self):
        return self.tab_names + [f"text:{w}" for w in self.tfidf_names]


def unigrams_bigrams(doc):
    return doc + [f"{a} {b}" for a, b in zip(doc, doc[1:])]


def build(cons: pd.DataFrame, lines: pd.DataFrame, labels: list, text_lookup=None) -> StudyData:
    names = F.brand_tokens(lines)
    docs = pd.Series([F.clean_text(t, names) for t in cons["complaint_text"]], index=cons.index)
    tab = F.tabular(cons)
    cx = concepts.matrix(cons["complaint_text"])
    y_all = label_matrix(cons, labels)
    train = cons["period"].eq("train")
    vocab = F.Vocabulary.fit(docs[train])
    scaler = F.Scaler.fit(tab[train])
    tfidf = TfidfVectorizer(analyzer=unigrams_bigrams, min_df=3, sublinear_tf=True)
    tfidf.fit(docs[train])
    splits = {}
    for period in ["train", "valid", "test"]:
        m = cons["period"].eq(period).to_numpy()
        raw = tab[m]
        z = scaler.transform(raw)
        splits[period] = Split(
            index=cons.index[m], y=y_all[m], raw=raw,
            num=z.fillna(0.0).to_numpy(np.float32), mask=raw.notna().to_numpy(np.float32),
            text=vocab.encode(list(docs[m])), tfidf=tfidf.transform(docs[m]).tocsr(),
            dense=F.dense_matrix(raw, scaler), patient=cons.loc[m, "patient_id"].to_numpy(),
            doctor=cons.loc[m, "doctor"].to_numpy(), docs=list(docs[m]),
            sent=None if text_lookup is None else embed.matrix(text_lookup, cons.index[m])[0], concepts=cx[m])
    return StudyData(labels=labels, tab_names=list(tab.columns), tab_groups=[F.feature_group(c) for c in tab.columns],
                     vocab=vocab, scaler=scaler, tfidf_vectorizer=tfidf, splits=splits)
