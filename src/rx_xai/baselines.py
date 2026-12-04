"""
Comparators for the deep model (one model per class; each is fitted and selected on the known labels of that class):

    prevalence   training-period class frequency (no information)
    guideline    ESH/ADA-style threshold score for antihypertensive and antidiabetic only (score = how far the
                 reading is above the guideline threshold; earlier treatment added)
    logistic     L2 logistic regression on imputed tabular inputs + missing indicators + TF-IDF
                 (or + pretrained sentence embedding of the complaint, `text="embedding"`)
    lightgbm     gradient-boosted trees on raw tabular inputs (native missing) + TF-IDF; early stopping on the
                 validation period. `lightgbm_tuned` gives it a validation search comparable to RxFormer's, and
                 `seeds` bags several seeds for an ensemble comparable to the RxFormer ensemble
    ebm          Explainable Boosting Machine (glass box) on tabular inputs + documented complaint concepts
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.linear_model import LogisticRegression

from .config import SEED
from .metrics import average_precision_score, summary


def _known(y):
    return ~np.isnan(y)


def prevalence(data):
    prev = np.nanmean(data["train"].y, 0)
    return {k: np.tile(prev, (len(data[k].y), 1)) for k in ("valid", "test")}


def guideline(data, key):
    """Continuous guideline scores; returns {class: score} for the classes a guideline covers."""
    raw = data[key].raw
    bp = np.fmax((raw["bp_sys"] - 140) / 20, (raw["bp_dia"] - 90) / 10).fillna(-5)
    glucose = np.fmax((raw["blood_glucose_PBS"] - 200) / 50, (raw["blood_glucose_FBS"] - 126) / 30).fillna(-5)
    return {"antihypertensive": bp.to_numpy() + 10 * raw["prior_antihypertensive"].to_numpy(),
            "antidiabetic": glucose.to_numpy() + 10 * raw["prior_antidiabetic"].to_numpy(),
            "antihypertensive_reading_only": bp.to_numpy(), "antidiabetic_reading_only": glucose.to_numpy()}


def logistic(data, grid=(0.03, 0.1, 0.3, 1.0), text="tfidf"):
    get = data.linear_inputs if text == "tfidf" else data.embedding_inputs
    Xtr, Xva, Xte = (get(k) for k in ("train", "valid", "test"))
    ytr, yva = data["train"].y, data["valid"].y
    out = {"valid": np.zeros(yva.shape), "test": np.zeros((Xte.shape[0], ytr.shape[1]))}
    chosen, models = [], []
    for k in range(ytr.shape[1]):
        tr, va = _known(ytr[:, k]), _known(yva[:, k])
        best = None
        for c in grid:
            m = LogisticRegression(C=c, max_iter=3000, solver="lbfgs").fit(Xtr[tr], ytr[tr, k])
            score = average_precision_score(yva[va, k], m.predict_proba(Xva[va])[:, 1])
            if best is None or score > best[0]:
                best = (score, c, m)
        _, c, m = best
        chosen.append(c)
        models.append(m)
        out["valid"][:, k] = m.predict_proba(Xva)[:, 1]
        out["test"][:, k] = m.predict_proba(Xte)[:, 1]
    return out, models, chosen


LGBM_PARAMS = dict(n_estimators=3000, learning_rate=0.03, num_leaves=15, min_child_samples=20, colsample_bytree=0.5,
                   subsample=0.8, subsample_freq=1, reg_lambda=1.0, verbose=-1, n_jobs=8)


def _inputs(data, text):
    if text == "tfidf":
        return [data.sparse_inputs(k) for k in ("train", "valid", "test")]
    if text == "concepts":
        return [data.concept_inputs(k).to_numpy(float) for k in ("train", "valid", "test")]
    return [data.embedding_inputs(k, dense_tab=False) for k in ("train", "valid", "test")]


def lightgbm(data, seed=SEED, text="tfidf", params=None, seeds=None):
    """One model per class; with `seeds`, the probabilities of one model per seed are averaged."""
    Xtr, Xva, Xte = _inputs(data, text)
    ytr, yva = data["train"].y, data["valid"].y
    params = {**LGBM_PARAMS, **(params or {})}
    out = {"valid": np.zeros(yva.shape), "test": np.zeros((Xte.shape[0], ytr.shape[1]))}
    models = []
    for s in seeds or [seed]:
        for k in range(ytr.shape[1]):
            tr, va = _known(ytr[:, k]), _known(yva[:, k])
            m = LGBMClassifier(random_state=s, **params)
            m.fit(Xtr[tr], ytr[tr, k], eval_set=[(Xva[va], yva[va, k])], eval_metric="binary_logloss",
                  callbacks=[early_stopping(200, verbose=False)])
            models.append(m)
            out["valid"][:, k] += m.predict_proba(Xva)[:, 1]
            out["test"][:, k] += m.predict_proba(Xte)[:, 1]
    n = len(seeds or [seed])
    return {k: v / n for k, v in out.items()}, models


def lightgbm_tuned(data, n_trials=16, seed=SEED, text="tfidf"):
    """Random search over tree size, learning rate, leaf size, feature and row sampling, and L2 penalty, selected on
    validation macro-AUPRC. Returns (best params, trial table)."""
    rng = np.random.default_rng(seed)
    space = dict(num_leaves=[7, 15, 31, 63], learning_rate=[0.02, 0.03, 0.05, 0.08], min_child_samples=[10, 20, 40, 80],
                 colsample_bytree=[0.3, 0.5, 0.7, 0.9], subsample=[0.6, 0.8, 1.0], reg_lambda=[0.0, 1.0, 5.0])
    trials = [{}] + [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(n_trials - 1)]
    rows = []
    for i, params in enumerate(trials):
        preds, _ = lightgbm(data, seed=seed, text=text, params=params)
        score = summary(data["valid"].y, preds["valid"])
        rows.append({"trial": i, **{**{k: LGBM_PARAMS[k] for k in space}, **params},
                     "valid_macro_auroc": score["macro_auroc"], "valid_macro_auprc": score["macro_auprc"]})
    table = pd.DataFrame(rows)
    best = table.loc[table["valid_macro_auprc"].idxmax(), list(space)].to_dict()
    best = {k: (int(v) if k in ("num_leaves", "min_child_samples") else float(v)) for k, v in best.items()}
    return best, table


def ebm(data, interactions=10, seed=SEED):
    """Explainable Boosting Machine per class on tabular inputs + documented complaint concepts. The model's own
    bagging and early stopping split only the training period; the validation period is used for thresholds only."""
    from interpret.glassbox import ExplainableBoostingClassifier
    Xtr, Xva, Xte = (data.concept_inputs(k) for k in ("train", "valid", "test"))
    ytr = data["train"].y
    out = {"valid": np.zeros(data["valid"].y.shape), "test": np.zeros((len(Xte), ytr.shape[1]))}
    models = []
    for k in range(ytr.shape[1]):
        tr = _known(ytr[:, k])
        m = ExplainableBoostingClassifier(interactions=interactions, random_state=seed, n_jobs=-2)
        m.fit(Xtr[tr], ytr[tr, k].astype(int))
        models.append(m)
        out["valid"][:, k] = m.predict_proba(Xva)[:, 1]
        out["test"][:, k] = m.predict_proba(Xte)[:, 1]
    return out, models


def ebm_terms(models, labels, top=8):
    """Global term importances (mean absolute score) of each class's EBM."""
    rows = []
    for m, c in zip(models, labels):
        imp = pd.Series(m.term_importances(), index=m.term_names_).sort_values(ascending=False)
        for rank, (term, value) in enumerate(imp.head(top).items(), 1):
            rows.append({"class": c, "rank": rank, "term": term, "importance": float(value)})
    return pd.DataFrame(rows)
