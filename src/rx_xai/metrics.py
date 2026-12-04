"""
Multi-label metrics with patient-level (cluster) bootstrap intervals and paired model comparisons.

AUROC, average precision, label-ranking average precision and F1 are implemented in vectorised NumPy (identical to
the scikit-learn definitions, verified in tests) because the bootstrap evaluates them hundreds of thousands of times.

Labels may be NaN (unknown: the consultation has a drug line whose class is not supported). Class-wise metrics use the
known cells of each class; example-based metrics (LRAP, recall@3, example F1) use consultations with every label
known. recall@3 is conventional recall: correct classes among the three highest-ranked, divided by all prescribed
classes.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .config import BOOTSTRAP, SEED


def roc_auc_score(y, s):
    y = np.asarray(y) > 0
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def average_precision_score(y, s):
    y = np.asarray(y) > 0
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-np.asarray(s), kind="mergesort")
    ys, ss = y[order], np.asarray(s)[order]
    last = np.r_[np.where(np.diff(ss))[0], len(ys) - 1]
    tps = np.cumsum(ys)[last]
    precision = tps / (last + 1)
    recall = tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def label_ranking_average_precision_score(y, p):
    y = np.asarray(y) > 0
    ge = p[:, None, :] >= p[:, :, None]                 # [i, j, l]: score of l >= score of j
    rank = ge.sum(2)
    pos_rank = (ge & y[:, None, :]).sum(2)
    ratio = np.where(y, pos_rank / rank, 0.0).sum(1)
    n_pos = y.sum(1)
    out = np.where(n_pos > 0, ratio / np.maximum(n_pos, 1), 1.0)   # samples without labels score 1 (sklearn)
    return float(out.mean())


def f1_score(y, pred, average):
    y, pred = np.asarray(y) > 0, np.asarray(pred) > 0
    tp = (y & pred)
    if average == "micro":
        d = y.sum() + pred.sum()
        return 2 * tp.sum() / d if d else 0.0
    if average == "macro":
        d = y.sum(0) + pred.sum(0)
        return float(np.mean(np.where(d > 0, 2 * tp.sum(0) / np.maximum(d, 1), 0.0)))
    d = y.sum(1) + pred.sum(1)                          # samples
    return float(np.mean(np.where(d > 0, 2 * tp.sum(1) / np.maximum(d, 1), 0.0)))


def _safe(fn, y, p):
    return fn(y, p) if 0 < y.sum() < len(y) else np.nan


def _known(y):
    return ~np.isnan(y)


def per_label(y: np.ndarray, p: np.ndarray, labels) -> pd.DataFrame:
    rows = []
    for k, c in enumerate(labels):
        m = _known(y[:, k])
        yk, pk = y[m, k], p[m, k]
        ap = _safe(average_precision_score, yk, pk)
        rows.append({"class": c, "positives": int(yk.sum()), "known": int(m.sum()), "prevalence": yk.mean(),
                     "auroc": _safe(roc_auc_score, yk, pk), "auprc": ap, "auprc_lift": ap / max(yk.mean(), 1e-9),
                     "brier": np.mean((pk - yk) ** 2)})
    return pd.DataFrame(rows)


def best_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-label threshold maximising F1 (chosen on the validation period, known labels only)."""
    grid = np.linspace(0.02, 0.9, 89)
    out = np.empty(y.shape[1])
    for k in range(y.shape[1]):
        m = _known(y[:, k])
        f = [f1_score(y[m, k], p[m, k] >= t, "micro") for t in grid]
        out[k] = grid[int(np.argmax(f))]
    return out


def summary(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray = None) -> dict:
    known = _known(y)
    y0 = np.where(known, y, 0.0)
    pos, n = y0.sum(0), known.sum(0)
    cols = np.where((pos > 0) & (pos < n))[0]
    au = [roc_auc_score(y[known[:, k], k], p[known[:, k], k]) for k in cols]
    ap = [average_precision_score(y[known[:, k], k], p[known[:, k], k]) for k in cols]
    # Micro discrimination pools ALL observed cells. A class with no positives
    # still contributes false positives; only macro discrimination excludes it.
    out = {"macro_auroc": np.mean(au) if au else np.nan, "micro_auroc": roc_auc_score(y[known], p[known]),
           "macro_auprc": np.mean(ap) if ap else np.nan, "micro_auprc": average_precision_score(y[known], p[known]),
           "brier": float(np.mean((p[known] - y[known]) ** 2))}
    complete = known.all(1)
    yc, pc = y0[complete], p[complete]
    has = yc.sum(1) > 0
    out["lrap"] = label_ranking_average_precision_score(yc[has], pc[has]) if has.any() else np.nan
    top3 = np.argsort(-pc, axis=1)[:, :3]
    hits = np.take_along_axis(yc, top3, axis=1).sum(1)
    out["recall_at_3"] = float(np.mean(hits[has] / yc[has].sum(1))) if has.any() else np.nan
    if thresholds is not None:
        pred = (p >= thresholds).astype(int)
        out["micro_f1"] = f1_score(y0[known], pred[known], "micro")
        out["macro_f1"] = float(np.mean([f1_score(y[known[:, k], k], pred[known[:, k], k], "micro") for k in range(y.shape[1])]))
        out["example_f1"] = f1_score(yc, pred[complete], "samples")
    return out


def _cluster_indices(groups: np.ndarray, rng, n_boot):
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == g)[0] for g in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[g] for g in pick])


def bootstrap(y, preds: dict, groups, labels, n_boot=BOOTSTRAP, thresholds=None):
    """Point estimate + 95% percentile interval of summary and per-label metrics for each model, resampling
    patients (all models see the same resamples)."""
    rng = np.random.default_rng(SEED)
    idx_list = list(_cluster_indices(np.asarray(groups), rng, n_boot))
    rows, label_rows = [], []
    for name, p in preds.items():
        thr = None if thresholds is None else thresholds.get(name)
        point = summary(y, p, thr)
        boots = pd.DataFrame([summary(y[i], p[i], thr) for i in idx_list])
        for m, v in point.items():
            rows.append({"model": name, "metric": m, "estimate": v, "ci_low": boots[m].quantile(.025),
                         "ci_high": boots[m].quantile(.975)})
        # per-label AUROC / AUPRC intervals
        pl = per_label(y, p, labels)
        b_au = np.full((len(idx_list), len(labels)), np.nan)
        b_ap = np.full((len(idx_list), len(labels)), np.nan)
        for b, i in enumerate(idx_list[: min(n_boot, 500)]):
            for k in range(len(labels)):
                m = _known(y[i, k])
                yk = y[i, k][m]
                if 0 < yk.sum() < len(yk):
                    b_au[b, k] = roc_auc_score(yk, p[i, k][m])
                    b_ap[b, k] = average_precision_score(yk, p[i, k][m])
        pl["auroc_low"], pl["auroc_high"] = np.nanpercentile(b_au, 2.5, 0), np.nanpercentile(b_au, 97.5, 0)
        pl["auprc_low"], pl["auprc_high"] = np.nanpercentile(b_ap, 2.5, 0), np.nanpercentile(b_ap, 97.5, 0)
        pl.insert(0, "model", name)
        label_rows.append(pl)
    return pd.DataFrame(rows), pd.concat(label_rows, ignore_index=True)


def paired_difference(y, p_a, p_b, groups, metric="macro_auroc", n_boot=BOOTSTRAP):
    """Model A minus model B with a paired patient bootstrap interval."""
    rng = np.random.default_rng(SEED + 1)
    point = summary(y, p_a)[metric] - summary(y, p_b)[metric]
    diffs = [summary(y[i], p_a[i])[metric] - summary(y[i], p_b[i])[metric]
             for i in _cluster_indices(np.asarray(groups), rng, n_boot)]
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), np.mean(np.array(diffs) <= 0)


def calibration(y, p, labels, bins=10) -> pd.DataFrame:
    """Expected calibration error and calibration slope/intercept (logistic recalibration) per label."""
    import statsmodels.api as sm
    rows = []
    for k, c in enumerate(labels):
        m = _known(y[:, k])
        yk, pk = y[m, k], np.clip(p[m, k], 1e-5, 1 - 1e-5)
        if not len(yk):
            rows.append({"class": c, "ece": np.nan, "calibration_slope": np.nan,
                         "calibration_in_the_large": np.nan, "observed": np.nan,
                         "predicted": np.nan, "known": 0, "status": "no_known_outcomes"})
            continue
        q = np.quantile(pk, np.linspace(0, 1, bins + 1))
        b = np.clip(np.searchsorted(q, pk, side="right") - 1, 0, bins - 1)
        ece = sum(abs(yk[b == j].mean() - pk[b == j].mean()) * (b == j).mean() for j in range(bins) if (b == j).any())
        logit = np.log(pk / (1 - pk))
        try:
            if len(np.unique(yk)) < 2:
                raise ValueError("Both outcome states required for calibration regression")
            fit = sm.GLM(yk, sm.add_constant(logit), family=sm.families.Binomial()).fit()
            slope = fit.params[1]
            citl = sm.GLM(yk, np.ones_like(logit), family=sm.families.Binomial(), offset=logit).fit().params[0]
        except Exception:
            slope = citl = np.nan
        rows.append({"class": c, "ece": ece, "calibration_slope": slope, "calibration_in_the_large": citl,
                     "observed": yk.mean(), "predicted": pk.mean(), "known": len(yk),
                     "status": "both_outcome_states" if len(np.unique(yk)) > 1 else "single_outcome_state"})
    return pd.DataFrame(rows)
