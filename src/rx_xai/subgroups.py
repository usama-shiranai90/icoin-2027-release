"""
Distribution factors: for whom the expected-practice model works, and whom the explicit criteria flag.

    S1  test-period discrimination by age band, sex, blood-pressure and glucose category, BMI category (WHO cut-offs
        for Asian populations), triage colour and first versus returning consultation, with patient-bootstrap intervals
    S2  explicit-criteria flag rates by the same factors (all periods), with Wilson intervals

Subgroups are descriptive. Criteria defined by a factor (for example blood pressure) are not interpreted within it.
"""
import numpy as np
import pandas as pd

from . import metrics
from .config import SEED
from .eda import _wilson, criteria

COLOURS = {0: "green", 1: "yellow", 2: "orange", 3: "red"}


def _levels(values, index) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=object), index=index).fillna("not recorded").astype(str).replace(
        {"nan": "not recorded", "<NA>": "not recorded"})


def factors(cons: pd.DataFrame) -> dict:
    age = pd.cut(cons["age_exact"], [0, 40, 65, 200], right=False, labels=["18-39 y", "40-64 y", ">=65 y"]).astype(str)
    bp = np.select([(cons["bp_sys"] >= 160) | (cons["bp_dia"] >= 100), (cons["bp_sys"] >= 140) | (cons["bp_dia"] >= 90),
                    cons["bp_sys"].notna()], [">=160/100", "140-159/90-99", "<140/90"], "not recorded")
    dm = (cons["blood_glucose_PBS"] >= 200) | (cons["blood_glucose_FBS"] >= 126)
    measured = cons["blood_glucose_PBS"].notna() | cons["blood_glucose_FBS"].notna()
    glucose = np.select([dm, measured], ["diabetes range", "below diabetes range"], "not recorded")
    bmi = pd.cut(cons["bmi"], [0, 18.5, 23, 27.5, 100], right=False,
                 labels=["<18.5", "18.5-22.9", "23-27.4", ">=27.5"]).astype(str).replace("nan", "not recorded")
    return {
        "Age": age, "Sex": cons["gender"].fillna("not recorded"),
        "Blood pressure (mmHg)": pd.Series(bp, index=cons.index),
        "Glucose": pd.Series(glucose, index=cons.index),
        "BMI (kg/m2, WHO Asian)": bmi,
        "Triage colour": cons["final_color"].map(COLOURS).fillna("not recorded"),
        "Consultation": np.where(cons["prior_consultations"].gt(0), "returning", "first"),
    }


def performance(data, cons, preds: dict, models, n_boot=200, min_n=100) -> pd.DataFrame:
    test = data["test"]
    sub = cons.loc[test.index]
    rng = np.random.default_rng(SEED)
    rows = []
    for factor, values in factors(sub).items():
        values = _levels(values, sub.index)
        for level in sorted(values.unique()):
            m = values.eq(level).to_numpy()
            if m.sum() < min_n:
                continue
            y, groups = test.y[m], test.patient[m]
            idx = list(metrics._cluster_indices(groups, rng, n_boot))
            for name in models:
                p = preds[name]["test"][m]
                point = metrics.summary(y, p)
                boots = np.array([metrics.summary(y[i], p[i])["macro_auroc"] for i in idx])
                known = ~np.isnan(y)
                rows.append({"factor": factor, "level": level, "model": name, "n": int(m.sum()),
                             "classes_evaluable": int(((np.nansum(y, 0) > 0) & (np.nansum(y, 0) < known.sum(0))).sum()),
                             "macro_auroc": point["macro_auroc"], "auroc_low": np.nanpercentile(boots, 2.5),
                             "auroc_high": np.nanpercentile(boots, 97.5), "macro_auprc": point["macro_auprc"],
                             "brier": point["brier"]})
    return pd.DataFrame(rows)


def criteria_by_factor(cons: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = criteria(cons)
    for factor, values in factors(cons).items():
        values = _levels(values, cons.index)
        for level in sorted(values.unique()):
            in_level = values.eq(level)
            for name, denom, flag in specs:
                m = denom & in_level
                n, k = int(m.sum()), int(flag[m].sum())
                lo, hi = _wilson(k, n)
                rows.append({"factor": factor, "level": level, "criterion": name, "denominator": n, "flagged": k,
                             "rate_%": 100 * k / n if n else np.nan, "ci_low_%": 100 * lo, "ci_high_%": 100 * hi})
    return pd.DataFrame(rows)
