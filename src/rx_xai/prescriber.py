"""
Between-doctor variation in prescribing.

P1  Mixed-effects logistic regression per class with a random intercept for the prescribing doctor, adjusted for
    case mix (age, sex, blood pressure, post-prandial and fasting glucose, BMI, earlier treatment, calendar year and
    complaint concepts). Consultations whose label is unknown (unresolved drug line) are left out for that class.
    Reported as the doctor-level variance, the latent-scale ICC and the median odds ratio (MOR): the median odds
    ratio between two randomly chosen doctors for the same patient.
P2  Predictive value of prescriber identity: LightGBM in patient-grouped 5-fold cross-validation with and without the
    doctor as a categorical input (AUROC gain = prescribing explained by who prescribes rather than by the patient).
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

from .cohort import doctor_codes
from .config import SEED

CONCEPTS = {
    "c_pain": r"pain|ache", "c_back_joint": r"back|joint|knee|neck|lbp", "c_weakness": r"weak|fatigue",
    "c_sleep_anxiety": r"insomnia|sleep|anxiety|\btension\b|restless", "c_gastric": r"acid|gastr|dyspep|heart ?burn|epigast|ulcer",
    "c_fever_infection": r"fever|burning micturi|discharge|cough|itch", "c_known_htn": r"htn|hypertens",
    "c_known_dm": r"\bdm\b|diabet", "c_vertigo_headache": r"vertigo|dizz|headache",
}


def _design(cons):
    d = pd.DataFrame(index=cons.index)
    d["age10"] = (cons["age_exact"] - 40) / 10
    d["male"] = cons["gender"].eq("Male").astype(float)
    d["sbp10"] = ((cons["bp_sys"] - 125) / 10).fillna(0)
    d["dbp10"] = ((cons["bp_dia"] - 80) / 10).fillna(0)
    d["bp_missing"] = cons["bp_sys"].isna().astype(float)
    # Post-prandial and fasting glucose are different measurements: separate terms, each with a missing indicator.
    d["pbs50"] = ((cons["blood_glucose_PBS"] - 140) / 50).fillna(0).clip(-3, 8)
    d["pbs_missing"] = cons["blood_glucose_PBS"].isna().astype(float)
    d["fbs50"] = ((cons["blood_glucose_FBS"] - 100) / 50).fillna(0).clip(-3, 8)
    d["fbs_missing"] = cons["blood_glucose_FBS"].isna().astype(float)
    d["bmi5"] = ((cons["bmi"] - 23) / 5).fillna(0)
    d["year"] = (cons["day"].dt.year - 2015).clip(-3, 5)
    for c in [c for c in cons.columns if c.startswith("prior_")]:
        d[c] = cons[c].astype(float)
    text = cons["complaint_text"].str.lower()
    for name, pattern in CONCEPTS.items():
        d[name] = text.str.contains(pattern, regex=True).astype(float)
    d["doctor"] = cons["doctor"].astype(str)
    return d


def mixed_models(cons, labels, min_consults=20):
    keep = cons["doctor"].map(cons["doctor"].value_counts()) >= min_consults
    d = _design(cons[keep])
    covars = [c for c in d.columns if c != "doctor"]
    rows, effects = [], []
    unknown = cons.loc[keep, "label_unknown"] if "label_unknown" in cons else pd.Series(False, index=d.index)
    for c in labels:
        df = d.assign(y=cons.loc[keep, c].astype(float))
        df = df[~(unknown & df["y"].eq(0))]
        prior = [p for p in covars if p.startswith("prior_") and df[p].sum() >= 20]
        base = [p for p in covars if not p.startswith("prior_")]
        out = {"class": c, "doctors": df["doctor"].nunique(), "consultations": len(df)}
        for tag, rhs in [("null", "1"), ("adjusted", " + ".join(base + prior))]:
            model = BinomialBayesMixedGLM.from_formula(f"y ~ {rhs}", {"doctor": "0 + C(doctor)"}, df)
            fit = model.fit_vb(minim_opts={"maxiter": 3000})
            sd = float(np.exp(fit.vcp_mean[0]))
            var = sd ** 2
            out[f"{tag}_doctor_sd"] = sd
            out[f"{tag}_icc"] = var / (var + np.pi ** 2 / 3)
            out[f"{tag}_mor"] = float(np.exp(np.sqrt(2 * var) * norm.ppf(0.75)))
            if tag == "adjusted":
                re = pd.Series(fit.vc_mean, index=[n.split("[")[-1].rstrip("]") for n in fit.model.vc_names])
                effects.append(pd.DataFrame({"class": c, "doctor": re.index, "effect_logodds": re.values,
                                             "sd": fit.vc_sd}))
        rows.append(out)
    effects = pd.concat(effects, ignore_index=True)
    effects["doctor"] = effects["doctor"].map(doctor_codes(cons))
    return pd.DataFrame(rows), effects


def identity_value(data_full, cons, labels, n_splits=5, n_estimators=300):
    """AUROC with and without prescriber identity (patient-grouped CV over all periods)."""
    from .baselines import LGBM_PARAMS
    params = {**LGBM_PARAMS, "n_estimators": n_estimators}
    X = sparse.vstack([data_full.sparse_inputs(k) for k in ("train", "valid", "test")]).tocsr()
    idx = np.concatenate([data_full[k].index for k in ("train", "valid", "test")])
    sub = cons.loc[idx]
    codes = sub["doctor"].astype("category").cat.codes.to_numpy()
    doctor_onehot = sparse.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)))
    X_doc = sparse.hstack([X, doctor_onehot]).tocsr()
    groups = sub["patient_id"].to_numpy()
    unknown = sub["label_unknown"].to_numpy() if "label_unknown" in sub else np.zeros(len(sub), bool)
    rows = []
    for c in labels:
        known = ~(unknown & sub[c].eq(0).to_numpy())
        y, Xc, Xd, g = sub[c].to_numpy()[known], X[known], X_doc[known], groups[known]
        p0, p1 = np.zeros(len(y)), np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(Xc, y, g):
            p0[te] = LGBMClassifier(random_state=SEED, **params).fit(Xc[tr], y[tr]).predict_proba(Xc[te])[:, 1]
            p1[te] = LGBMClassifier(random_state=SEED, **params).fit(Xd[tr], y[tr]).predict_proba(Xd[te])[:, 1]
        rows.append({"class": c, "auroc_patient_only": roc_auc_score(y, p0), "auroc_with_doctor": roc_auc_score(y, p1)})
    out = pd.DataFrame(rows)
    out["gain"] = out["auroc_with_doctor"] - out["auroc_patient_only"]
    return out
