"""
Constructed clinical vignettes (not patients) run through the fitted RxFormer ensemble, to illustrate personalised
explanations without showing patient records: predicted classes, and the inputs that integrated gradients credits.
"""
import numpy as np
import pandas as pd

from . import deep, drugs, features as F, plots, xai
from .config import TABLES
from .plots import INK2, SERIES, plt

VIGNETTES = {
    "A: 62-year-old woman, BP 168/102, known hypertension, insomnia": dict(
        age_exact=62, male=0, bp_sys=168, bp_dia=102, pulse_rate=84, bmi=26.5, blood_glucose_PBS=128, prior_antihypertensive=1,
        complaint="H/O HTN. Insomnia and headache for many days."),
    "B: 45-year-old man, glucose 286 mg/dL, burning feet": dict(
        age_exact=45, male=1, bp_sys=128, bp_dia=84, pulse_rate=78, bmi=24.0, blood_glucose_PBS=286,
        complaint="Burning sensation of feet. Generalized weakness."),
    "C: 34-year-old woman, normal readings, low back pain and acidity": dict(
        age_exact=34, male=0, bp_sys=112, bp_dia=74, pulse_rate=80, bmi=22.0, blood_glucose_PBS=104,
        complaint="Low back pain for 2 months. Acidity."),
    "D: 28-year-old woman, Hb 8.9 g/dL, weakness and irregular menstruation": dict(
        age_exact=28, male=0, bp_sys=104, bp_dia=68, pulse_rate=92, bmi=19.0, blood_hemoglobin=8.9, blood_glucose_PBS=98,
        complaint="Generalized weakness. Irregular menstruation."),
}


def _value_label(name, value):
    if name == "male":
        return "Sex = " + ("male" if value == 1 else "female")
    if name.startswith("prior_"):
        return f"Earlier {drugs.SHORT.get(name[6:], name[6:]).lower()} = {'yes' if value == 1 else 'no'}"
    label = F.feature_label(name).split(" (")[0]
    return f"{label} = {value:g}" if value == value else label


def _split(data, specs):
    import copy
    s = copy.copy(data["test"])
    raw = pd.DataFrame(np.nan, index=range(len(specs)), columns=data.tab_names)
    for c in [c for c in data.tab_names if c.startswith("prior_")] + ["log_prior_consultations", "smoker_yes", "arrhythmia_abnormal"]:
        raw[c] = 0.0
    raw["log_visit_number"] = 0.0
    docs = []
    for i, (_, v) in enumerate(specs.items()):
        for k, val in v.items():
            if k != "complaint":
                raw.loc[i, k] = float(val)
        if raw.loc[i, "prior_antihypertensive"] == 1 or raw.loc[i, "prior_antidiabetic"] == 1:
            raw.loc[i, "log_prior_consultations"] = np.log1p(1)
            raw.loc[i, "log_days_since_prior_consultation"] = np.log1p(90)
            raw.loc[i, "log_visit_number"] = np.log(2)
        docs.append(F.clean_text(v["complaint"]))
    z = data.scaler.transform(raw)
    s.raw, s.num, s.mask = raw, z.fillna(0).to_numpy(np.float32), raw.notna().to_numpy(np.float32)
    s.text, s.docs = data.vocab.encode(docs), docs
    s.y = np.zeros((len(specs), len(data.labels)), np.float32)
    return s


def run(models, data, top_classes=3, top_inputs=5):
    split = _split(data, VIGNETTES)
    probs = 1 / (1 + np.exp(-deep.logits(models, *xai._inputs(split))))
    attr, _ = xai.integrated_gradients(models, split, data.tab_groups, steps=32)
    n_tab = len(data.tab_names)
    rows = []
    fig, axes = plt.subplots(len(VIGNETTES), top_classes, figsize=(10.5, 2.1 * len(VIGNETTES)))
    for i, name in enumerate(VIGNETTES):
        order = np.argsort(-probs[i])[:top_classes]
        for j, k in enumerate(order):
            a = attr[i, :, k]
            labels_tok = [_value_label(f, split.raw.iloc[i][f]) for f in data.tab_names] + [data.vocab.itos[t] if t else "" for t in split.text[i]]
            cand = np.concatenate([split.mask[i] > 0, split.text[i] != 0])
            idx = [t for t in np.argsort(-np.abs(a)) if cand[t]][:top_inputs][::-1]
            ax = axes[i, j]
            colours = [SERIES[1] if a[t] > 0 else SERIES[0] for t in idx]
            ax.barh(range(len(idx)), a[idx], color=colours, height=0.6)
            ax.set_yticks(range(len(idx)), [("word: " + labels_tok[t]) if t >= n_tab else labels_tok[t] for t in idx], fontsize=6.5)
            ax.axvline(0, color=INK2, lw=0.6)
            ax.set_title(f"{drugs.SHORT[data.labels[k]]}: p = {probs[i, k]:.2f}", loc="left", fontsize=7.5)
            ax.tick_params(axis="x", labelsize=6)
            ax.grid(axis="y", visible=False)
            for t in idx:
                rows.append({"vignette": name, "class": data.labels[k], "probability": probs[i, k],
                             "input": labels_tok[t] if t < n_tab else f"word: {labels_tok[t]}", "ig_logit": a[t]})
        axes[i, 0].annotate(name, (0, 1.32), xycoords="axes fraction", fontsize=8, fontweight="bold", color="#0b0b0b")
    fig.suptitle("Constructed vignettes: top-3 predicted classes and the five inputs with the largest |IG| (orange raises, blue lowers)",
                 fontsize=8.5, x=0.01, ha="left")
    fig.tight_layout(h_pad=2.2)
    plots.save(fig, "f10_vignettes")
    pd.DataFrame(rows).to_csv(TABLES / "x8_vignettes.csv", index=False)
    full = pd.DataFrame(probs, index=list(VIGNETTES), columns=[drugs.SHORT[c] for c in data.labels])
    full.to_csv(TABLES / "x8_vignette_probabilities.csv")
    return full
