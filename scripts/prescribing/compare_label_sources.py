"""Sensitivity analysis: legacy class labels (brand-name rules + stored category) versus reviewed ATC-derived labels.

Reads the two runs' private caches (outputs/research_private/rx_v2 and rx_v2_atc) and their aggregate tables, and
writes aggregate comparison tables to outputs/rx_v2_atc/tables/k*.csv:

    k1  label agreement per class (consultation level; Cohen's kappa where both labels are known)
    k2  explicit-criteria audit rates under each label source
    k3  test-period discrimination of each model, retrained on each label source
    k4  per-class AUROC of the main models under each label source
    k5  cross-evaluation: legacy-trained and ATC-trained predictions scored against both test label sets

    PYTHONPATH=src python scripts/prescribing/compare_label_sources.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rx_xai import metrics
from rx_xai.cohort import label_matrix
from rx_xai.drug_identity import cohen_kappa

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"legacy": "rx_v2", "atc": "rx_v2_atc"}
OUT = ROOT / "outputs" / "rx_v2_atc" / "tables"
MODELS = ["RxFormer", "RxFormer (single seed)", "BiLSTM", "LightGBM (tuned, 5 seeds)", "LightGBM (tuned)",
          "EBM (tabular + concepts)", "Logistic regression", "Prevalence"]


def private(run, name):
    return pd.read_pickle(ROOT / "outputs" / "research_private" / RUNS[run] / f"{name}.pkl")


def table(run, name):
    return pd.read_csv(ROOT / "outputs" / RUNS[run] / "tables" / f"{name}.csv")


def label_agreement(labels):
    cons = {run: private(run, "cohort")["consultations"].sort_index() for run in RUNS}
    assert cons["legacy"].index.equals(cons["atc"].index)
    y = {run: label_matrix(cons[run], labels) for run in RUNS}
    test = cons["legacy"]["period"].eq("test").to_numpy()
    rows = []
    for k, c in enumerate(labels):
        a, b = y["legacy"][:, k], y["atc"][:, k]
        both = ~np.isnan(a) & ~np.isnan(b)
        rows.append({"class": c, "positive_legacy": int(np.nansum(a)), "positive_atc": int(np.nansum(b)),
                     "positive_both": int(((a == 1) & (b == 1)).sum()),
                     "legacy_only": int(((a == 1) & (b == 0)).sum()), "atc_only": int(((a == 0) & (b == 1)).sum()),
                     "unknown_legacy": int(np.isnan(a).sum()), "unknown_atc": int(np.isnan(b).sum()),
                     "known_both": int(both.sum()), "kappa_known_both": cohen_kappa(a[both], b[both]),
                     "test_positive_legacy": int(np.nansum(a[test])), "test_positive_atc": int(np.nansum(b[test]))})
    return pd.DataFrame(rows)


def audit_rates():
    e6 = {run: table(run, "e6_quality_indicators").query("period == 'all'").set_index("indicator") for run in RUNS}
    out = e6["legacy"][["denominator", "events", "rate_%"]].join(
        e6["atc"][["denominator", "events", "rate_%", "ci_low_%", "ci_high_%"]], lsuffix="_legacy", rsuffix="_atc")
    out["difference_pp"] = out["rate_%_atc"] - out["rate_%_legacy"]
    return out.reset_index()


def performance():
    m1 = {run: table(run, "m1_overall").set_index(["model", "metric"]) for run in RUNS}
    rows = []
    for model in MODELS:
        row = {"model": model}
        for metric in ("macro_auroc", "macro_auprc", "brier"):
            for run in RUNS:
                r = m1[run].loc[(model, metric)]
                row[f"{metric}_{run}"] = r["estimate"]
                if metric != "brier":
                    row[f"{metric}_{run}_ci"] = f"{r['ci_low']:.3f}-{r['ci_high']:.3f}"
            row[f"{metric}_difference"] = row[f"{metric}_atc"] - row[f"{metric}_legacy"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_class():
    m2 = {run: table(run, "m2_per_label") for run in RUNS}
    keep = ["RxFormer", "LightGBM (tuned)", "EBM (tabular + concepts)"]
    parts = []
    for run in RUNS:
        d = m2[run][m2[run]["model"].isin(keep)].pivot(index="class", columns="model", values="auroc")
        d.columns = [f"{c} AUROC ({run})" for c in d.columns]
        parts.append(d)
        pos = m2[run][m2[run]["model"].eq("RxFormer")].set_index("class")["positives"].rename(f"test cases ({run})")
        parts.append(pos)
    return pd.concat(parts, axis=1).reset_index()


def cross_evaluation(labels):
    data = {run: private(run, "data") for run in RUNS}
    preds = {run: private(run, "predictions") for run in RUNS}
    assert data["legacy"]["test"].index.equals(data["atc"]["test"].index)
    rows = []
    for model in ["RxFormer", "LightGBM (tuned)", "EBM (tabular + concepts)", "Logistic regression"]:
        for trained in RUNS:
            for scored in RUNS:
                s = metrics.summary(data[scored]["test"].y, preds[trained][model]["test"])
                rows.append({"model": model, "trained_on": trained, "scored_against": scored,
                             "macro_auroc": s["macro_auroc"], "macro_auprc": s["macro_auprc"], "brier": s["brier"]})
    return pd.DataFrame(rows)


def main():
    labels = json.loads((ROOT / "outputs" / "rx_v2" / "manifest.json").read_text(encoding="utf-8"))["labels"]
    OUT.mkdir(parents=True, exist_ok=True)
    label_agreement(labels).to_csv(OUT / "k1_label_agreement.csv", index=False)
    audit_rates().to_csv(OUT / "k2_audit_rates.csv", index=False)
    performance().to_csv(OUT / "k3_model_performance.csv", index=False)
    per_class().to_csv(OUT / "k4_per_class_auroc.csv", index=False)
    cross_evaluation(labels).to_csv(OUT / "k5_cross_evaluation.csv", index=False)
    print("wrote k1-k5 to", OUT)


if __name__ == "__main__":
    main()
