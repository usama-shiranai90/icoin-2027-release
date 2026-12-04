"""Test two fixed changes on the patient-disjoint PHC prescribing comparison.

Run in the research environment with PYTHONPATH=src and PHC_MEDICATION_RELEASE=v1.
The test labels and patients stay fixed. No weights or thresholds are fitted on test data.
"""
from dataclasses import replace
import json

import numpy as np
import pandas as pd

from rx_xai import baselines, metrics
from rx_xai.phc_followup_baselines import SEEDS, char_features, frozen
from rx_xai.phc_followup_data import CHRONOLOGY, OUT, PERIODS, PRIVATE, RELEASE, ROOT, sha256, write_json
from rx_xai.phc_followup_evaluate import load_predictions
from rx_xai.phc_label_confidence import OUT as CONFIDENCE, SOURCE_SNAPSHOT, documentation


def main():
    if RELEASE != "v1" or CHRONOLOGY:
        raise ValueError("Run with PHC_MEDICATION_RELEASE=v1 and the default chronology.")
    source, digest = frozen()
    data = source["data"]
    manifest = json.loads((CONFIDENCE / "manifest.json").read_text(encoding="utf-8"))
    for path in (PRIVATE / "cohort.pkl", SOURCE_SNAPSHOT):
        if sha256(path) != manifest["inputs_sha256"][path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Documentation source differs from its recorded version: {path}")
    cohort = pd.read_pickle(PRIVATE / "cohort.pkl")["consultations"]
    charts = pd.read_pickle(SOURCE_SNAPSHOT)
    status, _ = documentation(cohort, charts["prescriptions"], charts["advice"])
    del charts
    published = pd.read_csv(OUT / "ensemble_metrics.csv").set_index(["arm", "split"])
    leading = published.xs("valid", level="split").nlargest(2, "macro_auprc").index.tolist()
    if leading != ["char_lightgbm", "rxformer"]:
        raise ValueError("The two leading validation models differ from the planned comparison.")

    forecasts = {}
    for arm in leading:
        items = [load_predictions(data, arm, seed, digest) for seed in SEEDS]
        forecasts[arm] = {s: np.mean([p[s] for p in items], axis=0) for s in ("valid", "test")}
    forecasts["equal_average"] = {
        s: (forecasts["char_lightgbm"][s] + forecasts["rxformer"][s]) / 2 for s in ("valid", "test")
    }
    # Identical inputs, early stopping and seeds. Only the labels for these rows change.
    chars, _ = char_features(source["unicode_notes"])
    splits, counts = {}, {}
    for s in PERIODS:
        part = data[s]
        labels = part.y.copy()
        advice = status.loc[part.index].eq("medication_in_advice_text").to_numpy()
        counts[s] = int(advice.sum())
        if s in ("train", "valid"):
            if not np.all(labels[advice] == 0):
                raise ValueError(f"Unexpected supported drug class in {s} advice-only records.")
            labels[advice] = np.nan
        splits[s] = replace(part, y=labels, tfidf=chars[s])
    fit_data = replace(data, splits=splits)
    refit = {"valid": [], "test": []}
    for seed in SEEDS:
        params = json.loads((PRIVATE / "runs" / "char_lightgbm" / f"{seed}.json").read_text())["parameters"]
        predictions, models = baselines.lightgbm(fit_data, seed=seed, params=params)
        for s in refit:
            refit[s].append(predictions[s])
        del models
        print(f"Completed advice-only sensitivity, seed {seed}", flush=True)
    forecasts["advice_labels_unknown"] = {s: np.mean(values, axis=0) for s, values in refit.items()}

    estimates = {}
    for arm, predictions in forecasts.items():
        estimates[arm] = {}
        for s in ("valid", "test"):
            # All arms use the same outcome matrix even on validation.
            scores = metrics.summary(data[s].y, predictions[s])
            estimates[arm][s] = {k: float(scores[k]) for k in ("macro_auprc", "macro_auroc", "brier")}
            if arm in leading:
                for k, value in estimates[arm][s].items():
                    if not np.isclose(value, published.loc[(arm, s), k], atol=1e-7, rtol=0):
                        raise ValueError(f"Cannot reproduce the recorded {arm} {s} {k}.")
    contrasts = {}
    for arm in ("equal_average", "advice_labels_unknown"):
        delta, low, high, _ = metrics.paired_difference(
            data["test"].y, forecasts[arm]["test"], forecasts["char_lightgbm"]["test"],
            data["test"].patient, metric="macro_auprc", n_boot=1000,
        )
        contrasts[arm] = {"difference": float(delta), "low": float(low), "high": float(high)}
        print(arm, contrasts[arm], flush=True)
    write_json(OUT / "prescribing_refinements.json", {
        "endpoint": "macro average precision across the same 18 recorded classes",
        "reference": "char_lightgbm", "bootstrap_patient_draws": 1000,
        "seeds": list(SEEDS), "frozen_cache_sha256": digest,
        "evaluation_previously_examined": True, "average_weights": [0.5, 0.5],
        "advice_only_visits": counts,
        "evaluation_visits": len(data["test"].patient),
        "evaluation_patients": len(np.unique(data["test"].patient)),
        "scores": estimates, "test_macro_ap_contrasts": contrasts,
    })


if __name__ == "__main__":
    main()
