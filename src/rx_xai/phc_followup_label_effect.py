"""Separate medication-label effects from refit effects between the archived run and a revised release.

Each arm's five-seed mean probability from both runs is scored against both sets of test labels on the
same 2,732 historical evaluation consultations. Requires PHC_MEDICATION_RELEASE (for example v1); results are
written only to that release's output folder.
"""

import argparse

import numpy as np
import pandas as pd

from . import metrics
from .config import ROOT, SEED
from .phc_followup_baselines import SEEDS
from .phc_followup_data import OUT, PRIVATE, RELEASE, sha256, write_json

ARCHIVED_PRIVATE = ROOT / "outputs" / "research_private" / "phc_followup"
ARCHIVED_OUT = ROOT / "outputs" / "phc_followup"
ARMS = ("char_lightgbm", "rxformer", "hf_lora_r8")
SCORES = ("macro_auprc", "macro_auroc", "brier")


def load_release(private, out):
    """Return the test split and its verified frozen-cache digest."""
    import json

    manifest = json.loads((out / "data_manifest.json").read_text(encoding="utf-8"))
    digest = sha256(private / "frozen.pkl")
    if digest != manifest["frozen_cache_sha256"]:
        raise ValueError(f"{private / 'frozen.pkl'} does not match its manifest.")
    return pd.read_pickle(private / "frozen.pkl")["data"]["test"], digest


def ensemble(private, arm, digest, shape):
    """Mean test probability over the five seeds after checking each saved bundle against its record."""
    import json

    values = []
    for seed in SEEDS:
        path = private / "runs" / arm / f"{seed}.npz"
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if meta["frozen_cache_sha256"] != digest or meta["prediction_sha256"] != sha256(path):
            raise ValueError(f"Prediction bundle {path} does not match its record.")
        with np.load(path, allow_pickle=False) as bundle:
            test = bundle["test"]
        if test.shape != shape or not np.isfinite(test).all():
            raise ValueError(f"Invalid test predictions in {path}.")
        values.append(test)
    return np.mean(values, axis=0)


def paired_bootstrap(first, second, groups, n_boot):
    """Difference first minus second for (labels, probabilities) pairs over shared patient resamples."""
    rng = np.random.default_rng(SEED + 1)
    draws = {score: [] for score in SCORES}
    for rows in metrics._cluster_indices(np.asarray(groups), rng, n_boot):
        a = metrics.summary(first[0][rows], first[1][rows])
        b = metrics.summary(second[0][rows], second[1][rows])
        for score in SCORES:
            draws[score].append(a[score] - b[score])
    return {score: np.percentile(values, [2.5, 97.5]) for score, values in draws.items()}


def run(n_boot):
    if not RELEASE:
        raise RuntimeError("Set PHC_MEDICATION_RELEASE so the comparison is written beside the revised release.")
    archived, archived_digest = load_release(ARCHIVED_PRIVATE, ARCHIVED_OUT)
    revised, revised_digest = load_release(PRIVATE, OUT)
    same_rows = np.array_equal(np.asarray(archived.index), np.asarray(revised.index))
    if not (same_rows and np.array_equal(np.asarray(archived.patient), np.asarray(revised.patient))):
        raise ValueError("The two releases do not share the same evaluation consultations.")
    known_archived, known_revised = np.isfinite(archived.y), np.isfinite(revised.y)
    both = known_archived & known_revised
    if (archived.y[both] != revised.y[both]).any():
        raise ValueError("Labels known in both releases disagree; the decomposition assumes resolved or withheld labels only.")
    only_archived, only_revised = known_archived & ~known_revised, known_revised & ~known_archived
    labels = {"archived": archived.y, "revised": revised.y}
    cells = []
    paired = []
    for arm in ARMS:
        predictions = {
            "archived": ensemble(ARCHIVED_PRIVATE, arm, archived_digest, archived.y.shape),
            "revised": ensemble(PRIVATE, arm, revised_digest, revised.y.shape),
        }
        for fit, p in predictions.items():
            for target, y in labels.items():
                cells.append({"arm": arm, "model_fit": fit, "test_labels": target,
                              "known_cells": int(np.isfinite(y).sum()), "positives": int(np.nansum(y)),
                              **{score: metrics.summary(y, p)[score] for score in SCORES}})
        contrasts = (
            ("label_effect_archived_fit", (labels["revised"], predictions["archived"]),
             (labels["archived"], predictions["archived"])),
            ("refit_effect_revised_labels", (labels["revised"], predictions["revised"]),
             (labels["revised"], predictions["archived"])),
            ("total_change", (labels["revised"], predictions["revised"]),
             (labels["archived"], predictions["archived"])),
        )
        for name, first, second in contrasts:
            a, b = metrics.summary(*first), metrics.summary(*second)
            intervals = paired_bootstrap(first, second, archived.patient, n_boot)
            for score in SCORES:
                paired.append({"arm": arm, "contrast": name, "score": score, "difference": a[score] - b[score],
                               "low": intervals[score][0], "high": intervals[score][1]})
            print(f"{arm} {name}: macro-AP {a['macro_auprc'] - b['macro_auprc']:+.4f}", flush=True)
    names = pd.read_pickle(PRIVATE / "frozen.pkl")["data"].labels
    pd.DataFrame({
        "class": names,
        "known_archived": known_archived.sum(axis=0), "known_revised": known_revised.sum(axis=0),
        "positive_archived": np.nansum(archived.y, axis=0).astype(int),
        "positive_revised": np.nansum(revised.y, axis=0).astype(int),
    }).to_csv(OUT / "label_refit_test_support.csv", index=False)
    pd.DataFrame(cells).to_csv(OUT / "label_refit_cells.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "label_refit_paired.csv", index=False)
    write_json(OUT / "label_refit_manifest.json", {
        "archived_frozen_cache_sha256": archived_digest, "revised_frozen_cache_sha256": revised_digest,
        "release": RELEASE, "arms": list(ARMS), "seeds": list(SEEDS), "bootstrap_patient_draws": n_boot,
        "test_consultations": int(len(archived.y)),
        "archived_known_cells": int(known_archived.sum()),
        "revised_known_cells": int(known_revised.sum()),
        "known_in_both_with_different_label": 0,
        "cells_known_only_in_archived": int(only_archived.sum()),
        "positives_among_cells_known_only_in_archived": int(np.nansum(archived.y[only_archived])),
        "cells_known_only_in_revised": int(only_revised.sum()),
        "positives_among_cells_known_only_in_revised": int(np.nansum(revised.y[only_revised])),
        "consultations_with_unknown_label_archived": int((~known_archived).any(axis=1).sum()),
        "consultations_with_unknown_label_revised": int((~known_revised).any(axis=1).sum()),
        "label_effect": "archived-fit probabilities scored on revised minus archived test labels",
        "refit_effect": "revised-fit minus archived-fit probabilities, both scored on revised test labels; "
                        "the refit changes training labels and medication-history inputs together",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    run(args.bootstrap)


if __name__ == "__main__":
    main()
