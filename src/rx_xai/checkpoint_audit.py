"""Replay the saved PHC model runs and report aggregate performance and explanation stability."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from . import metrics
from .config import ROOT

FAMILIES = {"RxFormer": ("rxformer_states.pkl", "rxformer"), "BiLSTM": ("bilstm_states.pkl", "bilstm")}
TREE = "LightGBM (tuned, 5 seeds)"
SCORES = ("macro_auroc", "macro_auprc", "brier", "lrap", "recall_at_3")
BLEND_WEIGHTS = (1.0, 0.0, 0.25, 0.50, 0.75)


def scores(split, probability):
    values = metrics.summary(split.y, probability)
    rankable = np.isfinite(split.y).all(axis=1) & (np.nansum(split.y, axis=1) > 0)
    return {**{name: values[name] for name in SCORES}, "rankable_consultations": int(rankable.sum())}


def select_blend(validation, rxformer, lightgbm):
    """Select the RxFormer weight using validation AP, with single-family endpoints first on ties."""
    candidates = []
    for weight in BLEND_WEIGHTS:
        p = weight * rxformer + (1 - weight) * lightgbm
        candidates.append({"rxformer_weight": weight, **scores(validation, p)})
    weight = max(candidates, key=lambda row: row["macro_auprc"])["rxformer_weight"]
    return weight, pd.DataFrame(candidates)


def group_agreement(phi, labels, y, tolerance=1e-6):
    """Compare the strongest absolute group across seed pairs for known visit-class labels.

    Tied and negligible maxima are counted as uncomparable. A signed match also
    requires both seeds' strongest group to move the logit in the same direction.
    """
    if phi.ndim != 4 or phi.shape[:3] != (phi.shape[0], *y.shape) or len(labels) != y.shape[1]:
        raise ValueError("Expected Shapley values indexed by seed, consultation, class and group.")
    if phi.shape[0] < 2 or phi.shape[-1] < 2 or not np.isfinite(phi).all():
        raise ValueError("Comparisons require multiple finite seed and group estimates.")

    magnitude = np.abs(phi)
    strongest = magnitude.argmax(axis=-1)
    top = np.take_along_axis(phi, strongest[..., None], axis=-1)[..., 0]
    runner_up = np.partition(magnitude, -2, axis=-1)[..., -2]
    unique = np.abs(top) - runner_up > tolerance
    a, b = np.triu_indices(phi.shape[0], k=1)
    comparable = unique[a] & unique[b]
    matches = strongest[a] == strongest[b]
    signed_matches = matches & (np.sign(top[a]) == np.sign(top[b]))

    rows = []
    for label, cols in [("All classes", slice(None)), *[(name, i) for i, name in enumerate(labels)]]:
        for stratum, mask in [("known", np.isfinite(y)), ("positive", y == 1), ("negative", y == 0)]:
            eligible = mask[:, cols]
            compared = comparable[..., cols] & eligible
            n = int(compared.sum())
            group_matches = int((matches[..., cols] & compared).sum())
            sign_matches = int((signed_matches[..., cols] & compared).sum())
            rows.append({
                "class": label, "stratum": stratum, "visit_class_cells": int(eligible.sum()),
                "eligible_seed_pairs": int(eligible.sum()) * len(a), "comparable_seed_pairs": n,
                "top_group_agreement": group_matches / n if n else np.nan,
                "signed_top_group_agreement": sign_matches / n if n else np.nan,
            })
    return pd.DataFrame(rows)


def replay_family(data, states, seeds, name, kind, saved):
    from . import deep

    if len(seeds) < 2 or len(states) != len(seeds):
        raise ValueError(f"{name} checkpoint count does not match the training log.")
    options = {"num_emb": "plr" if "freq" in states[0] else "linear"} if kind == "rxformer" else {}
    models = [deep.build(data, state, kind=kind, **options) for state in states]
    rows, max_error = [], 0.0
    for period in ("valid", "test"):
        split = data[period]
        member_logits = np.stack([deep.predict([model], split)[1] for model in models])
        member_probabilities = expit(member_logits)
        ensemble = expit(member_logits.mean(axis=0))
        for reference, actual in [(saved[name][period], ensemble),
                                  (saved[f"{name} (single seed)"][period], member_probabilities[0])]:
            np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5, err_msg=f"{name} {period} replay")
            max_error = max(max_error, float(np.max(np.abs(actual - reference))))
        for seed, probability in zip(seeds, member_probabilities, strict=True):
            rows.append({"model": name, "split": period, "seed": str(seed), **scores(split, probability)})
        rows.append({"model": name, "split": period, "seed": "ensemble", **scores(split, ensemble)})
    return rows, models, max_error


def blend_holdout(split, rxformer, lightgbm, weight, n_boot):
    outcome = weight * rxformer + (1 - weight) * lightgbm
    rows = []
    for model, baseline in [("RxFormer", rxformer), (TREE, lightgbm)]:
        for metric in ("macro_auroc", "macro_auprc"):
            delta, low, high, _ = metrics.paired_difference(
                split.y, outcome, baseline, split.patient, metric=metric, n_boot=n_boot,
            )
            rows.append({"baseline": model, "metric": metric, "difference": delta, "ci_low": low, "ci_high": high})
    return {**scores(split, outcome), "rxformer_weight": weight}, pd.DataFrame(rows)


def run(tag, threads, n_boot):
    import torch

    from . import xai

    torch.set_num_threads(threads)
    cache = ROOT / "outputs" / "research_private" / tag
    aggregates = ROOT / "outputs" / tag
    history_path = aggregates / "tables" / "m0_training_history.csv"
    history = pd.read_csv(history_path)
    data = pd.read_pickle(cache / "data.pkl")
    saved = pd.read_pickle(cache / "predictions.pkl")
    historical_attribution = pd.read_pickle(cache / "xai.pkl")["shapley_logit"]

    rows, replay_errors, seeds_by_family, seed_attributions = [], {}, {}, []
    for name, (checkpoint, kind) in FAMILIES.items():
        seeds = history.loc[history["model"].eq(name), "seed"].drop_duplicates().astype(int).tolist()
        replay_rows, models, replay_errors[name] = replay_family(
            data, pd.read_pickle(cache / checkpoint), seeds, name, kind, saved,
        )
        seeds_by_family[name] = seeds
        rows.extend(replay_rows)
        print(f"{name}: replayed {len(seeds)} checkpoints on validation and hold-out", flush=True)
        if kind == "rxformer":
            for seed, model in zip(seeds, models, strict=True):
                phi, _, base, full = xai.group_shapley([model], data["test"], data.tab_groups)
                np.testing.assert_allclose(phi.sum(axis=-1) + base, full, rtol=1e-5, atol=1e-4)
                seed_attributions.append(phi)
                print(f"RxFormer seed {seed}: checked group Shapley completeness", flush=True)

    attribution = np.stack(seed_attributions)
    mean_attribution = attribution.mean(axis=0)
    np.testing.assert_allclose(mean_attribution, historical_attribution, rtol=1e-5, atol=1e-4)
    stability = group_agreement(attribution, data.labels, data["test"].y)
    weight, validation = select_blend(data["valid"], saved["RxFormer"]["valid"], saved[TREE]["valid"])
    heldout, paired = blend_holdout(data["test"], saved["RxFormer"]["test"], saved[TREE]["test"], weight, n_boot)

    output = aggregates / "checkpoint_audit"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in [("seed_metrics", pd.DataFrame(rows)), ("group_stability", stability),
                        ("blend_validation", validation), ("blend_paired_holdout", paired)]:
        frame.to_csv(output / f"{name}.csv", index=False)
    manifest = {
        "study_tag": tag,
        "analysis": "exploratory replay of archived validation and previously inspected hold-out periods",
        "seeds": seeds_by_family, "threads": threads, "paired_patient_bootstrap_draws": n_boot,
        "checkpoint_prediction_max_abs_error": replay_errors,
        "shapley_ensemble_max_abs_error": float(np.max(np.abs(mean_attribution - historical_attribution))),
        "holdout_blend": heldout,
        "numpy_version": np.__version__, "torch_version": str(torch.__version__),
        "checkpoint_sha256": {
            name: hashlib.sha256((cache / checkpoint).read_bytes()).hexdigest()
            for name, (checkpoint, _) in FAMILIES.items()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote aggregate checkpoint audit to {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="rx_v2_atc")
    parser.add_argument("--threads", default=4, type=int)
    parser.add_argument("--bootstrap", default=1000, type=int)
    args = parser.parse_args(argv)
    if Path(args.tag).name != args.tag or args.tag in ("", ".", "..") or min(args.threads, args.bootstrap) < 1:
        parser.error("Provide a run tag and positive thread and bootstrap counts.")
    run(args.tag, args.threads, args.bootstrap)


if __name__ == "__main__":
    main()
