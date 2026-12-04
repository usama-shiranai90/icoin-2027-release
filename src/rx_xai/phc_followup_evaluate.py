"""Evaluate the frozen local PHC models and choose configurations on validation only."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from . import metrics
from .phc_followup_baselines import ARMS, SEEDS, cached_run, frozen
from .phc_followup_data import OUT, PRIVATE, SNAPSHOT, write_json

PREDICTION_SPLITS = ("valid", "test")
ENCODERS = ("hf_frozen", "hf_lora_r4", "hf_lora_r8", "hf_lora_r16")
ENCODER_NAMES = {"frozen": "hf_frozen", "r4": "hf_lora_r4", "r8": "hf_lora_r8", "r16": "hf_lora_r16"}
PAIRED_FILES = {"macro_auprc": "paired_macro_ap", "macro_auroc": "paired_macro_auroc"}


def load_predictions(data, arm, seed, digest):
    if cached_run(arm, seed, digest) is None:
        raise FileNotFoundError(f"Missing prediction for {arm}, seed {seed}.")
    path = PRIVATE / "runs" / arm / f"{seed}.npz"
    with np.load(path) as bundle:
        outputs = {split: bundle[split] for split in PREDICTION_SPLITS}
    for split, value in outputs.items():
        if value.shape != data[split].y.shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid prediction shape or contents {arm} {seed} {split}.")
        if np.any((value < 0) | (value > 1)):
            raise ValueError(f"Predictions are not probabilities for {arm} {seed} {split}.")
    return outputs


def best_arm(arms, validation):
    """Stable arm order breaks ties without reference to evaluation results."""
    return max(arms, key=validation.__getitem__)


def calibration_slope(y, p):
    observed = np.isfinite(y)
    y = y[observed]
    p = p[observed]
    if len(np.unique(y)) < 2 or np.ptp(p) < 1e-7:
        return np.nan, np.nan
    x = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, max_iter=500).fit(x, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def groups_for_test(data):
    c = pd.read_pickle(SNAPSHOT / "cohort.pkl")["consultations"].loc[data["test"].index]
    groups = {
        "all": np.ones(len(c), dtype=bool),
        "2017–2019": c["year"].between(2017, 2019).to_numpy(),
        "2020–2025": c["year"].between(2020, 2025).to_numpy(),
        "age_under_65": c["age_exact"].lt(65).to_numpy(),
        "age_65_plus": c["age_exact"].ge(65).to_numpy(),
        "has_complaint": c["complaint_text"].fillna("").str.strip().ne("").to_numpy(),
        "medication_uncertain": c["label_unknown"].to_numpy(),
    }
    for value in ("Male", "Female"):
        groups[value] = c["gender"].eq(value).to_numpy()
    for site in sorted(c["site_id"].dropna().unique()):
        indicator = c["site_id"].eq(site).to_numpy()
        if indicator.sum() >= 100:
            groups[f"site_{site}"] = indicator
    return groups


def run(bootstrap, encoders=None, paired_metrics=("macro_auprc",)):
    """Evaluate all arms. ``encoders`` restricts the encoder arms to a prespecified subset with no
    augmentation arm; ``None`` keeps the original full rank comparison and its saved selection checks."""
    source, digest = frozen()
    data = source["data"]
    subset = encoders is not None
    encoder_arms = tuple(ENCODER_NAMES[name] for name in encoders) if subset else ENCODERS
    lora_arms = tuple(arm for arm in encoder_arms if arm != "hf_frozen")
    if subset and ("hf_frozen" not in encoder_arms or not lora_arms):
        raise ValueError("A prespecified encoder subset needs the frozen encoder and at least one LoRA rank.")
    arms = [*ARMS, *encoder_arms]
    augmented = sorted((PRIVATE / "runs").glob("hf_lora_r*_aug"))
    if not subset:
        if len(augmented) != 1:
            raise ValueError("Expected exactly one validation-selected LoRA augmentation arm.")
        arms.append(augmented[0].name)
    seed_rows, rows, per_class, subgroups = [], [], [], []
    forecasts, validation = {}, {}
    for arm in arms:
        items = [load_predictions(data, arm, seed, digest) for seed in SEEDS]
        forecasts[arm] = {split: np.mean([item[split] for item in items], axis=0) for split in PREDICTION_SPLITS}
        for split in PREDICTION_SPLITS:
            y, p = data[split].y, forecasts[arm][split]
            statistics = metrics.summary(y, p)
            rows.append({"arm": arm, "split": split, **statistics})
            if split == "valid":
                validation[arm] = statistics["macro_auprc"]
            for seed, item in zip(SEEDS, items, strict=True):
                seed_rows.append({"arm": arm, "split": split, "seed": seed, **metrics.summary(y, item[split])})
            for j, row in enumerate(metrics.per_label(y, p, data.labels).to_dict("records")):
                intercept, slope = calibration_slope(y[:, j], p[:, j])
                per_class.append({
                    "arm": arm, "split": split, **row,
                    "calibration_intercept": intercept, "calibration_slope": slope,
                })
    winner = best_arm(arms, validation)
    # The augmentation trial was assigned by mean individual-seed validation AP.
    rank_scores = {
        arm: float(np.mean([row["macro_auprc"] for row in seed_rows if row["arm"] == arm and row["split"] == "valid"]))
        for arm in lora_arms
    }
    rank = best_arm(lora_arms, rank_scores)
    if not subset:
        selection = json.loads((OUT / "encoder_rank_selection.json").read_text(encoding="utf-8"))
        if selection["frozen_cache_sha256"] != digest or rank != f"hf_lora_r{selection['selected_rank']}":
            raise ValueError("The encoder rank selection did not match the saved seed-level validation scores.")
        if augmented[0].name != f"{rank}_aug":
            raise ValueError("The augmentation arm did not use the validation-selected rank.")

    comparisons = [(rank, "hf_frozen")]
    if not subset:
        comparisons.append((f"{rank}_aug", rank))
    comparisons = [
        *comparisons, (winner, "char_logistic"), (winner, "rxformer"),
        ("rxformer", "rxformer_no_text"), ("hf_frozen", "char_logistic"),
    ]
    if subset:
        # Fixed contrasts that do not depend on which arm validation selects.
        comparisons.extend((("char_lightgbm", "rxformer"), (rank, "rxformer")))
    comparisons = list(dict.fromkeys(comparisons))
    test = data["test"]
    paired = {metric: [] for metric in paired_metrics}
    for challenger, reference in comparisons:
        if challenger == reference:
            continue
        for metric in paired_metrics:
            delta, low, high, _ = metrics.paired_difference(
                test.y, forecasts[challenger]["test"], forecasts[reference]["test"], test.patient,
                metric=metric, n_boot=bootstrap,
            )
            paired[metric].append({"arm": challenger, "reference": reference, "difference": delta, "low": low, "high": high})
            print(f"Paired evaluation ({metric}): {challenger} vs {reference}, {delta:+.4f}", flush=True)
    test_groups = groups_for_test(data)
    for arm in dict.fromkeys([winner, "char_logistic", "rxformer", "rxformer_no_text"]):
        for subgroup, group in test_groups.items():
            if group.any():
                subgroups.append({
                    "arm": arm, "subgroup": subgroup, "visits": int(group.sum()),
                    **metrics.summary(test.y[group], forecasts[arm]["test"][group]),
                })
    outputs = [("ensemble_metrics", rows), ("seed_metrics", seed_rows), ("per_class_metrics", per_class),
               *((PAIRED_FILES[metric], paired[metric]) for metric in paired_metrics), ("subgroup_metrics", subgroups)]
    for name, results in outputs:
        pd.DataFrame(results).to_csv(OUT / f"{name}.csv", index=False)
    if subset and len(lora_arms) == 1:
        rank_rule = "prespecified single LoRA rank from the archived-release validation selection"
    else:
        rank_rule = "mean of the individual seed validation average precisions"
    manifest = {
        "model_selection": "macro average precision on validation ensemble probabilities only",
        "selected_arm": winner, "selected_unaugmented_lora_rank": rank, "frozen_cache_sha256": digest,
        "lora_rank_selection": rank_rule,
        "lora_rank_mean_validation_macro_auprc": rank_scores,
        "evaluation_already_previously_examined": True, "bootstrap_patient_draws": bootstrap, "seeds": list(SEEDS),
        "arms": arms, "clinical_reference_used": False,
    }
    if subset:
        manifest["encoder_subset"] = list(encoder_arms)
        manifest["paired_metrics"] = list(paired_metrics)
    write_json(OUT / "evaluation_manifest.json", manifest)
    print(f"Selected arm: {winner}. Selected unaugmented LoRA arm: {rank}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument(
        "--encoders", nargs="+", choices=tuple(ENCODER_NAMES), default=None,
        help="Evaluate only these encoder arms (for example frozen r8) with no augmentation arm. "
             "By default every rank and the validation-selected augmentation arm are required.",
    )
    parser.add_argument(
        "--paired-metrics", nargs="+", choices=tuple(PAIRED_FILES), default=["macro_auprc"],
        help="Metrics for the paired patient-bootstrap comparisons; each is written to its own CSV.",
    )
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    run(args.bootstrap, args.encoders, tuple(dict.fromkeys(args.paired_metrics)))


if __name__ == "__main__":
    main()
