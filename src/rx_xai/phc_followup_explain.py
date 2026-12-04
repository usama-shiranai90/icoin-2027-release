"""Check grouped explanation faithfulness and seed agreement on held-out PHC records."""

import argparse
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
import torch

from . import deep, features, xai
from .checkpoint_audit import group_agreement
from .phc_followup_baselines import SEEDS, frozen
from .phc_followup_data import OUT, PRIVATE, write_json
from .phc_followup_evaluate import load_predictions

GROUPS = tuple(features.GROUPS)
EXPLAINABLE = ("rxformer", "char_lightgbm", "hf_frozen", "hf_lora_r4", "hf_lora_r8", "hf_lora_r16")


def rx_coalitions(source, seed, device):
    data = source["data"]
    state = torch.load(PRIVATE / "runs" / "rxformer" / f"{seed}.pt", map_location="cpu", weights_only=True)
    model = deep.build(data, state).to(device)
    values = xai.group_coalitions([model], data["test"], data.tab_groups, GROUPS)
    present = data["test"].text.any(axis=1)
    return values, present


@torch.no_grad()
def hf_coalitions(source, arm, seed, device):
    from .phc_followup_encoder import MODEL_DIR, AutoTokenizer, batches, encode, frozen_embeddings, restore_run

    data = source["data"]
    torch.set_float32_matmul_precision("high")  # Match the original encoder inference, including adapter matmul.
    head, encoder, recipe = restore_run(arm, seed, device=device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, use_fast=True)
    split = encode(tokenizer, data, source["unicode_notes"], device, recipe)["test"]
    vector = frozen_embeddings(encoder, {"test": split}, recipe)["test"]
    columns = len(data.tab_groups)
    batch_size = recipe.frozen_batch if arm == "hf_frozen" else recipe.encoder_batch
    batches_used_for_prediction = list(batches(split.lengths, batch_size))
    values = {}
    for r in range(len(GROUPS) + 1):
        for coalition in combinations(range(len(GROUPS)), r):
            x = split.features.clone()
            for index, group in enumerate(GROUPS):
                if index in coalition:
                    continue
                if group == "complaints":
                    x[:, -1] = 0
                else:
                    indices = [i for i, name in enumerate(data.tab_groups) if name == group]
                    x[:, indices] = 0
                    x[:, [i + columns for i in indices]] = 0
            logits = np.empty_like(split.y)
            for rows in batches_used_for_prediction:
                logits[rows] = head(vector[rows], x[rows]).cpu().numpy()
            values[coalition] = logits
    return values, split.features[:, -1].cpu().numpy().astype(bool)


def tree_coalitions(data, text, seed):
    """Use LightGBM's native missing values and withhold the whole text block."""
    models = pd.read_pickle(PRIVATE / "runs" / "char_lightgbm" / f"{seed}.pkl")
    withheld_text = sparse.csr_matrix(text.shape, dtype=text.dtype)
    values = {}
    feature_group = np.asarray(data.tab_groups)
    note_group = GROUPS.index("complaints")
    for r in range(len(GROUPS) + 1):
        for coalition in combinations(range(len(GROUPS)), r):
            numeric = data["test"].raw.to_numpy(dtype=float, copy=True)
            numeric[:, ~np.isin(feature_group, [GROUPS[i] for i in coalition])] = np.nan
            matrix = sparse.hstack(
                [sparse.csr_matrix(numeric), text if note_group in coalition else withheld_text], format="csr",
            )
            values[coalition] = np.column_stack([
                model.booster_.predict(matrix, raw_score=True, num_threads=4) for model in models
            ]).astype(np.float32)
    return values, np.asarray(text.getnnz(axis=1) > 0)


def available_groups(split, tab_groups, note_present):
    return np.column_stack([
        note_present if group == "complaints" else
        split.mask[:, [i for i, name in enumerate(tab_groups) if name == group]].any(axis=1)
        for group in GROUPS
    ])


def faithfulness(coalitions, phi, y, presence):
    """Test top-group perturbations of ensemble probabilities against uniform available groups."""
    g = len(GROUPS)
    base = coalitions[tuple(range(g))]
    enabled = presence[:, None, :]
    valid = presence.sum(axis=1) > 1
    top = np.where(enabled, np.abs(phi), -np.inf).argmax(axis=-1)[..., None]
    rows = []
    for check, keys in (
        ("withhold_one_group", [tuple(j for j in range(g) if j != i) for i in range(g)]),
        ("keep_one_group", [(i,) for i in range(g)]),
    ):
        effect = np.stack([np.abs(base - coalitions[key]) for key in keys], axis=-1)
        target = np.take_along_axis(effect, top, axis=-1)[..., 0]
        uniform = (effect * enabled).sum(axis=-1) / np.maximum(presence.sum(axis=-1)[:, None], 1)
        for stratum, included in (("known", np.isfinite(y)), ("positive", y == 1), ("negative", y == 0)):
            eligible = included & valid[:, None]
            if eligible.any():
                rows.append({
                    "diagnostic": check, "stratum": stratum, "visit_class_cells": int(eligible.sum()),
                    "top_group_mean_absolute_probability_change": float(target[eligible].mean()),
                    "uniform_available_group_mean_absolute_probability_change": float(uniform[eligible].mean()),
                    "difference": float((target - uniform)[eligible].mean()),
                })
    return rows


def run(device, requested=None):
    """Explain RxFormer, the best validation encoder and a selected LightGBM, or an explicit arm list."""
    torch.set_num_threads(4)
    source, digest = frozen()
    data = source["data"]
    evaluation = json.loads((OUT / "evaluation_manifest.json").read_text(encoding="utf-8"))
    if evaluation["frozen_cache_sha256"] != digest:
        raise ValueError("The evaluation used a different frozen dataset.")
    if requested is None:
        summary = pd.read_csv(OUT / "ensemble_metrics.csv")
        hf = summary[summary["split"].eq("valid") & summary["arm"].str.startswith("hf_")]
        encoder = hf.loc[hf["macro_auprc"].idxmax(), "arm"]
        arms = ["rxformer", encoder]
        if evaluation["selected_arm"] == "char_lightgbm":
            arms.append("char_lightgbm")
    else:
        missing = [arm for arm in requested if arm not in evaluation["arms"]]
        if missing:
            raise ValueError(f"Arms {missing} were not part of the saved evaluation.")
        arms = list(dict.fromkeys(requested))
    if "char_lightgbm" in arms:
        vectorizer = pd.read_pickle(PRIVATE / "char_vectorizer.pkl")
        tree_text = vectorizer.transform(source["unicode_notes"]["test"])
    results, stability, completeness = [], [], []
    for arm in arms:
        seeds, probability_seeds, means = [], [], {}
        for seed in SEEDS:
            if arm == "rxformer":
                value, present = rx_coalitions(source, seed, device)
            elif arm == "char_lightgbm":
                value, present = tree_coalitions(data, tree_text, seed)
            else:
                value, present = hf_coalitions(source, arm, seed, device)
            phi, phi_probability, empty, full = xai.shapley_from_coalitions(value, GROUPS)
            reconstructed = expit(full)
            recorded = load_predictions(data, arm, seed, digest)["test"]
            atol, rtol = (0.0015, 0.006) if arm == "rxformer" else (3e-5, 1e-4)
            replay_error = float(np.abs(reconstructed - recorded).max())
            if not np.allclose(reconstructed, recorded, rtol=rtol, atol=atol):
                raise ArithmeticError(f"Probability replay failed for {arm} seed {seed}. Max error {replay_error:.6g}.")
            error = np.abs(phi.sum(axis=-1) + empty - full).max()
            probability_error = np.abs(phi_probability.sum(axis=-1) + expit(empty) - reconstructed).max()
            if error > 1e-4 or probability_error > 1e-5:
                raise ArithmeticError(f"Incomplete group decomposition for {arm} seed {seed}.")
            completeness.append({
                "arm": arm, "seed": seed, "max_logit_additivity_error": float(error),
                "max_probability_additivity_error": float(probability_error),
                "max_probability_replay_error": replay_error,
            })
            seeds.append(phi)
            probability_seeds.append(phi_probability)
            for key, logits in value.items():
                component = expit(logits.astype(np.float64)) / len(SEEDS)
                if key not in means:
                    means[key] = component
                else:
                    means[key] += component
            print(f"{arm} {seed}: group decomposition verified", flush=True)
        phi = np.stack(seeds)
        agreement = group_agreement(phi, data.labels, data["test"].y)
        stability.append(agreement.assign(arm=arm))
        presence = available_groups(data["test"], data.tab_groups, present)
        probability_phi = np.stack(probability_seeds)
        results.extend(
            {"arm": arm, **row} for row in faithfulness(means, probability_phi.mean(axis=0), data["test"].y, presence)
        )
        np.savez_compressed(PRIVATE / f"{arm}_group_explanations.npz", attribution=phi,
                            probability_attribution=probability_phi, groups=GROUPS)
    pd.concat(stability, ignore_index=True).to_csv(OUT / "explanation_agreement.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "explanation_faithfulness.csv", index=False)
    pd.DataFrame(completeness).to_csv(OUT / "explanation_completeness.csv", index=False)
    manifest = {
        "frozen_cache_sha256": digest, "arms": arms, "seeds": list(SEEDS), "groups": list(GROUPS),
        "stability_scale": "class logit", "faithfulness_scale": "ensemble mean class probability",
        "encoder_replay": "same matmul precision and sorted inference batches as the trained checkpoints",
        "baseline": "withheld group", "comparison": "uniform among available groups",
        "clinical_utility_evaluated": False,
    }
    if requested is not None:
        manifest["arm_choice"] = "prespecified on the command line"
    write_json(OUT / "explanation_manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--arms", nargs="+", choices=EXPLAINABLE, default=None,
        help="Explain exactly these evaluated arms. By default: RxFormer, the encoder arm with the best validation "
             "ensemble macro-AP, and character LightGBM when validation selected it.",
    )
    args = parser.parse_args()
    run(args.device, args.arms)


if __name__ == "__main__":
    main()
