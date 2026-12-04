"""Fit paired PHC-only baseline models on the frozen follow-up split."""

import argparse
from dataclasses import replace
import json
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import deep, metrics
from .phc_followup_data import OUT, PERIODS, PRIVATE, sha256, write_json

SEEDS = (2026, 2027, 2028, 2029, 2030)
ARMS = ("prevalence", "structured_logistic", "char_logistic", "char_lightgbm", "rxformer", "rxformer_no_text", "bilstm")
NEURAL = {"rxformer", "rxformer_no_text", "bilstm"}
NEURAL_TRAIN = {"epochs": 28, "patience": 5, "batch": 256, "lr": 0.001}
LOGISTIC_GRID = (0.03, 0.1, 0.3, 1.0)


def frozen():
    manifest = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    path = PRIVATE / "frozen.pkl"
    digest = sha256(path)
    if digest != manifest["frozen_cache_sha256"]:
        raise ValueError("Frozen dataset does not match its manifest.")
    return pd.read_pickle(path), digest


def char_features(notes):
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, dtype=np.float32,
    )
    vectorizer.fit(notes["train"])
    return {split: vectorizer.transform(notes[split]) for split in PERIODS}, vectorizer


def logistic(data, inputs):
    result = {split: np.empty_like(data[split].y) for split in ("valid", "test")}
    options, models = [], []
    for index in range(len(data.labels)):
        train = data["train"].y[:, index]
        valid = data["valid"].y[:, index]
        tr = np.isfinite(train)
        va = np.isfinite(valid)
        best, choice, model = -np.inf, None, None
        for c in LOGISTIC_GRID:
            candidate = LogisticRegression(C=c, solver="liblinear", random_state=SEEDS[0], max_iter=2000)
            candidate.fit(inputs["train"][tr], train[tr])
            score = metrics.average_precision_score(valid[va], candidate.predict_proba(inputs["valid"][va])[:, 1])
            if score > best:
                best, choice, model = score, c, candidate
        options.append(choice)
        models.append(model)
        for split in result:
            result[split][:, index] = model.predict_proba(inputs[split])[:, 1]
    return result, options, models


def save_run(arm, seed, predictions, digest, details):
    folder = PRIVATE / "runs" / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{seed}.npz"
    temp = path.with_suffix(".pending.npz")
    np.savez_compressed(temp, **predictions)
    temp.replace(path)
    write_json(path.with_suffix(".json"), {
        "arm": arm, "seed": seed, "frozen_cache_sha256": digest,
        "prediction_sha256": sha256(path), **details,
    })


def cached_run(arm, seed, digest):
    path = PRIVATE / "runs" / arm / f"{seed}.npz"
    meta = path.with_suffix(".json")
    if not path.exists() or not meta.exists():
        return None
    details = json.loads(meta.read_text(encoding="utf-8"))
    if details["frozen_cache_sha256"] != digest or details["prediction_sha256"] != sha256(path):
        raise ValueError(f"Incompatible existing result for {arm} seed {seed}.")
    return details


def run(arms, device, threads):
    import torch

    torch.set_num_threads(threads)
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but is unavailable.")
        torch.set_float32_matmul_precision("high")
    source, digest = frozen()
    data = source["data"]
    if any(arm.startswith("char") for arm in arms):
        char, vectorizer = char_features(source["unicode_notes"])
        pd.to_pickle(vectorizer, PRIVATE / "char_vectorizer.pkl")
    for arm in arms:
        pending = [seed for seed in SEEDS if cached_run(arm, seed, digest) is None]
        if not pending:
            print(f"{arm}: five verified results already present", flush=True)
            continue
        folder = PRIVATE / "runs" / arm
        folder.mkdir(parents=True, exist_ok=True)
        if arm == "prevalence" or arm.endswith("logistic"):
            start = perf_counter()
            if arm == "prevalence":
                rate = np.nanmean(data["train"].y, axis=0)
                predictions = {split: np.broadcast_to(rate, data[split].y.shape) for split in ("valid", "test")}
                options = None
            else:
                tabular = {split: sparse.csr_matrix(data[split].dense.to_numpy(dtype=np.float32)) for split in PERIODS}
                inputs = tabular if arm == "structured_logistic" else {
                    split: sparse.hstack([tabular[split], char[split]], format="csr") for split in PERIODS
                }
                predictions, options, models = logistic(data, inputs)
                pd.to_pickle(models, folder / "models.pkl")
            for seed in pending:
                save_run(arm, seed, predictions, digest, {
                    "seconds": round(perf_counter() - start, 3), "deterministic_reference_shared_across_seeds": True,
                    "C_by_class": options,
                })
            score = metrics.summary(data["valid"].y, predictions["valid"])["macro_auprc"]
            print(f"{arm}: validation macro-AP {score:.4f}", flush=True)
            continue
        for seed in pending:
            start = perf_counter()
            if arm == "char_lightgbm":
                from . import baselines

                char_data = replace(data, splits={split: replace(data[split], tfidf=char[split]) for split in PERIODS})
                params = {"n_estimators": 450, "n_jobs": threads}
                predictions, models = baselines.lightgbm(char_data, seed=seed, params=params)
                pd.to_pickle(models, folder / f"{seed}.pkl")
                details = {"parameters": params}
            else:
                kind = "bilstm" if arm == "bilstm" else "rxformer"
                withheld = ("complaints",) if arm == "rxformer_no_text" else ()
                # Zero the token-presence channel for the screening-only sensitivity arm.
                fit_data = data if not withheld else replace(data, splits={
                    split: replace(data[split], text=np.zeros_like(data[split].text)) for split in PERIODS
                })
                model, history = deep.train(fit_data, seed=seed, device=device, kind=kind, **NEURAL_TRAIN)
                predictions = {split: deep.predict([model], fit_data[split])[0] for split in ("valid", "test")}
                torch.save(model.state_dict(), folder / f"{seed}.pt")
                details = {"parameters": NEURAL_TRAIN, "history": history, "device": device}
            save_run(arm, seed, predictions, digest, {"seconds": round(perf_counter() - start, 3), **details})
            score = metrics.summary(data["valid"].y, predictions["valid"])["macro_auprc"]
            print(f"{arm} seed {seed}: validation macro-AP {score:.4f}, {perf_counter() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.arms, args.device, args.threads)


if __name__ == "__main__":
    main()
