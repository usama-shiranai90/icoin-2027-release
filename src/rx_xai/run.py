"""
Prescribing study pipeline.

    python -m rx_xai.run                       # every stage
    python -m rx_xai.run --stages xai report   # selected stages (earlier results are read from the private cache)

Stages: cohort, eda, models, ablation, evaluate, subgroups, xai, thresholds, vignettes, prescriber, report.
Patient-level data and fitted models stay in outputs/research_private/<tag>; tables and figures in outputs/<tag>
contain aggregates only (tag from config.TAG, "rx_v2" by default). Set RX_EMBED=1 to add the pretrained-text-embedding
comparators (needs a local Ollama server).
"""
import argparse
import hashlib
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import baselines, cohort, concepts, dataset, deep, eda, embed, metrics, prescriber, subgroups, xai
from .config import LABEL_SOURCE, MIN_EVAL_EVENTS, OUT, PRIVATE, SEED, TABLES, TAG, ensure_dirs

warnings.filterwarnings("ignore")
SEEDS = [SEED + i for i in range(5)]
ABLATION_SEEDS = SEEDS[:3]
ARCH = dict(num_emb="linear")  # chosen on validation macro AUPRC among 4 candidates (table m0_architecture_selection)
BILSTM = dict(kind="bilstm")
DATA_PATH = PRIVATE / "data.pkl"
ABLATIONS = {"no complaint text": ("complaints",), "no medication history": ("history",),
             "no vitals or laboratory": ("vitals", "labs"), "no demographics": ("demographics",)}


def _save(obj, name):
    pd.to_pickle(obj, PRIVATE / f"{name}.pkl")


def _load(name):
    return pd.read_pickle(PRIVATE / f"{name}.pkl")


def _models_from_states(states, data):
    return [deep.build(data, st, **ARCH) for st in states]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def stage_cohort():
    cons, visits, lines, flow, completion = cohort.build()
    cohort.save(cons, visits, lines, flow, completion)
    flow.to_csv(TABLES / "e1_flow.csv", index=False)
    completion.to_csv(TABLES / "d1_completion_from_earlier_visits.csv", index=False)
    labels = by_rule = cohort.model_labels(cons)
    if os.getenv("RX_FIXED_LABELS"):      # reuse another run's class list (manifest path) for a like-for-like comparison
        labels = json.loads(Path(os.getenv("RX_FIXED_LABELS")).read_text(encoding="utf-8"))["labels"]
    lookup = embed.build(cons, lines) if os.getenv("RX_EMBED") == "1" else None
    data = dataset.build(cons, lines, labels, text_lookup=lookup)
    _save(data, "data")
    cx = pd.concat([data[k].concepts for k in ("train", "valid", "test")])
    concepts.coverage(cons.loc[cx.index], cx).to_csv(TABLES / "c1_concept_lexicon.csv", index=False)
    counts = cons.groupby("period")[cohort.LABELS_ALL].sum().T
    counts["modelled"] = counts.index.isin(labels)
    counts.rename_axis("class").to_csv(TABLES / "e0_class_selection.csv")
    mapping = lines.groupby(["drug_name", "basis", "drug_class"], dropna=False).size().reset_index().to_csv(index=False)
    src = Path(cohort.__file__).parent
    manifest = {"tag": TAG, "label_source": LABEL_SOURCE, "labels": labels, "labels_by_selection_rule": by_rule,
                "n_labels": len(labels),
                "label_hash": hashlib.sha256(json.dumps(labels).encode()).hexdigest()[:16],
                "mapping_hash": hashlib.sha256(mapping.encode()).hexdigest()[:16],
                "consultations": int(len(cons)), "label_unknown": int(cons["label_unknown"].sum()),
                "periods": cons["period"].value_counts().to_dict(),
                "source": {f.name: _sha(f) for f in sorted(src.glob("*.py"))},
                "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("consultations", len(cons), "labels", len(labels), "unknown-label consultations", int(cons["label_unknown"].sum()))


def stage_eda():
    cons, visits, lines, _ = cohort.load()
    eda.run(cons, visits, lines, _load("data").labels)


def stage_models():
    data = _load("data")
    preds, timing = {}, {}
    preds["Prevalence"] = baselines.prevalence(data)
    t = time.time()
    lr, _, C = baselines.logistic(data)
    preds["Logistic regression"], timing["Logistic regression"] = lr, time.time() - t
    t = time.time()
    preds["LightGBM"], _ = baselines.lightgbm(data)
    timing["LightGBM"] = time.time() - t
    t = time.time()
    best, trials = baselines.lightgbm_tuned(data)
    trials.to_csv(TABLES / "m0_lightgbm_tuning.csv", index=False)
    timing["LightGBM tuning (16 trials)"] = time.time() - t
    t = time.time()
    preds["LightGBM (tuned)"], gb_models = baselines.lightgbm(data, params=best)
    timing["LightGBM (tuned)"] = time.time() - t
    _save(gb_models, "lightgbm_models")
    t = time.time()
    preds["LightGBM (tuned, 5 seeds)"], _ = baselines.lightgbm(data, params=best, seeds=SEEDS)
    timing["LightGBM (tuned, 5 seeds)"] = time.time() - t
    t = time.time()
    preds["MLP"], _ = deep.train_mlp(data)
    timing["MLP"] = time.time() - t
    t = time.time()
    preds["Residual MLP"], search = deep.resmlp_search(data)
    search.to_csv(TABLES / "m0_resmlp_search.csv", index=False)
    timing["Residual MLP (8-configuration search)"] = time.time() - t
    t = time.time()
    preds["EBM (tabular + concepts)"], ebms = baselines.ebm(data)
    timing["EBM (tabular + concepts)"] = time.time() - t
    _save(ebms, "ebm_models")
    baselines.ebm_terms(ebms, data.labels).to_csv(TABLES / "x9_ebm_terms.csv", index=False)
    preds["LightGBM (tabular + concepts)"], _ = baselines.lightgbm(data, params=best, text="concepts")
    if data["train"].sent is not None:
        preds["Logistic regression (pretrained text embedding)"] = baselines.logistic(data, text="embedding")[0]
        preds["LightGBM (pretrained text embedding)"] = baselines.lightgbm(data, text="embedding")[0]
    _save(preds, "predictions")
    t = time.time()
    jobs = [(s, (), ARCH) for s in SEEDS] + [(s, (), BILSTM) for s in SEEDS]
    results = deep.train_jobs(DATA_PATH, jobs, workers=len(jobs), threads=2)
    timing["RxFormer + BiLSTM (10 runs, parallel)"] = time.time() - t
    histories = []
    for kind, arch, part in [("RxFormer", ARCH, results[:len(SEEDS)]), ("BiLSTM", BILSTM, results[len(SEEDS):])]:
        states = [r[0] for r in part]
        for r, s in zip(part, SEEDS):
            h = pd.DataFrame(r[1]).assign(seed=s, model=kind)
            histories.append(h)
            print(kind, "seed", s, "epochs", len(h), "best valid macro AUPRC", round(h["valid_macro_auprc"].max(), 4))
        _save(states, "rxformer_states" if kind == "RxFormer" else "bilstm_states")
        models = [deep.build(data, st, **arch) for st in states]
        preds[kind] = {k: deep.predict(models, data[k])[0] for k in ("valid", "test")}
        preds[f"{kind} (single seed)"] = {k: deep.predict(models[:1], data[k])[0] for k in ("valid", "test")}
    pd.concat(histories).to_csv(TABLES / "m0_training_history.csv", index=False)
    pd.Series(timing).rename("seconds").to_csv(TABLES / "m0_training_time.csv")
    _save(preds, "predictions")


def stage_ablation():
    data = _load("data")
    preds = {}
    jobs = [(s, groups, ARCH) for groups in ABLATIONS.values() for s in ABLATION_SEEDS]
    results = deep.train_jobs(DATA_PATH, jobs, workers=len(jobs), threads=2)
    _save([r[0] for r in results], "ablation_states")
    for i, (name, groups) in enumerate(ABLATIONS.items()):
        states = [r[0] for r in results[i * len(ABLATION_SEEDS):(i + 1) * len(ABLATION_SEEDS)]]
        models = _models_from_states(states, data)
        preds[name] = {k: deep.predict(models, data[k], withheld=groups, tab_groups=data.tab_groups)[0] for k in ("valid", "test")}
    _save(preds, "ablation_predictions")      # the full-model reference is added in stage_evaluate


MAIN = ["RxFormer", "RxFormer (single seed)", "BiLSTM", "BiLSTM (single seed)", "LightGBM (tuned, 5 seeds)",
        "LightGBM (tuned)", "LightGBM", "Residual MLP", "MLP", "EBM (tabular + concepts)", "LightGBM (tabular + concepts)",
        "Logistic regression"]


def stage_evaluate():
    data = _load("data")
    preds = _load("predictions")
    y, groups, labels = data["test"].y, data["test"].patient, data.labels
    thresholds = {name: metrics.best_thresholds(data["valid"].y, p["valid"]) for name, p in preds.items()}
    test = {name: p["test"] for name, p in preds.items()}
    overall, per_label = metrics.bootstrap(y, test, groups, labels, thresholds=thresholds)
    overall.to_csv(TABLES / "m1_overall.csv", index=False)
    per_label["imprecise_lt_100_events"] = per_label["positives"] < MIN_EVAL_EVENTS
    per_label.to_csv(TABLES / "m2_per_label.csv", index=False)
    rows = []
    pairs = [("RxFormer", r) for r in ["LightGBM (tuned, 5 seeds)", "BiLSTM", "LightGBM (tuned)", "LightGBM",
                                       "Residual MLP", "EBM (tabular + concepts)", "Logistic regression"]]
    pairs += [("RxFormer (single seed)", "BiLSTM (single seed)"), ("RxFormer (single seed)", "LightGBM (tuned)"),
              ("EBM (tabular + concepts)", "LightGBM (tabular + concepts)"),
              ("EBM (tabular + concepts)", "Logistic regression")]
    for a, b in pairs:
        for metric in ["macro_auroc", "macro_auprc"]:
            d, lo, hi, p_le0 = metrics.paired_difference(y, test[a], test[b], groups, metric)
            rows.append({"comparison": f"{a} - {b}", "metric": metric, "difference": d, "ci_low": lo, "ci_high": hi,
                         "bootstrap_p_le_0": p_le0})
    pd.DataFrame(rows).to_csv(TABLES / "m3_paired_differences.csv", index=False)
    ref = per_label[per_label["model"] == "RxFormer"].set_index("class")["auroc"]
    wins = []
    for m in [m for m in MAIN if m != "RxFormer" and m in test]:
        d = per_label[per_label["model"] == m].set_index("class")["auroc"] - ref
        wins.append({"model": m, "classes": int(d.notna().sum()), "better_than_rxformer": int((d > 0.005).sum()),
                     "within_0.005": int(d.abs().le(0.005).sum()), "worse_than_rxformer": int((d < -0.005).sum())})
    pd.DataFrame(wins).to_csv(TABLES / "m8_class_wins.csv", index=False)
    cal = pd.concat([metrics.calibration(y, test[m], labels).assign(model=m)
                     for m in ["RxFormer", "BiLSTM", "LightGBM (tuned)", "EBM (tabular + concepts)", "Logistic regression"]])
    cal.to_csv(TABLES / "m4_calibration.csv", index=False)

    g_scores = baselines.guideline(data, "test")
    from sklearn.metrics import roc_auc_score, average_precision_score
    rows = []
    for c in ["antihypertensive", "antidiabetic"]:
        k = labels.index(c)
        m = ~np.isnan(y[:, k])
        for name, score in [("Guideline reading", g_scores[f"{c}_reading_only"]), ("Guideline reading + earlier treatment", g_scores[c]),
                            ("LightGBM (tuned)", test["LightGBM (tuned)"][:, k]), ("RxFormer", test["RxFormer"][:, k])]:
            rows.append({"class": c, "model": name, "auroc": roc_auc_score(y[m, k], np.asarray(score)[m]),
                         "auprc": average_precision_score(y[m, k], np.asarray(score)[m])})
    pd.DataFrame(rows).to_csv(TABLES / "m5_guideline_comparison.csv", index=False)

    if (PRIVATE / "ablation_predictions.pkl").exists():     # sensitivity runs may skip the ablation stage
        ab = _load("ablation_predictions")
        if "full (3 seeds)" not in ab:
            full = _models_from_states(_load("rxformer_states")[:len(ABLATION_SEEDS)], data)
            ab["full (3 seeds)"] = {k: deep.predict(full, data[k])[0] for k in ("valid", "test")}
        abl = []
        full = metrics.per_label(y, ab["full (3 seeds)"]["test"], labels)
        for name, p in ab.items():
            pl = metrics.per_label(y, p["test"], labels)
            s = metrics.summary(y, p["test"])
            abl.append(pl.assign(model=name, macro_auroc=s["macro_auroc"], macro_auprc=s["macro_auprc"],
                                 d_auroc=pl["auroc"] - full["auroc"], d_auprc=pl["auprc"] - full["auprc"]))
        pd.concat(abl).to_csv(TABLES / "m6_ablation.csv", index=False)

    # Transfer to new prescribers: test consultations by doctors who never prescribed in the training period
    cons, *_ = cohort.load()
    seen = set(cons.loc[cons["period"] == "train", "doctor"])
    new = ~np.isin(data["test"].doctor, list(seen))
    rows = []
    for name in ["RxFormer", "BiLSTM", "LightGBM (tuned)", "EBM (tabular + concepts)", "Logistic regression"]:
        for tag, m in [("doctor seen in training", ~new), ("new doctor", new)]:
            s = metrics.summary(y[m], test[name][m])
            rows.append({"model": name, "subset": tag, "n": int(m.sum()), **s})
    pd.DataFrame(rows).to_csv(TABLES / "m7_new_prescribers.csv", index=False)


def stage_subgroups():
    data = _load("data")
    cons, *_ = cohort.load()
    preds = _load("predictions")
    subgroups.performance(data, cons, preds, ["RxFormer", "LightGBM (tuned)", "EBM (tabular + concepts)"]).to_csv(
        TABLES / "s1_subgroup_performance.csv", index=False)
    subgroups.criteria_by_factor(cons).to_csv(TABLES / "s2_criteria_by_factor.csv", index=False)


def stage_xai():
    data = _load("data")
    labels = data.labels
    models = _models_from_states(_load("rxformer_states"), data)
    test = data["test"]
    out = {}
    t = time.time()
    attr, delta = xai.integrated_gradients_parallel(DATA_PATH, _load("rxformer_states"), ARCH)
    out["ig"], out["ig_delta"] = attr, delta
    comp = {c: xai.completeness(attr, delta, k) for k, c in enumerate(labels)}
    pd.DataFrame(comp).T.to_csv(TABLES / "x1_ig_completeness.csv")
    feats, words, groups = xai.ig_tables(data, test, attr, labels)
    feats.to_csv(TABLES / "x1_ig_features.csv", index=False)
    words.to_csv(TABLES / "x1_ig_words.csv", index=False)
    groups.to_csv(TABLES / "x1_ig_groups.csv", index=False)
    print("IG", round(time.time() - t), "s")

    phi_logit, phi_prob, base, fullv = xai.group_shapley(models, test, data.tab_groups)
    out["shapley_logit"], out["shapley_prob"] = phi_logit, phi_prob
    rows = []
    for k, c in enumerate(labels):
        pos = test.y[:, k] == 1
        for gi, g in enumerate(xai.F.GROUPS):
            rows.append({"class": c, "group": g, "mean_abs_logit": float(np.abs(phi_logit[:, k, gi]).mean()),
                         "mean_abs_prob": float(np.abs(phi_prob[:, k, gi]).mean()),
                         "mean_prob_prescribed": float(phi_prob[pos, k, gi].mean()) if pos.any() else np.nan,
                         "mean_prob_not_prescribed": float(phi_prob[~pos, k, gi].mean())})
    pd.DataFrame(rows).to_csv(TABLES / "x2_group_shapley.csv", index=False)
    ig_g = xai.group_sums(data, attr)
    agree = [{"class": c, "group": g, "pearson_ig_vs_shapley": float(np.corrcoef(ig_g[:, gi, k], phi_logit[:, k, gi])[0, 1])}
             for k, c in enumerate(labels) for gi, g in enumerate(xai.F.GROUPS)]
    pd.DataFrame(agree).to_csv(TABLES / "x2_ig_shapley_agreement.csv", index=False)

    attn = xai.cross_attention(models, test)
    out["attention"] = attn
    xai.faithfulness(models, test, attr, attn, labels).to_csv(TABLES / "x3_faithfulness.csv", index=False)
    rc = {c: xai.randomisation_check(models[0], data, test, labels.index(c))
          for c in ["antihypertensive", "benzodiazepine", "acid_suppressant", "iron_folate"]}
    pd.DataFrame(rc).T.to_csv(TABLES / "x4_randomisation_check.csv")

    thr = metrics.best_thresholds(data["valid"].y, _load("predictions")["RxFormer"]["valid"])
    pd.Series(thr, index=labels).to_csv(TABLES / "x5_operating_thresholds.csv")
    out["thresholds"] = thr
    raw = test.raw
    bp_rows = np.where(raw["bp_sys"].notna() & raw["bp_dia"].notna())[0]
    grid = np.arange(100, 202, 2.0)
    ratio = (raw["bp_dia"] / raw["bp_sys"]).to_numpy()
    spec = (grid, [("bp_sys", lambda g, r: np.full(len(r), g)),
                   ("bp_dia", lambda g, r: g * (r["bp_dia"] / r["bp_sys"]).to_numpy())])
    ice_bp = xai.ice_curves(models, data, test, "antihypertensive", spec, rows=bp_rows)
    glu_rows = np.where(raw["blood_glucose_PBS"].notna())[0]
    ggrid = np.arange(80, 452, 6.0)
    ice_glu = xai.ice_curves(models, data, test, "antidiabetic",
                             (ggrid, [("blood_glucose_PBS", lambda g, r: np.full(len(r), g))]), rows=glu_rows)
    out.update(ice_bp=ice_bp, ice_bp_rows=bp_rows, ice_bp_grid=grid, ice_glu=ice_glu, ice_glu_rows=glu_rows, ice_glu_grid=ggrid)

    probes = {"sex swapped": xai.probe(models, data, test, xai.sex_swap(data)),
              "age +10 years": xai.probe(models, data, test, xai.age_shift(data, 10))}
    out["probes"] = probes
    rows = []
    rng = np.random.default_rng(SEED)
    uniq, inv = np.unique(test.patient, return_inverse=True)
    for name, dp in probes.items():
        for k, c in enumerate(labels):
            vals = dp[:, k]
            boots = []
            for _ in range(500):
                pick = rng.integers(0, len(uniq), len(uniq))
                w = np.bincount(pick, minlength=len(uniq))[inv]
                boots.append(np.average(vals, weights=w))
            male = test.raw["male"].to_numpy() == 1
            rows.append({"probe": name, "class": c, "mean_change_pp": 100 * vals.mean(), "ci_low_pp": 100 * np.percentile(boots, 2.5),
                         "ci_high_pp": 100 * np.percentile(boots, 97.5), "female_to_male_pp": 100 * vals[~male].mean(),
                         "male_to_female_pp": 100 * vals[male].mean()})
    pd.DataFrame(rows).to_csv(TABLES / "x6_counterfactual_probes.csv", index=False)

    gb = _load("lightgbm_models")
    shap_feats, shap_groups, shap_g = xai.tree_shap(gb, data.sparse_inputs("test"), data.sparse_names, data.tab_groups, labels)
    shap_feats.to_csv(TABLES / "x7_treeshap_features.csv", index=False)
    shap_groups.to_csv(TABLES / "x7_treeshap_groups.csv", index=False)
    tab_ig = feats[["class", "feature", "mean_abs"]]
    tab_shap = shap_feats[shap_feats["feature"].isin(data.tab_names)][["class", "feature", "mean_abs"]]
    xai.rank_agreement(tab_ig, tab_shap).to_csv(TABLES / "x7_rank_agreement.csv", index=False)
    out["treeshap_groups"] = shap_g
    _save(out, "xai")


def stage_thresholds():
    """Personal prescribing thresholds from the ICE curves: the reading at which each patient's predicted
    probability first reaches the operating threshold (validation-F1) or 0.5."""
    data, x = _load("data"), _load("xai")
    test, labels = data["test"], data.labels
    rows = []
    specs = [("antihypertensive", "ice_bp", "prior_antihypertensive", 140, "systolic BP (diastolic scaled with it)"),
             ("antidiabetic", "ice_glu", "prior_antidiabetic", 200, "post-prandial glucose")]
    for label, key, prior, guide, reading in specs:
        ice, idx, grid = x[key], x[f"{key}_rows"], x[f"{key}_grid"]
        raw = test.raw.iloc[idx]
        age, male, treated = raw["age_exact"].to_numpy(), raw["male"].to_numpy() == 1, raw[prior].to_numpy() == 1
        dm = ((raw["prior_antidiabetic"] == 1) | (raw["blood_glucose_PBS"] >= 200) | (raw["blood_glucose_FBS"] >= 126)).to_numpy()
        groups = {"all": np.ones(len(raw), bool), "untreated": ~treated, "treated earlier": treated,
                  "untreated, age < 40": ~treated & (age < 40), "untreated, age 40-59": ~treated & (age >= 40) & (age < 60),
                  "untreated, age >= 60": ~treated & (age >= 60), "untreated men": ~treated & male, "untreated women": ~treated & ~male}
        if label == "antihypertensive":
            groups.update({"untreated, diabetes-range glucose or antidiabetic": ~treated & dm,
                           "untreated, no diabetes indication": ~treated & ~dm})
        k = labels.index(label)
        for cut_name, cut in [("operating threshold", float(x["thresholds"][k])), ("probability 0.5", 0.5)]:
            first, mono = xai.crossing(grid, ice, cut)
            for g, m in groups.items():
                f = first[m]
                ok = ~np.isnan(f)
                rows.append({"class": label, "reading": reading, "cut": cut_name, "cut_value": cut, "subgroup": g, "n": int(m.sum()),
                             "crosses_within_grid_%": 100 * ok.mean() if m.any() else np.nan,
                             "median": np.nanmedian(f) if ok.any() else np.nan,
                             "q1": np.nanpercentile(f, 25) if ok.any() else np.nan,
                             "q3": np.nanpercentile(f, 75) if ok.any() else np.nan,
                             f"above_guideline_{guide}_%": 100 * np.mean(f[ok] > guide) if ok.any() else np.nan,
                             "monotone_%": 100 * mono[m].mean() if m.any() else np.nan,
                             "population_curve_crossing": float(xai.crossing(grid, ice[m].mean(0, keepdims=True), cut)[0][0]) if m.any() else np.nan})
    pd.DataFrame(rows).to_csv(TABLES / "x5_learned_thresholds.csv", index=False)


def stage_vignettes():
    from . import vignettes
    data = _load("data")
    print(vignettes.run(_models_from_states(_load("rxformer_states"), data), data).round(2).T)


def stage_prescriber():
    cons, *_ = cohort.load()
    data = _load("data")
    mm, effects = prescriber.mixed_models(cons, data.labels)
    mm.to_csv(TABLES / "p1_mixed_models.csv", index=False)
    effects.to_csv(TABLES / "p1_doctor_effects.csv", index=False)
    prescriber.identity_value(data, cons, data.labels).to_csv(TABLES / "p2_identity_value.csv", index=False)


def stage_report():
    from . import report
    report.build()


STAGES = {"cohort": stage_cohort, "eda": stage_eda, "models": stage_models, "ablation": stage_ablation,
          "evaluate": stage_evaluate, "subgroups": stage_subgroups, "xai": stage_xai, "thresholds": stage_thresholds, "vignettes": stage_vignettes,
          "prescriber": stage_prescriber,
          "report": stage_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    args = parser.parse_args()
    ensure_dirs()
    for name in args.stages:
        t = time.time()
        print(f"== {name}", flush=True)
        STAGES[name]()
        print(f"   {name} finished in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
