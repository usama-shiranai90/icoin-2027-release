"""Medication-label confidence for release v1: exact-formulation sensitivity and visit documentation status.

Release v1 assigns an ATC study class to 93.07% of named lines. That figure is class coverage: a class can rest on a
product matched by brand only, or by brand and form, whose recorded strength was never matched to a source product.
This analysis grades each line's evidence, rebuilds the evaluation labels with only exact-formulation evidence, and
separates visits whose prescription documents no medication line from visits whose prescription record is empty.

The saved v1 predictions are rescored under each labelling; nothing is refitted. From the repository root, with the
Windows base environment that reads the private v1 caches:

    PYTHONPATH=src python -m rx_xai.phc_label_confidence
"""
import argparse
import hashlib
import json
import re
from datetime import date

import numpy as np
import pandas as pd

from . import metrics
from .cohort import label_matrix
from .config import ROOT
from .hearts_audit import PROTOCOL_AGENTS, earlier_context, moiety, prescription_map

PRIVATE_ROOT = ROOT / "outputs" / "research_private"
PRIVATE = PRIVATE_ROOT / "phc_medication_normalization" / "v1"
MODEL_DATA = ROOT / "outputs" / "phc_followup" / "medication_normalization" / "v1" / "model_data"
OUT = ROOT / "outputs" / "phc_followup" / "medication_normalization" / "v1" / "label_confidence"
INVENTORY = ROOT / "outputs" / "phc_followup" / "medication_identity" / "pharmacist_queue.csv"
EVIDENCE = ROOT / "outputs" / "phc_followup" / "medication_normalization" / "source_evidence.json"
SOURCE_SNAPSHOT = PRIVATE_ROOT / "medication_safety" / "source_snapshot.pkl"
HEARTS_STATES = PRIVATE_ROOT / "hearts_audit" / "consultation_states.csv"
ARMS = ("prevalence", "structured_logistic", "char_logistic", "char_lightgbm", "rxformer", "rxformer_no_text",
        "bilstm", "hf_frozen", "hf_lora_r8")
SEEDS = (2026, 2027, 2028, 2029, 2030)
CONTRASTS = (("char_lightgbm", "rxformer"), ("char_lightgbm", "char_logistic"), ("hf_lora_r8", "hf_frozen"),
             ("hf_lora_r8", "rxformer"), ("rxformer", "rxformer_no_text"), ("hf_frozen", "char_logistic"))
TIERS = ("exact_formulation", "brand_form_class_corroborated", "brand_form", "brand_only")
NON_EXACT = TIERS[1:]
HEARTS_INDICATORS = ("HA1", "HA1_D", "HA2", "HA2_R", "HA3", "HA4", "HA4b", "HA5", "HA6", "HA7", "HA7_P")
MEDICATION_TEXT = re.compile(r"\b(?:tab|tablet|cap|capsule|syp|syrup|inj|injection|susp|cream|ointment)\b\.?\s*[a-z]"
                             r"|\b\d+(?:\.\d+)?\s*(?:mg|mcg|ml)\b|\b[01]\s*\+\s*[01]\s*\+\s*[01]\b")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# ------------------------------------------------------------------------------------------------ line evidence
def line_tiers(lines, inventory, evidence):
    """Evidence tier of each medication line.

    exact_formulation: brand, form and recorded strength matched a source product (inventory exact_product) or the
    v1 source evidence applied an exact identity. brand_form / brand_only: the class is inherited from a product
    matched by brand and form, or by brand alone. brand_form_class_corroborated: v1 source evidence corroborated the
    class of a brand-and-form match without an exact formulation (for example a blank recorded strength)."""
    match = lines["review_key"].map(inventory.set_index("review_key")["proposal_match_level"]).fillna("")
    decision = lines["review_key"].map({e["review_key"]: e["decision"] for e in evidence}).fillna("")
    named = lines["drug_name"].fillna("").str.strip().ne("")
    classified = lines["basis"].eq("atc")
    tier = pd.Series("unresolved", index=lines.index, dtype=object)
    tier[~named] = "unnamed"
    tier[classified & match.eq("brand_only")] = "brand_only"
    tier[classified & match.eq("brand_form")] = "brand_form"
    tier[classified & decision.eq("corroborate_existing_class")] = "brand_form_class_corroborated"
    tier[classified & (match.eq("exact_product") | decision.eq("apply_exact_identity"))] = "exact_formulation"
    leftover = classified & ~tier.isin(TIERS)
    if leftover.any():
        raise ValueError(f"{int(leftover.sum())} classified lines have no evidence tier.")
    return tier


def coverage(lines):
    named = lines[lines["tier"].ne("unnamed")]
    rows = [{"scope": "all named lines", "study_class": "all", "named_lines": len(named),
             **{tier: int(named["tier"].eq(tier).sum()) for tier in (*TIERS, "unresolved")}}]
    for study_class, group in named[named["tier"].isin(TIERS)].groupby("drug_class"):
        rows.append({"scope": "classified lines by study class", "study_class": study_class,
                     "named_lines": len(group), **{tier: int(group["tier"].eq(tier).sum()) for tier in TIERS},
                     "unresolved": 0})
    table = pd.DataFrame(rows)
    table["atc_class_coverage_pct"] = 100 * table[list(TIERS)].sum(axis=1) / table["named_lines"]
    table["exact_formulation_pct"] = 100 * table["exact_formulation"] / table["named_lines"]
    return table


# ------------------------------------------------------------------------------------------------ visit documentation
def documentation(cons, prescriptions, advice):
    """Documentation status of each consultation's linked prescription.

    medication_lines: at least one medication line. documented_without_medication: no medication line, but the
    prescription records advice, tests or a referral, so it was completed without an order.
    medication_in_advice_text: no medication line, but the advice names a dose form, strength or schedule
    ("tab.", "150mg", "1+0+1"), so an order was written outside the medication fields. empty_prescription: no
    medication line and nothing else documented, so a missing medication record cannot be ruled out. The last two
    are missing medication data; their all-negative labels are not evidence that nothing was prescribed."""
    extra = cons["prescription_id"].map(prescriptions.set_index("prescription_id")["extra_advice"]).fillna("")
    text = (advice["advice_en"].fillna("") + " " + advice["advice_bn"].fillna("")).str.lower()
    advice_text = text.groupby(advice["prescription_id"]).agg(" ".join)
    joined = cons["prescription_id"].map(advice_text).fillna("") + " " + extra.str.lower()
    documented = (cons["n_advice"].fillna(0).gt(0) | cons["advice"].fillna("").str.strip().ne("")
                  | extra.str.strip().ne("") | cons["n_tests"].fillna(0).gt(0)
                  | cons["tests"].fillna("").str.strip().ne("") | cons["referred"].eq(1)
                  | cons["ref_hospital_id"].fillna(0).gt(0))
    status = pd.Series("medication_lines", index=cons.index, dtype=object)
    zero = cons["n_drugs"].eq(0)
    medication_text = zero & joined.str.contains(MEDICATION_TEXT)
    status[zero & documented] = "documented_without_medication"
    status[medication_text] = "medication_in_advice_text"
    status[zero & ~documented] = "empty_prescription"
    return status, medication_text


MISSING_MEDICATION = ("medication_in_advice_text", "empty_prescription")


# ------------------------------------------------------------------------------------------------ labels
def class_flags(cons, lines, labels, tiers):
    """Consultation-by-class flags from the linked lines whose tier is in ``tiers``."""
    use = lines[lines["tier"].isin(tiers) & lines["checkup_id"].notna()]
    flags = pd.crosstab(use["checkup_id"], use["drug_class"]).gt(0)
    return flags.reindex(index=cons.index, columns=list(labels), fill_value=False).to_numpy(dtype=float, copy=True)


def labellings(cons, lines, labels, status):
    """v1 labels and three sensitivity labellings for the same consultations.

    exact: positives need an exact-formulation line; a visit with any brand-only or brand-and-form line is treated
    like a visit with an unresolved line (its negatives become unknown). documented: visits with missing medication
    data (an empty prescription record, or an order only in the advice text) become unknown. exact_and_documented:
    both."""
    v1 = label_matrix(cons, labels)
    every = class_flags(cons, lines, labels, TIERS)
    if not np.array_equal(every, cons[list(labels)].to_numpy(dtype=float)):
        raise ValueError("Line-level class flags do not reproduce the cohort labels.")
    exact = class_flags(cons, lines, labels, TIERS[:1])
    non_exact = lines[lines["tier"].isin(NON_EXACT)].groupby("checkup_id").size().reindex(cons.index, fill_value=0)
    unknown = cons["label_unknown"].to_numpy(bool) | non_exact.gt(0).to_numpy()
    exact[unknown[:, None] & (exact == 0)] = np.nan
    empty = status.isin(MISSING_MEDICATION).to_numpy()
    documented = v1.copy()
    documented[empty] = np.nan
    both = exact.copy()
    both[empty] = np.nan
    return {"v1": v1, "exact": exact, "documented": documented, "exact_and_documented": both}


# ------------------------------------------------------------------------------------------------ evaluation
def predictions(data):
    out = {}
    for arm in ARMS:
        stack = []
        for seed in SEEDS:
            with np.load(PRIVATE / "runs" / arm / f"{seed}.npz") as bundle:
                stack.append(bundle["test"])
        out[arm] = np.mean(stack, axis=0)
        if out[arm].shape != data["test"].y.shape:
            raise ValueError(f"Prediction shape differs for {arm}")
    return out


def evaluate(test, label_sets, forecasts, labels, bootstrap):
    rows, per_class, paired = [], [], []
    for name, y in label_sets.items():
        for arm, p in forecasts.items():
            stats = metrics.summary(y, p)
            rows.append({"labelling": name, "arm": arm, "known_cells": int(np.isfinite(y).sum()),
                         "positive_cells": int(np.nansum(y)), **{k: stats[k] for k in
                                                                  ("macro_auprc", "macro_auroc", "brier")}})
            if arm in ("char_lightgbm", "rxformer", "hf_lora_r8"):
                for row in metrics.per_label(y, p, labels).to_dict("records"):
                    per_class.append({"labelling": name, "arm": arm, **row})
        for challenger, reference in CONTRASTS:
            for metric in ("macro_auprc", "macro_auroc"):
                delta, low, high, _ = metrics.paired_difference(y, forecasts[challenger], forecasts[reference],
                                                                test.patient, metric=metric, n_boot=bootstrap)
                paired.append({"labelling": name, "metric": metric, "arm": challenger, "reference": reference,
                               "difference": delta, "low": low, "high": high})
    return pd.DataFrame(rows), pd.DataFrame(per_class), pd.DataFrame(paired)


# ------------------------------------------------------------------------------------------------ HEARTS
def hearts_sensitivity(lines, cons):
    """HEARTS indicators with every brand-only or brand-and-form line treated as unresolved, as in the exact
    labelling: a visit with such a line (or, for HA7, whose previous visit has one) leaves the assessable set.
    A non-exact line could hide an antihypertensive as well as carry one, so departures are removed too."""
    states = pd.read_csv(HEARTS_STATES, index_col="checkup_id")
    if not states.index.equals(cons.index):
        raise ValueError("HEARTS consultation states do not match the v1 cohort.")
    pending = lines[lines["tier"].isin(NON_EXACT) & lines["checkup_id"].notna()]
    non_exact = set(pending["checkup_id"].astype(int))
    affected = pd.Series(states.index.isin(non_exact), index=states.index)
    previous = earlier_context(cons)["previous_id"]
    follow_up = affected | previous.map(lambda v: pd.notna(v) and int(v) in non_exact).astype(bool)
    rows = []
    for indicator in HEARTS_INDICATORS:
        column = states[indicator]
        hit = follow_up if indicator.startswith("HA7") else affected
        for period in ("all", "2017-2025"):
            mask = pd.Series(True, index=states.index) if period == "all" else states["period"].eq("test")
            assessable = column.str.match(r"(concordant|departure)") & mask
            concordant = column.str.startswith("concordant") & mask
            kept = assessable & ~hit
            rows.append({"indicator": indicator, "period": period, "assessable": int(assessable.sum()),
                         "concordant": int(concordant.sum()),
                         "concordant_pct": 100 * concordant.sum() / assessable.sum() if assessable.sum() else np.nan,
                         "assessable_with_non_exact_line": int((assessable & hit).sum()),
                         "exact_only_assessable": int(kept.sum()), "exact_only_concordant": int((concordant & kept).sum()),
                         "exact_only_pct": 100 * (concordant & kept).sum() / kept.sum() if kept.sum() else np.nan})
    return pd.DataFrame(rows), affected, states


def priority_queue(lines, inventory, cons, hearts_affected_visits):
    """Variants whose class rests on brand-only or brand-and-form evidence, HEARTS rule drugs and combinations first."""
    pending = lines[lines["tier"].isin(NON_EXACT)]
    test_ids = set(cons.index[cons["period"].eq("test")])
    info = inventory.set_index("review_key")
    rows = []
    for key, group in pending.groupby("review_key"):
        record = info.loc[key]
        ingredients = [part.strip().lower() for part in re.split(r"[;+]", record["proposed_ingredients"]) if part.strip()]
        moieties = {moiety(name) for name in ingredients}
        classes = sorted(set(group["drug_class"]))
        protocol = bool(moieties & PROTOCOL_AGENTS)
        acei_arb = str(record["proposed_atc"]).startswith("C09")
        blood_pressure = bool({"antihypertensive", "propranolol"} & set(classes))
        visits = set(group["checkup_id"].dropna().astype(int))
        rows.append({
            "review_key": key, "brand": record["brand"], "dosage_form": record["dosage_form"],
            "recorded_strength": record["recorded_strength"], "evidence_tier": group["tier"].iloc[0],
            "study_classes": "; ".join(classes), "proposed_ingredients": record["proposed_ingredients"],
            "proposed_atc": record["proposed_atc"], "components": max(len(ingredients), 1),
            "combination": len(ingredients) > 1, "hearts_protocol_agent": protocol, "hearts_acei_or_arb": acei_arb,
            "hearts_blood_pressure_class": blood_pressure, "lines": len(group), "consultations": len(visits),
            "evaluation_consultations": len(visits & test_ids),
            "hearts_assessable_visits": len(visits & hearts_affected_visits),
        })
    table = pd.DataFrame(rows)
    table["hearts_rule_drug"] = table[["hearts_protocol_agent", "hearts_acei_or_arb", "hearts_blood_pressure_class"]].any(axis=1)
    table["priority_group"] = np.select([table["hearts_rule_drug"], table["combination"]],
                                        ["1 HEARTS rule drug", "2 combination product"], "3 other")
    table = table.sort_values(["priority_group", "lines", "review_key"], ascending=[True, False, True])
    table.insert(0, "priority_rank", range(1, len(table) + 1))
    table["cumulative_lines"] = table["lines"].cumsum()
    return table


# ------------------------------------------------------------------------------------------------ entry point
def run(bootstrap=1000):
    cohort = pd.read_pickle(PRIVATE / "cohort.pkl")
    cons, lines = cohort["consultations"], cohort["lines"].copy()
    snapshot = pd.read_pickle(SOURCE_SNAPSHOT)
    inventory = pd.read_csv(INVENTORY, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    lines["tier"] = line_tiers(lines, inventory, evidence)
    lines["checkup_id"] = lines["prescription_id"].map(prescription_map(cons, snapshot["prescriptions"])).astype("Int64")
    frozen = pd.read_pickle(PRIVATE / "frozen.pkl")["data"]
    labels = list(frozen.labels)
    status, medication_text = documentation(cons, snapshot["prescriptions"], snapshot["advice"])
    sets = labellings(cons, lines, labels, status)
    test_index = frozen["test"].index
    rows = cons.index.get_indexer(test_index)
    test_sets = {name: y[rows] for name, y in sets.items()}
    if not np.array_equal(np.nan_to_num(test_sets["v1"], nan=-1), np.nan_to_num(frozen["test"].y, nan=-1)):
        raise ValueError("Rebuilt v1 labels differ from the frozen evaluation labels.")

    coverage_table = coverage(lines)
    split_of = pd.Series("not modelled", index=cons.index, dtype=object)
    for split in ("train", "valid", "test"):
        split_of[frozen[split].index] = split
    docs = (pd.DataFrame({"split": split_of, "status": status}).groupby(["split", "status"]).size()
            .rename("consultations").reset_index())
    docs["missing_medication_data"] = docs["status"].isin(MISSING_MEDICATION)
    cells = []
    for name, y in sets.items():
        for split in ("train", "valid", "test"):
            part = y[cons.index.get_indexer(frozen[split].index)]
            cells.append({"labelling": name, "split": split, "known_cells": int(np.isfinite(part).sum()),
                          "positive_cells": int(np.nansum(part)), "consultations": len(part),
                          "consultations_with_any_known_cell": int(np.isfinite(part).any(axis=1).sum())})
    forecasts = predictions(frozen)
    models, per_class, paired = evaluate(frozen["test"], test_sets, forecasts, labels, bootstrap)
    published = pd.read_csv(MODEL_DATA / "ensemble_metrics.csv")
    published = published[published["split"].eq("test")].set_index("arm")["macro_auprc"]
    replay = models[models["labelling"].eq("v1")].set_index("arm")["macro_auprc"]
    if not np.allclose(replay.loc[published.index.intersection(replay.index)],
                       published.loc[published.index.intersection(replay.index)], atol=1e-9):
        raise ValueError("Rescored v1 macro-AP differs from the published evaluation.")
    hearts, affected, states = hearts_sensitivity(lines, cons)
    assessable_any = states[list(HEARTS_INDICATORS)].apply(lambda c: c.str.match(r"(concordant|departure)")).any(axis=1)
    queue = priority_queue(lines, inventory, cons, set(states.index[assessable_any & affected]))

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {"line_evidence_coverage.csv": coverage_table, "documentation_status.csv": docs,
               "label_cells.csv": pd.DataFrame(cells), "model_sensitivity.csv": models,
               "per_class_sensitivity.csv": per_class, "paired_contrasts.csv": paired,
               "hearts_exact_formulation.csv": hearts, "exact_formulation_priority_queue.csv": queue}
    for name, table in outputs.items():
        table.to_csv(OUT / name, index=False, float_format="%.6g")
    inputs = [PRIVATE / "cohort.pkl", PRIVATE / "frozen.pkl", SOURCE_SNAPSHOT, INVENTORY, EVIDENCE, HEARTS_STATES,
              MODEL_DATA / "ensemble_metrics.csv"]
    manifest = {
        "run_date": date.today().isoformat(),
        "inputs_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in inputs},
        "checks": {"line_flags_reproduce_cohort_labels": True, "rebuilt_v1_labels_equal_frozen_test_labels": True,
                   "rescored_v1_macro_ap_equals_published": True},
        "tiers": list(TIERS), "exact_formulation_rule": "inventory exact_product or v1 apply_exact_identity",
        "bootstrap_patient_draws": bootstrap, "seeds": list(SEEDS), "refitted": False,
        "clinical_reference_used": False,
        "outputs_sha256": {name: sha256(OUT / name) for name in outputs},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    outputs = run(args.bootstrap)
    print(outputs["line_evidence_coverage.csv"].head(1).to_string(index=False))
    print(outputs["documentation_status.csv"].to_string(index=False))
    print(outputs["label_cells.csv"].to_string(index=False))
    models = outputs["model_sensitivity.csv"]
    print(models.pivot(index="arm", columns="labelling", values="macro_auprc").round(4).to_string())
    print(outputs["hearts_exact_formulation.csv"].to_string(index=False))


if __name__ == "__main__":
    main()
