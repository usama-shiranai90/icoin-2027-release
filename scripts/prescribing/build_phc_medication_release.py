"""Build a versioned PHC medication label snapshot and a source lookup queue offline."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rx_xai.cohort import LABELS_ALL, _history, label_matrix
from rx_xai.config import UNRESOLVED_BASES
from rx_xai.drug_identity import study_class
from rx_xai.drugs import CLASSES

PRIVATE = ROOT / "outputs" / "research_private"
FOLLOWUP = ROOT / "outputs" / "phc_followup"
REPORT = FOLLOWUP / "medication_normalization"
COHORT = PRIVATE / "rx_v2_atc" / "cohort.pkl"
ANNOTATED = PRIVATE / "coding_audit" / "annotated_drug_lines.pkl"
SOURCE = PRIVATE / "medication_safety" / "source_snapshot.pkl"
INVENTORY = FOLLOWUP / "medication_identity" / "pharmacist_queue.csv"
RXNORM = ROOT / "outputs" / "drug_identity" / "ingredient_rxnorm_atc.csv"
EXACT = "apply_exact_identity"
CORROBORATE = "corroborate_existing_class"
CANDIDATE = "candidate_only"
HOLD = "hold_conflicting_identity"
PRODUCT = ["brand", "dosage_form", "recorded_strength"]
LABEL_FIELDS = [*CLASSES, "n_drugs", "n_unresolved"]
HISTORY_FIELDS = [*[f"prior_{label}" for label in LABELS_ALL], "prior_consultations",
                  "days_since_prior_consultation", "history_excluded_late"]


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_index(frame, column):
    indexed = frame.set_index(column)
    if not indexed.index.is_unique:
        raise ValueError(f"Duplicate keys in {column}")
    return indexed


def validate_evidence(records, inventory, rxnorm):
    evidence = unique_index(pd.DataFrame(records).fillna(""), "review_key")
    terms = rxnorm.loc[rxnorm["match"].eq("exact") & rxnorm["kind"].eq("ingredient")]
    known_terms = set(zip(terms["ingredient"], terms["rxcui"])) | set(zip(terms["rxnorm_name"], terms["rxcui"]))
    for key, row in evidence.iterrows():
        if key not in inventory.index or any(row[field] != inventory.at[key, field] for field in PRODUCT):
            raise ValueError(f"Product tuple differs from the observed inventory for {key}")
        if not row["evidence"] or not row["source_urls"] or any(
            urlparse(url).scheme != "https" or not urlparse(url).hostname for url in row["source_urls"]
        ):
            raise ValueError(f"Source evidence is missing or invalid for {key}")
        decision = row["decision"]
        baseline_class = inventory.at[key, "proposed_study_class"]
        if decision in {CANDIDATE, HOLD}:
            if decision == HOLD and not baseline_class:
                raise ValueError(f"Only an existing mapping can be held for conflict: {key}")
            continue
        if decision not in {EXACT, CORROBORATE}:
            raise ValueError(f"Invalid decision {decision!r} for {key}")
        atc = row["atc"]
        parsed = urlparse(row["atc_url"])
        if (
            not re.fullmatch(r"[A-Z]\d{2}[A-Z][A-Z0-9]{0,3}", atc)
            or parsed.scheme != "https" or parsed.hostname != "atcddd.fhi.no"
            or parsed.path != "/atc_ddd_index/" or parse_qs(parsed.query).get("code") != [atc]
            or any(not row[field] for field in ["source_product", "ingredients", "source_strengths", "route", "rxcuis"])
        ):
            raise ValueError(f"Incomplete product evidence or ATC reference for {key}")
        components = [component.strip() for component in row["ingredients"].split(";")]
        codes = dict(part.split("=", 1) for part in row["rxcuis"].split(";"))
        if len(components) != len(codes) or set(components) != set(codes) or not set(codes.items()) <= known_terms:
            raise ValueError(f"RxNorm component coverage or exact reference is incomplete for {key}")
        if decision == EXACT and (not all(row[field] for field in PRODUCT) or len(atc) != 7 or baseline_class):
            raise ValueError(f"A new exact mapping requires recorded form and strength, ATC level 5 and a class gap: {key}")
        if decision == CORROBORATE and (not baseline_class or baseline_class != study_class(atc)):
            raise ValueError(f"Corroboration must preserve the existing study class for {key}")
    return evidence


def revise_lines(lines, annotated, inventory, evidence):
    aligned = unique_index(annotated, "line_id").reindex(lines["line_id"])
    if not lines["line_id"].is_unique or len(aligned) != len(annotated) or aligned["review_key"].isna().any():
        raise ValueError("The source medication lines and cohort do not align uniquely")
    if not lines["prescription_id"].reset_index(drop=True).equals(aligned["prescription_id"].reset_index(drop=True)):
        raise ValueError("Prescription linkage changed between the source and archived cohort")
    revised = lines.assign(review_key=aligned["review_key"].to_numpy())
    named = revised["review_key"].isin(inventory.index)
    observed = revised.loc[named, "review_key"].value_counts().reindex(inventory.index, fill_value=0)
    if not observed.eq(inventory["lines"]).all() or not named.equals(~aligned.set_axis(lines.index)["missing_name"]):
        raise ValueError("Named-line denominator differs from the source inventory")
    baseline_classes = revised["review_key"].map(inventory["proposed_study_class"]).fillna("")
    baseline_mapped = revised["basis"].eq("atc")
    if not baseline_mapped.equals(baseline_classes.ne("")) or not revised.loc[baseline_mapped, "drug_class"].eq(
        baseline_classes[baseline_mapped]
    ).all():
        raise ValueError("Archived line labels differ from the product inventory")

    additions = evidence[evidence["decision"].eq(EXACT)]
    supported = evidence[evidence["decision"].isin({EXACT, CORROBORATE})]
    applied_keys = revised["review_key"].isin(additions.index)
    held_keys = revised["review_key"].isin(evidence[evidence["decision"].eq(HOLD)].index)
    if not revised.loc[applied_keys, "basis"].isin(UNRESOLVED_BASES).all():
        raise ValueError("The mapping would overwrite a supported medication class")
    revised.loc[applied_keys, "drug_class"] = revised.loc[applied_keys, "review_key"].map(additions["atc"].map(study_class))
    revised.loc[applied_keys, "basis"] = "atc"
    revised.loc[held_keys, "drug_class"] = "other"
    revised.loc[held_keys, "basis"] = "unverified"
    revised["normalized_atc"] = revised["review_key"].map(supported["atc"]).fillna(
        revised["review_key"].map(inventory["proposed_atc"])
    ).fillna("")
    revised["normalization_decision"] = revised["review_key"].map(supported["decision"]).fillna("")
    revised.loc[held_keys, "normalized_atc"] = ""
    revised.loc[held_keys, "normalization_decision"] = HOLD
    return revised, named


def consultation_links(consultations, prescriptions):
    source = prescriptions[["prescription_id", "source_patient_id", "source_checkup_date"]].dropna().copy()
    source["day"] = pd.to_datetime(source.pop("source_checkup_date")).dt.normalize()
    source = source.rename(columns={"source_patient_id": "patient_id"})
    keys = consultations[["patient_id", "day"]].reset_index()
    links = source.merge(keys, on=["patient_id", "day"], validate="many_to_one")
    if not links["prescription_id"].is_unique:
        raise ValueError("A source prescription links to multiple consultations")
    linked = set(zip(links["checkup_id"], links["prescription_id"]))
    if any(pair not in linked for pair in consultations["prescription_id"].items()):
        raise ValueError("A representative archived prescription does not link to its consultation")
    return links[["prescription_id", "checkup_id"]]


def aggregate_labels(lines, links, index):
    linked = lines.merge(links, on="prescription_id", validate="many_to_one")
    unresolved = linked["basis"].isin(UNRESOLVED_BASES)
    positives = pd.crosstab(linked.loc[~unresolved, "checkup_id"], linked.loc[~unresolved, "drug_class"])
    aggregated = positives.reindex(index=index, columns=list(CLASSES), fill_value=0).gt(0).astype(int)
    aggregated["n_drugs"] = linked.groupby("checkup_id").size().reindex(index, fill_value=0)
    aggregated["n_unresolved"] = linked.loc[unresolved].groupby("checkup_id").size().reindex(index, fill_value=0)
    return aggregated


def revise_consultations(consultations, lines, revised, prescriptions):
    links = consultation_links(consultations, prescriptions)
    counts = links.groupby("checkup_id").size().reindex(consultations.index, fill_value=0)
    baseline = aggregate_labels(lines, links, consultations.index)
    if not counts.eq(consultations["n_prescriptions"]).all() or not baseline.eq(consultations[LABEL_FIELDS]).all().all():
        raise ValueError("The offline source fails to reproduce the archived consultation counts or labels")
    if not baseline["n_unresolved"].gt(0).equals(consultations["label_unknown"]):
        raise ValueError("The archived unresolved-label mask does not replay")
    history_input = consultations.drop(columns=HISTORY_FIELDS)
    replayed = _history(history_input).reindex(consultations.index)
    pd.testing.assert_frame_equal(replayed[HISTORY_FIELDS], consultations[HISTORY_FIELDS], check_dtype=False)
    refreshed = aggregate_labels(revised, links, consultations.index)
    history_input[LABEL_FIELDS] = refreshed[LABEL_FIELDS]
    history_input["label_unknown"] = refreshed["n_unresolved"].gt(0)
    return _history(history_input).reindex(consultations.index)


def lookup_queue(inventory, evidence):
    effective = inventory["proposed_study_class"].copy()
    applied = evidence[evidence["decision"].eq(EXACT)]
    effective.loc[applied.index] = applied["atc"].map(study_class)
    effective.loc[evidence[evidence["decision"].eq(HOLD)].index] = ""
    queue = inventory.loc[effective.eq(""), [*PRODUCT, "lines", "proposal_match_level", "proposed_ingredients",
                                          "proposed_ingredient_strengths", "source_url", "second_source_url"]].copy()
    notes = evidence.reindex(queue.index)
    queue["candidate_product"] = notes["source_product"].fillna("")
    queue["candidate_ingredients"] = notes["ingredients"].fillna("")
    queue["candidate_source_strengths"] = notes["source_strengths"].fillna("")
    queue["candidate_source_urls"] = notes["source_urls"].map(lambda urls: " | ".join(urls) if isinstance(urls, list) else "")
    queue["candidate_evidence"] = notes["evidence"].fillna("")
    queue["normalization_decision"] = notes["decision"].fillna("")
    queue["researcher_action"] = "Find a historical formulary, registration or manufacturer insert for the recorded product"
    queue.loc[queue["candidate_evidence"].ne(""), "researcher_action"] = "Check the cited candidate and resolve the discrepancy"
    queue.loc[queue["recorded_strength"].eq(""), "researcher_action"] += "; look for missing strength in source records"
    queue[["researcher_decision", "researcher_id", "researcher_source_url", "researcher_source_locator",
           "researcher_source_year", "researcher_form", "researcher_route", "researcher_ingredients",
           "researcher_ingredient_strengths", "researcher_rxcuis", "researcher_atc", "researcher_atc_url",
           "researcher_notes"]] = ""
    return queue.sort_values(["lines", "brand", "dosage_form", "recorded_strength"], ascending=[False, True, True, True])


def report_tables(data, cons, lines, named, inventory, evidence, queue):
    previous = data["consultations"]
    previous_y = label_matrix(previous, LABELS_ALL)
    current_y = label_matrix(cons, LABELS_ALL)
    support = pd.DataFrame({"study_class": LABELS_ALL, "positive_before": (previous_y == 1).sum(axis=0),
                            "positive_after": (current_y == 1).sum(axis=0),
                            "known_before": ((previous_y == 0) | (previous_y == 1)).sum(axis=0),
                            "known_after": ((current_y == 0) | (current_y == 1)).sum(axis=0)})
    coverage = pd.DataFrame([
        ("Named medication variants", len(inventory), len(inventory)),
        ("Named medication lines", int(named.sum()), int(named.sum())),
        ("Named variants with an ATC study class", int(inventory["proposed_study_class"].ne("").sum()), len(inventory) - len(queue)),
        ("Named lines with an ATC study class", int(data["lines"]["basis"].eq("atc").sum()), int(lines["basis"].eq("atc").sum())),
        ("Named variants without an ATC study class", int(inventory["proposed_study_class"].eq("").sum()), len(queue)),
        ("Named lines without an ATC study class", int((named & data["lines"]["basis"].ne("atc")).sum()), int(queue["lines"].sum())),
        ("Unnamed medication lines", int((~named).sum()), int((~named).sum())),
        ("Consultations with any unresolved medication line", int(previous["label_unknown"].sum()), int(cons["label_unknown"].sum())),
    ], columns=["measure", "before", "after"])
    trace = evidence.join(inventory[["lines", "proposed_atc", "proposed_study_class"]])
    trace["source_urls"] = trace["source_urls"].map(" | ".join)
    trace["supported_study_class"] = trace["atc"].map(study_class).where(trace["decision"].isin({EXACT, CORROBORATE}), "")
    return coverage, support, trace


def build(evidence_path, out, private_out):
    inventory = unique_index(read_csv(INVENTORY), "review_key").astype({"lines": int})
    evidence = validate_evidence(json.loads(evidence_path.read_text(encoding="utf-8")), inventory, read_csv(RXNORM))
    data = pd.read_pickle(COHORT)
    lines, named = revise_lines(data["lines"], pd.read_pickle(ANNOTATED), inventory, evidence)
    cons = revise_consultations(data["consultations"], data["lines"], lines, pd.read_pickle(SOURCE)["prescriptions"])
    queue = lookup_queue(inventory, evidence)
    coverage, support, trace = report_tables(data, cons, lines, named, inventory, evidence, queue)
    flow = data["flow"].copy()
    row = flow["step"].str.contains("with an unresolved drug line", regex=False)
    if row.sum() != 1:
        raise ValueError("Could not identify the archived cohort-flow row to update")
    flow.loc[row, ["records", "patients"]] = [int(cons["label_unknown"].sum()),
                                             cons.loc[cons["label_unknown"], "patient_id"].nunique()]
    release = data | {"consultations": cons, "lines": lines, "flow": flow}
    inputs = {"inventory": INVENTORY, "rxnorm": RXNORM, "baseline_cohort": COHORT,
              "annotated_lines": ANNOTATED, "prescription_snapshot": SOURCE, "source_evidence": evidence_path}
    mapped_before = data["lines"]["basis"].eq("atc")
    mapped_after = lines["basis"].eq("atc")
    out.mkdir(parents=True, exist_ok=True)
    private_out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as public_stage, TemporaryDirectory(dir=private_out) as private_stage:
        staged_release = Path(private_stage) / "cohort.pkl"
        pd.to_pickle(release, staged_release)
        artifacts = {"coverage.csv": coverage, "consultation_label_support.csv": support,
                     "evidence_audit.csv": trace.reset_index(), "researcher_lookup_queue.csv": queue.reset_index()}
        for name, table in artifacts.items():
            table.to_csv(Path(public_stage) / name, index=False, encoding="utf-8-sig")
        manifest = {
            "stage": "PHC source-backed medication normalization",
            "baseline_replayed": ["prescription linkage", "consultation counts and classes", "unknown mask", "prior-day history"],
            "consultations": len(cons), "medication_lines": len(lines),
            "new_atc_lines": int((mapped_after & ~mapped_before).sum()),
            "withheld_atc_lines": int((mapped_before & ~mapped_after).sum()),
            "net_atc_lines_in_eligible_consultations": int((data["consultations"]["n_unresolved"] - cons["n_unresolved"]).sum()),
            "inputs_sha256": {label: digest(path) for label, path in inputs.items()},
            "private_release_sha256": digest(staged_release),
        }
        staged_release.replace(private_out / "cohort.pkl")
        for name in artifacts:
            (Path(public_stage) / name).replace(out / name)
        manifest_path = Path(public_stage) / "release_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest_path.replace(out / manifest_path.name)
    print(coverage.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=REPORT / "source_evidence.json")
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--private-output", type=Path, default=PRIVATE / "phc_medication_normalization" / "v1")
    args = parser.parse_args()
    build(args.evidence, args.output, args.private_output)


if __name__ == "__main__":
    main()
