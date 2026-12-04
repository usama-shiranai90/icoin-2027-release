"""Prioritize PHC product proposals for pharmacist review using local inventories."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "inventory": ROOT / "outputs/research_private/coding_audit/drug_identity_review.csv",
    "proposals": ROOT / "outputs/drug_identity/brand_identity_reviewed.csv",
    "disagreements": ROOT / "outputs/drug_identity/second_review_disagreements.csv",
}
DEFAULT_OUT = ROOT / "outputs/phc_followup/medication_identity"
PRIORITIES = {
    1: "Resolve conflicting ingredient evidence",
    2: "Resolve identity or check each combination component",
    3: "Check form, strength or classification",
    4: "Confirm cited product evidence",
    5: "Previously marked accepted or rejected in the local review file",
}
CONFLICTS = {"different active moieties", "identified by one arm only"}
RESULT_COLUMNS = (
    "rank", "priority", "priority_action", "review_key", "brand", "dosage_form",
    "recorded_strength", "lines", "review_status", "review_reasons",
    "proposal_match_level", "candidate_component_count", "proposed_ingredients",
    "proposed_ingredient_strengths", "proposed_form", "proposed_route",
    "proposed_atc", "proposed_study_class", "proposed_rxcuis", "prior_legacy_classes",
    "proposal_confidence", "source_type", "source_url", "second_source_url",
    "atc_source_url", "independent_lookup_disagreement",
)


def read_index(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = {}
        for row in csv.DictReader(stream):
            key = row["review_key"]
            if not key or key in entries:
                raise ValueError(f"Missing or duplicate review_key in {path.name}")
            entries[key] = row
    return entries


def parts(value):
    return {item.strip().casefold() for item in value.split(";") if item.strip()}


def evidence_reasons(inventory, proposal, comparison, ingredients):
    if proposal is None:
        return ["outside_previous_lookup_scope"]

    reasons = []
    if comparison in CONFLICTS:
        reasons.append("independent_lookup_conflict")
    if proposal["identified"] != "True":
        reasons.append("identity_unresolved_or_nonmedicine")
    if len(ingredients) > 1:
        reasons.append("combination_components")
    if proposal["identified"] == "True" and (
        proposal["needs_atc_review"] == "True" or not proposal["atc_class"]
    ):
        reasons.append("atc_class_unresolved")
    if proposal["match_level"] in {"brand_form", "brand_only"}:
        reasons.append("form_or_strength_not_exact")
    old_classes = parts(inventory["legacy_classes"])
    if proposal["atc_class"] and old_classes and old_classes != {proposal["atc_class"].casefold()}:
        reasons.append("legacy_and_atc_class_differ")
    if proposal["source_type"] not in {"manufacturer", "regulator"}:
        reasons.append("manufacturer_or_regulator_source_needed")
    if proposal["confidence"] == "low":
        reasons.append("low_lookup_confidence")
    return reasons


def priority_for(reasons, review_status):
    if review_status in {"accepted", "rejected"}:
        return 5
    if "independent_lookup_conflict" in reasons:
        return 1
    if {
        "outside_previous_lookup_scope", "combination_components",
        "identity_unresolved_or_nonmedicine", "atc_class_unresolved",
    }.intersection(reasons):
        return 2
    if {"form_or_strength_not_exact", "legacy_and_atc_class_differ", "low_lookup_confidence"}.intersection(reasons):
        return 3
    return 4


def candidate(inventory, proposal, comparison):
    details = proposal or {}
    ingredients = parts(details.get("ingredient_set", "")) if details.get("identified") == "True" else set()
    reasons = evidence_reasons(inventory, proposal, comparison, ingredients)
    state = inventory["review_status"].strip().casefold()
    priority = priority_for(reasons, state)
    return {
        "priority": priority,
        "priority_action": PRIORITIES[priority],
        "review_key": inventory["review_key"],
        "brand": inventory["brand"],
        "dosage_form": inventory["dosage_form"],
        "recorded_strength": inventory["recorded_strength"],
        "lines": int(inventory["lines"]),
        "review_status": state,
        "review_reasons": ";".join(reasons),
        "proposal_match_level": details.get("match_level", "not_in_prior_scope"),
        "candidate_component_count": len(ingredients) if ingredients else "",
        "proposed_ingredients": details.get("ingredients", ""),
        "proposed_ingredient_strengths": details.get("ingredient_strengths", ""),
        "proposed_form": details.get("source_dosage_form", ""),
        "proposed_route": details.get("route", ""),
        "proposed_atc": details.get("reviewed_atc", ""),
        "proposed_study_class": details.get("atc_class", ""),
        "proposed_rxcuis": details.get("rxcuis", ""),
        "prior_legacy_classes": inventory["legacy_classes"],
        "proposal_confidence": details.get("confidence", ""),
        "source_type": details.get("source_type", ""),
        "source_url": details.get("source_url", ""),
        "second_source_url": details.get("second_source_url", ""),
        "atc_source_url": details.get("atc_source_url", ""),
        "independent_lookup_disagreement": comparison,
    }


def measure(label, rows, denominator):
    line_count = sum(row["lines"] for row in rows)
    return {
        "measure": label, "products": len(rows), "lines": line_count,
        "percent_of_named_lines": round(100 * line_count / denominator, 3),
    }


def write_table(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(output):
    inventory = read_index(SOURCES["inventory"])
    proposals = read_index(SOURCES["proposals"])
    disagreements = read_index(SOURCES["disagreements"])
    included = [row for row in inventory.values() if row["currently_observed"].strip().casefold() == "true"]
    named = [row for row in included if row["brand_key"].strip()]
    unnamed = [row for row in included if not row["brand_key"].strip()]
    rows = [
        candidate(row, proposals.get(row["review_key"]), disagreements.get(row["review_key"], {}).get("kind", ""))
        for row in named
    ]
    rows.sort(key=lambda row: (row["priority"], -row["lines"], row["brand"].casefold(), row["review_key"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank

    denominator = sum(row["lines"] for row in rows)
    if denominator == 0:
        raise ValueError("The observed inventory contains no named drug lines")
    groups = {
        "Named products": rows,
        "Previous public-source lookup scope": [r for r in rows if r["proposal_match_level"] != "not_in_prior_scope"],
        "Exact product match in prior lookup": [r for r in rows if r["proposal_match_level"] == "exact_product"],
        "Proposed ATC study class": [r for r in rows if r["proposed_study_class"]],
        "Source-supported combination candidate": [r for r in rows if (r["candidate_component_count"] or 0) > 1],
        "Independent lookup conflict": [r for r in rows if r["independent_lookup_disagreement"] in CONFLICTS],
        "Outside previous lookup scope": [r for r in rows if r["proposal_match_level"] == "not_in_prior_scope"],
        "Marked pending or deferred in the local review file": [r for r in rows if r["review_status"] in {"pending", "defer"}],
        "Marked accepted in the local review file": [r for r in rows if r["review_status"] == "accepted"],
    }
    for priority, action in PRIORITIES.items():
        groups[f"Priority {priority} - {action}"] = [r for r in rows if r["priority"] == priority]
    coverage = [measure(label, group, denominator) for label, group in groups.items()]

    manifest = {
        "stage": "phc_medication_identity_priority",
        "inputs": {
            label: {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for label, path in SOURCES.items()
        },
        "unit": "Recorded brand, form and strength variant in the observed PHC source inventory",
        "named_products": len(rows),
        "named_lines": denominator,
        "unnamed_groups_requiring_source_reconciliation": len(unnamed),
        "unnamed_lines_requiring_source_reconciliation": sum(int(row["lines"]) for row in unnamed),
        "review_states_named_products": dict(sorted(Counter(row["review_status"] for row in rows).items())),
        "order": "Priority tier, descending line count, then brand and review key",
        "review_decision_input": SOURCES["inventory"].relative_to(ROOT).as_posix(),
        "validation_status": "Prior proposals are source suggestions. This stage does not assign pharmacist acceptance or alter PHC labels.",
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary)
        write_table(staged / "pharmacist_queue.csv", rows, RESULT_COLUMNS)
        write_table(staged / "coverage.csv", coverage, tuple(coverage[0]))
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for artifact in ("pharmacist_queue.csv", "coverage.csv", "manifest.json"):
            (staged / artifact).replace(output / artifact)
    print(f"Ranked {len(rows):,} named products across {denominator:,} recorded lines.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().output)


if __name__ == "__main__":
    main()
