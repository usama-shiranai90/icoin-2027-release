"""Evaluate registration retrieval and evidence-constrained selection on the locked PHC queries."""
import argparse
import csv
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

from bdmed_decisions import A, DEFER, LocalSelector, PRIVATE, unique_registration
from verify_local_medical_models import TEXT_MODELS, ollama


OUT = A.NORM / "bdmed_rag"


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False, dir=path.parent) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp.name, path)


def decision(case, method, selected):
    wanted = case["expected"]
    return {"case": case["case_id"], "stratum": case["stratum"], "method": method,
            "expected": wanted["decision"], "selected": selected,
            "correct_product": int(selected in wanted["serials"]),
            "deferred": int(selected == DEFER)}


def matched_baseline(case):
    record = A.baseline(case, strict=False)
    return record["catalog_serial"] if record else DEFER


def score_ranks(case, rankings):
    gold = set(case["expected"]["serials"])
    return [{"case": case["case_id"], "stratum": case["stratum"], "method": method,
             "rank_within_five": next((i for i, serial in enumerate(serials[:5], 1) if serial in gold), 0)}
            for method, serials in rankings.items()]


def summarize_ranks(out, name, ranks):
    save_rows(out / f"{name}_ranks.csv", ranks)
    summary = []
    for method in dict.fromkeys(r["method"] for r in ranks):
        for group in ["all", *sorted({r["stratum"] for r in ranks})]:
            values = [r["rank_within_five"] for r in ranks
                      if r["method"] == method and (group == "all" or r["stratum"] == group)]
            summary.append({"method": method, "stratum": group, "n": len(values),
                            "first": values.count(1), "within_five": sum(bool(v) for v in values),
                            "mrr_at_5": round(sum(1 / v for v in values if v) / len(values), 4)})
    save_rows(out / f"{name}_summary.csv", summary)


def transpositions(registry, cases, seen_serials):
    from collections import defaultdict
    from benchmark_medication_retrieval import SEED, typo

    # Synthetic retrieval stress only. Preserve all non-brand fields and exclude name collisions.
    groups = defaultdict(list)
    for case in cases:
        query = case["recorded"]
        source = query["brand"].casefold()
        altered = typo(source, "transpose", random.Random(f"{SEED}:bdmed:{source}"))
        if altered and A.brand_key(altered, query["strength"]) not in registry.family:
            key = (altered, query["form"], query["strength"])
            groups[key].append(case)
    ranks = []
    for (brand, _, _), group in groups.items():
        if len({tuple(sorted(case["expected"]["serials"])) for case in group}) == 1:
            case = group[0]
            rankings = registry.retrieve(dict(case["recorded"], brand=brand))["ranks"]
            seen_serials.update(serial for ordered in rankings.values() for serial in ordered)
            ranks.extend(score_ranks(case, rankings))
    return ranks


def prepare_review_panel(registry, seen_serials, out):
    import benchmark_medication_retrieval as names

    previous = [c for split in ("dev", "test", "timing") for c in A.read_jsonl(A.CASES / f"{split}.jsonl")]
    seen_keys = {c.get("review_key") for c in previous}
    seen_families = {A.brand_family(c["recorded"]["brand"], c["recorded"]["strength"]) for c in previous}
    experiments, _ = names.collect_names(names.INPUT / "ingredient_rxnorm_atc.csv", A.REFERENCE)
    brand_names, aliases = experiments["catalogue_product"]
    for q in names.get_queries(brand_names, aliases, names.SEED)[0]["natural_alias"]:
        seen_families.update((A.brand_family(q.text), A.brand_family(q.concept.split("|")[0])))
    for case in previous:
        seen_serials.update(r["catalog_serial"] for r in case["records"])
    seen_families.update(A.brand_family(p.brand, p.strength) for p in registry.products if p.serial in seen_serials)
    with A.DEV_CANDIDATES.open(encoding="utf-8-sig", newline="") as stream:
        exposed_keys = {r["review_key"] for r in csv.DictReader(stream) if r["catalog_serial"] in seen_serials
                        and r["brand_relation"] in {"literal", "dose_suffix"}}
    with A.DEV_INVENTORY.open(encoding="utf-8-sig", newline="") as stream:
        inventory = sorted(csv.DictReader(stream), key=lambda r: (-int(r["recorded_lines"]), r["review_key"]))
    # Supply naturally recorded controls when earlier timing or test packets exhausted the exact-match queue.
    # A directory proposal is used only to find a possible control, never as the validation reference.
    with A.REFERENCE.open(encoding="utf-8-sig", newline="") as stream:
        controls = sorted((r for r in csv.DictReader(stream) if r["match_level"] == "exact_product"
                           and r["identified"].lower() == "true" and r["recorded_strength"].strip()),
                          key=lambda r: (r["source_type"] not in {"manufacturer", "regulator"},
                                         -int(r["lines"]), r["review_key"]))
    inventory.extend({"review_key": r["review_key"], "recorded_brand": r["brand"], "recorded_form": r["dosage_form"],
                      "recorded_strength": r["recorded_strength"], "recorded_lines": r["lines"],
                      "verified_name": r["verified_brand_name"], "retrieval_outcome": "prior_product_proposal"}
                     for r in controls)
    selected, counts, used = [], Counter(), set(seen_families)
    blocked_keys = seen_keys | exposed_keys
    for row in inventory:
        group = row["retrieval_outcome"]
        family = A.brand_family(row["recorded_brand"], row["recorded_strength"])
        control = group in {"brand_form_strength", "prior_product_proposal"}
        sampled = counts["brand_form_strength"] + counts["prior_product_proposal"] if control else counts[group]
        verified = row.get("verified_name", "")
        source_family = A.brand_family(verified, row["recorded_strength"]) if verified else ""
        if (group != "brand_form" and not control
                or sampled >= 6 or not family or family in used or row["review_key"] in blocked_keys
                or (source_family and source_family in used)
                or (verified and A.brand_key(verified, row["recorded_strength"]) not in registry.family)):
            continue
        used.add(family)
        if source_family:
            used.add(source_family)
        counts[group] += 1
        selected.append(row)
    # Fixed, mixed order. Reviewers see neither the sampling stratum nor any candidates or predictions.
    selected.sort(key=lambda r: A.sha256_text("bdmed-review:" + r["review_key"]))
    forms = [{"item": f"R{i:02d}", "recorded_brand": r["recorded_brand"],
              "recorded_form": r["recorded_form"], "recorded_strength": r["recorded_strength"],
              **dict.fromkeys(("decision", "manufacturer", "form", "release", "ingredient_strength_pairs",
                               "strength_basis", "source_url", "page_or_section", "source_quote"), "")}
             for i, r in enumerate(selected, 1)]
    if not forms:
        raise ValueError("No unseen families available for independent review")
    # Changing the selection creates a new directory. Replaying never overwrites a reviewer's entries.
    panel_id = A.sha256_text(json.dumps(forms, sort_keys=True))[:12]
    for row in forms:
        row.update(document_date="", registration_identifier_if_printed="")
    folder = PRIVATE / f"review_{panel_id}"
    folder.mkdir(parents=True, exist_ok=True)
    for reviewer in ("reviewer_A", "reviewer_B"):
        path = folder / f"{reviewer}.csv"
        try:
            with path.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=forms[0])
                writer.writeheader()
                writer.writerows(forms)
        except FileExistsError:
            pass
    A.write_json(out / "review_panel.json", {"forms_directory": str(folder.relative_to(A.ROOT)),
                 "families": len(forms), "drug_lines": sum(int(r["recorded_lines"]) for r in selected),
                 "sampling_strata": dict(counts), "input_sha256": A.sha256_file(A.DEV_INVENTORY),
                 "unit": "One recorded variant per selected brand family. Drug lines are selection frequencies."})


def reviewed_cases(panel, reference):
    """Load only the recorded fields and the reconciled key. Individual reviewers' answers stay blinded."""
    with (panel / "reviewer_A.csv").open(encoding="utf-8-sig", newline="") as stream:
        queries = {r["item"]: {key: r["recorded_" + key] for key in ("brand", "form", "strength")}
                   for r in csv.DictReader(stream)}
    if reference is None:
        reference = panel / "reconciled_key.csv"
        if not reference.exists():
            with reference.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("item", "status", "accepted_serials", "source_url",
                                                            "page_or_section", "source_date"))
                writer.writeheader()
                writer.writerows({"item": item, "status": "pending"} for item in queries)
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(queries) or {r["item"] for r in rows} != set(queries):
        raise ValueError("The reference must contain each selected item exactly once, including pending items")
    cases = []
    for row in rows:
        status = row["status"].strip().lower()
        if status in {"", "pending"}:
            continue
        printed = row["accepted_serials"].strip()
        serials = sorted(set(re.findall(r"\d+", printed)), key=int)
        if (status not in {"supported", "must_defer"} or (status == "must_defer" and printed)
                or (status == "supported" and not re.fullmatch(r"\d+(?:[\s,;]+\d+)*", printed))
                or not row["source_url"].strip() or not row["page_or_section"].strip()):
            raise ValueError(f"Invalid reference for {row['item']}. Use a sourced status and accepted serials only for supported cases.")
        cases.append({"case_id": row["item"], "recorded": queries[row["item"]], "stratum": status,
                      "expected": {"decision": "accept" if status == "supported" else "abstain", "serials": serials}})
    return cases, reference, len(queries) - len(cases)


def reading_agreement(panel, reference):
    """Summarize the saved source readings after scoring. Neither reading supplies model inputs."""
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        statuses = {r["item"]: r["status"] or "pending" for r in csv.DictReader(stream)}
    readings, hashes = [], {}
    for name in ("reviewer_A.csv", "reviewer_B.csv"):
        path = panel / name
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        answers = {r["item"]: r["decision"].strip() for r in rows}
        if len(answers) != len(rows) or answers.keys() != statuses.keys():
            raise ValueError(f"Review item mismatch in {name}")
        if set(answers.values()) - {"", "supported", "insufficient", "conflict"}:
            raise ValueError(f"Unrecognised decision in {name}")
        readings.append(answers)
        hashes[name] = A.sha256_file(path)
    a, b = readings
    paired = [(a[i], b[i]) for i in statuses if a[i] and b[i]]
    return {"families": len(statuses), "both_read": len(paired),
            "same_decision": sum(left == right for left, right in paired),
            "decision_pairs": dict(sorted(Counter(f"{left}/{right}" for left, right in paired).items())),
            "reference_status": dict(sorted(Counter(statuses.values()).items())),
            "reader_sha256": hashes, "reference_sha256": A.sha256_file(reference)}


def evaluate(scope, cases, models, out, reference=None, pending=0):
    import torch
    from bdmed_vectors import CACHE, CATALOG, RETRIEVER, REVISION
    from build_phc_catalog_candidates import CATALOG_SHA256

    cases_path = A.CASES / "test.jsonl"
    registry = None
    if scope != "fixed":
        from bdmed_rag import Registry
        registry = Registry(CATALOG, CACHE)
        if scope == "full":
            cases = [case for case in cases if case["expected"]["decision"] == "accept"]
        known_serials = set(registry.serials)
        if any(set(case["expected"]["serials"]) - known_serials for case in cases):
            raise ValueError("A reference serial does not exist in the pinned registry")
    selectors = [LocalSelector(model) for model in models]
    rows, ranks, packets, seen_serials = [], [], [], set()
    for case in cases:
        query = case["recorded"]
        if registry is None:
            visible = evidence = case["records"]
        else:
            found = registry.retrieve(query)
            visible, evidence = found["visible"], found["family"]
            if case["expected"]["decision"] == "accept":
                ranks.extend(score_ranks(case, found["ranks"]))
            seen_serials.update(serial for ordered in found["ranks"].values() for serial in ordered)
        rows.append(decision(case, "study_normalized_rule",
                             matched_baseline({"recorded": query, "records": evidence})))
        unique = unique_registration(query, evidence)
        rows.append(decision(case, "explicit_fields_only", unique))
        packets.append((case, visible, unique))
    for selector in selectors:
        for i, (case, visible, unique) in enumerate(packets, 1):
            selected = selector(case["recorded"], visible)["serial"]
            rows.append(decision(case, selector.model, selected))
            rows.append(decision(case, selector.model + "_checked", selected if selected == unique else DEFER))
            if i % 20 == 0 or i == len(packets):
                print(f"{scope} {selector.model} {i}/{len(packets)}", flush=True)
    save_rows(out / f"{scope}_decisions.csv", rows)
    summary = []
    for method in dict.fromkeys(r["method"] for r in rows):
        for group in ["all", *sorted({r["stratum"] for r in rows})]:
            subset = [r for r in rows if r["method"] == method and (group == "all" or r["stratum"] == group)]
            correct = sum(r["correct_product"] for r in subset)
            chosen = sum(1 - r["deferred"] for r in subset)
            positives = sum(r["expected"] == "accept" for r in subset)
            summary.append({"method": method, "stratum": group, "n": len(subset), "answerable": positives,
                            "correct_product": correct, "other_serial_on_answerable":
                            sum(r["expected"] == "accept" and not r["deferred"] and not r["correct_product"] for r in subset),
                            "false_accept_on_abstention": sum(r["expected"] == "abstain" and not r["deferred"] for r in subset),
                            "accepted": chosen, "deferred": len(subset) - chosen})
    save_rows(out / f"{scope}_decision_summary.csv", summary)
    if ranks:
        summarize_ranks(out, "registration", ranks)
    if scope == "full":
        summarize_ranks(out, "transposition", transpositions(registry, cases, seen_serials))
        prepare_review_panel(registry, seen_serials, out)
    evidence = {"full": "full registry, reference serials on answerable queries",
                "fixed": "original case-specific shortlists including deliberately removed targets",
                "review": "full registry, reconciled primary-source formulations linked to matching registrations"}
    manifest = {"scope": scope, "n": len(cases),
                "catalog_sha256": CATALOG_SHA256, "registry_entries": len(registry.products) if registry else None,
                "evidence": evidence[scope],
                "versions": {p: version(p) for p in ("faiss-cpu", "langchain-core", "transformers",
                                                      "sentence-transformers", "torch", "scikit-learn")},
                "ollama": ollama("version")["version"] if selectors else None,
                "models": {s.model: s.tag["digest"] for s in selectors}}
    if reference:
        manifest.update(reference_sha256=A.sha256_file(reference), pending=pending)
    else:
        manifest["test_file_sha256"] = A.sha256_file(cases_path)
    if registry:
        from bdmed_rag import CROSS, CROSS_REVISION, POOL, DEPTH, RRF_K
        manifest.update({"encoder": [RETRIEVER, REVISION], "reranker": [CROSS, CROSS_REVISION],
                         "rrf_depth": DEPTH, "rrf_k": RRF_K, "cross_encoder_pool": POOL,
                         "embedding_dimensions": registry.vectors.d, "device": "cpu",
                         "torch_threads": torch.get_num_threads()})
    A.write_json(out / f"{scope}_manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("fixed", "full", "review"), required=True)
    parser.add_argument("--models", nargs="+", default=TEXT_MODELS)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, help="Reconciled independent key for the review scope")
    args = parser.parse_args()
    if args.scope == "review":
        panel = A.ROOT / json.loads((OUT / "review_panel.json").read_text())["forms_directory"]
        cases, reference, pending = reviewed_cases(panel, args.reference)
        if cases:
            destination = args.output / "independent" / A.sha256_file(reference)[:12]
            evaluate("review", cases, args.models, destination, reference, pending)
            A.write_json(destination / "review_agreement.json", reading_agreement(panel, reference))
        print(f"{len(cases)} scored, {pending} pending. Reference: {reference}")
    else:
        evaluate(args.scope, A.read_jsonl(A.CASES / "test.jsonl"), args.models, args.output)
