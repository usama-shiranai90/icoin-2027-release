"""Retrieve public Bangladesh medicine catalog candidates for local PHC product groups."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUEUE = ROOT / "outputs/phc_followup/medication_identity/pharmacist_queue.csv"
DEFAULT_OUTPUT = ROOT / "outputs/phc_followup/medication_normalization"
CATALOG_COMMIT = "5b63b46b5c6beaa32168b72fb71468e67dfb161f"
CATALOG_SHA256 = "527ec1d0c2dc61c7daba9b9b5988abd17219176e16eb0a693f66543e7eb1cb9c"
CATALOG_URL = (
    "https://raw.githubusercontent.com/sabsar42/Bangladesh-Medicine-Data-Analysis/"
    f"{CATALOG_COMMIT}/datasets/allopathic.json"
)
CATALOG_PUBLICATION = "https://doi.org/10.1038/s41597-026-08643-9"
FORM_ALIASES = {
    "tab": "tablet", "cap": "capsule", "syp": "syrup", "inj": "injection",
    "oint": "ointment", "suppos": "suppository", "eye drop": "eye drops",
    "ear drop": "ear drops", "nasal drop": "nasal drops",
}
UNIT = r"(?:micrograms?|milligrams?|millilit(?:ers?|res?)|grams?|mcg|[µμ]g|mg|g|ml|iu|%|units?)"
STRENGTH_PART = rf"\d+(?:\.\d+)?\s*{UNIT}"
TRAILING_STRENGTH = re.compile(
    rf"(?<=\s)\(?{STRENGTH_PART}(?:\s*[+/]\s*(?:{STRENGTH_PART}|{UNIT}))*\)?$",
    re.IGNORECASE,
)
INGREDIENT_ALIASES = {
    "acetaminophen": "paracetamol",
    "aluminum": "aluminium",
    "simeticone": "simethicone",
    "cholecalciferol": "vitamin d3",
}
CANDIDATE_FIELDS = (
    "review_key", "query_scope", "recorded_brand", "recorded_form", "recorded_strength",
    "recorded_lines", "rank", "brand_relation", "form_relation", "strength_relation",
    "character_ngram_cosine", "edit_similarity", "catalog_brand", "catalog_form", "catalog_strength",
    "catalog_generic", "catalog_manufacturer", "catalog_dar", "catalog_serial",
    "catalog_source_url", "candidate_use",
)
INVENTORY_FIELDS = (
    "review_key", "query_scope", "recorded_brand", "recorded_form", "recorded_strength",
    "recorded_lines", "returned_candidates", "exact_name_catalog_products",
    "exact_name_form_catalog_products", "exact_name_form_distinct_generic_strings",
    "retrieval_outcome", "review_action",
)


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return " ".join("".join(
        char if unicodedata.category(char)[0] in "LMN" else " " for char in value
    ).split())


def brand_forms(value):
    canonical = unicodedata.normalize("NFKC", value)
    return tuple(dict.fromkeys((normalize(canonical), normalize(TRAILING_STRENGTH.sub("", canonical)))))


def normalize_form(value):
    key = normalize(value)
    return FORM_ALIASES.get(key, key)


def normalize_strength(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    value = re.sub(r"(?:μg|ug|micrograms?)", "mcg", value)
    return re.sub(r"[\s()]", "", value)


def component_set(value, separator):
    for alias, preferred in INGREDIENT_ALIASES.items():
        value = re.sub(rf"\b{alias}\b", preferred, value, flags=re.IGNORECASE)
    return frozenset(normalize(part) for part in value.split(separator) if part.strip())


def relation(recorded, catalog):
    if not recorded or not catalog:
        return "unrecorded"
    return "same" if recorded == catalog else "different"


@dataclass(frozen=True)
class Product:
    brand: str
    dosage_form: str
    strength: str
    generic: str
    manufacturer: str
    dar: str
    serial: str


def read_catalog(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CATALOG_SHA256:
        raise ValueError("The catalog does not match the pinned BDMedData revision")
    records = json.loads(data.decode("utf-8-sig"))
    use_counts = Counter(record["Use for"] for record in records)
    products = []
    for row in records:
        if row["Use for"] != "Human" or not row["Brand Name"].strip() or not row["Generic Name"].strip():
            continue
        products.append(Product(
            row["Brand Name"].strip(), row["Dosage Description"].strip(), row["Strength"].strip(),
            row["Generic Name"].strip(), row["Name of the Pharmaceutical"].strip(),
            row["DAR"], row["SL"],
        ))
    return products, dict(sorted(use_counts.items()))


def read_queue(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        release_queue = "researcher_action" in fields
        required = {"review_key", "brand", "dosage_form", "recorded_strength", "lines", "proposal_match_level"}
        if not release_queue:
            required.update({"proposed_study_class", "source_type", "source_url", "proposed_ingredients"})
        if not required <= fields:
            raise ValueError(f"Product queue missing columns: {sorted(required - fields)}")
        rows = list(reader)
    selected = []
    for row in rows:
        if not row["brand"].strip() or row["proposal_match_level"] == "not_a_medicine":
            continue
        if release_queue or not row["proposed_study_class"]:
            selected.append((row, "class_unresolved"))
        elif (
            row["proposal_match_level"] == "exact_product"
            and row["source_type"] in {"manufacturer", "regulator"}
            and row["source_url"] and row["proposed_ingredients"]
        ):
            selected.append((row, "catalog_retrieval_check"))
    if not selected:
        raise ValueError("No eligible PHC product groups found")
    return selected


def char_grams(value):
    padded = f" {value} "
    return Counter(
        padded[start:start + size]
        for size in (2, 3, 4)
        for start in range(len(padded) - size + 1)
    )


class BrandIndex:
    """Index both printed brands and brands with an explicit trailing dose removed."""

    def __init__(self, products):
        self.products = products
        self.brands = defaultdict(list)
        for index, product in enumerate(products):
            for name in brand_forms(product.brand):
                if name:
                    self.brands[name].append(index)
        self.names = sorted(self.brands)
        document_frequency = Counter()
        name_terms = [char_grams(name) for name in self.names]
        for terms in name_terms:
            document_frequency.update(terms.keys())
        self.idf = {
            term: 1 + math.log((1 + len(self.names)) / (1 + count))
            for term, count in document_frequency.items()
        }
        self.postings = defaultdict(list)
        for name_index, terms in enumerate(name_terms):
            for term, weight in self.weights(terms).items():
                self.postings[term].append((name_index, weight))

    def weights(self, terms):
        unknown_idf = 1 + math.log(1 + len(self.names))
        weighted = {
            term: (1 + math.log(count)) * self.idf.get(term, unknown_idf)
            for term, count in terms.items()
        }
        norm = math.sqrt(sum(weight ** 2 for weight in weighted.values()))
        return {term: weight / norm for term, weight in weighted.items()} if norm else {}

    def retrieve(self, recorded_brand, recorded_form, recorded_strength):
        raw_query, *query_aliases = brand_forms(recorded_brand)
        query_names = [raw_query, *query_aliases]
        query_form = normalize_form(recorded_form)
        query_strength = normalize_strength(recorded_strength)
        name_scores = {}
        exact_ids = set()
        for query in query_names:
            if not query:
                continue
            exact_ids.update(self.brands.get(query, ()))
            scores = defaultdict(float)
            for term, query_weight in self.weights(char_grams(query)).items():
                for name_id, document_weight in self.postings.get(term, ()):
                    scores[name_id] += query_weight * document_weight
            for name_id in sorted(scores, key=scores.get, reverse=True)[:50]:
                name = self.names[name_id]
                cosine = scores[name_id]
                edit_ratio = SequenceMatcher(None, query, name, autojunk=False).ratio()
                if name == query or (len(query) >= 3 and cosine >= 0.42 and edit_ratio >= 0.68):
                    score = ((cosine + edit_ratio) / 2, cosine, edit_ratio)
                    name_scores[name] = max(score, name_scores.get(name, (0.0, 0.0, 0.0)))

        product_scores = {index: (1.0, 1.0, 1.0) for index in exact_ids}
        for name, score in name_scores.items():
            for index in self.brands[name]:
                product_scores[index] = max(score, product_scores.get(index, (0.0, 0.0, 0.0)))
        candidates = []
        for index, (similarity, cosine, edit_ratio) in product_scores.items():
            product = self.products[index]
            is_literal = normalize(product.brand) == raw_query
            brand_match = "literal" if is_literal else "dose_suffix" if index in exact_ids else "similar"
            form_match = relation(query_form, normalize_form(product.dosage_form))
            strength_match = relation(query_strength, normalize_strength(product.strength))
            rerank = (
                index in exact_ids,
                form_match != "different",
                strength_match != "different",
                form_match == "same",
                strength_match == "same",
                is_literal,
                round(similarity, 8),
            )
            candidates.append((rerank, product, brand_match, form_match, strength_match, cosine, edit_ratio))
        candidates.sort(key=lambda item: item[1].dar)
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates


def query_fields(row, scope):
    return {
        "review_key": row["review_key"], "query_scope": scope,
        "recorded_brand": row["brand"], "recorded_form": row["dosage_form"],
        "recorded_strength": row["recorded_strength"], "recorded_lines": int(row["lines"]),
    }


def matching_outcome(candidates, same_name, same_form):
    if any(item[4] == "same" for item in same_form):
        return "brand_form_strength", "Verify catalog product against issuer evidence"
    if same_form:
        return "brand_form", "Check strengths and component composition for the recorded variant"
    if same_name:
        return "brand_only", "Reconcile recorded dosage form and strength"
    if candidates:
        return "similar_brand_only", "Investigate spelling, dosage form, and alternative brands"
    return "no_candidate", "Look up the recorded name or registration number in a primary source"


def build(path, queue, output, limit):
    products, use_counts = read_catalog(path)
    rows = read_queue(queue)
    names = BrandIndex(products)
    candidates, inventory = [], []
    counts, lines, check = Counter(), Counter(), Counter()
    for row, scope in rows:
        fields = query_fields(row, scope)
        results = names.retrieve(row["brand"], row["dosage_form"], row["recorded_strength"])
        same_name = [item for item in results if item[2] != "similar"]
        same_form = [item for item in same_name if item[3] == "same"]
        outcome, action = matching_outcome(results, same_name, same_form)
        top = results[:limit]
        if scope == "class_unresolved":
            counts[outcome] += 1
            lines[outcome] += fields["recorded_lines"]
        else:
            expected = component_set(row["proposed_ingredients"], ";")
            agreement = [
                bool(expected) and component_set(item[1].generic, "+") == expected for item in top
            ]
            check["groups"] += 1
            check["candidate_returned"] += bool(top)
            check["literal_component_agreement_top1"] += bool(agreement and agreement[0])
            check["literal_component_agreement_topk"] += any(agreement)
        inventory.append({
            **fields,
            "returned_candidates": len(top),
            "exact_name_catalog_products": len(same_name),
            "exact_name_form_catalog_products": len(same_form),
            "exact_name_form_distinct_generic_strings": len({normalize(item[1].generic) for item in same_form}),
            "retrieval_outcome": outcome,
            "review_action": action,
        })
        for rank, (_, product, brand_match, form_match, strength_match, cosine, edit_ratio) in enumerate(top, 1):
            candidates.append({
                **fields, "rank": rank, "brand_relation": brand_match, "form_relation": form_match,
                "strength_relation": strength_match, "character_ngram_cosine": round(min(cosine, 1), 6),
                "edit_similarity": round(edit_ratio, 6),
                "catalog_brand": product.brand, "catalog_form": product.dosage_form,
                "catalog_strength": product.strength, "catalog_generic": product.generic,
                "catalog_manufacturer": product.manufacturer, "catalog_dar": product.dar,
                "catalog_serial": product.serial, "catalog_source_url": CATALOG_URL,
                "candidate_use": "research_evidence_queue",
            })

    manifest = {
        "catalog_publication": CATALOG_PUBLICATION,
        "catalog_data_doi": "https://doi.org/10.34740/kaggle/ds/8100082",
        "catalog_license": (
            "The publication reports CC0 for its Kaggle deposit. This input is the authors' "
            "pinned GitHub snapshot, which also contains DAR codes."
        ),
        "catalog_url": CATALOG_URL,
        "catalog_sha256": CATALOG_SHA256,
        "catalog_registered_use_counts": use_counts,
        "indexed_human_catalog_records": len(products),
        "input_queue_sha256": hashlib.sha256(queue.read_bytes()).hexdigest(),
        "maximum_candidates_per_group": limit,
        "unresolved_groups": sum(counts.values()),
        "unresolved_lines": sum(lines.values()),
        "unresolved_groups_by_outcome": dict(sorted(counts.items())),
        "unresolved_lines_by_outcome": dict(sorted(lines.items())),
        "catalog_retrieval_check": dict(check),
        "catalog_retrieval_check_scope": (
            "Previously class-mapped exact-product proposals citing a regulator or manufacturer, "
            "with candidate comparison based on normalized literal ingredient-set agreement"
        ),
        "catalog_retrieval_check_limit": (
            "A convenience check of prior proposals. Salt, moiety, formulation and synonym "
            "differences can disagree with a literal component comparison."
        ),
        "retrieval": (
            "Local character 2-4 gram TF-IDF cosine and edit similarity. Exact normalized names "
            "and compatible form and strength rank first, followed by the mean of the two "
            "similarity scores. Results are candidate identities for evidence review."
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staging = Path(temporary)
        for filename, records, columns in (
            ("catalog_candidates.csv", candidates, CANDIDATE_FIELDS),
            ("catalog_inventory.csv", inventory, INVENTORY_FIELDS),
        ):
            with (staging / filename).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, columns, lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        (staging / "catalog_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        for artifact in ("catalog_candidates.csv", "catalog_inventory.csv", "catalog_manifest.json"):
            (staging / artifact).replace(output / artifact)
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="Pinned BDMedData allopathic.json")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    build(args.catalog, args.queue, args.output, args.top_k)


if __name__ == "__main__":
    main()
