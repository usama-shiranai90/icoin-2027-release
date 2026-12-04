"""Benchmark name retrieval against existing PHC-linked public terminology mappings."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import string
import unicodedata

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs" / "drug_identity"
OUTPUT = ROOT / "outputs" / "phc_followup" / "medication_normalization" / "retrieval_benchmark"
SAPBERT = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
SAPBERT_REVISION = "090663c3ae57bf35ffe4d0d468a2a88d03051a4d"
SEED = 20261120
TYPO_OPERATIONS = ("delete", "insert", "substitute", "transpose")


@dataclass(frozen=True, order=True)
class Name:
    concept: str
    text: str


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


def brand_id(row):
    fields = ("verified_brand_name", "manufacturer", "source_dosage_form", "ingredient_strengths")
    return "|".join(normalize(row[field]) for field in fields)


def collect_names(ingredient_path, brand_path):
    ingredients = [
        row for row in csv_rows(ingredient_path)
        if row["kind"] == "ingredient" and row["tty"] == "IN"
        and row["match"] == "exact" and row["rxcui"].isdigit()
        and row["source"] == "https://rxnav.nlm.nih.gov/REST/"
    ]
    brands = [
        row for row in csv_rows(brand_path)
        if row["identified"].casefold() == "true" and row["match_level"] == "exact_product"
        and row["source_url"].startswith("https://") and row["verified_brand_name"].strip()
    ]
    return {
        "rxnorm_ingredient": (
            {Name(row["rxcui"], normalize(row["rxnorm_name"])) for row in ingredients},
            {Name(row["rxcui"], normalize(row["ingredient"])) for row in ingredients},
        ),
        "catalogue_product": (
            {Name(brand_id(row), normalize(row["verified_brand_name"])) for row in brands},
            {Name(brand_id(row), normalize(row["brand"])) for row in brands},
        ),
    }, sorted({row["rxnorm_version"] for row in ingredients})


def text_owners(names):
    owners = defaultdict(set)
    for name in names:
        if name.text:
            owners[name.text].add(name.concept)
    return owners


def typo(text, operation, rng):
    positions = [index for index, char in enumerate(text) if char in string.ascii_lowercase]
    if len(positions) < 5:
        return None
    if operation == "transpose":
        pairs = [index for index in positions if index + 1 in positions and text[index] != text[index + 1]]
        if not pairs:
            return None
        index = rng.choice(pairs)
        return text[:index] + text[index + 1] + text[index] + text[index + 2:]
    index = rng.choice(positions)
    if operation == "delete":
        return text[:index] + text[index + 1:]
    replacement = rng.choice(string.ascii_lowercase.replace(text[index], ""))
    end = index if operation == "insert" else index + 1
    return text[:index] + replacement + text[end:]


def get_queries(catalogue, aliases, seed):
    # Every concept stays in the fixed reference index. Partition only query groups.
    def is_test(concept):
        return int(digest(f"{seed}:partition:{concept}")[:8], 16) % 5 != 0

    index_owners = text_owners(catalogue)
    known_owners = text_owners(catalogue | aliases)
    known_ids = {name.concept for name in catalogue}
    exclusions = Counter()
    natural = []
    for name in sorted(aliases):
        if not name.text or name.concept not in known_ids:
            exclusions["alias_missing_name_or_concept"] += 1
        elif name.text in index_owners:
            exclusions["alias_in_catalogue"] += 1
        elif len(known_owners[name.text]) != 1:
            exclusions["alias_ambiguous"] += 1
        elif not is_test(name.concept):
            exclusions["alias_reserved_concept"] += 1
        else:
            natural.append(name)

    proposed = defaultdict(set)
    for name in sorted(catalogue):
        if not is_test(name.concept):
            continue
        if len(known_owners[name.text]) != 1:
            exclusions["typo_ambiguous_seed_name"] += 1
            continue
        for operation in TYPO_OPERATIONS:
            rng = random.Random(digest(f"{seed}:typo:{operation}:{name.concept}:{name.text}"))
            altered = typo(name.text, operation, rng)
            if altered is None:
                exclusions["typo_no_eligible_edit"] += 1
            elif altered in known_owners:
                exclusions["typo_known_name_collision"] += 1
            else:
                proposed[altered].add((name.concept, operation))
    queries = {"natural_alias": natural, **{op: [] for op in TYPO_OPERATIONS}}
    for text, matches in sorted(proposed.items()):
        if len(matches) != 1:
            exclusions["typo_duplicate_text"] += 1
            continue
        concept, operation = next(iter(matches))
        queries[operation].append(Name(concept, text))
    queries["all_typos"] = [name for op in TYPO_OPERATIONS for name in queries[op]]
    exclusions["held_out_concepts"] = sum(is_test(concept) for concept in known_ids)
    exclusions["reserved_concepts"] = len(known_ids) - exclusions["held_out_concepts"]
    return queries, dict(sorted(exclusions.items()))


def ngrams(text):
    padded = f"^{text}$"
    return Counter(padded[index:index + size] for size in (2, 3, 4) for index in range(len(padded) - size + 1))


def lexical_scores(references, queries):
    reference_ngrams = [ngrams(name) for name in references]
    document_frequency = Counter(gram for counts in reference_ngrams for gram in counts)
    vocab = {gram: index for index, gram in enumerate(sorted(document_frequency))}
    idf = np.array([1 + np.log((1 + len(references)) / (1 + document_frequency[gram])) for gram in vocab])

    def encode(rows):
        matrix = np.zeros((len(rows), len(vocab)), dtype=np.float32)
        for index, counts in enumerate(rows):
            for gram, count in counts.items():
                if gram in vocab:
                    column = vocab[gram]
                    matrix[index, column] = (1 + np.log(count)) * idf[column]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms > 0, norms, 1)

    return encode([ngrams(name) for name in queries]) @ encode(reference_ngrams).T


def sapbert_encoder(revision, device):
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    snapshot = Path(snapshot_download(SAPBERT, revision=revision, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(
        snapshot, local_files_only=True, use_safetensors=True, trust_remote_code=False,
    ).to(device).eval()
    if device == "cpu":
        torch.set_num_threads(4)

    def encode(texts):
        vectors = []
        with torch.inference_mode():
            for offset in range(0, len(texts), 32):
                tokens = tokenizer(
                    texts[offset:offset + 32], padding=True, truncation=True,
                    max_length=64, return_tensors="pt",
                ).to(device)
                embeddings = model(**tokens).last_hidden_state[:, 0]
                vectors.append(torch.nn.functional.normalize(embeddings, dim=1).cpu().numpy())
        return np.concatenate(vectors)

    return encode, {
        "model": SAPBERT, "revision": snapshot.name, "device": device,
        "pooling": "CLS", "max_tokens": 64,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }


def concept_scores(scores, references, concepts):
    by_concept = defaultdict(list)
    for index, name in enumerate(references):
        by_concept[name.concept].append(index)
    return np.stack([scores[:, by_concept[concept]].max(axis=1) for concept in concepts], axis=1)


def rank_scores(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    return np.argsort(order, axis=1) + 1


def score_catalogue(catalogue, query_sets, encode):
    references = sorted(catalogue)
    queries = sorted({name for subset in query_sets.values() for name in subset})
    if not references or not queries:
        raise ValueError("Benchmark needs a reference catalogue and eligible held-out queries")
    reference_texts = [name.text for name in references]
    query_texts = [name.text for name in queries]
    concepts = sorted({name.concept for name in references})
    lexical = lexical_scores(reference_texts, query_texts)
    scores = {"char_tfidf": concept_scores(lexical, references, concepts)}
    if encode:
        dense = encode(query_texts) @ encode(reference_texts).T
        scores["sapbert"] = concept_scores(dense, references, concepts)
        scores["reciprocal_rank_fusion"] = (
            1 / (60 + rank_scores(scores["char_tfidf"])) + 1 / (60 + rank_scores(scores["sapbert"]))
        )
    row_ids = {query: index for index, query in enumerate(queries)}
    column_ids = {concept: index for index, concept in enumerate(concepts)}
    for method, values in scores.items():
        ranks = rank_scores(values)
        tied = (values == values.max(axis=1, keepdims=True)).sum(axis=1) > 1
        for subset, query_list in query_sets.items():
            indices = [row_ids[name] for name in query_list]
            gold_ranks = ranks[indices, [column_ids[name.concept] for name in query_list]]
            yield {
                "query_set": subset, "method": method, "catalogue_concepts": len(concepts),
                "queries": len(query_list), "query_concepts": len({name.concept for name in query_list}),
                "top1": round(float(np.mean(gold_ranks <= 1)), 6) if len(gold_ranks) else None,
                "recall_at_3": round(float(np.mean(gold_ranks <= 3)), 6) if len(gold_ranks) else None,
                "recall_at_5": round(float(np.mean(gold_ranks <= 5)), 6) if len(gold_ranks) else None,
                "mrr": round(float(np.mean(1 / gold_ranks)), 6) if len(gold_ranks) else None,
                "top_score_ties": int(tied[indices].sum()),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sapbert", action="store_true", help="Use a locally cached Hugging Face snapshot")
    parser.add_argument("--revision", default=SAPBERT_REVISION)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    ingredient_path = args.input / "ingredient_rxnorm_atc.csv"
    brand_path = args.input / "brand_identity_reviewed.csv"
    experiments, versions = collect_names(ingredient_path, brand_path)
    encode, model_info = sapbert_encoder(args.revision, args.device) if args.sapbert else (None, None)
    metrics = []
    counts = {}
    for task, (catalogue, aliases) in experiments.items():
        catalogue = {name for name in catalogue if name.text}
        query_sets, counts[task] = get_queries(catalogue, aliases, args.seed)
        metrics.extend({"task": task, **row} for row in score_catalogue(catalogue, query_sets, encode))

    manifest = {
        "scope": "Candidate retrieval against closed PHC-linked public terminology catalogues",
        "seed": args.seed,
        "split": "Concept hash modulo five reserves bucket 0. Buckets 1–4 supply held-out queries. "
                 "All canonical names stay in the fixed candidate index. There is no query-based training or tuning.",
        "synthetic_queries": "One deterministic ASCII letter deletion, insertion, substitution or adjacent "
                             "transposition per operation per canonical name. Five ASCII letters required. "
                             "Reject known-name collisions and duplicate mutated text.",
        "natural_queries": "Unique RxNorm exact ingredient variants and unique, exact-product names recorded "
                           "in PHC which differ from the verified source name after normalization.",
        "normalization": "NFKC, case folding, split at non-alphanumeric characters, single spaces",
        "product_key": "Verified product name, manufacturer, source dosage form and ingredient strengths",
        "product_scope": "Brand forms with ambiguous natural queries are excluded. Matching is based on name only.",
        "lexical": "Reference-fitted TF-IDF over character n-grams of sizes 2–4, sublinear term frequency, cosine",
        "fusion": "Equal-weight reciprocal rank fusion with fixed rank constant 60" if encode else None,
        "tie_break": "Product key or RxCUI as text, ascending on equal scores",
        "rxnorm_versions": versions,
        "sapbert": model_info,
        "numpy": np.__version__,
        "inputs_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest() for path in (ingredient_path, brand_path)
        },
        "counts": counts,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(metrics)} benchmark rows to {args.output}")


if __name__ == "__main__":
    main()
