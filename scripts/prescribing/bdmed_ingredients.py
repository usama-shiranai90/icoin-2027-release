"""Search BDMedData generic names by ingredient alias using local SapBERT embeddings."""
import argparse
from collections import defaultdict
import json

import faiss
import numpy as np

import benchmark_medication_retrieval as names
from bdmed_vectors import CATALOG
from benchmark_bdmed_rag import OUT, save_rows
from build_phc_catalog_candidates import CATALOG_SHA256, CATALOG_URL, read_catalog


class IngredientSearch:
    def __init__(self):
        products, _ = read_catalog(CATALOG)
        self.products = defaultdict(list)
        for p in products:
            if "+" not in p.generic and names.normalize(p.generic):
                self.products[names.normalize(p.generic)].append(p)
        self.terms = sorted(self.products)
        self.encode, self.model = names.sapbert_encoder(names.SAPBERT_REVISION, "cpu")
        self.index = faiss.IndexFlatIP(768)
        self.index.add(np.ascontiguousarray(self.encode(self.terms), dtype=np.float32))

    def rankings(self, queries):
        lexical = names.lexical_scores(self.terms, queries)
        scores, ids = self.index.search(np.ascontiguousarray(self.encode(queries), dtype=np.float32), len(self.terms))
        dense = np.empty_like(scores)
        np.put_along_axis(dense, ids, scores, axis=1)
        fusion = 1 / (60 + names.rank_scores(lexical)) + 1 / (60 + names.rank_scores(dense))
        return {method: np.argsort(-values, axis=1, kind="stable")[:, :5]
                for method, values in (("char_tfidf", lexical), ("sapbert_faiss", dense), ("rank_fusion", fusion))}

    def search(self, name):
        ranked = self.rankings([names.normalize(name)])["sapbert_faiss"][0]
        hits = []
        for pos in ranked:
            rows = self.products[self.terms[pos]]
            hits.append({"generic": rows[0].generic, "registrations": len(rows),
                         "examples": [{"serial": p.serial, "brand": p.brand, "form": p.dosage_form,
                                       "strength": p.strength} for p in rows[:3]]})
        return {"query": name, "source": CATALOG_URL, "ingredient_candidates": hits}


def benchmark(engine, out):
    rxnorm = names.INPUT / "ingredient_rxnorm_atc.csv"
    ex, versions = names.collect_names(rxnorm, names.INPUT / "brand_identity_reviewed.csv")
    canonical, aliases = ex["rxnorm_ingredient"]
    # The reference map is used for scoring only. The index has no RxNorm synonyms or identifiers.
    owners = names.text_owners(canonical | aliases)
    anchored = {n.concept for n in canonical if n.text in engine.products and owners[n.text] == {n.concept}}
    original = names.get_queries(canonical, aliases, names.SEED)[0]["natural_alias"]
    eligible = [q for q in original if q.concept in anchored and q.text not in engine.products]
    methods = engine.rankings([q.text for q in eligible])
    rows, summary = [], []
    for method, rankings in methods.items():
        ranks = []
        for query, result in zip(eligible, rankings):
            rank = next((i for i, pos in enumerate(result, 1)
                         if owners.get(engine.terms[pos]) == {query.concept}), 0)
            ranks.append(rank)
            rows.append({"query": query.text, "rxcui": query.concept, "method": method,
                         "first_candidate": engine.terms[result[0]], "rank_within_five": rank})
        summary.append({"method": method, "queries": len(ranks), "unique_rxcuis": len({q.concept for q in eligible}),
                        "first": ranks.count(1), "within_five": sum(bool(r) for r in ranks),
                        "mrr_at_5": round(sum(1 / r for r in ranks if r) / len(ranks), 4)})
    save_rows(out / "ingredient_ranks.csv", rows)
    save_rows(out / "ingredient_summary.csv", summary)
    from bdmed_decisions import A
    A.write_json(out / "ingredient_manifest.json", {"model": engine.model, "catalog_sha256": CATALOG_SHA256,
                 "input_sha256": A.sha256_file(rxnorm), "rxnorm_version": versions, "all_prior_aliases": len(original),
                 "candidate_names": len(engine.terms), "eligible": len(eligible), "eligibility":
                 "Distinct recorded alias absent as a registry name, with an unambiguously mapped canonical "
                 "RxNorm IN name present in the registry. A hit is any registry name uniquely mapped to that RxCUI."})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ingredient")
    mode.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    engine = IngredientSearch()
    if args.benchmark:
        benchmark(engine, OUT)
    else:
        print(json.dumps(engine.search(args.ingredient), indent=2, ensure_ascii=False))
