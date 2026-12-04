"""Search the local BDMedData registry and return a cited registration or a deferral."""
import argparse
from collections import defaultdict
import json

import faiss
import numpy as np
from langchain_core.runnables import RunnableLambda
from langsmith import tracing_context
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer

from bdmed_decisions import A, LocalSelector, MODEL, decision_reason, packet, unique_registration
from bdmed_vectors import CACHE, CATALOG, QUERY_PREFIX, catalogue_index, encode, load_encoder, passage
from build_phc_catalog_candidates import BrandIndex, CATALOG_URL, normalize, read_catalog


CROSS = "ncbi/MedCPT-Cross-Encoder"
CROSS_REVISION = "71caf65d4927987813984f54c284405a13fcca49"
DEPTH, POOL, RRF_K = 40, 12, 60


def record(product):
    return {"catalog_serial": product.serial, "catalog_brand": product.brand,
            "catalog_form": product.dosage_form, "catalog_strength": product.strength,
            "catalog_generic": product.generic, "catalog_manufacturer": product.manufacturer,
            "catalog_dar": product.dar}


class CrossEncoder:
    def __init__(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        opts = dict(revision=CROSS_REVISION, local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(CROSS, **opts)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            CROSS, use_safetensors=False, weights_only=True, **opts).eval()

    def scores(self, query, passages):
        import torch

        results = []
        with torch.inference_mode():
            for start in range(0, len(passages), 16):
                batch = passages[start:start + 16]
                inputs = self.tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                        max_length=256, return_tensors="pt")
                results.extend(self.model(**inputs).logits[:, 0].tolist())
        return results


class Registry:
    def __init__(self, catalog=CATALOG, cache=CACHE, threads=6):
        self.products, _ = read_catalog(catalog)
        self.records = [record(p) for p in self.products]
        self.serials = [p.serial for p in self.products]
        self.serial_order = np.asarray([int(s) for s in self.serials])
        if len(set(self.serials)) != len(self.products):
            raise ValueError("Duplicate BDMedData serial in the pinned registry")
        self.docs = [passage(p) for p in self.products]
        self.family = defaultdict(list)
        for i, p in enumerate(self.products):
            key = A.brand_key(p.brand, p.strength)
            if key:
                self.family[key].append(i)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, dtype=np.float32)
        self.brand_vectors = self.char.fit_transform([normalize(p.brand) for p in self.products])
        self.all_char = clone(self.char)
        self.all_char_vectors = self.all_char.fit_transform(self.docs)
        self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b\w+\b",
                                    dtype=np.float32)
        self.word_vectors = self.word.fit_transform(self.docs)
        self.encoder = load_encoder(threads)
        faiss.omp_set_num_threads(threads)
        self.vectors = catalogue_index(self.products, self.encoder, cache)
        self.cross = CrossEncoder()
        self.legacy = BrandIndex(self.products)
        self.chain = RunnableLambda(self._candidates) | RunnableLambda(self._rerank)

    def _candidates(self, query):
        text = query.get("text") or " | ".join(query[k] for k in ("brand", "form", "strength"))
        if query.get("text"):
            sparse = self.word_vectors @ self.word.transform([text]).T
        else:
            sparse = self.brand_vectors @ self.char.transform([normalize(query["brand"])]).T
        lexical = np.lexsort((self.serial_order, -sparse.toarray().ravel()))[:DEPTH].tolist()
        vector = encode(self.encoder, [text], QUERY_PREFIX)
        # Sort all exact inner products once to break ties by catalogue serial, including boundary ties.
        distances, ids = self.vectors.search(vector, self.vectors.ntotal)
        order = np.lexsort((self.serial_order[ids[0]], -distances[0]))[:DEPTH]
        dense = ids[0, order].tolist()
        scores = defaultdict(float)
        for ranked in (lexical, dense):
            for rank, index in enumerate(ranked, 1):
                scores[index] += 1 / (RRF_K + rank)
        fused = sorted(scores, key=lambda i: (-scores[i], self.serial_order[i]))
        return query, text, lexical, dense, fused

    def _rerank(self, candidates):
        query, text, lexical, dense, fused = candidates
        pool = fused[:POOL]
        scores = dict(zip(pool, self.cross.scores(text, [self.docs[i] for i in pool])))
        cross = sorted(pool, key=lambda i: -scores[i])
        if query.get("text"):
            return {"visible": [self.records[i] for i in cross[:5]], "family": [], "ranks": {}}
        brand, form, strength = (query[k] for k in ("brand", "form", "strength"))
        brand_key = A.brand_key(brand, strength)
        family = self.family.get(brand_key, [])
        family_set = set(family)
        form_key, release = A.form_family(form), A.release_type(brand, form)

        def fields(i):
            p = self.products[i]
            relation = A.strength_relation(strength, p.strength)
            return (i in family_set, A.form_family(p.dosage_form) == form_key,
                    A.release_type(p.brand, p.dosage_form) == release, relation == "same", relation == "partial")

        # Preserve rank within ties. Every exact brand-family rival remains visible to the final check.
        def by_fields(ranked):
            joined = dict.fromkeys([*ranked, *family])
            return sorted(joined, key=fields, reverse=True)

        spelling_fields = by_fields(lexical)
        hybrid = by_fields(cross)
        # A misspelled brand has no verified family. Offer dense neighbours for source review.
        routed = spelling_fields if family else dense
        ranks = {"brand_char_tfidf": lexical, "openmed_faiss": dense, "reciprocal_rank_fusion": fused,
                 "medcpt_rerank": cross, "fields_lexical": spelling_fields, "fields_rrf": by_fields(pool),
                 "fields_medcpt": hybrid, "routed": routed}
        for method, vectorizer, matrix in (("all_fields_word_tfidf", self.word, self.word_vectors),
                                           ("all_fields_char_tfidf", self.all_char, self.all_char_vectors)):
            values = (matrix @ vectorizer.transform([text]).T).toarray().ravel()
            ranks[method] = np.lexsort((self.serial_order, -values))[:5]
        ranks = {method: [self.serials[i] for i in ranked[:5]] for method, ranked in ranks.items()}
        ranks["existing_catalogue"] = [row[1].serial for row in self.legacy.retrieve(brand, form, strength)[:5]]
        return {"visible": [self.records[i] for i in routed[:5]],
                "family": [self.records[i] for i in family], "ranks": ranks}

    def retrieve(self, query):
        with tracing_context(enabled=False):
            return self.chain.invoke(query)

    def answer(self, query, selector):
        result = self.retrieve(query)
        if query.get("text"):
            return {"evidence": result["visible"], "source": CATALOG_URL}
        selected = selector(query, result["visible"])["serial"]
        valid = unique_registration(query, result["family"])
        chosen = next((r for r in result["visible"] if r["catalog_serial"] == selected == valid), None)
        return {"decision": "found" if chosen else "defer", "registration": chosen,
                "reason": decision_reason(query, result["family"], selected),
                "model_choice": selected, "evidence": packet(query, result["visible"])["records"],
                "source": CATALOG_URL}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--brand", help="Recorded product name for a source-checked model decision")
    mode.add_argument("--text", help="Free-text evidence search across all products")
    parser.add_argument("--form", default="")
    parser.add_argument("--strength", default="")
    parser.add_argument("--model", default=MODEL)
    args = parser.parse_args()
    registry = Registry()
    query = {"text": args.text} if args.text else {"brand": args.brand, "form": args.form, "strength": args.strength}
    print(json.dumps(registry.answer(query, None if args.text else LocalSelector(args.model)),
                     indent=2, ensure_ascii=False))
