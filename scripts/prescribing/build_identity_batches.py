"""Split the drug-identity review queue into verification batches for public-source lookup.

Reads the coding-audit review queue (brand + dosage form + recorded strength, aggregate line counts; no patient data)
and writes outputs/drug_identity/inventory.csv plus one batch file per verifier. Scope: every product of the brands
that together cover 95% of drug lines, plus every complaint-inferred or unmapped product. Rows of one brand stay in one
batch so each brand is looked up once. A random 20% of brands also go to an independent second-review batch.

    python scripts/prescribing/build_identity_batches.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
QUEUE = ROOT / "outputs" / "research_private" / "coding_audit" / "drug_identity_review.csv"
OUT = ROOT / "outputs" / "drug_identity"
COVERAGE = 0.95
N_BATCHES = 6
SECOND_REVIEW_SHARE = 0.20
SEED = 2026
COLUMNS = ["review_key", "brand", "dosage_form", "recorded_strength", "lines", "prescriptions", "stored_categories",
           "legacy_classes", "legacy_bases", "source_ingredients"]


def main():
    q = pd.read_csv(QUEUE, dtype=str, keep_default_na=False)
    q = q[q["brand_key"].ne("")].copy()
    q["lines"] = q["lines"].astype(int)
    by_brand = q.groupby("brand_key")["lines"].sum().sort_values(ascending=False)
    share = by_brand.cumsum() / by_brand.sum()
    top = set(share.index[: int((share < COVERAGE).sum()) + 1])
    flagged = set(q.loc[q["legacy_bases"].str.contains("inferred|unmapped"), "brand_key"])
    scope = q[q["brand_key"].isin(top | flagged)].copy()
    scope["scope_reason"] = np.where(scope["brand_key"].isin(top), f"top brands to {COVERAGE:.0%} of lines",
                                     "complaint-inferred or unmapped")

    # Greedy balance of brands across batches by number of products.
    brands = scope.groupby("brand_key").size().sort_values(ascending=False)
    load, assign = [0] * N_BATCHES, {}
    for brand, n in brands.items():
        k = int(np.argmin(load))
        assign[brand], load[k] = k + 1, load[k] + n
    scope["batch"] = scope["brand_key"].map(assign)
    rng = np.random.default_rng(SEED)
    second = set(rng.choice(sorted(brands.index), size=int(round(SECOND_REVIEW_SHARE * len(brands))), replace=False))
    scope["second_review"] = scope["brand_key"].isin(second)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "batches").mkdir(exist_ok=True)
    scope = scope.sort_values(["batch", "brand_key", "lines"], ascending=[True, True, False])
    scope[COLUMNS + ["scope_reason", "batch", "second_review"]].to_csv(OUT / "inventory.csv", index=False,
                                                                      encoding="utf-8")
    for b in range(1, N_BATCHES + 1):
        scope.loc[scope["batch"].eq(b), COLUMNS].to_csv(OUT / "batches" / f"batch_{b}_input.csv", index=False)
    scope.loc[scope["second_review"], COLUMNS].to_csv(OUT / "batches" / "second_review_input.csv", index=False)
    print("products", len(scope), "brands", len(brands), "lines covered", int(scope["lines"].sum()), "of",
          int(q["lines"].sum()), "| per batch", [int(x) for x in load], "| second review products",
          int(scope["second_review"].sum()), "brands", len(second))


if __name__ == "__main__":
    main()
