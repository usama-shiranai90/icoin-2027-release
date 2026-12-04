"""Count what the flagged omission visits documented when they have no medication line.

Table I flags a visit when the trigger is met, every medication line is resolved and the drug class is absent. A visit
with no medication line meets that definition, so the flag can reflect advice only, or an order written in the advice
field. This groups the flagged visits by documentation status and repeats each rate among visits with at least one
medication line. It writes aggregate counts only. From the repository root, in the environment that reads the private
caches:

    PYTHONPATH=src python scripts/prescribing/omission_documentation.py
"""
import json

import pandas as pd

from rx_xai.audit_omissions import PERIODS, build_evidence, reconcile, summarize
from rx_xai.config import ROOT
from rx_xai.phc_label_confidence import OUT as CONFIDENCE, PRIVATE, SOURCE_SNAPSHOT, documentation, sha256

ARCHIVED = ROOT / "outputs" / "research_private" / "rx_v2_atc" / "cohort.pkl"
TABLE = ROOT / "outputs" / "phc_followup" / "hearts_audit" / "omission_documentation.csv"
WITHOUT_LINES = ("documented_without_medication", "medication_in_advice_text", "empty_prescription")


def count(mapping, cohort, charts):
    status, _ = documentation(cohort, charts["prescriptions"], charts["advice"])
    evidence = build_evidence(cohort)
    evidence = evidence[evidence["status"].isin(["flagged", "assessable_no_flag"])]
    evidence = evidence.assign(flagged=evidence["status"].eq("flagged"), documented=evidence["consultation_id"].map(status))
    for rule, group in evidence.groupby("rule", sort=False):
        for period in PERIODS:
            visits = group if period == "all" else group[group["period"].eq(period)]
            flagged, with_lines = visits[visits["flagged"]], visits[visits["documented"].eq("medication_lines")]
            if not visits.loc[~visits.index.isin(with_lines.index), "flagged"].all():
                raise ValueError(f"A visit without a medication line has a {rule} recorded.")
            yield {"mapping": mapping, "rule": rule, "period": period, "flagged": len(flagged), "assessable": len(visits),
                   **{f"flagged_{name}": int(flagged["documented"].eq(name).sum()) for name in WITHOUT_LINES},
                   "with_lines_flagged": int(with_lines["flagged"].sum()), "with_lines_assessable": len(with_lines),
                   "with_lines_flagged_pct": 100 * with_lines["flagged"].mean()}


def main():
    manifest = json.loads((CONFIDENCE / "manifest.json").read_text(encoding="utf-8"))["inputs_sha256"]
    for path in (PRIVATE / "cohort.pkl", SOURCE_SNAPSHOT):
        if sha256(path) != manifest[path.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Source differs from its recorded version: {path}")
    charts = pd.read_pickle(SOURCE_SNAPSHOT)
    initial = pd.read_pickle(ARCHIVED)["consultations"]
    published = pd.read_csv(ROOT / "outputs" / "rx_v2_atc" / "tables" / "e6_quality_indicators.csv")
    reconcile(summarize(build_evidence(initial)), published)
    expanded = pd.read_pickle(PRIVATE / "cohort.pkl")["consultations"]
    table = pd.DataFrame([*count("initial", initial, charts), *count("expanded", expanded, charts)])
    table.to_csv(TABLE, index=False, float_format="%.4f", lineterminator="\n")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
