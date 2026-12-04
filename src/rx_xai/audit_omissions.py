"""Replay the three ICOIN omission indicators and trace them to recorded evidence."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import pandas as pd

from .config import ROOT

RULESET_VERSION = "phc-omission-proxies-v1"
PERIODS = ("all", "train", "test")
SBP_MIN, DBP_MIN = 160, 100
PPG_MIN, FPG_MIN = 300, 200
STATIN_AGE_MIN = 40


class OmissionRule(NamedTuple):
    key: str
    indicator: str
    drug_class: str
    fields: tuple[str, ...]
    trigger: str
    guidance: str
    stored_event_is_presence: bool = False


RULES = (
    OmissionRule(
        "antihypertensive", "No antihypertensive when BP >= 160/100 (treatment gap)", "antihypertensive",
        ("bp_sys", "bp_dia"), f"SBP >= {SBP_MIN} or DBP >= {DBP_MIN} mmHg",
        "https://www.ncbi.nlm.nih.gov/books/NBK573627/",
    ),
    OmissionRule(
        "antidiabetic", "No antidiabetic when glucose >= 300 PBS / >= 200 FBS (treatment gap)", "antidiabetic",
        ("blood_glucose_PBS", "blood_glucose_FBS"),
        f"Post-prandial glucose >= {PPG_MIN} or fasting glucose >= {FPG_MIN} mg/dL",
        "https://doi.org/10.2337/dc24-S002",
    ),
    OmissionRule(
        "statin", "Statin when antidiabetic prescribed, age >= 40", "lipid_lowering",
        ("age_exact", "antidiabetic"), f"Age >= {STATIN_AGE_MIN} years and a recorded antidiabetic",
        "https://doi.org/10.2337/dc24-S010", stored_event_is_presence=True,
    ),
)


def severe_blood_pressure(consultations):
    """An observed systolic or diastolic reading crosses the PHC audit cutoff."""
    return (consultations["bp_sys"].astype("Float64").ge(SBP_MIN)
            | consultations["bp_dia"].astype("Float64").ge(DBP_MIN))


def _unresolved_medications(consultations):
    # Older aggregate callers provided already-resolved data without this column.
    if "label_unknown" not in consultations:
        return pd.Series(False, index=consultations.index)
    return consultations["label_unknown"].astype("boolean").fillna(True)


def _recorded(consultations, drug_class, unresolved):
    presence = consultations[drug_class].astype("boolean")
    return presence.mask(unresolved & presence.eq(False), pd.NA)


def _assessments(consultations, unresolved):
    glucose = (consultations["blood_glucose_PBS"].astype("Float64").ge(PPG_MIN)
               | consultations["blood_glucose_FBS"].astype("Float64").ge(FPG_MIN))
    statin = (consultations["age_exact"].astype("Float64").ge(STATIN_AGE_MIN)
              & _recorded(consultations, "antidiabetic", unresolved))
    for rule, trigger in zip(RULES, (severe_blood_pressure(consultations), glucose, statin), strict=True):
        recorded = _recorded(consultations, rule.drug_class, unresolved)
        assessable = (trigger & ~unresolved & recorded.notna()).fillna(False)
        yield rule, trigger, recorded, assessable


def historical_criteria(consultations):
    """Yield the existing E6 indicator names, denominators and event masks."""
    unresolved = _unresolved_medications(consultations)
    for rule, _, recorded, assessable in _assessments(consultations, unresolved):
        event = recorded if rule.stored_event_is_presence else ~recorded
        yield rule.indicator, assessable, event.fillna(False)


def build_evidence(consultations):
    """Return private rule states and only the fields used by each rule.

    A known trigger failure is outside the criterion. An unknown trigger or an
    unresolved medication list leaves a possible omission unassessable.
    """
    if "label_unknown" not in consultations:
        raise ValueError("The evidence ledger requires the cohort's label_unknown field.")
    if not consultations.index.is_unique or consultations.index.hasnans:
        raise ValueError("Each consultation needs a unique, nonmissing index key.")

    unresolved = _unresolved_medications(consultations)
    tables = []
    for rule, trigger, recorded, assessable in _assessments(consultations, unresolved):
        status = pd.Series("not_assessable", index=consultations.index)
        status = status.mask(trigger.eq(False).fillna(False), "outside_criterion")
        status = status.mask(assessable & recorded, "assessable_no_flag")
        status = status.mask(assessable & ~recorded, "flagged")
        tables.append(consultations.loc[:, list(rule.fields)].assign(
            consultation_id=consultations.index, period=consultations["period"],
            rule=rule.key, ruleset_version=RULESET_VERSION, trigger_definition=rule.trigger,
            guidance=rule.guidance, trigger_met=trigger, unresolved_medication=unresolved,
            target_class=rule.drug_class, target_recorded=recorded, status=status,
        ))
    return pd.concat(tables, ignore_index=True)


def summarize(evidence):
    """Aggregate as omission flags, including for the statin co-prescribing indicator."""
    rows = []
    for period in PERIODS:
        period_evidence = evidence if period == "all" else evidence.loc[evidence["period"].eq(period)]
        for rule in RULES:
            statuses = period_evidence.loc[period_evidence["rule"].eq(rule.key), "status"]
            flagged = int(statuses.eq("flagged").sum())
            assessable = flagged + int(statuses.eq("assessable_no_flag").sum())
            rows.append({"indicator": rule.indicator, "period": period, "denominator": assessable, "flagged": flagged})
    return pd.DataFrame(rows)


def reconcile(summary, historical):
    """Fail if any denominator or flag count diverges from the manuscript source."""
    keys = ["indicator", "period"]
    expected = historical.loc[historical["indicator"].isin(rule.indicator for rule in RULES)].copy()
    presence = expected["indicator"].isin(rule.indicator for rule in RULES if rule.stored_event_is_presence)
    expected["flagged"] = expected["events"].where(~presence, expected["denominator"] - expected["events"])
    actual = summary.set_index(keys)
    expected = expected.set_index(keys)
    if not actual.index.is_unique or not expected.index.is_unique:
        raise ValueError("Each E6 indicator and period must have one row.")
    mismatch = actual.ne(expected.reindex_like(actual)).any(axis=1)
    if mismatch.any():
        raise ValueError(f"Counts differ from the saved E6 table for {list(actual.index[mismatch])}.")


def _write_evidence(evidence, path: Path):
    # Write adjacent to the destination so concurrent readers see a complete file.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        evidence.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-private", action="store_true", help="Save consultation-level traces in the private ATC cache")
    args = parser.parse_args(argv)
    private = ROOT / "outputs" / "research_private" / "rx_v2_atc"
    cache = private / "cohort.pkl"
    if not cache.is_file():
        parser.error("The local ATC cohort cache is required at outputs/research_private/rx_v2_atc/cohort.pkl.")
    cohort = pd.read_pickle(cache)["consultations"]
    evidence = build_evidence(cohort)
    summary = summarize(evidence)
    historical = pd.read_csv(ROOT / "outputs" / "rx_v2_atc" / "tables" / "e6_quality_indicators.csv")
    reconcile(summary, historical)
    names = {rule.indicator: f"No {rule.key} recorded" for rule in RULES}
    print(summary.assign(indicator=summary["indicator"].map(names)).to_string(index=False))
    if args.write_private:
        _write_evidence(evidence, private / "omission_evidence.csv")


if __name__ == "__main__":
    main()
