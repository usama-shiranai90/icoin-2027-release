"""Replay the frozen HEARTS audit and add patient-clustered intervals."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rx_xai import hearts_audit as audit

SEED = 20261126
DRAWS = 2000
TABLES = (
    "indicators.csv", "assessability.csv", "initiation_agents.csv", "severe_initiations.csv",
    "prescription_timing.csv", "v1_omission_sensitivity.csv", "v1_omission_transitions.csv",
)


def clustered_intervals(states, cohort, expected):
    rng = np.random.default_rng(SEED)
    expected = expected.set_index(["period", "indicator"])
    rows = []
    for period, mask in audit.period_masks(cohort):
        for indicator in audit.INDICATORS:
            values = states.loc[mask, indicator]
            eligible = values.str.startswith(("concordant", "departure"))
            correct = values.loc[eligible].str.startswith("concordant").astype(int)
            by_patient = correct.groupby(cohort.loc[correct.index, "patient_id"]).agg(["sum", "size"])
            numerators, denominators = by_patient.to_numpy().T
            concordant, assessable, patients = int(numerators.sum()), int(denominators.sum()), len(by_patient)
            point = expected.loc[(period, indicator)]
            if (concordant, assessable) != (point["concordant"], point["assessable"]):
                raise ValueError(f"Patient grouping changes the audit counts for {period} / {indicator}")
            low = high = np.nan
            if patients >= 2 and 0 < concordant < assessable:
                estimates = []
                for start in range(0, DRAWS, 250):
                    sample = rng.integers(patients, size=(min(250, DRAWS - start), patients))
                    estimates.extend(100 * numerators[sample].sum(axis=1) / denominators[sample].sum(axis=1))
                low, high = np.quantile(estimates, [0.025, 0.975])
            rows.append({"period": period, "indicator": indicator, "assessable_patients": patients,
                         "assessable_consultations": assessable, "concordant": concordant,
                         "unassessable_consultations": int(point["unassessable"]),
                         "concordant_pct": point["concordant_pct"], "patient_ci_low_pct": low,
                         "patient_ci_high_pct": high})
    return pd.DataFrame(rows)


def main():
    output, private = audit.OUT, audit.PRIVATE_OUT
    original = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for source, digest in original["inputs"].items():
        if audit.sha256(ROOT / source) != digest:
            raise ValueError(f"Frozen audit input changed: {source}")
    with TemporaryDirectory(dir=private) as directory:
        temporary = Path(directory)
        audit.OUT = audit.PRIVATE_OUT = temporary
        try:
            audit.run(write_private=True)
        finally:
            audit.OUT, audit.PRIVATE_OUT = output, private
        for table in TABLES:
            pd.testing.assert_frame_equal(pd.read_csv(temporary / table), pd.read_csv(output / table),
                                          check_dtype=False)
        states_name = "consultation_states.csv"
        states = pd.read_csv(temporary / states_name, index_col="checkup_id")
        archived_states = pd.read_csv(private / states_name, index_col="checkup_id")
        pd.testing.assert_frame_equal(states, archived_states, check_dtype=False)
        cohort = pd.read_pickle(audit.V1_COHORT)["consultations"]
        pd.testing.assert_index_equal(states.index, cohort.index)
        if cohort["patient_id"].isna().any():
            raise ValueError("Consultations are missing patient groups")
        intervals = clustered_intervals(states, cohort, pd.read_csv(output / "indicators.csv"))
    intervals_path = output / "patient_clustered_intervals.csv"
    audit.write_csv(intervals, intervals_path)
    manifest = {"verified_utc": datetime.now(timezone.utc).isoformat(), "ruleset": audit.RULESET_VERSION,
                "inputs_sha256": original["inputs"], "private_consultation_states_replayed": len(states),
                "replayed_aggregate_tables_sha256": {name: audit.sha256(output / name) for name in TABLES},
                "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "patients with assessable visits per indicator and period",
                              "method": "95% percentile, undefined for zero or complete concordance or fewer than two patients"},
                "patient_clustered_intervals_sha256": audit.sha256(intervals_path)}
    (output / "replay_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(TABLES)} aggregate tables and {len(states):,} consultation states.")
    print(intervals.loc[intervals["period"].isin({"2018-2019", "2020-2025"}) & intervals["indicator"].isin({"HA1", "HA2", "HA7"})]
          .to_string(index=False))


if __name__ == "__main__":
    main()
