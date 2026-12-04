"""Compare the strict-chronology refit with the v1 run on the same 2,732 historical evaluation consultations.

The strict run (PHC_CHRONOLOGY=strict) dropped the training and validation consultations whose last recorded order
was created in a later partition period than the check-up. The evaluation set and its labels are unchanged, so each
arm's ensemble is compared with its v1 fit by a paired patient bootstrap. GPU training is not bit-for-bit
deterministic and LightGBM ran on four threads without its deterministic option, so a difference combines the
exclusion with run-to-run variation.

    PYTHONPATH=src python scripts/prescribing/compare_strict_chronology.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rx_xai import metrics  # noqa: E402

PRIVATE = ROOT / "outputs" / "research_private" / "phc_medication_normalization"
V1, STRICT = PRIVATE / "v1", PRIVATE / "v1_strict_chronology"
OUT = ROOT / "outputs" / "phc_followup" / "medication_normalization" / "v1" / "model_data" / "strict_chronology"
ARMS = ("prevalence", "structured_logistic", "char_logistic", "char_lightgbm", "rxformer", "rxformer_no_text",
        "bilstm", "hf_frozen", "hf_lora_r8")
SEEDS = (2026, 2027, 2028, 2029, 2030)


def ensemble(folder, arm):
    stack = []
    for seed in SEEDS:
        with np.load(folder / "runs" / arm / f"{seed}.npz") as bundle:
            stack.append(bundle["test"])
    return np.mean(stack, axis=0)


def main(n_boot=1000):
    v1 = pd.read_pickle(V1 / "frozen.pkl")["data"]["test"]
    strict = pd.read_pickle(STRICT / "frozen.pkl")["data"]["test"]
    if not v1.index.equals(strict.index) or not np.array_equal(np.nan_to_num(v1.y, nan=-1), np.nan_to_num(strict.y, nan=-1)):
        raise ValueError("The strict run must evaluate the same consultations and labels as v1.")
    rows = []
    for arm in ARMS:
        old, new = ensemble(V1, arm), ensemble(STRICT, arm)
        for metric in ("macro_auprc", "macro_auroc"):
            delta, low, high, _ = metrics.paired_difference(v1.y, new, old, v1.patient, metric=metric, n_boot=n_boot)
            rows.append({"arm": arm, "metric": metric, "v1": metrics.summary(v1.y, old)[metric],
                         "strict_chronology": metrics.summary(v1.y, new)[metric],
                         "strict_minus_v1": delta, "low": low, "high": high})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison_with_v1.csv", index=False, float_format="%.6g")
    manifest = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    (OUT / "comparison_manifest.json").write_text(json.dumps({
        "evaluation_consultations": int(len(v1.index)), "bootstrap_patient_draws": n_boot,
        "excluded_boundary_consultations": manifest["chronology"]["last_order_crosses_partition_period"],
        "note": "paired patient bootstrap of the strict fit minus the v1 fit, same labels",
    }, indent=2) + "\n", encoding="utf-8")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
