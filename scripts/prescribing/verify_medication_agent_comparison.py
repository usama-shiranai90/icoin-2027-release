"""Check completeness and summarize two models scored on the same medication excerpts."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rx_xai import medication_agent as pilot

REFERENCE = "medgemma:latest"
QWEN = "hf.co/ggml-org/Qwen3.5-4B-GGUF:Q4_K_M"


def verify_calls(model, lock):
    run = pilot.RUNS / pilot.model_slug(model)
    extraction = {}
    paths = [run / f"{split}_extract.jsonl" for split in ("dev", "test")]
    for split, path in zip(("dev", "test"), paths):
        by_case = {case["case_id"]: case for case in pilot.load_cases(split)}
        calls = pilot.read_jsonl(path)
        extraction[split] = {call["case_id"]: call for call in calls}
        if len(calls) != len(by_case) or set(extraction[split]) != set(by_case):
            raise ValueError(f"Incomplete or duplicate {split} calls")
        for key, call in extraction[split].items():
            expected_hash = pilot.sha256_text(pilot.extraction_message(by_case[key]))
            if (call["input_sha256"] != expected_hash or call["model"] != model or
                    call["prompt_sha256"] != pilot.EXTRACT_HASH or call["meta"]["error"]):
                raise ValueError(f"Mismatched or failed extraction for {key}")
    verifier_path = run / f"test_llm_verify_of_{pilot.model_slug(model)}.jsonl"
    verifier = pilot.read_jsonl(verifier_path)
    supported = {key for key, call in extraction["test"].items()
                 if (call.get("parsed") or {}).get("status") == "supported"}
    if len(verifier) != len(supported) or {call["case_id"] for call in verifier} != supported:
        raise ValueError("Verifier coverage differs from supported test extractions")
    for call in verifier:
        if call["prompt_sha256"] != pilot.VERIFY_HASH or call["meta"]["error"]:
            raise ValueError(f"Mismatched or failed verifier call for {call['case_id']}")
    if min(call["utc"] for call in extraction["test"].values())[:19] < lock["locked_utc"][:19]:
        raise ValueError("At least one held-out Qwen call predates its comparison lock")
    return [*paths, verifier_path]


def compare(reference, challenger):
    keys = ["case_id", "arm"]
    reference = reference.set_index(keys).sort_index()
    challenger = challenger.set_index(keys).sort_index()
    if not reference.index.is_unique or not challenger.index.is_unique:
        raise ValueError("Decision rows must be unique by case and arm")
    columns = ["stratum", "expected", "review_key", "recorded_brand", "recorded_form", "recorded_strength"]
    pd.testing.assert_frame_equal(reference[columns], challenger[columns])
    rows = []
    for arm in pilot.ARMS:
        base = reference.xs(arm, level="arm")
        new = challenger.xs(arm, level="arm")
        answerable = base["expected"].eq("accept")
        for measure, mask, labels in (
            ("correct acceptance on answerable cases", answerable, {"correct_accept"}),
            ("false acceptance on abstain-expected cases", ~answerable, {"false_accept"}),
            ("erroneous acceptance across all cases", pd.Series(True, index=base.index), {"false_accept", "wrong_accept"}),
        ):
            old_hit = base.loc[mask, "outcome"].isin(labels)
            new_hit = new.loc[mask, "outcome"].isin(labels)
            rows.append({"arm": arm, "measure": measure, "cases": int(mask.sum()),
                         "medgemma_count": int(old_hit.sum()), "comparator_count": int(new_hit.sum()),
                         "medgemma_only": int((old_hit & ~new_hit).sum()),
                         "comparator_only": int((new_hit & ~old_hit).sum())})
    return pd.DataFrame(rows)


LOCKED_MODULE = pilot.PILOT / "locked_code" / "medication_agent_locked_f00732a1.py"


def unchanged_outcomes(locked_path, amended_path):
    """Case-arm rows whose decision, outcome or identity verdict differs between locked and amended scoring."""
    keys, columns = ["case_id", "arm"], ["accepted", "outcome", "identity_ok", "product_ok"]
    locked = pilot.read_csv(locked_path).set_index(keys)[columns].sort_index()
    amended = pilot.read_csv(amended_path).set_index(keys)[columns].sort_index()
    if not locked.index.equals(amended.index):
        raise ValueError(f"Locked and amended decisions cover different case-arm rows: {amended_path}")
    return int((locked != amended).any(axis=1).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=QWEN)
    parser.add_argument("--scoring", choices=("amended", "locked"), default="amended",
                        help="amended: amendment 1 decisions (pair-level verifier); locked: the original decisions")
    args = parser.parse_args()
    directory = pilot.PILOT / "comparators" / pilot.model_slug(args.model)
    lock_path = directory / "comparison_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    # The module hash in both locks is the archived copy; the live module carries amendment 1.
    source_paths = {"module": LOCKED_MODULE, "original_protocol_lock": pilot.PILOT / "protocol_lock.json",
                    "dev_cases": pilot.CASES / "dev.jsonl", "test_cases": pilot.CASES / "test.jsonl"}
    if lock["model"] != args.model or any(pilot.sha256_file(path) != lock[f"{key}_sha256"]
                                         for key, path in source_paths.items()):
        raise ValueError("Comparator inputs differ from the locked evidence")
    calls = verify_calls(args.model, lock)
    locked_reference, locked_comparison = pilot.PILOT / "decisions_test.csv", directory / "decisions_test.csv"
    record = {"reference": REFERENCE, "comparator": args.model, "expected_case_inputs_replayed": True,
              "scoring": args.scoring}
    if args.scoring == "locked":
        reference_path, comparison_path, folder = locked_reference, locked_comparison, directory
    else:
        folder = pilot.AMENDMENT / f"comparison_{pilot.model_slug(args.model)}"
        reference_path = pilot.AMENDMENT / pilot.model_slug(REFERENCE) / "decisions_test.csv"
        comparison_path = pilot.AMENDMENT / pilot.model_slug(args.model) / "decisions_test.csv"
        record["amended_module_sha256"] = pilot.sha256_file(Path(pilot.__file__))
        record["case_arm_rows_changed_by_amendment"] = {
            REFERENCE: unchanged_outcomes(locked_reference, reference_path),
            args.model: unchanged_outcomes(locked_comparison, comparison_path)}
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "matched_model_comparison.csv"
    comparison = compare(pilot.read_csv(reference_path), pilot.read_csv(comparison_path))
    comparison.to_csv(output, index=False)
    record["files_sha256"] = {path.relative_to(ROOT).as_posix(): pilot.sha256_file(path)
                              for path in [lock_path, LOCKED_MODULE, *calls, reference_path, comparison_path, output]}
    pilot.write_json(folder / "verification.json", record)
    print(comparison.to_string(index=False))
    if "case_arm_rows_changed_by_amendment" in record:
        print("Case-arm rows changed by amendment 1:", record["case_arm_rows_changed_by_amendment"])


if __name__ == "__main__":
    main()
