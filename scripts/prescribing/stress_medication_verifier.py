"""Mutation stress test of the medication-evidence verifier: locked code against amendment 1.

For every held-out case where a model's extraction lists two or more components that pair one to one with the cited
record, every duplicate substitution (component j replaced by a copy of component i) and every strength swap between
two components with different strengths is generated. Each mutant is checked by the locked verifier and scorer
(agent_pilot/locked_code/) and by the amended ones. A mutant is a known-wrong identity, so the correct result is a
routing reason from the verifier and a wrong identity from the scorer. The identity-only columns drop the ATC rule
(arm A2i). Offline: cached RxNav responses only.

    PYTHONPATH=src python scripts/prescribing/stress_medication_verifier.py
"""
import copy
import importlib.util
import itertools
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rx_xai import medication_agent as amended  # noqa: E402

MODELS = ("medgemma:latest", "hf.co/ggml-org/Qwen3.5-4B-GGUF:Q4_K_M")
LOCKED_PATH = amended.PILOT / "locked_code" / "medication_agent_locked_f00732a1.py"
LOCKED_SHA256 = "f00732a1b61bf60cfcb7676d4bcc3fd000e6bcbfcd0fccffc09a5e6914aed022"


def load_locked():
    if amended.sha256_file(LOCKED_PATH) != LOCKED_SHA256:
        raise ValueError("The archived locked module differs from the protocol lock")
    spec = importlib.util.spec_from_file_location("rx_xai.medication_agent_locked", LOCKED_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def mutants(extraction):
    items = extraction["ingredients"]
    for i, j in itertools.permutations(range(len(items)), 2):
        mutant = copy.deepcopy(extraction)
        mutant["ingredients"][j] = copy.deepcopy(items[i])
        yield "duplicate", f"component {j + 1} replaced by component {i + 1}", mutant
    for i, j in itertools.combinations(range(len(items)), 2):
        a, b = items[i].get("strength_as_printed"), items[j].get("strength_as_printed")
        if amended.component_strengths([a])[0] == amended.component_strengths([b])[0]:
            continue
        mutant = copy.deepcopy(extraction)
        mutant["ingredients"][i]["strength_as_printed"], mutant["ingredients"][j]["strength_as_printed"] = b, a
        yield "strength_swap", f"strengths of components {i + 1} and {j + 1} swapped", mutant


def locked_identity_ok(locked, case, mutant, checked):
    keys, strengths = locked.identity_of_extraction(mutant, checked["identity"])
    return locked.judge(case, True, keys, strengths, checked["cited_serial"])["identity_ok"]


def main():
    locked = load_locked()
    rx, who = amended.RxNav(online=False), amended.who_review_table()
    cases = {case["case_id"]: case for case in amended.load_cases("test")}
    rows = []
    for model in MODELS:
        runs = amended.latest(amended.read_jsonl(amended.RUNS / amended.model_slug(model) / "test_extract.jsonl"),
                              amended.EXTRACT_HASH)
        for case_id, record in sorted(runs.items()):
            case, extraction = cases[case_id], record.get("parsed")
            if not extraction or extraction.get("status") != "supported":
                continue
            if len(amended.llm_components(extraction)) != len(extraction.get("ingredients") or []):
                continue
            seed = amended.verify(case, extraction, rx, who)
            if len(extraction["ingredients"]) < 2 or not seed["checks"].get("component_pairs"):
                continue
            expected = amended.expected_pairs(case, rx)
            for kind, change, mutant in mutants(extraction):
                old = locked.verify(case, mutant, rx, who)
                new = amended.verify(case, mutant, rx, who)
                rows.append({
                    "model": model, "case_id": case_id, "stratum": case["stratum"],
                    "seed_passes_amended_verifier": not seed["reasons"], "mutation": kind, "change": change,
                    "locked_verifier_passes": not old["reasons"], "amended_verifier_passes": not new["reasons"],
                    "locked_identity_checks_pass": not old["identity_reasons"],
                    "amended_identity_checks_pass": not new["identity_reasons"],
                    "locked_identity_ok": locked_identity_ok(locked, case, mutant, old),
                    "amended_identity_ok": amended.judge(case, True, amended.extraction_pairs(mutant, new["identity"]),
                                                         new["cited_serial"], expected)["identity_ok"],
                    "locked_reasons": " | ".join(old["reasons"]), "amended_reasons": " | ".join(new["reasons"]),
                })
    table = pd.DataFrame(rows)
    folder = amended.AMENDMENT
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "mutation_stress.csv", index=False)
    summary = table.groupby(["model", "mutation"]).agg(
        seed_cases=("case_id", "nunique"), mutants=("case_id", "size"),
        locked_verifier_passes=("locked_verifier_passes", "sum"),
        amended_verifier_passes=("amended_verifier_passes", "sum"),
        locked_identity_checks_pass=("locked_identity_checks_pass", "sum"),
        amended_identity_checks_pass=("amended_identity_checks_pass", "sum"),
        locked_scored_correct_identity=("locked_identity_ok", "sum"),
        amended_scored_correct_identity=("amended_identity_ok", "sum")).reset_index()
    summary.to_csv(folder / "mutation_stress_summary.csv", index=False)
    print(summary.to_string(index=False))
    passed = table.loc[table["locked_verifier_passes"], ["model", "case_id", "change"]]
    if len(passed):
        print("\nMutants the locked verifier passed:\n" + passed.to_string(index=False))


if __name__ == "__main__":
    main()
