"""Regression tests for the medication-evidence verifier and scorer (amendment 1: ingredient-strength pairs).

The synthetic tests need no network and no model. The frozen-case tests replay held-out case T093 and the locked
answer key from the repository's cached RxNav responses, and are skipped when those files are absent.
"""
import copy

import pytest

from rx_xai import medication_agent as M

RECORD = {"catalog_brand": "Cylac Gel", "catalog_form": "Gel", "catalog_strength": "4 gm + 12 gm/100 gm",
          "catalog_generic": "Lactic Acid + Salicylic Acid", "catalog_manufacturer": "Pharmasia Ltd.",
          "catalog_dar": "118-0232-071", "catalog_serial": "24613", "catalog_source_url": "https://example.org/catalog"}
CORRECT = [("Lactic Acid", "4 gm"), ("Salicylic Acid", "12 gm")]


def reasons_for(comps, record=RECORD):
    return M.pair_reasons(comps, M.record_components(record))


def test_correct_pairs_in_any_order_pass():
    assert reasons_for(CORRECT) == ([], True)
    assert reasons_for(CORRECT[::-1]) == ([], True)


def test_duplicate_cannot_replace_a_missing_ingredient():
    reasons, paired = reasons_for([CORRECT[0], CORRECT[0]])
    assert not paired
    assert "ingredient listed more than once: Lactic Acid" in reasons
    assert "ingredient of the cited record missing from the extraction: Salicylic Acid" in reasons


def test_swapped_strengths_are_routed():
    reasons, paired = reasons_for([("Lactic Acid", "12 gm"), ("Salicylic Acid", "4 gm")])
    assert not paired
    assert reasons == ["strength of another ingredient assigned to Lactic Acid",
                       "strength of another ingredient assigned to Salicylic Acid"]


def test_wrong_strength_and_extra_ingredient_are_routed():
    reasons, paired = reasons_for([("Lactic Acid", "5 gm"), ("Salicylic Acid", "12 gm")])
    assert not paired and reasons == ["strength not as printed for Lactic Acid"]
    reasons, paired = reasons_for(CORRECT + [("Urea", "10 gm")])
    assert not paired and reasons == ["ingredient not in the cited record: Urea"]


def test_shared_denominator_printed_once_or_per_component():
    record = {**RECORD, "catalog_strength": "100 mg + 500 mg/100 ml", "catalog_generic": "Dexamethasone + Moxifloxacin"}
    assert reasons_for([("Dexamethasone", "100 mg"), ("Moxifloxacin", "500 mg/100 ml")], record) == ([], True)
    assert reasons_for([("Dexamethasone", "100 mg/100 ml"), ("Moxifloxacin", "500 mg/100 ml")], record) == ([], True)


def test_same_moiety_twice_in_the_record_needs_both_components():
    record = {**RECORD, "catalog_strength": "200 mg + 400 mg", "catalog_generic": "Ferrous Fumarate + Ferrous Sulphate"}
    source = M.record_components(record)
    if source[0][1] != source[1][1]:
        pytest.skip("moiety normalisation keeps these salts apart")
    reasons, paired = M.pair_reasons([("Ferrous Fumarate", "200 mg"), ("Ferrous Fumarate", "200 mg")], source)
    assert not paired and reasons


def test_judge_compares_complete_pairs():
    case = {"expected": {"decision": "accept", "serials": ["24613"]}}
    expected = ["114202=4000 mg", "9525=12000 mg"]
    assert M.judge(case, True, expected[::-1], "24613", expected)["outcome"] == "correct_accept"
    swapped = ["114202=12000 mg", "9525=4000 mg"]
    assert M.judge(case, True, swapped, "24613", expected)["identity_ok"] is False
    duplicated = ["114202=4000 mg", "114202=4000 mg"]
    assert M.judge(case, True, duplicated, "24613", expected)["outcome"] == "wrong_accept"
    assert M.judge(case, False, expected, "", expected)["outcome"] == "abstain_on_answerable"


def frozen_case(case_id):
    path = M.CASES / "test.jsonl"
    if not path.exists() or not M.RXNAV_CACHE.exists():
        pytest.skip("frozen cases or cached RxNav responses are not available")
    return next(c for c in M.load_cases("test") if c["case_id"] == case_id)


def extraction(case):
    return {"status": "supported", "matched_product": "Cylac Gel", "manufacturer": "Pharmasia Ltd.", "form": "Gel",
            "route": "topical", "conflicts": [],
            "ingredients": [{"name_as_printed": n, "strength_as_printed": s, "strength_basis": None} for n, s in CORRECT],
            "evidence": [{"url": case["excerpts"][0]["url"], "locator": case["excerpts"][0]["locator"],
                          "quote": "Generic: Lactic Acid + Salicylic Acid"}]}


def test_t093_duplicate_and_swap_are_blocked_and_scored_wrong():
    case = frozen_case("T093")
    rx, who = M.RxNav(online=False), M.who_review_table()
    expected = M.expected_pairs(case, rx)
    good = extraction(case)
    checked = M.verify(case, good, rx, who)
    assert checked["reasons"] == [] and checked["checks"]["component_pairs"]
    assert M.judge(case, True, M.extraction_pairs(good, checked["identity"]), checked["cited_serial"],
                   expected)["outcome"] == "correct_accept"

    duplicate = copy.deepcopy(good)
    duplicate["ingredients"][1] = copy.deepcopy(duplicate["ingredients"][0])
    checked = M.verify(case, duplicate, rx, who)
    assert "ingredient listed more than once: Lactic Acid" in checked["reasons"]
    assert M.judge(case, True, M.extraction_pairs(duplicate, checked["identity"]), checked["cited_serial"],
                   expected)["outcome"] == "wrong_accept"

    swapped = copy.deepcopy(good)
    first, second = swapped["ingredients"]
    first["strength_as_printed"], second["strength_as_printed"] = second["strength_as_printed"], first["strength_as_printed"]
    checked = M.verify(case, swapped, rx, who)
    assert "strength of another ingredient assigned to Lactic Acid" in checked["reasons"]
    assert M.judge(case, True, M.extraction_pairs(swapped, checked["identity"]), checked["cited_serial"],
                   expected)["identity_ok"] is False


def test_pairs_reproduce_the_locked_answer_key():
    frozen_case("T093")
    rx = M.RxNav(online=False)
    for case in M.load_cases("test"):
        pairs = M.expected_pairs(case, rx)          # raises if the pairs disagree with the locked key
        assert bool(pairs) == ("moiety_keys" in case["expected"])
