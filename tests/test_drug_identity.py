"""Tests for the brand -> ingredient -> RxCUI -> ATC review rules (synthetic inputs, no network)."""
import numpy as np

from rx_xai import drug_identity as D

METRONIDAZOLE = ["A01AB17", "D06BX01", "G01AF01", "J01XD01", "P01AB01"]


def test_route_decides_between_atc_codes():
    assert D.choose_atc("metronidazole", "oral", METRONIDAZOLE)[0] == "P01AB01"
    assert D.choose_atc("metronidazole", "vaginal", METRONIDAZOLE)[0] == "G01AF01"
    assert D.choose_atc("metronidazole", "topical", METRONIDAZOLE)[0] == "D06BX01"
    assert D.choose_atc("diclofenac", "topical", ["M01AB05", "M02AA15", "S01BC03"])[0] == "M02AA15"
    assert D.choose_atc("ciprofloxacin", "ophthalmic", ["J01MA02", "S01AE03", "S02AA15", "S03AA07"])[0] == "S01AE03"


def test_salt_and_inn_names_reach_the_route_rule():
    assert D.base_name("esomeprazole magnesium trihydrate") == "esomeprazole"
    assert D.choose_atc("esomeprazole magnesium", "oral", [])[0] == "A02BC05"
    assert D.normalise_ingredient("Paracetamol") == "acetaminophen"
    assert D.ingredient_list("Paracetamol; Caffeine") == ["acetaminophen", "caffeine"]


def test_aspirin_dose_separates_antiplatelet_from_analgesic():
    assert D.choose_atc("aspirin", "oral", ["A01AD05", "B01AC06", "N02BA01"], "aspirin 75 mg")[0] == "B01AC06"
    assert D.choose_atc("aspirin", "oral", ["A01AD05", "B01AC06", "N02BA01"], "acetylsalicylic acid 300 mg")[0] == "N02BA01"
    assert D.choose_atc("aspirin", "oral", ["B01AC06", "N02BA01"], "", "75 mg")[0] == "B01AC06"


def test_unresolvable_ambiguity_keeps_only_a_shared_level():
    code, rule = D.choose_atc("unknownium", "oral", ["J01AA02", "J01AA07"])
    assert code == "J01AA" and rule.startswith("ambiguous")
    code, rule = D.choose_atc("unknownium", "oral", ["J01AA02", "P01AB01"])
    assert code == "" and rule.startswith("ambiguous")


def test_study_class_keeps_published_definitions():
    assert D.study_class("N03AE01") == "benzodiazepine"          # clonazepam
    assert D.study_class("C07AA05") == "propranolol"
    assert D.study_class("C07AB07") == "antihypertensive"        # bisoprolol
    assert D.study_class("M01AX05") == "msk_neuropathic"         # glucosamine, not NSAID
    assert D.study_class("M01AX") == "msk_neuropathic"           # glucosamine + chondroitin/diacerein combinations
    assert D.study_class("M01AX01") == "nsaid"                   # nabumetone
    assert D.study_class("M01AB05") == "nsaid"
    assert D.study_class("B03BA01") == "vitamin_b_multi"         # cyanocobalamin
    assert D.study_class("B03BB01") == "iron_folate"             # folic acid
    assert D.study_class("H02AB06") == "other"
    assert D.study_class("") == ""


def test_identified_rows_need_ingredients_and_a_source():
    row = dict(match_level="exact_product", route="oral", ingredients="amlodipine", source_url="")
    assert "source URL" in D.format_problems(row)
    row["source_url"] = "https://example.org/product"
    assert D.format_problems(row) == ""
    assert "unknown match_level" in D.format_problems(dict(row, match_level="maybe"))


def test_tension_does_not_match_hypertension():
    from rx_xai import concepts
    assert "anxiety_depression" not in concepts.mentions("H/O hypertension")
    assert "anxiety_depression" in concepts.mentions("mental tension, insomnia")


def test_cohen_kappa():
    assert D.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    a, b = [1, 1, 1, 0, 0, 0, 1, 0], [1, 1, 0, 0, 0, 1, 1, 0]   # po = 0.75, pe = 0.5
    assert np.isclose(D.cohen_kappa(a, b), 0.5)
