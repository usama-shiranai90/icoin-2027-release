"""Rule tests for the Bangladesh HEARTS concordance audit, ruleset v1.2 (synthetic consultations, no private data)."""
import numpy as np
import pandas as pd

from rx_xai import hearts_audit as H

# id: (sbp, dbp, age, sex, antihypertensive, ingredients, doses, previous visit, gap days, same-day order,
#      earlier raised reading)
VISITS = {
    1: (170, 100, 55, "Male", 1, {"amlodipine"}, {}, None, np.nan, True, False),
    2: (172, 98, 60, "Male", 1, {"amlodipine"}, {}, None, np.nan, False, False),
    3: (150, 92, 50, "Male", 1, {"amlodipine"}, {}, None, np.nan, True, False),
    4: (150, 92, 50, "Male", 1, {"amlodipine"}, {}, None, np.nan, True, True),
    # Follow-ups of earlier treated visits 11-14, all above target.
    5: (150, 95, 60, "Male", 1, {"amlodipine", "losartan"}, {}, 11, 30.0, True, True),
    6: (150, 95, 60, "Male", 1, {"amlodipine", "atenolol"}, {}, 12, 30.0, True, True),
    7: (150, 95, 60, "Male", 1, {"amlodipine", "losartan"}, {"amlodipine": 5.0, "losartan": 100.0}, 13, 30.0, True, True),
    8: (150, 95, 60, "Male", 1, {"amlodipine"}, {"amlodipine": 10.0}, 14, 30.0, True, True),
    11: (150, 95, 60, "Male", 1, {"amlodipine"}, {}, None, np.nan, True, True),
    12: (150, 95, 60, "Male", 1, {"atenolol"}, {}, None, np.nan, True, True),
    13: (150, 95, 60, "Male", 1, {"amlodipine", "losartan"}, {"amlodipine": 5.0, "losartan": 50.0}, None, np.nan, True, True),
    14: (150, 95, 60, "Male", 1, {"amlodipine"}, {"amlodipine": 5.0}, None, np.nan, True, True),
}


def synthetic():
    index = pd.Index(list(VISITS), name="checkup_id")
    rows = [VISITS[i] for i in index]
    cons = pd.DataFrame({
        "bp_sys": [r[0] for r in rows], "bp_dia": [r[1] for r in rows], "age_exact": [r[2] for r in rows],
        "gender": [r[3] for r in rows], "antihypertensive": [r[4] for r in rows], "propranolol": 0,
        "label_unknown": False, "referred": 0}, index=index)
    regimen = pd.DataFrame({
        "ingredients": [frozenset(r[5]) for r in rows], "ingredient_unknown": False, "acei_arb": False,
        "doses": [{name: ((r[6][name], "verified") if name in r[6] else (np.nan, "strength_unverified"))
                   for name in r[5]} for r in rows]}, index=index)
    previous = pd.Series([r[7] for r in rows], index=index, dtype=object)
    context = pd.DataFrame({"prior_ah": previous.notna().astype(int), "prior_unresolved": False,
                            "previous_id": previous, "previous_gap_days": [r[8] for r in rows]}, index=index)
    same_day = pd.Series([r[9] for r in rows], index=index)
    earlier = pd.Series([r[10] for r in rows], index=index)
    return cons, regimen, context, earlier, same_day


def states():
    cons, regimen, context, earlier, same_day = synthetic()
    result, _ = H.evaluate(cons, regimen, context, earlier, same_day)
    return result


def test_treatment_is_recorded_on_the_linked_prescription_with_a_same_day_sensitivity():
    s = states()
    assert s.at[1, "HA1"] == "concordant" and s.at[1, "HA1_D"] == "concordant"
    assert s.at[2, "HA1"] == "concordant"
    assert s.at[2, "HA1_D"] == "unassessable:prescription_created_another_day"


def test_step1_needs_an_earlier_raised_reading_in_the_strict_estimate():
    s = states()
    assert s.at[3, "HA2"] == s.at[4, "HA2"] == "concordant:step1_amlodipine"
    assert s.at[3, "HA2_R"] == H.REASSESSMENT_DEPARTURE
    assert s.at[4, "HA2_R"] == "concordant:step1_amlodipine_after_earlier_raised_reading"


def test_follow_up_counts_intensification_and_separately_the_protocol_step():
    s = states()
    assert s.at[5, "HA7"] == "concordant:agent_added" and s.at[5, "HA7_P"] == "concordant:step1_to_step2"
    assert s.at[6, "HA7"] == "concordant:agent_added"
    assert s.at[6, "HA7_P"] == "departure:agent_added_not_next_protocol_step"
    assert s.at[7, "HA7"] == "concordant:dose_increased" and s.at[7, "HA7_P"] == "concordant:losartan_50_to_100mg"
    # Amlodipine 10 mg is the protocol step only on the pathway for women aged 18-49.
    assert s.at[8, "HA7"] == "concordant:dose_increased"
    assert s.at[8, "HA7_P"] == "departure:dose_increase_not_protocol_step"


def test_initiation_agent_ties_are_ordered_by_name():
    cons, regimen, _, _, _ = synthetic()
    cons["period"] = "test"
    cons["day"] = pd.Timestamp("2018-06-01")
    s = pd.DataFrame({"HA3": ["concordant"] * len(cons)}, index=cons.index)
    table = H.initiation_agents(s, regimen, cons)
    tied = table[(table["period"] == "all") & (table["kind"] == "ingredient")]
    order = list(zip(-tied["count"], tied["name"]))
    assert order == sorted(order)
