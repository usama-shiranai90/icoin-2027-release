"""Bangladesh HEARTS protocol concordance audit of PHC hypertension prescribing.

Run from the repository root with ``src`` importable:

    python -m rx_xai.hearts_audit                   # aggregate tables only
    python -m rx_xai.hearts_audit --write-private   # also consultation-level states (git-ignored)

The rules follow the Bangladesh Hypertension Management Protocol for Primary Health Care Setting, reproduced as
Figure 1 of Abrar et al., Heart 2024 (doi:10.1136/heartjnl-2024-324253). The specification, with each rule's
locator, is outputs/phc_followup/hearts_audit/HEARTS_AUDIT_SPEC.md. A result describes concordance with that
published protocol, not clinical appropriateness, error or harm.

The module also recomputes the three published omission indicators (``rx_xai.audit_omissions``, unchanged) on the
v1 medication release and compares them, consultation by consultation, with the archived release behind Table I.
"""

import argparse
import hashlib
import json
import platform
import re
from datetime import date

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from rx_safety.core import parse_schedule

from . import audit_omissions
from .config import ROOT, UNRESOLVED_BASES

RULESET_VERSION = "bd-hearts-fig1-v1.2"
PRIVATE_ROOT = ROOT / "outputs" / "research_private"
V1_COHORT = PRIVATE_ROOT / "phc_medication_normalization" / "v1" / "cohort.pkl"
ARCHIVED_COHORT = PRIVATE_ROOT / "rx_v2_atc" / "cohort.pkl"
ANNOTATED_LINES = PRIVATE_ROOT / "coding_audit" / "annotated_drug_lines.pkl"
SOURCE_SNAPSHOT = PRIVATE_ROOT / "medication_safety" / "source_snapshot.pkl"
INVENTORY = ROOT / "outputs" / "phc_followup" / "medication_identity" / "pharmacist_queue.csv"
EVIDENCE = ROOT / "outputs" / "phc_followup" / "medication_normalization" / "source_evidence.json"
PUBLISHED_E6 = ROOT / "outputs" / "rx_v2_atc" / "tables" / "e6_quality_indicators.csv"
OUT = ROOT / "outputs" / "phc_followup" / "hearts_audit"
PRIVATE_OUT = PRIVATE_ROOT / "hearts_audit"

SCREEN_SYS, SCREEN_DIA = 140, 90        # screen-positive reading (P2, P16)
SEVERE_SYS, SEVERE_DIA = 160, 100       # immediate treatment at step 2 (P7)
TARGET_SYS, TARGET_DIA = 140, 90        # most-patients target, at or below 140/90 (P14)
FOLLOW_UP_DAYS = (14, 180)              # 2-week review (P2) to a study-chosen 6-month limit
CHILDBEARING_AGE = (18, 50)             # study proxy, [18, 50) years (P10, P15)
FIRST_READING_AGE = (18, 40)            # below the age-40 risk-based decision (P12)
PROTOCOL_AGENTS = frozenset({"amlodipine", "losartan", "hydrochlorothiazide"})
AMLODIPINE_START_MG = (2.5, 5.0)        # P3, P7, P8
LOSARTAN_START_MG = (50.0,)             # P4, P7
SALT_WORDS = frozenset({"besilate", "besylate", "potassium", "tartrate", "fumarate", "medoxomil",
                        "hydrochloride", "succinate", "mesylate", "maleate"})
VERIFIED_MATCH = frozenset({"exact_product"})
# Amlodipine alone at >=160/100 in the childbearing-age proxy. The protocol's pathway for women who may become
# pregnant uses amlodipine 10 mg at its step 2 (P15), so this start is reported apart and counted only in HA2_S1.
CHILDBEARING_AMLODIPINE = "departure:amlodipine_alone_female_18_49_at_severe_reading"
STUDY_PERIODS = {"train": "2012-2015", "valid": "2016", "test": "2017-2025"}
WINDOWS = (("before 2018", None, "2018-01-01"), ("2018-2019", "2018-01-01", "2020-01-01"),
           ("2020-2025", "2020-01-01", None))

INDICATORS = {
    "HA1": ("Antihypertensive recorded on the linked prescription at SBP >=160 or DBP >=100, no earlier PHC "
            "antihypertensive", "P7"),
    "HA2": ("Starting regimen matches the protocol's ingredient pattern for the reading", "P3;P7"),
    "HA3": ("Only protocol agents (amlodipine, losartan, hydrochlorothiazide) at initiation", "P3;P4;P5"),
    "HA3b": ("Amlodipine included at initiation", "P3"),
    "HA4": ("Amlodipine starting daily dose 2.5 or 5 mg", "P3;P7;P8"),
    "HA4b": ("Losartan starting daily dose 50 mg", "P4;P7"),
    "HA5": ("No ACE inhibitor or ARB at initiation, women aged 18-49", "P10;P15"),
    "HA6": ("No same-visit drug at a first 140-159/90-99 reading, age 18-39", "P2;P12"),
    "HA7": ("Recorded intensification or referral at an above-target follow-up within 14-180 days",
            "P4;P5;P6;P11;P14"),
    "HA1_S1": ("HA1 counting propranolol as blood-pressure lowering", "P7"),
    "HA1_D": ("HA1 among visits whose linked prescriptions were all created on the assessment day", "P7"),
    "HA2_S1": ("HA2 counting amlodipine alone at >=160/100 in women aged 18-49 as concordant", "P7;P15"),
    "HA2_R": ("HA2 counting step 1 at 140-159/90-99 only after an earlier recorded raised reading (reassessment)",
              "P2;P3;P7"),
    "HA3_S1": ("HA3 counting propranolol as a non-protocol agent", "P3;P4;P5"),
    "HA7_S2": ("HA7 with the trial control definition (above target at >=140/90)", "P18"),
    "HA7_P": ("HA7 counting only the protocol's next step (step 1 to 2, step 2 to 3, losartan 50 to 100 mg, "
              "amlodipine 5 to 10 mg in women aged 18-49) or referral", "P4;P5;P6;P11;P15"),
}
REASSESSMENT_DEPARTURE = "departure:step1_without_recorded_reassessment"


# --------------------------------------------------------------------------------------------- product identity
def moiety(name):
    """Active moiety from an ingredient name (amlodipine besilate -> amlodipine)."""
    return " ".join(w for w in re.split(r"\s+", str(name).strip().lower()) if w and w not in SALT_WORDS)


def ingredient_names(text):
    return tuple(sorted({moiety(part) for part in str(text or "").split(";") if part.strip()}))


_STRENGTH = re.compile(r"^(?P<name>.+?)\s+(?P<mg>\d+(?:\.\d+)?)\s*mg$")


def ingredient_strengths(text):
    """Per-ingredient label strength in mg; anything other than one mg amount per component is left out."""
    strengths = {}
    for part in str(text or "").split(";"):
        match = _STRENGTH.match(part.strip().lower())
        if match:
            strengths[moiety(match["name"])] = float(match["mg"])
    return strengths


def evidence_strengths(ingredients, text):
    names = ingredient_names(ingredients)
    amounts = set(re.findall(r"(\d+(?:\.\d+)?)\s*mg", str(text or "").lower()))
    if len(names) == 1 and len(amounts) == 1:
        return {names[0]: float(amounts.pop())}
    return ingredient_strengths(text)


def product_identity():
    """Ingredients, ATC and verified strengths for each recorded product (brand, form, recorded strength)."""
    inventory = pd.read_csv(INVENTORY, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not inventory["review_key"].is_unique:
        raise ValueError("Duplicate review keys in the product inventory.")
    identity = {}
    for row in inventory.itertuples(index=False):
        verified = row.proposal_match_level in VERIFIED_MATCH
        identity[row.review_key] = {
            "ingredients": ingredient_names(row.proposed_ingredients), "atc": row.proposed_atc,
            "strengths": ingredient_strengths(row.proposed_ingredient_strengths) if verified else {},
            "source": "inventory:" + (row.proposal_match_level or "none"),
        }
    for record in json.loads(EVIDENCE.read_text(encoding="utf-8")):
        if record["decision"] == "apply_exact_identity":
            identity[record["review_key"]] = {
                "ingredients": ingredient_names(record["ingredients"]), "atc": record["atc"],
                "strengths": evidence_strengths(record["ingredients"], record["source_strengths"]),
                "source": "v1_source_evidence",
            }
    return identity


def medication_lines(cohort_lines, annotated, identity):
    lines = cohort_lines[["line_id", "prescription_id", "drug_class", "basis", "review_key"]].copy()
    schedule = annotated.drop_duplicates("line_id").set_index("line_id")["schedule"]
    lines["units_daily"] = lines["line_id"].map(schedule).map(parse_schedule).astype(float)
    supported = ~lines["basis"].isin(UNRESOLVED_BASES)
    lines["antihypertensive"] = supported & lines["drug_class"].eq("antihypertensive")
    lines["propranolol"] = supported & lines["drug_class"].eq("propranolol")
    records = [identity.get(key) for key in lines["review_key"]]
    lines["ingredients"] = [r["ingredients"] if r else () for r in records]
    lines["atc"] = [r["atc"] if r else "" for r in records]
    lines["strengths"] = [r["strengths"] if r else {} for r in records]
    return lines


# --------------------------------------------------------------------------------------------- linkage and history
def prescription_map(cons, prescriptions):
    """Every source prescription linked to its consultation by patient and check-up day, as in the cohort build."""
    rx = prescriptions.dropna(subset=["source_patient_id"])
    rx = pd.DataFrame({"prescription_id": rx["prescription_id"].to_numpy(),
                       "patient_id": rx["source_patient_id"].astype("int64").to_numpy(),
                       "day": pd.to_datetime(rx["source_checkup_date"]).dt.normalize().to_numpy()})
    key = pd.DataFrame({"checkup_id": cons.index.to_numpy(), "patient_id": cons["patient_id"].astype("int64").to_numpy(),
                        "day": pd.to_datetime(cons["day"]).dt.normalize().to_numpy()})
    linked = rx.merge(key, on=["patient_id", "day"], how="inner", validate="many_to_one")
    if not linked["prescription_id"].is_unique or not cons["prescription_id"].isin(linked["prescription_id"]).all():
        raise ValueError("Prescription-to-consultation linkage does not reproduce the cohort.")
    return linked.set_index("prescription_id")["checkup_id"]


def reconcile_labels(cons, lines):
    """Recomputed consultation class flags and line counts must equal the cohort's own."""
    linked = lines.dropna(subset=["checkup_id"])
    supported = linked[~linked["basis"].isin(UNRESOLVED_BASES)]
    for label in ("antihypertensive", "propranolol"):
        flag = supported.loc[supported["drug_class"].eq(label)].groupby("checkup_id").size().gt(0)
        flag = flag.reindex(cons.index, fill_value=False).astype(int)
        if not flag.equals(cons[label].astype(int)):
            raise ValueError(f"Recomputed {label} flags differ from the cohort.")
    n_drugs = linked.groupby("checkup_id").size().reindex(cons.index, fill_value=0)
    unresolved = linked.loc[linked["basis"].isin(UNRESOLVED_BASES)].groupby("checkup_id").size()
    unresolved = unresolved.reindex(cons.index, fill_value=0)
    if not (n_drugs.to_numpy() == cons["n_drugs"].to_numpy()).all() or not (
            unresolved.to_numpy() == cons["n_unresolved"].to_numpy()).all():
        raise ValueError("Recomputed line counts differ from the cohort.")


def prescription_timing(cons, prescriptions, rx_map):
    """Creation day of every linked prescription relative to the assessment (check-up) calendar day.

    Returns per consultation whether all linked prescriptions were created on that day, and whether any was created
    on an earlier or a later day. The linkage itself uses patient and check-up day, as in the cohort build."""
    created = prescriptions.set_index("prescription_id")["created"]
    link = pd.DataFrame({"checkup_id": rx_map.to_numpy()}, index=rx_map.index)
    link["created_day"] = pd.to_datetime(link.index.map(created)).normalize()
    link["day"] = link["checkup_id"].map(pd.to_datetime(cons["day"]).dt.normalize())
    if link["created_day"].isna().any():
        raise ValueError("A linked prescription has no creation timestamp.")
    link["earlier"] = link["created_day"] < link["day"]
    link["later"] = link["created_day"] > link["day"]
    timing = link.groupby("checkup_id")[["earlier", "later"]].any().reindex(cons.index, fill_value=False)
    timing["same_day"] = ~(timing["earlier"] | timing["later"])
    return timing


def timing_table(states, timing):
    """Assessable consultations per indicator by the creation day of their linked prescriptions."""
    rows = []
    for indicator, column in states.items():
        assessable = column.str.match(r"(concordant|departure)")
        concordant = column.str.startswith("concordant")
        for label, mask in (("all linked prescriptions created on the assessment day", timing["same_day"]),
                            ("a linked prescription created on an earlier day", timing["earlier"]),
                            ("a linked prescription created on a later day", timing["later"])):
            n, k = int((assessable & mask).sum()), int((concordant & assessable & mask).sum())
            low, high = wilson(k, n)
            rows.append({"indicator": indicator, "prescription_creation": label, "assessable": n, "concordant": k,
                         "concordant_pct": 100 * k / n if n else np.nan, "ci_low_pct": low, "ci_high_pct": high})
    return pd.DataFrame(rows)


def regimens(cons, lines):
    """Antihypertensive ingredients, ACE inhibitor/ARB use and daily dose per ingredient for each consultation."""
    table = pd.DataFrame(index=cons.index)
    table["ingredients"] = [frozenset()] * len(table)
    table["ingredient_unknown"] = False
    table["acei_arb"] = False
    table["doses"] = [{} for _ in range(len(table))]
    ah = lines.loc[lines["antihypertensive"] & lines["checkup_id"].notna()]
    for checkup_id, group in ah.groupby("checkup_id"):
        ingredients, doses, unknown, acei_arb = set(), {}, False, False
        for line in group.itertuples(index=False):
            unknown |= not line.ingredients
            acei_arb |= str(line.atc).startswith("C09")
            ingredients.update(line.ingredients)
            for name in line.ingredients:
                strength = line.strengths.get(name, np.nan)
                if np.isnan(strength):
                    state, amount = "strength_unverified", np.nan
                elif np.isnan(line.units_daily):
                    state, amount = "schedule_unparseable", np.nan
                else:
                    state, amount = "verified", strength * line.units_daily
                total, total_state = doses.get(name, (0.0, "verified"))
                doses[name] = (total + amount, "verified") if total_state == state == "verified" else (
                    np.nan, total_state if total_state != "verified" else state)
        table.at[checkup_id, "ingredients"] = frozenset(ingredients)
        table.at[checkup_id, "ingredient_unknown"] = unknown
        table.at[checkup_id, "acei_arb"] = acei_arb
        table.at[checkup_id, "doses"] = doses
    return table


def earlier_context(cons):
    """Time-qualified PHC history, replicating rx_xai.cohort._history, plus auditability and the latest visit."""
    ordered = cons.sort_values(["patient_id", "day"])
    prior_ah = pd.Series(0, index=ordered.index, dtype=int)
    prior_unresolved = pd.Series(False, index=ordered.index, dtype=bool)
    previous_id = pd.Series(None, index=ordered.index, dtype=object)
    previous_gap = pd.Series(np.nan, index=ordered.index, dtype=float)
    for _, group in ordered.groupby("patient_id", sort=False):
        if len(group) == 1:
            continue
        days = group["day"].to_numpy()
        created = pd.to_datetime(group["rx_last"]).to_numpy()
        seen_at = pd.to_datetime(group["checkup_date"]).to_numpy()
        treated = group["antihypertensive"].to_numpy()
        unknown = group["label_unknown"].to_numpy(dtype=bool)
        for position, checkup_id in enumerate(group.index):
            earlier = (days < days[position]) & ~(created > seen_at[position])
            if not earlier.any():
                continue
            latest = np.flatnonzero(earlier)[np.argmax(days[earlier])]
            prior_ah.at[checkup_id] = int(treated[earlier].max())
            prior_unresolved.at[checkup_id] = bool(unknown[earlier].any())
            previous_id.at[checkup_id] = group.index[latest]
            previous_gap.at[checkup_id] = (days[position] - days[latest]) / np.timedelta64(1, "D")
    context = pd.DataFrame({"prior_ah": prior_ah, "prior_unresolved": prior_unresolved,
                            "previous_id": previous_id, "previous_gap_days": previous_gap}).reindex(cons.index)
    if not context["prior_ah"].astype(int).equals(cons["prior_antihypertensive"].astype(int)):
        raise ValueError("Replicated history differs from the cohort's prior_antihypertensive.")
    return context


def earlier_screen_positive(cons, visits):
    """Whether any earlier PHC screening check-up of the patient had a reading of at least 140/90."""
    positive = known(visits["bp_sys"].astype("Float64").ge(SCREEN_SYS) | visits["bp_dia"].astype("Float64").ge(SCREEN_DIA))
    first = (pd.to_datetime(visits.loc[positive, "checkup_date"]).dt.normalize()
             .groupby(visits.loc[positive, "patient_id"]).min())
    first_day = cons["patient_id"].map(first)
    return first_day.notna() & (first_day < pd.to_datetime(cons["day"]).dt.normalize())


# --------------------------------------------------------------------------------------------- indicator states
def known(series, value=True):
    return series.eq(value).fillna(False).astype(bool)


def readings(cons):
    sbp, dbp = cons["bp_sys"].astype("Float64"), cons["bp_dia"].astype("Float64")
    screen = sbp.ge(SCREEN_SYS) | dbp.ge(SCREEN_DIA)
    severe = sbp.ge(SEVERE_SYS) | dbp.ge(SEVERE_DIA)
    band = pd.Series(pd.NA, index=cons.index, dtype="boolean")
    band[known(screen, False) | known(severe, True)] = False
    band[known(screen, True) & known(severe, False)] = True
    above_target = sbp.gt(TARGET_SYS) | dbp.gt(TARGET_DIA)
    return screen, severe, band, above_target


def select(conditions, default):
    states = pd.Series(default, index=conditions[0][0].index, dtype=object)
    for condition, state in reversed(conditions):
        states[condition] = state
    return states


def evaluate(cons, regimen, context, earlier_positive, same_day):
    """Indicator states per consultation. ``same_day`` marks visits whose linked prescriptions were all created on the
    assessment (check-up) calendar day; it only restricts the HA1_D sensitivity analysis."""
    screen, severe, band, above_target = readings(cons)
    age, female = cons["age_exact"].astype(float), cons["gender"].eq("Female")
    unresolved = cons["label_unknown"].astype(bool)
    treated_before = context["prior_ah"].eq(1)
    history_unknown = context["prior_unresolved"].astype(bool) & ~treated_before
    ah = cons["antihypertensive"].eq(1)
    propranolol = cons["propranolol"].eq(1)
    ingredients = regimen["ingredients"]
    n_ingredients = ingredients.map(len)
    childbearing = female & age.ge(CHILDBEARING_AGE[0]) & age.lt(CHILDBEARING_AGE[1])
    states = {}

    def ha1(started, timing=()):
        """Treatment recorded on the prescription linked to the visit by patient and check-up day. The order's
        creation time is not checked here, so the record shows treatment linked to the visit, not its timing."""
        return select([
            (known(severe, False), "outside:below_160_100"),
            (treated_before, "outside:phc_treated_before"),
            (severe.isna(), "unassessable:pressure_missing"),
            (history_unknown, "unassessable:prior_history"),
            (unresolved, "unassessable:unresolved_medication"),
            *timing,
            (started, "concordant"),
        ], "departure")

    states["HA1"] = ha1(ah)
    states["HA1_S1"] = ha1(ah | propranolol)
    states["HA1_D"] = ha1(ah, [(~same_day, "unassessable:prescription_created_another_day")])

    def initiation(started, known_outside=()):
        """Known eligibility criteria come before abstention, so unassessable visits could belong to the population.

        Sex, age, the reading thresholds, earlier PHC treatment and, with a complete medication record, whether an
        antihypertensive (or a given drug) was started are known; pressure, history and medication gaps abstain.
        """
        return [
            (known(screen, False), "outside:below_140_90"),
            (treated_before, "outside:phc_treated_before"),
            (~unresolved & ~started, "outside:no_antihypertensive_started"),
            *known_outside,
            (screen.isna(), "unassessable:pressure_missing"),
            (history_unknown, "unassessable:prior_history"),
            (unresolved, "unassessable:unresolved_medication"),
            (started & regimen["ingredient_unknown"], "unassessable:ingredient_unknown"),
        ]

    base = initiation(ah)
    is_initiation = select(base, "initiation").eq("initiation")
    severe_initiation = is_initiation & known(severe)

    amlodipine_only = ingredients.map(lambda s: s == frozenset({"amlodipine"}))
    step2 = ingredients.map(lambda s: s == frozenset({"amlodipine", "losartan"}))
    states["HA2"] = select(base + [
        (is_initiation & severe.isna(), "unassessable:pressure_missing"),
        (is_initiation & known(band) & amlodipine_only, "concordant:step1_amlodipine"),
        (is_initiation & known(band) & n_ingredients.gt(1), "departure:combination_at_band_reading"),
        (is_initiation & known(band), "departure:other_single_agent_at_band_reading"),
        (severe_initiation & step2, "concordant:step2_amlodipine_losartan"),
        (severe_initiation & childbearing & amlodipine_only, CHILDBEARING_AMLODIPINE),
        (severe_initiation & n_ingredients.eq(1), "departure:single_agent_at_severe_reading"),
    ], "departure:other_regimen_at_severe_reading")
    states["HA2_S1"] = states["HA2"].replace(CHILDBEARING_AMLODIPINE,
                                             CHILDBEARING_AMLODIPINE.replace("departure:", "concordant:"))
    # HA2 matches ingredient patterns only. The protocol starts step 1 when a 140-159/90-99 reading is still raised at
    # the 2-week review (P2), so the stricter estimate needs an earlier recorded raised reading. Readings outside PHC
    # are unobserved, so HA2_R is a lower bound on protocol concordance.
    step1 = states["HA2"].eq("concordant:step1_amlodipine")
    states["HA2_R"] = states["HA2"].mask(step1 & earlier_positive,
                                         "concordant:step1_amlodipine_after_earlier_raised_reading")
    states["HA2_R"] = states["HA2_R"].mask(step1 & ~earlier_positive, REASSESSMENT_DEPARTURE)

    protocol_only = ingredients.map(lambda s: s <= PROTOCOL_AGENTS)
    states["HA3"] = select(base + [(is_initiation & protocol_only, "concordant")], "departure")
    states["HA3b"] = select(base + [(is_initiation & ingredients.map(lambda s: "amlodipine" in s), "concordant")],
                            "departure")

    started_s1 = ah | propranolol
    base_s1 = initiation(started_s1)
    states["HA3_S1"] = select(base_s1 + [(protocol_only & ~propranolol, "concordant")], "departure")

    def dose_states(drug, allowed):
        has_drug = ingredients.map(lambda s: drug in s)
        known_absent = ~unresolved & ~regimen["ingredient_unknown"] & ~has_drug
        values = regimen["doses"].map(lambda d: d.get(drug, (np.nan, "absent")))
        amount, state = values.map(lambda v: v[0]), values.map(lambda v: v[1])
        detail = amount.map(lambda v: f"{v:g}mg" if pd.notna(v) else "")
        rules = initiation(ah, [(known_absent, f"outside:no_{drug}")]) + [
            (is_initiation & state.eq("strength_unverified"), "unassessable:strength_unverified"),
            (is_initiation & state.eq("schedule_unparseable"), "unassessable:schedule_unparseable"),
            (is_initiation & amount.isin(allowed), "concordant:" + detail),
        ]
        result = select(rules, "departure")
        return result.where(result.ne("departure"), "departure:" + detail)

    states["HA4"] = dose_states("amlodipine", AMLODIPINE_START_MG)
    states["HA4b"] = dose_states("losartan", LOSARTAN_START_MG)

    states["HA5"] = select([(~childbearing, "outside:not_female_18_49")] + base + [
        (is_initiation & ~regimen["acei_arb"], "concordant"),
    ], "departure:acei_or_arb")

    # Age 40 or older is outside HA6. A first band reading at that age is kept as its own state because the
    # protocol allows a cardiovascular-risk decision (P12) that PHC does not record.
    young = age.ge(FIRST_READING_AGE[0]) & age.lt(FIRST_READING_AGE[1])
    states["HA6"] = select([
        (known(screen, False), "outside:below_140_90"),
        (known(severe, True), "outside:severe_reading"),
        (treated_before, "outside:phc_treated_before"),
        (earlier_positive, "outside:earlier_screen_positive_reading"),
        (~young & known(band), "outside:age_40_plus_cvd_risk_decision"),
        (~young, "outside:age_40_plus"),
        (band.isna(), "unassessable:pressure_missing"),
        (history_unknown, "unassessable:prior_history"),
        (unresolved, "unassessable:unresolved_medication"),
        (ah, "departure:drug_started"),
    ], "concordant")

    previous = context["previous_id"]
    gap = context["previous_gap_days"]
    has_previous = previous.notna()
    previous_ids = previous.where(has_previous, cons.index[0])
    previous_ah = pd.Series(cons.loc[previous_ids, "antihypertensive"].to_numpy(), index=cons.index).eq(1) & has_previous
    previous_unresolved = pd.Series(cons.loc[previous_ids, "label_unknown"].to_numpy(dtype=bool), index=cons.index)
    previous_ingredients = pd.Series(regimen.loc[previous_ids, "ingredients"].to_numpy(), index=cons.index)
    previous_unknown = pd.Series(regimen.loc[previous_ids, "ingredient_unknown"].to_numpy(dtype=bool), index=cons.index)
    previous_doses = pd.Series(regimen.loc[previous_ids, "doses"].to_numpy(), index=cons.index)
    follow_up = has_previous & previous_ah & gap.between(*FOLLOW_UP_DAYS)
    referred = cons["referred"].eq(1)

    def change(index):
        now, before = ingredients.at[index], previous_ingredients.at[index]
        if len(now) > len(before):
            return "concordant:agent_added"
        if len(now) < len(before):
            return "departure:fewer_agents"
        if now != before:
            return "departure:switched"
        current, earlier = regimen.at[index, "doses"], previous_doses.at[index]
        pairs = [(current.get(n, (np.nan, "absent")), earlier.get(n, (np.nan, "absent"))) for n in now]
        if any(c[1] != "verified" or e[1] != "verified" for c, e in pairs):
            return "unassessable:dose_not_comparable"
        diffs = [round(c[0] - e[0], 6) for c, e in pairs]
        if any(d > 0 for d in diffs) and not any(d < 0 for d in diffs):
            return "concordant:dose_increased"
        if all(d == 0 for d in diffs):
            return "departure:unchanged"
        return "departure:dose_reduced_or_mixed"

    def ha7(raised):
        states_ = select([
            (~follow_up, "outside:no_phc_antihypertensive_14_180_days_earlier"),
            (known(raised, False), "outside:at_target"),
            (raised.isna(), "unassessable:pressure_missing"),
            (unresolved, "unassessable:unresolved_medication"),
            (previous_unresolved, "unassessable:earlier_regimen_unresolved"),
            (regimen["ingredient_unknown"] | previous_unknown, "unassessable:ingredient_unknown"),
            (referred, "concordant:referred"),
            (~ah, "departure:no_antihypertensive_recorded"),
        ], "compare")
        compare = states_.eq("compare")
        states_[compare] = [change(index) for index in states_.index[compare]]
        return states_

    def protocol_step(index, state):
        """The specific regimen transition behind a recorded intensification (HA7_P)."""
        now, before = ingredients.at[index], previous_ingredients.at[index]
        if state == "concordant:agent_added":
            if before == {"amlodipine"} and now == {"amlodipine", "losartan"}:
                return "concordant:step1_to_step2"
            if before == {"amlodipine", "losartan"} and now == PROTOCOL_AGENTS:
                return "concordant:step2_to_step3"
            return "departure:agent_added_not_next_protocol_step"
        # A dose increase has the same ingredients and verified, comparable doses (see change()).
        current, earlier = regimen.at[index, "doses"], previous_doses.at[index]
        raised = {n for n in now if round(current[n][0] - earlier[n][0], 6) > 0}
        if now == {"amlodipine"} and childbearing.at[index] and earlier["amlodipine"][0] == 5 \
                and current["amlodipine"][0] == 10:
            return "concordant:amlodipine_5_to_10mg_childbearing_pathway"
        if raised == {"losartan"} and "losartan" in now and now <= PROTOCOL_AGENTS and earlier["losartan"][0] == 50 \
                and current["losartan"][0] == 100:
            return "concordant:losartan_50_to_100mg"
        return "departure:dose_increase_not_protocol_step"

    states["HA7"] = ha7(above_target)
    states["HA7_S2"] = ha7(screen)
    intensified = states["HA7"].isin(["concordant:agent_added", "concordant:dose_increased"])
    states["HA7_P"] = states["HA7"].copy()
    states["HA7_P"][intensified] = [protocol_step(index, states["HA7"].at[index])
                                    for index in states["HA7"].index[intensified]]
    return pd.DataFrame(states), severe_initiation


# --------------------------------------------------------------------------------------------- aggregation
def period_masks(cons):
    day = pd.to_datetime(cons["day"])
    yield "all", pd.Series(True, index=cons.index)
    for key, label in STUDY_PERIODS.items():
        yield label, cons["period"].eq(key)
    for label, start, end in WINDOWS:
        mask = pd.Series(True, index=cons.index)
        if start:
            mask &= day >= pd.Timestamp(start)
        if end:
            mask &= day < pd.Timestamp(end)
        yield label, mask


def wilson(successes, n):
    if not n:
        return np.nan, np.nan
    low, high = proportion_confint(successes, n, method="wilson")
    return 100 * low, 100 * high


def summarize(states, cons):
    rows, assessability = [], []
    for period, mask in period_masks(cons):
        for indicator, column in states.items():
            values = column[mask]
            concordant = int(values.str.startswith("concordant").sum())
            departure = int(values.str.startswith("departure").sum())
            unassessable = int(values.str.startswith("unassessable").sum())
            assessable = concordant + departure
            low, high = wilson(concordant, assessable)
            description, items = INDICATORS[indicator]
            rows.append({
                "indicator": indicator, "description": description, "protocol_items": items, "period": period,
                "consultations": int(mask.sum()), "eligible_or_undetermined": assessable + unassessable,
                "unassessable": unassessable, "assessable": assessable, "concordant": concordant,
                "departure": departure,
                "concordant_pct": 100 * concordant / assessable if assessable else np.nan,
                "ci_low_pct": low, "ci_high_pct": high,
            })
            for state, count in values.value_counts().sort_index().items():
                assessability.append({"indicator": indicator, "period": period, "state": state,
                                      "consultations": int(count)})
    return pd.DataFrame(rows), pd.DataFrame(assessability)


def initiation_agents(states, regimen, cons):
    """Agents and regimens among initiations at a screen-positive reading (HA3 denominator)."""
    rows = []
    initiated = states["HA3"].str.match(r"(concordant|departure)")
    for period, mask in period_masks(cons):
        subset = regimen.loc[initiated & mask, "ingredients"]
        n = len(subset)
        rows.append({"period": period, "kind": "initiations", "name": "all", "initiations": n, "count": n,
                     "pct": 100.0 if n else np.nan})
        # Ties are ordered by name: frozenset iteration follows per-process string hashing, which broke replays.
        counts = pd.Series([name for s in subset for name in sorted(s)], dtype=object).value_counts()
        counts = counts.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
        for name, count in counts.items():
            rows.append({"period": period, "kind": "ingredient", "name": name, "initiations": n,
                         "count": int(count), "pct": 100 * count / n})
        patterns = subset.map(lambda s: " + ".join(sorted(s))).value_counts()
        patterns = patterns.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
        for name, count in patterns.items():
            rows.append({"period": period, "kind": "regimen", "name": name, "initiations": n,
                         "count": int(count), "pct": 100 * count / n})
    return pd.DataFrame(rows)


def severe_initiations(severe_initiation, regimen, cons):
    """Starting regimens among initiations at >=160/100 (the HA2 severe-reading population), by period."""
    age = cons["age_exact"].astype(float)
    childbearing = cons["gender"].eq("Female") & age.ge(CHILDBEARING_AGE[0]) & age.lt(CHILDBEARING_AGE[1])
    ingredients = regimen["ingredients"]
    measures = {
        "amlodipine_losartan_any": ingredients.map(lambda s: {"amlodipine", "losartan"} <= s),
        "amlodipine_losartan_exact": ingredients.map(lambda s: s == frozenset({"amlodipine", "losartan"})),
        "single_agent": ingredients.map(len).eq(1),
        "atenolol_containing": ingredients.map(lambda s: "atenolol" in s),
        "amlodipine_alone_female_18_49": childbearing & ingredients.map(lambda s: s == frozenset({"amlodipine"})),
    }
    rows = []
    for period, mask in period_masks(cons):
        population = severe_initiation & mask
        n = int(population.sum())
        row = {"period": period, "initiations_at_160_100": n}
        for name, flag in measures.items():
            count = int((population & flag).sum())
            low, high = wilson(count, n)
            row.update({name: count, f"{name}_pct": 100 * count / n if n else np.nan,
                        f"{name}_ci_low_pct": low, f"{name}_ci_high_pct": high})
        rows.append(row)
    return pd.DataFrame(rows)


def check_states(states, severe_initiation, severe_table):
    """HA2_S1 differs from HA2 only at amlodipine-alone starts, and the severe table describes the HA2 states.
    The v1.2 estimates only narrow their parent: HA1_D moves visits to unassessable, HA2_R reclassifies step-1
    matches, and HA7_P reclassifies recorded intensifications."""
    alone = states["HA2"].eq(CHILDBEARING_AMLODIPINE)
    if not (states["HA2_S1"].eq(states["HA2"]) | alone).all() or not states.loc[alone, "HA2_S1"].str.startswith(
            "concordant").all():
        raise ValueError("HA2_S1 must differ from HA2 only at amlodipine-alone starts in women aged 18-49.")
    moved = states["HA1_D"].ne(states["HA1"])
    if not states.loc[moved, "HA1_D"].eq("unassessable:prescription_created_another_day").all() or \
            not states.loc[moved, "HA1"].str.match(r"(concordant|departure)").all():
        raise ValueError("HA1_D must differ from HA1 only by removing visits with a prescription created another day.")
    step1 = states["HA2"].eq("concordant:step1_amlodipine")
    if not (states["HA2_R"].eq(states["HA2"]) | step1).all():
        raise ValueError("HA2_R must differ from HA2 only at step-1 ingredient matches.")
    intensified = states["HA7"].isin(["concordant:agent_added", "concordant:dose_increased"])
    if not (states["HA7_P"].eq(states["HA7"]) | intensified).all() or \
            states["HA7_P"].str.startswith("concordant").sum() > states["HA7"].str.startswith("concordant").sum():
        raise ValueError("HA7_P must only reclassify recorded intensifications.")
    severe_states = states["HA2"].str.contains("severe_reading") | states["HA2"].eq("concordant:step2_amlodipine_losartan")
    if not severe_states.equals(severe_initiation):
        raise ValueError("The severe-reading HA2 states and the initiation mask differ.")
    total = severe_table.set_index("period").loc["all"]
    if (total["initiations_at_160_100"] != int(severe_initiation.sum())
            or total["amlodipine_losartan_exact"] != int(states["HA2"].eq("concordant:step2_amlodipine_losartan").sum())
            or total["amlodipine_alone_female_18_49"] != int(alone.sum())):
        raise ValueError("severe_initiations.csv does not match the HA2 states.")


# --------------------------------------------------------------------------------------------- v1 omission rows
def omission_sensitivity():
    published = pd.read_csv(PUBLISHED_E6)
    archived = pd.read_pickle(ARCHIVED_COHORT)["consultations"]
    revised = pd.read_pickle(V1_COHORT)["consultations"]
    if not archived.index.sort_values().equals(revised.index.sort_values()):
        raise ValueError("The archived and v1 cohorts must contain the same consultations.")
    archived_evidence = audit_omissions.build_evidence(archived)
    archived_summary = audit_omissions.summarize(archived_evidence)
    audit_omissions.reconcile(archived_summary, published)       # the replay must equal the published Table I source
    revised_evidence = audit_omissions.build_evidence(revised)
    revised_summary = audit_omissions.summarize(revised_evidence)

    keys = ["consultation_id", "rule"]
    paired = archived_evidence[[*keys, "period", "status"]].merge(
        revised_evidence[[*keys, "status"]], on=keys, suffixes=("_published", "_v1"), validate="one_to_one")
    assessable_states = {"flagged", "assessable_no_flag"}
    rows, transitions = [], []
    rule_of = {rule.indicator: rule.key for rule in audit_omissions.RULES}
    merged = archived_summary.merge(revised_summary, on=["indicator", "period"], suffixes=("_published", "_v1"))
    for row in merged.itertuples(index=False):
        rule = rule_of[row.indicator]
        pair = paired.loc[paired["rule"].eq(rule)]
        if row.period != "all":
            pair = pair.loc[pair["period"].eq(row.period)]
        before, after = pair["status_published"], pair["status_v1"]
        low, high = wilson(row.flagged_v1, row.denominator_v1)
        rows.append({
            "rule": rule, "indicator": row.indicator, "period": row.period,
            "published_flagged": row.flagged_published, "published_assessable": row.denominator_published,
            "published_pct": 100 * row.flagged_published / row.denominator_published,
            "v1_flagged": row.flagged_v1, "v1_assessable": row.denominator_v1,
            "v1_pct": 100 * row.flagged_v1 / row.denominator_v1, "v1_ci_low_pct": low, "v1_ci_high_pct": high,
            "change_assessable": row.denominator_v1 - row.denominator_published,
            "change_flagged": row.flagged_v1 - row.flagged_published,
            "change_pct_points": 100 * (row.flagged_v1 / row.denominator_v1
                                        - row.flagged_published / row.denominator_published),
            "assessable_in_both": int((before.isin(assessable_states) & after.isin(assessable_states)).sum()),
            "flag_kept": int((before.eq("flagged") & after.eq("flagged")).sum()),
            "flag_removed": int((before.eq("flagged") & after.eq("assessable_no_flag")).sum()),
            "flag_added": int((before.eq("assessable_no_flag") & after.eq("flagged")).sum()),
            "entered_assessable": int((~before.isin(assessable_states) & after.isin(assessable_states)).sum()),
            "left_assessable": int((before.isin(assessable_states) & ~after.isin(assessable_states)).sum()),
        })
        if row.period == "all":
            counts = pair.groupby(["status_published", "status_v1"]).size()
            for (old, new), count in counts.items():
                transitions.append({"rule": rule, "status_published": old, "status_v1": new,
                                    "consultations": int(count)})
    return pd.DataFrame(rows), pd.DataFrame(transitions)


# --------------------------------------------------------------------------------------------- entry point
def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(frame, path):
    pending = path.with_suffix(path.suffix + ".pending")
    frame.to_csv(pending, index=False, float_format="%.4f")
    pending.replace(path)


def run(write_private=False):
    cohort = pd.read_pickle(V1_COHORT)
    cons, visits = cohort["consultations"], cohort["visits"]
    lines = medication_lines(cohort["lines"], pd.read_pickle(ANNOTATED_LINES), product_identity())
    prescriptions = pd.read_pickle(SOURCE_SNAPSHOT)["prescriptions"]
    rx_map = prescription_map(cons, prescriptions)
    lines["checkup_id"] = lines["prescription_id"].map(rx_map).astype("Int64")
    reconcile_labels(cons, lines)
    regimen = regimens(cons, lines)
    context = earlier_context(cons)
    timing = prescription_timing(cons, prescriptions, rx_map)
    earlier_positive = earlier_screen_positive(cons, visits)
    states, severe_initiation = evaluate(cons, regimen, context, earlier_positive, timing["same_day"])
    indicators, assessability = summarize(states, cons)
    agents = initiation_agents(states, regimen, cons)
    severe_table = severe_initiations(severe_initiation, regimen, cons)
    check_states(states, severe_initiation, severe_table)
    linkage = timing_table(states, timing)
    sensitivity, transitions = omission_sensitivity()

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(indicators, OUT / "indicators.csv")
    write_csv(assessability, OUT / "assessability.csv")
    write_csv(agents, OUT / "initiation_agents.csv")
    write_csv(severe_table, OUT / "severe_initiations.csv")
    write_csv(linkage, OUT / "prescription_timing.csv")
    write_csv(sensitivity, OUT / "v1_omission_sensitivity.csv")
    write_csv(transitions, OUT / "v1_omission_transitions.csv")
    ha1 = states["HA1"].str.match(r"(concordant|departure)")
    step1 = states["HA2"].eq("concordant:step1_amlodipine")
    inputs = [V1_COHORT, ARCHIVED_COHORT, ANNOTATED_LINES, SOURCE_SNAPSHOT, INVENTORY, EVIDENCE, PUBLISHED_E6]
    manifest = {
        "ruleset_version": RULESET_VERSION, "run_date": date.today().isoformat(),
        "inputs": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in inputs},
        "checks": {
            "prescription_linkage": f"{len(rx_map)} prescriptions linked to {cons.shape[0]} consultations",
            "class_flags_and_line_counts_reconciled": True,
            "history_replicates_prior_antihypertensive": True,
            "archived_omission_replay_equals_published_table": True,
            "ha2_s1_differs_only_at_amlodipine_alone_starts": True,
            "severe_initiations_match_ha2_states": True,
            "ha1_d_ha2_r_ha7_p_only_narrow_their_parent_indicator": True,
        },
        "treatment_definition": "antihypertensive recorded on a prescription linked to the visit by patient and "
                                "check-up day; the order's creation time is not part of HA1",
        "ha1_assessable_prescription_timing": {
            "assessable": int(ha1.sum()),
            "any_linked_prescription_created_another_day": int((ha1 & ~timing["same_day"]).sum()),
            "created_earlier_day": int((ha1 & timing["earlier"]).sum()),
            "created_later_day": int((ha1 & timing["later"]).sum()),
        },
        "ha2_step1_matches": {"ingredient_pattern": int(step1.sum()),
                              "no_earlier_recorded_raised_reading": int((step1 & ~earlier_positive).sum())},
        "state_order": "known eligibility criteria before abstention; unassessable counts describe each "
                       "indicator's own population",
        "antihypertensive_lines_supported": int(lines["antihypertensive"].sum()),
        "antihypertensive_lines_with_verified_strength_and_schedule": int(
            (lines["antihypertensive"] & lines["units_daily"].notna()
             & lines["strengths"].map(bool)).sum()),
        "software": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
        "clinical_reference_used": False,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if write_private:
        PRIVATE_OUT.mkdir(parents=True, exist_ok=True)
        private = states.copy()
        private.insert(0, "period", cons["period"])
        private.insert(1, "bp_sys", cons["bp_sys"])
        private.insert(2, "bp_dia", cons["bp_dia"])
        private.insert(3, "antihypertensive_ingredients", regimen["ingredients"].map(lambda s: " + ".join(sorted(s))))
        private.insert(4, "daily_doses", regimen["doses"].map(
            lambda d: "; ".join(f"{k} {v[0]:g} mg" if v[1] == "verified" else f"{k} {v[1]}" for k, v in sorted(d.items()))))
        private.insert(5, "previous_gap_days", context["previous_gap_days"])
        private.insert(6, "prescriptions_created_same_day", timing["same_day"])
        private.insert(7, "earlier_raised_reading", earlier_positive)
        private.to_csv(PRIVATE_OUT / "consultation_states.csv", index_label="checkup_id")
    return indicators, assessability, agents, sensitivity, transitions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write-private", action="store_true",
                        help="Save consultation-level states under outputs/research_private/hearts_audit/")
    args = parser.parse_args(argv)
    indicators, _, _, sensitivity, _ = run(args.write_private)
    shown = indicators.loc[indicators["period"].isin(["all", "2017-2025"]),
                           ["indicator", "period", "concordant", "assessable", "concordant_pct", "ci_low_pct",
                            "ci_high_pct", "unassessable"]]
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(sensitivity[["rule", "period", "published_flagged", "published_assessable", "v1_flagged", "v1_assessable",
                       "change_pct_points"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
