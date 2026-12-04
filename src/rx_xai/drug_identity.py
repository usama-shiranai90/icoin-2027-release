"""
Bangladesh brand + formulation -> verified ingredient(s) -> RxCUI -> reviewed ATC -> study drug class.

Step 1, the public-source ingredient lookup, follows docs/prescribing/DRUG_IDENTITY_VERIFICATION_PROTOCOL.md and
writes outputs/drug_identity/batches/*_output.csv (one row per brand + dosage form + recorded strength). This module:

    merge          primary batches -> one verified product table, with format checks
    agreement      independent second review vs primary arm (Cohen's kappa on ingredient identity and match level)
    rxnorm         verified ingredient -> RxNorm ingredient (IN, via the precise ingredient when a salt is named) and the
                   WHO ATC level-5 codes RxNorm carries for it (public RxNav API; only ingredient names are sent)
    review_atc     product ATC chosen by ingredient, route and strength; ambiguity recorded, never guessed
    study_class    reviewed ATC -> the study's drug classes, compared with the legacy name/category rules

Outputs (aggregate reference tables, no patient data) go to outputs/drug_identity. Nothing here changes the
coding-audit review CSV or the study labels; results are "AI-assisted public-source verification, pending pharmacist
review".

    python -m rx_xai.drug_identity            # needs the batch outputs; queries RxNav once, then uses the cache
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import drugs
from .config import ROOT

OUT = ROOT / "outputs" / "drug_identity"
CACHE = ROOT / "outputs" / "research_private" / "drug_identity" / "rxnav_cache"
OUTPUT_COLUMNS = ["review_key", "brand", "dosage_form", "recorded_strength", "verified_brand_name", "manufacturer",
                  "ingredients", "ingredient_strengths", "source_dosage_form", "route", "match_level", "source_type",
                  "source_url", "second_source_url", "retrieved_on", "confidence", "notes"]
MATCH_LEVELS = ["exact_product", "brand_form", "brand_only", "ambiguous", "not_found", "not_a_medicine"]
IDENTIFIED = {"exact_product", "brand_form", "brand_only"}
ROUTES = {"oral", "topical", "vaginal", "rectal", "inhalation", "nasal", "ophthalmic", "otic", "parenteral", ""}

# International non-proprietary names used in Bangladesh -> RxNorm (US) names.
SYNONYMS = {
    "paracetamol": "acetaminophen", "salbutamol": "albuterol", "levosalbutamol": "levalbuterol",
    "frusemide": "furosemide", "glibenclamide": "glyburide", "adrenaline": "epinephrine", "lignocaine": "lidocaine",
    "chlorphenamine": "chlorpheniramine", "vitamin d3": "cholecalciferol", "vitamin d": "cholecalciferol",
    "vitamin b1": "thiamine", "vitamin b6": "pyridoxine", "vitamin b12": "cyanocobalamin", "vitamin c": "ascorbic acid",
    "vitamin e": "vitamin e", "vitamin a": "vitamin a", "aluminium hydroxide": "aluminum hydroxide",
    "colecalciferol": "cholecalciferol", "acetylsalicylic acid": "aspirin", "glyceryl trinitrate": "nitroglycerin",
    "isosorbide mononitrate": "isosorbide mononitrate", "simethicone": "simethicone", "dimeticone": "simethicone",
    "orphenadrine citrate": "orphenadrine", "amoxycillin": "amoxicillin", "cephradine": "cephradine",
    "cefuroxime axetil": "cefuroxime", "pivmecillinam": "pivmecillinam", "rabeprazole sodium": "rabeprazole",
    "methylcobalamin": "methylcobalamin", "flupentixol": "flupentixol", "meclozine": "meclizine",
    "chlorphenamine maleate": "chlorpheniramine", "chlorpheniramine maleate": "chlorpheniramine",
    "macrogol": "polyethylene glycol", "povidone-iodine": "povidone iodine", "alpha tocopherol": "vitamin e",
    "alpha tocopheryl acetate": "vitamin e", "alpha-tocopheryl acetate": "vitamin e", "tocopherol": "vitamin e",
    "indometacin": "indomethacin", "colecalciferol": "cholecalciferol",
}
SALT_WORDS = r"\b(hydrochloride|hcl|sodium|potassium|besilate|besylate|maleate|mesylate|mesilate|citrate|sulfate|" \
             r"sulphate|magnesium|calcium|trihydrate|dihydrate|monohydrate|tartrate|succinate|fumarate|phosphate|" \
             r"bromide|hyclate|acetate|propionate|dipropionate|valerate|medoxomil|axetil|dihydrochloride|" \
             r"methylsulfate|methylsulphate|mononitrate|hydrobromide|disodium|bisulfate|bisulphate|sesquihydrate|" \
             r"hemihydrate|anhydrous|acetate)\b"

# Route decides between an ingredient's ATC codes (WHO assigns route-specific codes).
LOCAL_PREFIXES = ("D", "G01", "G02", "S01", "S02", "S03", "R01", "A01", "M02", "C05")
# Preference tiers per local route: the first tier with a candidate wins (S03 = combined eye/ear preparations).
ROUTE_PREFIXES = {"topical": [("D", "M02", "C05")], "vaginal": [("G01", "G02")], "ophthalmic": [("S01",), ("S03",)],
                  "otic": [("S02",), ("S03",)], "nasal": [("R01",)], "inhalation": [("R03",)]}
# Ingredient + route -> code, where WHO separates use within the same route family.
SPECIAL = {
    ("metronidazole", "oral"): "P01AB01", ("metronidazole", "rectal"): "P01AB01", ("metronidazole", "parenteral"): "J01XD01",
    ("tinidazole", "oral"): "P01AB02", ("ornidazole", "oral"): "P01AB03", ("secnidazole", "oral"): "P01AB07",
    ("calcium carbonate", "oral"): "A12AA04",   # magnesium hydroxide (antacid A02AA04 or laxative A06AD02) is reviewed
    ("prednisolone", "oral"): "H02AB06", ("betamethasone", "oral"): "H02AB01", ("dexamethasone", "oral"): "H02AB02",
    ("hydrocortisone", "oral"): "H02AB09", ("clotrimazole", "oral"): "A01AB18", ("miconazole", "oral"): "A01AB09",
    ("salbutamol", "oral"): "R03CC02", ("albuterol", "oral"): "R03CC02", ("ketotifen", "oral"): "R06AX17",
    ("ranitidine", "oral"): "A02BA02", ("famotidine", "oral"): "A02BA03", ("omeprazole", "oral"): "A02BC01",
    ("esomeprazole", "oral"): "A02BC05", ("pantoprazole", "oral"): "A02BC02", ("rabeprazole", "oral"): "A02BC04",
    ("domperidone", "oral"): "A03FA03", ("cinnarizine", "oral"): "N07CA02", ("flunarizine", "oral"): "N07CA03",
    ("betahistine", "oral"): "N07CA01", ("clonazepam", "oral"): "N03AE01", ("pregabalin", "oral"): "N03AX16",
    ("gabapentin", "oral"): "N03AX12", ("diclofenac", "oral"): "M01AB05", ("ibuprofen", "oral"): "M01AE01",
    ("naproxen", "oral"): "M01AE02", ("ketorolac", "oral"): "M01AB15", ("cetirizine", "oral"): "R06AE07",
    ("fexofenadine", "oral"): "R06AX26", ("loratadine", "oral"): "R06AX13", ("desloratadine", "oral"): "R06AX27",
    ("chlorpheniramine", "oral"): "R06AB04", ("promethazine", "oral"): "R06AD02", ("ciprofloxacin", "oral"): "J01MA02",
    ("levofloxacin", "oral"): "J01MA12", ("azithromycin", "oral"): "J01FA10", ("doxycycline", "oral"): "J01AA02",
    ("fluconazole", "oral"): "J02AC01", ("albendazole", "oral"): "P02CA03", ("mebendazole", "oral"): "P02CA01",
    ("ivermectin", "oral"): "P02CF01", ("permethrin", "topical"): "P03AC04", ("acetaminophen", "oral"): "N02BE01",
    ("acetaminophen", "rectal"): "N02BE01", ("cholecalciferol", "oral"): "A11CC05", ("folic acid", "oral"): "B03BB01",
    ("cyanocobalamin", "oral"): "B03BA01", ("zinc sulfate", "oral"): "A12CB01", ("ferrous fumarate", "oral"): "B03AA02",
    ("ferrous sulfate", "oral"): "B03AA07", ("ferrous ascorbate", "oral"): "B03AA",
}
ASPIRIN_LOW_DOSE_MG = 150   # aspirin <= 150 mg per unit: platelet inhibitor B01AC06, otherwise analgesic N02BA01

# Reviewed ATC -> study class (first matching prefix wins). Exceptions keep the study's published class definitions:
# clonazepam (ATC N03AE01) is a benzodiazepine; prochlorperazine (N05AB04) and meclozine (R06AE05) are counted as
# antivertigo; glucosamine, chondroitin and diacerein (M01AX) are grouped with muscle relaxants and gabapentinoids,
# while nabumetone (M01AX01) stays an NSAID.
ATC_CLASS = [
    ("C07AA05", "propranolol"), ("N03AE01", "benzodiazepine"), ("N05BA", "benzodiazepine"), ("N05CD", "benzodiazepine"),
    ("N05AB04", "antivertigo"), ("R06AE05", "antivertigo"), ("R06AE55", "antivertigo"), ("N07CA", "antivertigo"),
    ("A01AB", "antimicrobial"),   # local oral anti-infectives (e.g. miconazole oral gel)
    ("M01AX01", "nsaid"), ("M01AX", "msk_neuropathic"), ("M03", "msk_neuropathic"), ("N03AX12", "msk_neuropathic"),
    ("N03AX16", "msk_neuropathic"),
    ("C02", "antihypertensive"), ("C03", "antihypertensive"), ("C07", "antihypertensive"), ("C08", "antihypertensive"),
    ("C09", "antihypertensive"), ("A10", "antidiabetic"), ("C10AA", "lipid_lowering"), ("C10B", "lipid_lowering"),
    ("B01AC", "antiplatelet_nitrate"), ("C01DA", "antiplatelet_nitrate"), ("A02", "acid_suppressant"),
    ("A03", "gi_motility"), ("A04", "gi_motility"), ("A06", "gi_motility"), ("A07CA", "gi_motility"),
    ("A07DA", "gi_motility"), ("N02BE", "paracetamol"), ("M01A", "nsaid"), ("M02AA", "nsaid"),
    ("N06A", "antidepressant"), ("N06CA", "antidepressant"), ("A12AA", "calcium_vitd"), ("A12AX", "calcium_vitd"),
    ("A11CC", "calcium_vitd"), ("B03A", "iron_folate"), ("B03BB", "iron_folate"), ("B03BA", "vitamin_b_multi"),
    ("A11", "vitamin_b_multi"), ("A12CB", "vitamin_b_multi"), ("J01", "antimicrobial"), ("J02", "antimicrobial"),
    ("J04", "antimicrobial"), ("P01", "antimicrobial"), ("P02", "antimicrobial"), ("P03", "antimicrobial"),
    ("D01", "antimicrobial"), ("D06", "antimicrobial"), ("G01", "antimicrobial"), ("A07A", "antimicrobial"),
    ("R06", "antihistamine_respiratory"), ("R03", "antihistamine_respiratory"), ("R05", "antihistamine_respiratory"),
    ("R01", "antihistamine_respiratory"),
]


# ----------------------------------------------------------------------------- step 1: merge and agreement
def _read(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in OUTPUT_COLUMNS if c not in df]
    for c in missing:
        df[c] = ""
    return df[OUTPUT_COLUMNS].apply(lambda s: s.str.strip())


def ingredient_list(text) -> list:
    return sorted({normalise_ingredient(x) for x in re.split(r"[;+]", str(text or "")) if x.strip()})


def normalise_ingredient(name) -> str:
    name = re.sub(r"\s+", " ", str(name).lower().replace("_", " ")).strip(" .,")
    return SYNONYMS.get(name, name)


def format_problems(row) -> str:
    issues = []
    if row["match_level"] not in MATCH_LEVELS:
        issues.append("unknown match_level")
    if row["route"] not in ROUTES:
        issues.append("unknown route")
    if row["match_level"] in IDENTIFIED:
        if not row["ingredients"]:
            issues.append("identified without ingredients")
        if not row["source_url"].startswith(("http://", "https://")):
            issues.append("identified without a source URL")
    return "; ".join(issues)


def merge(inventory: pd.DataFrame) -> pd.DataFrame:
    paths = sorted((OUT / "batches").glob("batch_*_output.csv"))
    primary = pd.concat([_read(p).assign(batch_file=p.name) for p in paths], ignore_index=True)
    primary = primary.drop_duplicates("review_key", keep="last")
    out = inventory.merge(primary.drop(columns=["brand", "dosage_form", "recorded_strength"]), on="review_key", how="left")
    out["match_level"] = out["match_level"].fillna("not_returned").replace("", "not_returned")
    out = out.fillna("")
    out["ingredient_set"] = out["ingredients"].map(lambda t: ";".join(ingredient_list(t)))
    out["format_problems"] = out.apply(format_problems, axis=1)
    out["identified"] = out["match_level"].isin(IDENTIFIED) & out["format_problems"].eq("")
    return out


def cohen_kappa(a, b) -> float:
    a, b = pd.Series(list(a)), pd.Series(list(b))
    labels = sorted(set(a) | set(b))
    po = float((a.to_numpy() == b.to_numpy()).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agreement(verified: pd.DataFrame) -> tuple:
    path = OUT / "batches" / "second_review_output.csv"
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    second = _read(path)
    second["ingredient_set_2"] = second["ingredients"].map(lambda t: ";".join(ingredient_list(t)))
    both = verified.merge(second[["review_key", "match_level", "ingredient_set_2"]].rename(
        columns={"match_level": "match_level_2"}), on="review_key", how="inner")
    id1, id2 = both["match_level"].isin(IDENTIFIED), both["match_level_2"].isin(IDENTIFIED)
    both_id = id1 & id2
    same_set = both["ingredient_set"].eq(both["ingredient_set_2"])
    # Active-moiety sets: salt and spelling conventions ("pantoprazole sodium" vs "pantoprazole sodium
    # sesquihydrate", meclizine vs meclozine) are not identity disagreements.
    moiety = lambda s: ";".join(sorted({base_name(i) for i in s.split(";") if i}))
    m1, m2 = both["ingredient_set"].map(moiety), both["ingredient_set_2"].map(moiety)
    same_moiety = m1.eq(m2)
    # Identity outcome per product: the active-moiety set when identified, otherwise "unidentified".
    o1 = np.where(id1, m1, "unidentified")
    o2 = np.where(id2, m2, "unidentified")
    rows = [
        {"measure": "products double-reviewed", "value": len(both)},
        {"measure": "identified by both arms", "value": int(both_id.sum())},
        {"measure": "identified by one arm only", "value": int((id1 ^ id2).sum())},
        {"measure": "same ingredient names when both identified, %", "value": 100 * same_set[both_id].mean() if both_id.any() else np.nan},
        {"measure": "same active moieties when both identified, %", "value": 100 * same_moiety[both_id].mean() if both_id.any() else np.nan},
        {"measure": "Cohen's kappa, identified vs not", "value": cohen_kappa(id1, id2)},
        {"measure": "Cohen's kappa, identity outcome (active moieties or unidentified)", "value": cohen_kappa(o1, o2)},
        {"measure": "Cohen's kappa, match level", "value": cohen_kappa(both["match_level"], both["match_level_2"])},
    ]
    both["moieties"], both["moieties_2"] = m1, m2
    both["kind"] = np.where(id1 != id2, "identified by one arm only",
                            np.where(same_moiety, "naming only (same active moieties)", "different active moieties"))
    disagreements = both[(id1 != id2) | (both_id & ~same_set)][
        ["review_key", "brand", "dosage_form", "recorded_strength", "kind", "match_level", "ingredient_set",
         "match_level_2", "ingredient_set_2"]]
    return pd.DataFrame(rows), disagreements


# ----------------------------------------------------------------------------- step 2: RxNorm
def _client(enabled=True):
    from .coding_audit import RxNavClient
    return RxNavClient(CACHE, enabled=enabled)


def _ids(result):
    return ((result or {}).get("data", {}).get("idGroup") or {}).get("rxnormId") or []


def _to_ingredient(client, rxcui):
    """RxNorm ingredient (IN or MIN) for a concept found by name; a precise ingredient (salt) maps to its IN."""
    props = ((client.get(f"rxcui/{rxcui}/properties.json") or {}).get("data", {}).get("properties") or {})
    tty = props.get("tty", "")
    if tty in ("IN", "MIN"):
        return rxcui, tty, props.get("name", "")
    related = (client.get(f"rxcui/{rxcui}/related.json", {"tty": "IN"}) or {}).get("data", {})
    for group in (related.get("relatedGroup") or {}).get("conceptGroup") or []:
        for concept in group.get("conceptProperties") or []:
            return concept["rxcui"], "IN", concept["name"]
    return "", tty, props.get("name", "")


def rxnorm_ingredient(client, name):
    """(rxcui, tty, rxnorm_name, how) for one verified ingredient name; exact normalised match only."""
    for how, query in (("exact", name), ("salt removed", re.sub(r"\s+", " ", re.sub(SALT_WORDS, "", name)).strip())):
        if not query:
            continue
        ids = _ids(client.get("rxcui.json", {"name": query, "search": 2}))
        if ids:
            rxcui, tty, rx_name = _to_ingredient(client, ids[0])
            if rxcui:
                return rxcui, tty, rx_name, how
    return "", "", "", "not in RxNorm"


def atc_codes(client, rxcui) -> list:
    data = (client.get(f"rxcui/{rxcui}/property.json", {"propName": "ATC"}) or {}).get("data", {})
    return sorted({p["propValue"] for p in (data.get("propConceptGroup") or {}).get("propConcept") or []})


def combination_key(ingredients) -> str:
    """RxNorm multiple-ingredient (MIN) name, e.g. "esomeprazole / naproxen"."""
    return " / ".join(sorted({base_name(i) for i in ingredients}))


def rxnorm(verified: pd.DataFrame) -> pd.DataFrame:
    client = _client(enabled=True)
    sets = [[i for i in s.split(";") if i] for s in verified.loc[verified["identified"], "ingredient_set"]]
    names = sorted({i for s in sets for i in s})
    combos = sorted({combination_key(s) for s in sets if len({base_name(i) for i in s}) > 1})
    rows = []
    for name in names:
        rxcui, tty, rx_name, how = rxnorm_ingredient(client, name)
        rows.append({"ingredient": name, "kind": "ingredient", "rxcui": rxcui, "tty": tty, "rxnorm_name": rx_name,
                     "match": how, "atc_codes": ";".join(atc_codes(client, rxcui)) if rxcui else ""})
    for name in combos:
        ids = _ids(client.get("rxcui.json", {"name": name, "search": 2}))
        props = ((client.get(f"rxcui/{ids[0]}/properties.json") or {}).get("data", {}).get("properties") or {}) if ids else {}
        is_min = props.get("tty") == "MIN"
        rows.append({"ingredient": name, "kind": "combination", "rxcui": ids[0] if is_min else "",
                     "tty": props.get("tty", ""), "rxnorm_name": props.get("name", ""),
                     "match": "exact" if is_min else "not in RxNorm",
                     "atc_codes": ";".join(atc_codes(client, ids[0])) if is_min else ""})
    version = (client.get("version.json") or {}).get("data", {}).get("version", "")
    return pd.DataFrame(rows).assign(rxnorm_version=version, source="https://rxnav.nlm.nih.gov/REST/")


# ----------------------------------------------------------------------------- step 3: ATC review
def base_name(name) -> str:
    """Active moiety: parenthetical text removed and salt words dropped after the first word, so
    "esomeprazole magnesium" -> "esomeprazole" but "calcium carbonate" and "magnesium hydroxide" stay whole."""
    name = re.sub(r"\(.*?\)", " ", str(name).lower()).replace("-", " ")
    words = name.split()
    if not words:
        return ""
    tail = re.sub(SALT_WORDS, "", " ".join(words[1:]))
    stripped = re.sub(r"\s+", " ", f"{words[0]} {tail}").strip()
    return SYNONYMS.get(stripped, stripped)


def _strength_mg(text, pattern):
    m = re.search(r"(?:" + pattern + r")[^;]*?(\d+(?:\.\d+)?)\s*mg", str(text).lower())
    return float(m.group(1)) if m else np.nan


def choose_atc(ingredient, route, codes, strengths="", recorded_strength=""):
    """(code, rule) for one ingredient: aspirin dose, ingredient + route rule, route filter, then the single
    remaining candidate. Ambiguity is returned as the common ATC level (>= 4 characters) or no code."""
    route = route or "oral"
    full = normalise_ingredient(ingredient)
    base = full if (full, route) in SPECIAL else base_name(ingredient)
    if base == "aspirin" and route == "oral":
        mg = _strength_mg(strengths, r"aspirin|acetylsalicylic")
        if np.isnan(mg):
            mg = _strength_mg(recorded_strength, r"")
        if not np.isnan(mg):
            return ("B01AC06", "aspirin low dose") if mg <= ASPIRIN_LOW_DOSE_MG else ("N02BA01", "aspirin analgesic dose")
    if (base, route) in SPECIAL:
        return SPECIAL[(base, route)], "ingredient and route rule"
    if not codes:
        return "", "no ATC candidate"
    kept = []
    for tier in ROUTE_PREFIXES.get(route, []):
        kept = [c for c in codes if c.startswith(tier)]
        if kept:
            break
    if route not in ROUTE_PREFIXES:                         # oral, rectal, parenteral: systemic codes
        kept = [c for c in codes if not c.startswith(LOCAL_PREFIXES)]
    kept = kept or codes
    if len(kept) == 1:
        return kept[0], "single candidate after route filter"
    common = _common_prefix(kept)
    return (common if len(common) >= 4 else ""), f"ambiguous: {';'.join(kept)}"


def _common_prefix(codes):
    prefix = codes[0]
    for c in codes[1:]:
        while not c.startswith(prefix):
            prefix = prefix[:-1]
    # ATC levels have lengths 1, 3, 4, 5 and 7
    for length in (7, 5, 4, 3, 1):
        if len(prefix) >= length:
            return prefix[:length]
    return ""


ADJUVANTS = {"caffeine", "simethicone"}   # ignored when they accompany another active ingredient


def review_atc(verified: pd.DataFrame, rx: pd.DataFrame) -> pd.DataFrame:
    table = rx.set_index("ingredient")
    codes = table["atc_codes"].map(lambda s: [c for c in s.split(";") if c]).to_dict()
    rxcuis = table["rxcui"].to_dict()
    rows = []
    for _, r in verified.iterrows():
        ings = [i for i in r["ingredient_set"].split(";") if i] if r["identified"] else []
        picks = [choose_atc(i, r["route"], codes.get(i, []), r["ingredient_strengths"], r["recorded_strength"])
                 for i in ings]
        atc = [p[0] for p in picks]
        active = [(i, c) for i, c in zip(ings, atc) if base_name(i) not in ADJUVANTS] or list(zip(ings, atc))
        classes = {study_class(c) for _, c in active if c}
        if not ings:
            code, rule = "", "not identified"
        elif len(ings) == 1:
            code, rule = picks[0]
        elif codes.get(combination_key(ings)):
            code, rule = choose_atc(combination_key(ings), r["route"], codes[combination_key(ings)])
            rule = f"combination code from RxNorm ({rule})"
        else:
            known = [c for _, c in active if c]
            code = _common_prefix(known) if known and len(known) == len(active) else ""
            code = code if len(code) >= 3 else ""
            rule = ("combination: common ATC level" if code else
                    "combination: ingredients share the study class" if len(classes) == 1 and len(known) == len(active)
                    else "combination: ingredients differ or lack ATC")
        product_class = study_class(code) if code and study_class(code) != "other" else (
            next(iter(classes)) if len(classes) == 1 and all(c for _, c in active) else "")
        rows.append({"review_key": r["review_key"],
                     "rxcuis": ";".join(f"{i}={rxcuis.get(i) or '?'}" for i in ings),
                     "all_in_rxnorm": bool(ings) and all(rxcuis.get(i) for i in ings),
                     "ingredient_atc": ";".join(f"{i}={c or '?'}" for i, c in zip(ings, atc)),
                     "reviewed_atc": code, "atc_rule": rule,
                     "atc_scope": "product_verified" if r["match_level"] == "exact_product" and r["route"] else "ingredient_candidate",
                     "atc_class": product_class,
                     # WHO gives combinations their own codes (e.g. N02BE51), so a combination without an RxNorm
                     # combination code is always reviewed against the WHO index.
                     "needs_atc_review": bool(ings) and (not product_class or "ambiguous" in rule or "differ" in rule
                                                         or (len(ings) > 1 and "RxNorm" not in rule))})
    return verified.merge(pd.DataFrame(rows), on="review_key", how="left")


def group_key(ingredient_set, route) -> str:
    """Review unit for WHO-index decisions: active moieties + route (blank route = oral)."""
    return ";".join(sorted({base_name(i) for i in ingredient_set.split(";") if i})) + " | " + (route or "oral")


def apply_who_review(reviewed: pd.DataFrame) -> pd.DataFrame:
    """Overwrite automated results with WHO-index review decisions (outputs/drug_identity/atc_review/*_output.csv)
    for products still flagged for review."""
    paths = sorted((OUT / "atc_review").glob("atc_batch_*_output.csv"))
    if not paths:
        return reviewed
    decisions = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in paths], ignore_index=True)
    decisions = decisions[decisions["decision"].isin(["assigned", "common_level"]) & decisions["reviewed_atc"].ne("")]
    lookup = decisions.set_index("group_key")
    r = reviewed.copy()
    r["group_key"] = [group_key(s, rt) for s, rt in zip(r["ingredient_set"], r["route"])]
    hit = r["needs_atc_review"].astype(bool) & r["group_key"].isin(lookup.index)
    r.loc[hit, "reviewed_atc"] = r.loc[hit, "group_key"].map(lookup["reviewed_atc"])
    r.loc[hit, "atc_rule"] = "WHO ATC index review: " + r.loc[hit, "group_key"].map(lookup["decision"])
    r.loc[hit, "atc_source_url"] = r.loc[hit, "group_key"].map(lookup["who_url"])
    r.loc[hit, "atc_class"] = r.loc[hit, "reviewed_atc"].map(study_class)
    r.loc[hit, "needs_atc_review"] = False
    return r


def line_classes() -> pd.DataFrame:
    """line_id -> ATC-derived study class and code for every drug line, via the line's product review key
    (coding-audit line inventory). Blank class = product not verified or not classified."""
    lines = pd.read_pickle(ROOT / "outputs" / "research_private" / "coding_audit" / "annotated_drug_lines.pkl")
    reviewed = pd.read_csv(OUT / "brand_identity_reviewed.csv", dtype=str, keep_default_na=False)
    return lines[["line_id", "review_key"]].merge(reviewed[["review_key", "atc_class", "reviewed_atc"]],
                                                  on="review_key", how="left").fillna("")


# ----------------------------------------------------------------------------- step 4: study classes
def study_class(atc) -> str:
    for prefix, cls in ATC_CLASS:
        if str(atc).startswith(prefix):
            return cls
    return "other" if atc else ""


def compare_classes(reviewed: pd.DataFrame) -> tuple:
    r = reviewed.copy()
    r["lines"] = r["lines"].astype(int)
    first_category = r["stored_categories"].str.split(" | ", regex=False).str[0]
    r["legacy_class"] = [drugs.classify(b, c if c else None)[0] for b, c in zip(r["brand"], first_category)]
    has = r["atc_class"].ne("")
    r["agrees"] = has & r["legacy_class"].eq(r["atc_class"])
    by_class = r[has].groupby("legacy_class").agg(products=("review_key", "size"), lines=("lines", "sum"),
                                                  agree_lines=("lines", lambda s: int(s[r.loc[s.index, "agrees"]].sum())))
    by_class["agreement_%"] = 100 * by_class["agree_lines"] / by_class["lines"]
    confusion = r[has].pivot_table(index="legacy_class", columns="atc_class", values="lines", aggfunc="sum", fill_value=0)
    changes = r[has & ~r["agrees"]].sort_values("lines", ascending=False)[
        ["brand", "dosage_form", "recorded_strength", "lines", "legacy_bases", "stored_categories", "legacy_class",
         "ingredient_set", "reviewed_atc", "atc_class", "match_level", "source_url"]]
    return by_class.reset_index(), confusion, changes


def coverage(reviewed: pd.DataFrame, total_lines: int) -> pd.DataFrame:
    r = reviewed.assign(lines=reviewed["lines"].astype(int))
    rows = [{"state": "all drug lines in the database", "products": np.nan, "lines": total_lines}]
    rows.append({"state": "in verification scope", "products": len(r), "lines": int(r["lines"].sum())})
    for level in MATCH_LEVELS + ["not_returned"]:
        m = r["match_level"].eq(level)
        rows.append({"state": f"match level: {level}", "products": int(m.sum()), "lines": int(r.loc[m, "lines"].sum())})
    for label, m in [("identified ingredient(s) with source URL", r["identified"]),
                     ("every ingredient has an RxNorm concept", r["all_in_rxnorm"].astype(bool)),
                     ("reviewed ATC code assigned", r["reviewed_atc"].ne("")),
                     ("study class from ATC", r["atc_class"].ne("")),
                     ("needs manual ATC review", r["needs_atc_review"].astype(bool))]:
        rows.append({"state": label, "products": int(m.sum()), "lines": int(r.loc[m, "lines"].sum())})
    out = pd.DataFrame(rows)
    out["percent_of_all_lines"] = 100 * out["lines"] / total_lines
    return out


def main():
    inventory = pd.read_csv(OUT / "inventory.csv", dtype=str, keep_default_na=False)
    queue = pd.read_csv(ROOT / "outputs" / "research_private" / "coding_audit" / "drug_identity_review.csv", dtype=str,
                        keep_default_na=False)
    total_lines = int(queue.loc[queue["brand_key"].ne(""), "lines"].astype(int).sum())
    verified = merge(inventory)
    agree, disagreements = agreement(verified)
    rx = rxnorm(verified)
    reviewed = apply_who_review(review_atc(verified, rx))
    by_class, confusion, changes = compare_classes(reviewed)
    OUT.mkdir(parents=True, exist_ok=True)
    reviewed.to_csv(OUT / "brand_identity_reviewed.csv", index=False)
    rx.to_csv(OUT / "ingredient_rxnorm_atc.csv", index=False)
    agree.to_csv(OUT / "second_review_agreement.csv", index=False)
    disagreements.to_csv(OUT / "second_review_disagreements.csv", index=False)
    coverage(reviewed, total_lines).to_csv(OUT / "coverage.csv", index=False)
    by_class.to_csv(OUT / "class_agreement.csv", index=False)
    confusion.to_csv(OUT / "class_confusion_lines.csv")
    changes.to_csv(OUT / "class_changes.csv", index=False)
    reviewed[reviewed["needs_atc_review"].astype(bool)].to_csv(OUT / "atc_review_queue.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "protocol": "docs/prescribing/DRUG_IDENTITY_VERIFICATION_PROTOCOL.md", "rxnorm_version": rx["rxnorm_version"].iloc[0] if len(rx) else "",
        "products": len(reviewed), "status": "AI-assisted public-source verification, pending pharmacist review"}, indent=2),
        encoding="utf-8")
    print(coverage(reviewed, total_lines).to_string(index=False))
    print(agree.to_string(index=False))


if __name__ == "__main__":
    main()
