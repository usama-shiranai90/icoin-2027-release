"""
Drug name -> therapeutic class.

The stored rx_category is a free-text label typed by data-entry staff and is wrong for several frequent brands
(propranolol and baclofen under "Beta Blocker", aspirin under "NSAIDs", nitrates under "ARB/ACEI", insulin under
"Others"), and 4,005 drug lines have no category at all. Classes are therefore assigned by name rules first and by
the stored category second. Each rule records its basis:

    generic    the brand's generic ingredient is known (Bangladesh brand register)
    inferred   generic not verified; class inferred from the complaints recorded with the prescriptions
    category   no name rule; the stored category is trusted

The mapping table written by `mapping_table` is meant for review by a Bangladeshi clinician or pharmacist.
"""
import re

import pandas as pd

CLASSES = {
    "antihypertensive": "Antihypertensive (ACEI/ARB, CCB, cardioselective beta-blocker, diuretic, combination)",
    "propranolol": "Propranolol (non-selective beta-blocker, symptomatic use)",
    "antidiabetic": "Antidiabetic (metformin, sulfonylurea, DPP-4 inhibitor, insulin)",
    "lipid_lowering": "Statin",
    "antiplatelet_nitrate": "Antiplatelet or nitrate",
    "acid_suppressant": "Acid suppressant (PPI, H2-blocker, antacid, sucralfate)",
    "gi_motility": "GI motility (prokinetic, antispasmodic, antiemetic, laxative, antidiarrhoeal)",
    "paracetamol": "Paracetamol",
    "nsaid": "NSAID",
    "msk_neuropathic": "Muscle relaxant, gabapentinoid or glucosamine",
    "benzodiazepine": "Benzodiazepine",
    "antidepressant": "Antidepressant (TCA, SSRI/SNRI, flupentixol-melitracen)",
    "calcium_vitd": "Calcium with or without vitamin D",
    "iron_folate": "Iron and/or folic acid",
    "vitamin_b_multi": "Vitamin B complex, multivitamin or zinc",
    "antimicrobial": "Antimicrobial (antibacterial, antifungal, antiprotozoal, anthelmintic, scabicide)",
    "antihistamine_respiratory": "Antihistamine, montelukast, bronchodilator, inhaled steroid, cough or nasal preparation",
    "antivertigo": "Antivertigo (cinnarizine, flunarizine, betahistine, prochlorperazine, meclizine)",
    "other": "Other or unmapped",
}

SHORT = {
    "antihypertensive": "Antihypertensive", "propranolol": "Propranolol", "antidiabetic": "Antidiabetic",
    "lipid_lowering": "Statin", "antiplatelet_nitrate": "Antiplatelet/nitrate", "acid_suppressant": "Acid suppressant",
    "gi_motility": "GI motility", "paracetamol": "Paracetamol", "nsaid": "NSAID", "msk_neuropathic": "Muscle relaxant/neuropathic",
    "benzodiazepine": "Benzodiazepine", "antidepressant": "Antidepressant", "calcium_vitd": "Calcium/vit D",
    "iron_folate": "Iron/folate", "vitamin_b_multi": "Vitamin B/multivitamin", "antimicrobial": "Antimicrobial",
    "antihistamine_respiratory": "Antihistamine/respiratory", "antivertigo": "Antivertigo", "other": "Other",
}

# (class, basis, pattern matched against the lower-cased, whitespace-collapsed brand name)
NAME_RULES = [
    ("propranolol", "generic", r"^indever"),
    ("msk_neuropathic", "generic", r"^(flexibac|beklo|myolax|pregab|pegalin|pregalin|gaba-?p|joinix|jointec)"),
    ("msk_neuropathic", "inferred", r"^(relentus|ternilla)"),
    ("antiplatelet_nitrate", "generic", r"^(ecosprin|clopid|anclog|nitromint|nitrocard|nidocard)"),
    ("antihypertensive", "generic", r"^(camlodin|fixocard|angilock|losart|omlesan|olmesan|bisoprol|amdocal|osartil|prosan|duopres|lipril)"),
    ("antihypertensive", "inferred", r"^tenocab"),
    ("antidiabetic", "generic", r"^(mixt[ae]rd|metfo|linatab|ansulin|maxsulin|humulin|actrapid|insulin)"),
    ("lipid_lowering", "generic", r"^(atova|rosuva|tiginor|angitor)"),
    ("acid_suppressant", "generic", r"^(seclo|finix|rabeca|rabe\b|pep 20|marlox|exium|esoral|nexum|pantobex|maganta|entacyd|gastralfet)"),
    ("acid_suppressant", "inferred", r"^neso"),
    ("gi_motility", "generic", r"^(avolac|mom$|.*milk of magnesia|magsulf|meverin|zymet|flatameal|ors$|flacol|ridon|emistat|"
                               r"visceralgine|algin|onium|omidon|domiren|deflux)"),
    ("gi_motility", "inferred", r"^(mave|viset|magfin|butapen|iriban|rostril)"),
    ("paracetamol", "generic", r"^(napa|ace$|ace plus|parapyrol|pyrenol|tamen x)"),
    ("nsaid", "generic", r"^(naprosyn|naprox|anaflex|tufnil|torax|dysmen|flexi$|mervan|zolfin)"),
    ("benzodiazepine", "generic", r"^(sedil|dormicum|zolium|epitra|arotril|pase$|rivotril|clonatril|laxyl|bopam|xionil|norry)"),
    ("antidepressant", "generic", r"^(nortrin|melixol|esita|duloxen)"),
    ("calcium_vitd", "generic", r"^(calbo|acical|ostocal|coracal|fossical|caldil|calvimax|calcin|ostogen|nameso)"),
    ("iron_folate", "generic", r"^(ferocit|zif-?ci|feofol|ipec|hemofix|folison)"),
    ("vitamin_b_multi", "generic", r"^(fil+wel|zinc|xinc|power b|x-?trum|vidalin|novelta)"),
    ("antimicrobial", "generic", r"^(filmet|metro$|cef-3|furocef|cefotil|ceftron|nintoin|scabex|econate|gynokmix|gynomix|"
                                 r"gynaepro|microral|micoral|omastin|flugal|secnid|zox$|doxicab|quinox|flucloxin|"
                                 r"fimoxyclav|zimax|azin$|rutix|nystat|alben|flamyd|nebanol)"),
    ("antimicrobial", "inferred", r"^kilmax"),
    ("antihistamine_respiratory", "generic", r"^(alatrol|deslor|fexo|oradin|tofen|loratin|loratadin|rupa$|montene|monas|"
                                             r"montair|adovas|bukof|ambrox|mucolet|mucolyte|sultolin|ventolin|azmasol|"
                                             r"beclomin|ticamet|doxiva|contine|unicontine|afrin|flixonase)"),
    ("antihistamine_respiratory", "inferred", r"^(acitrin|docopa)"),
    ("antivertigo", "generic", r"^(cinaron|norium|revert|stemetil|vergon|acliz|vertina|cinneri|flunari)"),
    ("other", "generic", r"^(pizofen|pizo a|migranil|tramal|normens|nordette|ovulet|febustat|febus|feburen|esloric|uromax|"
                         r"urodart|cortan|dermovate|dermasol|clob|exovate|traxyl|anustat|apsol|daflon|encorate)"),
    ("other", "inferred", r"^(antazol|renova|amelin|normanol|hpr$|ucol|reelife|adiponil|tamen$)"),
]

CATEGORY_CLASS = {
    "ARB/ACEI": "antihypertensive", "Beta Blocker": "antihypertensive", "Ca Blocker": "antihypertensive",
    "Combination Antihypertenive": "antihypertensive", "Diuretics": "antihypertensive", "Anti-HTM": "antihypertensive",
    "Oral Hypo Glycenic Drug": "antidiabetic", "Insulin": "antidiabetic", "Hypoglycaemic Agent": "antidiabetic",
    "Lipid Lowering agents": "lipid_lowering",
    "Anti-Platelet": "antiplatelet_nitrate", "GTN": "antiplatelet_nitrate",
    "PPI": "acid_suppressant", "H2-Blocker": "acid_suppressant", "Antacids": "acid_suppressant",
    "PANTOPRAZOL": "acid_suppressant", "ESOMEPRAZOL": "acid_suppressant",
    "Domperidne": "gi_motility", "Antispasmodics": "gi_motility", "Trimonium": "gi_motility",
    "Temorium Methylsulphate": "gi_motility", "Ondansetron": "gi_motility", "anti emetic": "gi_motility",
    "Anti-Vomiting": "gi_motility",
    "Paracetamol": "paracetamol",
    "NSAIDs": "nsaid", "Naproxen": "nsaid", "Aceclofcnac": "nsaid", "Diclofenac": "nsaid", "Ibuprofen": "nsaid",
    "Bromazepum": "benzodiazepine", "BROMAZEPAM": "benzodiazepine", "Clonazepum": "benzodiazepine",
    "Sedative": "benzodiazepine",
    "TCA/SSRI": "antidepressant", "Antidepresent": "antidepressant",
    "Calcium+Vit+D": "calcium_vitd", "Calcium": "calcium_vitd",
    "FERROUS ASCORBATE": "iron_folate",
    "Vitamin": "vitamin_b_multi", "Vitamin+Minaral": "vitamin_b_multi", "Minerals": "vitamin_b_multi",
    "Vitamin B1 + Vitamin B6 + Vitamin B12": "vitamin_b_multi",
    "Anti-biotics": "antimicrobial", "Ciprofloxacin": "antimicrobial", "Levofloxacin": "antimicrobial",
    "Anti Fungal": "antimicrobial", "Albendazole": "antimicrobial",
    "Monteleukast": "antihistamine_respiratory", "Fexofenadin": "antihistamine_respiratory",
    "Anti Histacin": "antihistamine_respiratory", "anti asthmatics": "antihistamine_respiratory",
    "LORATADINE": "antihistamine_respiratory", "RUPATADINE": "antihistamine_respiratory",
    "CINNERIZIN+DIMENHYDRYNATE": "antivertigo", "FLUNARIZIN": "antivertigo",
}
_COMPILED = [(cls, basis, re.compile(pattern)) for cls, basis, pattern in NAME_RULES]


def normalise_name(name) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def classify(name, category) -> tuple:
    """(class, basis) for one drug line."""
    key = normalise_name(name)
    for cls, basis, pattern in _COMPILED:
        if pattern.search(key):
            return cls, basis
    if category in CATEGORY_CLASS:
        return CATEGORY_CLASS[category], "category"
    return "other", "unmapped"


def drug_lines() -> pd.DataFrame:
    """Every prescribed drug line with its brand, stored category and assigned class."""
    # Name classification also serves offline dictionary audits; database access
    # is needed only when extracting source lines.
    from phc_xai.config import DB_CONFIG
    from phc_xai.data import fq, qdf

    s = DB_CONFIG["schema"]
    lines = qdf(f"""
        SELECT d.id AS line_id, d.prescription_id, trim(n.drug_name) AS drug_name, c.cat_name AS stored_category
        FROM {fq(s, "rx_prescription_drugs")} d
        LEFT JOIN {fq(s, "rx_drug_name")} n ON n.drug_id = d.drug_id
        LEFT JOIN {fq(s, "rx_category")} c ON c.cat_id = n.cat_id
    """)
    assigned = [classify(n, c) for n, c in zip(lines["drug_name"], lines["stored_category"])]
    lines["drug_class"] = [a[0] for a in assigned]
    lines["basis"] = [a[1] for a in assigned]
    lines.loc[lines["drug_name"].fillna("").str.strip().eq(""), ["drug_class", "basis"]] = ["other", "blank name"]
    return lines


def mapping_table(lines: pd.DataFrame) -> pd.DataFrame:
    """Brand-level mapping with use counts, for clinical review (aggregate, no patient data)."""
    table = (lines.assign(drug_name=lines["drug_name"].fillna(""), stored_category=lines["stored_category"].fillna("<none>"))
             .groupby(["drug_class", "drug_name", "stored_category", "basis"]).size().rename("lines").reset_index()
             .sort_values(["drug_class", "lines"], ascending=[True, False]))
    table["recategorised"] = table["stored_category"].map(CATEGORY_CLASS).fillna("other").ne(table["drug_class"])
    return table
