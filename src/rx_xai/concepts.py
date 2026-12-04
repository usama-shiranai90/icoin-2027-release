"""
Documented complaint concepts.

The complaint text (structured template picks and the doctor's free text) is the only record of why a patient came.
This lexicon codes it into named concepts, each with an ICPC-2 reason-for-encounter code and an ICD-10 code. The codes
name the concept; they are not confirmed diagnoses, and the doctor writes the text inside the prescription, so the
concepts are retrospective documentation.

A mention is negated when a negation word precedes it in the same clause ("no DM", "not diabetic").
"""
import re

import numpy as np
import pandas as pd

# name: (pattern, ICPC-2, ICD-10, description)
LEXICON = {
    "known_hypertension": (r"\bhtn\b|hypertens|high (blood )?pressure|high bp\b", "K86", "I10", "Hypertension"),
    "known_diabetes": (r"\bdm\b|diabet|\bsugar\b", "T90", "E11", "Diabetes mellitus"),
    "hypotension": (r"hypotens|low (blood )?pressure|low bp\b", "K88", "I95", "Low blood pressure"),
    "asthma_copd": (r"asthma|copd|wheez", "R96", "J45", "Asthma or COPD"),
    "chest_pain": (r"chest pain|chest tight|angina", "A11", "R07.4", "Chest pain"),
    "palpitation": (r"palpitat", "K04", "R00.2", "Palpitations"),
    "breathlessness": (r"breathless|\bsob\b|short(ness)? of breath|dyspn", "R02", "R06.0", "Breathlessness"),
    "cough_cold": (r"cough|\bcold\b|sore throat|pharyng|rhinit|sneez|coryza", "R05", "J06.9", "Cough or cold"),
    "fever": (r"fever|pyrexia", "A03", "R50.9", "Fever"),
    "dyspepsia": (r"gastri|\bacid|dyspep|heart ?burn|epigast|ulcer|burning sensation|indigestion|flatulen", "D07",
                  "K30", "Dyspepsia, gastric acidity"),
    "abdominal_pain": (r"abdominal pain|abdomen pain|pain (in|at) (the )?abdomen", "D01", "R10.4", "Abdominal pain"),
    "bowel": (r"constipat|loose motion|diarrh|dysentery", "D12", "K59.0", "Constipation or diarrhoea"),
    "nausea_vomiting": (r"nausea|vomit", "D09", "R11", "Nausea or vomiting"),
    "back_pain": (r"back ?pain|\blbp\b|backache|low back", "L03", "M54.5", "Back pain"),
    "joint_pain": (r"joint|knee|arthr|shoulder|neck pain|ankle", "L20", "M25.5", "Joint pain"),
    "body_ache": (r"body ?ache|myalg|generali[sz]ed (body )?pain|muscle pain|cramp", "L18", "M79.1", "Body ache"),
    "headache": (r"headache|head ache|migraine", "N01", "R51", "Headache"),
    "vertigo": (r"vertigo|dizz|giddi", "N17", "R42", "Vertigo or dizziness"),
    "weakness": (r"weak|fatigue|tired|letharg", "A04", "R53", "Weakness or fatigue"),
    "insomnia": (r"insomnia|sleep", "P06", "G47.0", "Sleep disturbance"),
    # \btension\b: "tension" must not match inside "hypertension"
    "anxiety_depression": (r"anxiety|anxious|\btension\b|depress|restless|worr", "P01", "F41.9", "Anxiety or low mood"),
    "numbness": (r"numb|tingl|paraesth|pins and needles", "N06", "R20.2", "Numbness or tingling"),
    "anaemia": (r"anaemi|anemi|pallor", "B82", "D64.9", "Anaemia"),
    "skin": (r"itch|scabies|rash|fung|ringworm|skin|eczema|pruritus", "S02", "L29.9", "Skin complaint or itch"),
    "urinary": (r"\buti\b|burning micturi|dysuria|micturi|urinary|urine", "U01", "N39.0", "Urinary complaint"),
    "vaginal_discharge": (r"leucorr|leukorr|white discharge|vaginal", "X14", "N89.8", "Vaginal discharge"),
    "obesity": (r"obes|overweight", "T82", "E66.9", "Obesity"),
    "anorexia": (r"anorexia|appetite", "T03", "R63.0", "Loss of appetite"),
}
INFECTION = ("fever", "cough_cold", "urinary", "skin", "vaginal_discharge", "bowel")
NEGATION = re.compile(r"\b(no|not|without|nil|denies|never)\b")
CLAUSE = re.compile(r"[;,.\n\r]+|\band\b")
_COMPILED = {name: re.compile(spec[0]) for name, spec in LEXICON.items()}


def mentions(text) -> set:
    """Affirmed concepts in one complaint text."""
    found = set()
    for clause in CLAUSE.split(str(text or "").lower()):
        for name, pattern in _COMPILED.items():
            m = pattern.search(clause)
            if m and not NEGATION.search(clause[:m.start()]):
                found.add(name)
    return found


def matrix(texts: pd.Series) -> pd.DataFrame:
    """Binary concept features (cx_<concept>) for each consultation."""
    found = texts.map(mentions)
    return pd.DataFrame({f"cx_{n}": found.map(lambda s, n=n: float(n in s)) for n in LEXICON}, index=texts.index)


def coverage(cons: pd.DataFrame, cx: pd.DataFrame) -> pd.DataFrame:
    """Lexicon with codes and per-period mention rates; the last rows give the share with at least one concept."""
    rows = []
    has_text = cons["complaint_text"].fillna("").str.strip().ne("")
    for name, (_, icpc, icd, desc) in LEXICON.items():
        row = {"concept": name, "description": desc, "icpc2": icpc, "icd10": icd}
        for period in ["train", "valid", "test"]:
            m = cons["period"].eq(period)
            row[f"{period}_%"] = 100 * cx.loc[m, f"cx_{name}"].mean()
        rows.append(row)
    any_cx = cx.sum(1).gt(0)
    summary = {"concept": "any concept (of consultations with complaint text)", "description": "", "icpc2": "", "icd10": ""}
    for period in ["train", "valid", "test"]:
        m = cons["period"].eq(period) & has_text
        summary[f"{period}_%"] = 100 * any_cx[m].mean()
    rows.append(summary)
    return pd.DataFrame(rows)


def has_any(cx: pd.DataFrame, names) -> np.ndarray:
    return cx[[f"cx_{n}" for n in names]].sum(1).gt(0).to_numpy()
