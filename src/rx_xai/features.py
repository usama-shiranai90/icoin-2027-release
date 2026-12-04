"""
Model inputs, grouped for explanation:

    demographics   age, sex
    vitals         anthropometry, temperature, SpO2, blood pressure, pulse, arrhythmia, smoking
    labs           glucose (post-prandial, fasting), haemoglobin, cholesterol, uric acid, urine dipsticks
    complaints     presenting-complaint text (structured complaint picks + free text), drug names masked
    history        classes prescribed at earlier consultations, number of earlier consultations and visits, gaps

Everything that learns from data (vocabulary, scaling, imputation) is fitted on the training period only.
"""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cohort import LABELS_ALL
from .config import MAX_TEXT_TOKENS, MIN_TOKEN_COUNT

NUMERIC = {
    "age_exact": ("demographics", "Age (years)"),
    "bmi": ("vitals", "BMI (kg/m2)"),
    "waist": ("vitals", "Waist (cm)"),
    "waist_hip_ratio": ("vitals", "Waist-hip ratio"),
    "temperature": ("vitals", "Temperature (F)"),
    "oxygen_of_blood": ("vitals", "SpO2 (%)"),
    "bp_sys": ("vitals", "Systolic BP (mmHg)"),
    "bp_dia": ("vitals", "Diastolic BP (mmHg)"),
    "pulse_rate": ("vitals", "Pulse (beats/min)"),
    "blood_glucose_PBS": ("labs", "Post-prandial glucose (mg/dL)"),
    "blood_glucose_FBS": ("labs", "Fasting glucose (mg/dL)"),
    "blood_hemoglobin": ("labs", "Haemoglobin (g/dL)"),
    "cholesterol": ("labs", "Total cholesterol (mg/dL)"),
    "uric_acid": ("labs", "Uric acid (mg/dL)"),
    "urine_glucose": ("labs", "Urine glucose (dipstick 0-4)"),
    "urine_protein": ("labs", "Urine protein (dipstick 0-4)"),
    "log_visit_number": ("history", "Screening visit number (log)"),
    "log_prior_consultations": ("history", "Earlier consultations (log)"),
    "log_days_since_prior_consultation": ("history", "Days since last consultation (log)"),
}
BINARY = {
    "male": ("demographics", "Male sex"),
    "arrhythmia_abnormal": ("vitals", "Arrhythmia flagged"),
    "smoker_yes": ("vitals", "Smoker"),
}
HISTORY = {f"prior_{c}": ("history", f"Earlier: {c}") for c in LABELS_ALL}
GROUPS = ["demographics", "vitals", "labs", "complaints", "history"]
GROUP_NAMES = {"demographics": "Demographics", "vitals": "Vital signs", "labs": "Laboratory", "complaints": "Complaint text",
               "history": "Medication history"}
DIPSTICK = {"-": 0, "+-": 1, "+": 2, "++": 3, "+++": 4}

ABBREVIATIONS = [
    (r"k/c/o", " known case "), (r"h/o", " history "), (r"c/o", " complains "), (r"\bhtn\b", " hypertension "),
    (r"\bdm\b", " diabetes "), (r"\blbp\b", " low back pain "), (r"b/l", " bilateral "), (r"\bihd\b", " ischaemic heart "),
    (r"\bpud\b", " peptic ulcer "), (r"\boha\b", " oral hypoglycaemic "), (r"\buti\b", " urinary infection "),
    (r"\bptb\b", " tuberculosis "), (r"\bsob\b", " breathlessness "), (r"\brt\b", " right "), (r"\blt\b", " left "),
    (r"\byrs?\b", " years "), (r"micturation", "micturition"), (r"generalised", "generalized"), (r"bodyache", "body ache"),
    (r"hypertensive", "hypertension"), (r"diabetic", "diabetes"), (r"\bmos?\b", " months "), (r"\bwks?\b", " weeks "),
    (r"oedema", "edema"), (r"anaemia", "anemia"), (r"gastritis", "gastric"), (r"joints", "joint"), (r"limbs", "limb"),
    (r"complaints", "complaint"), (r"pains", "pain"), (r"headaches", "headache"),
]
# Generic drug names and dose words written in complaint text are part of the order, not of the complaint: generics
# are masked like brand names and dose words dropped, so the text cannot spell out the label.
GENERIC_NAMES = set("""insulin metformin gliclazide glimepiride sitagliptin linagliptin vildagliptin empagliflozin
dapagliflozin amlodipine losartan olmesartan telmisartan bisoprolol atenolol metoprolol propranolol nifedipine
hydrochlorothiazide frusemide furosemide atorvastatin rosuvastatin aspirin clopidogrel omeprazole esomeprazole
pantoprazole rabeprazole ranitidine famotidine antacid domperidone paracetamol napa naproxen diclofenac aceclofenac
ibuprofen clonazepam bromazepam diazepam alprazolam amitriptyline escitalopram calcium ferrous folic cetirizine
fexofenadine loratadine montelukast salbutamol ciprofloxacin azithromycin metronidazole amoxicillin cefuroxime
flucloxacillin albendazole fluconazole cinnarizine flunarizine betahistine""".split())
DOSE_WORDS = {"tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "mg", "ml", "mcg", "syp", "syrup", "inj",
              "bd", "tds", "qds", "od", "hs", "sos"}
STOPWORDS = set("""a an the and or of for in on at to with from by as is are was were be been has have had this that it its
his her he she patient pt since same duration day days week weeks month months year years ago time times also some very
mainly while during per about over under after before last""".split())
NEGATIONS = {"no", "not", "without", "never", "nil"}


def clean_text(text: str, drug_names=frozenset()) -> list:
    """Lower-cased word tokens with clinical abbreviations expanded, drug brand and generic names masked and dose words
    dropped."""
    t = str(text or "").lower()
    for pattern, repl in ABBREVIATIONS:
        t = re.sub(pattern, repl, t)
    tokens = []
    for w in re.findall(r"[a-z]+", t):
        if w in drug_names or w in GENERIC_NAMES:
            tokens.append("drugname")
        elif w in DOSE_WORDS:
            continue
        elif (len(w) >= 2 and w not in STOPWORDS) or w in NEGATIONS:
            tokens.append(w)
    return tokens


def brand_tokens(lines: pd.DataFrame) -> frozenset:
    """First word of every brand name (>= 4 letters), excluding ordinary English or clinical words."""
    keep_words = {"milk", "power", "calcium", "insulin", "zinc", "vitamin", "plus", "gold", "silver", "select", "cool",
                  "jelly", "glycerine", "nasal", "spray", "ointment", "intimate", "maxima", "necter", "endeavour"}
    first = lines["drug_name"].dropna().str.lower().str.split().str[0].dropna()
    return frozenset(w for w in set(first) if len(w) >= 4 and w.isalpha() and w not in keep_words)


def tabular(cons: pd.DataFrame) -> pd.DataFrame:
    """Raw (unscaled, missing kept) model inputs."""
    x = pd.DataFrame(index=cons.index)
    for col in ["age_exact", "bmi", "waist", "waist_hip_ratio", "temperature", "oxygen_of_blood", "bp_sys", "bp_dia",
                "pulse_rate", "blood_glucose_PBS", "blood_glucose_FBS", "blood_hemoglobin", "cholesterol", "uric_acid"]:
        x[col] = pd.to_numeric(cons[col], errors="coerce")
    x["urine_glucose"] = cons["urinary_glucose"].map(DIPSTICK)
    x["urine_protein"] = cons["urinary_protein"].map(DIPSTICK)
    x["log_visit_number"] = np.log(cons["visit_number"].astype(float))
    x["log_prior_consultations"] = np.log1p(cons["prior_consultations"].astype(float))
    x["log_days_since_prior_consultation"] = np.log1p(cons["days_since_prior_consultation"].astype(float))
    x["male"] = cons["gender"].eq("Male").astype(float)
    x["arrhythmia_abnormal"] = cons["arrhythmia"].map({"Abnormal": 1.0, "Normal": 0.0})
    x["smoker_yes"] = cons["smoker"].map({"Yes": 1.0, "No": 0.0})
    for col in HISTORY:
        x[col] = cons[col].astype(float)
    return x


def feature_group(name: str) -> str:
    for table in (NUMERIC, BINARY, HISTORY):
        if name in table:
            return table[name][0]
    return "complaints"


def feature_label(name: str) -> str:
    for table in (NUMERIC, BINARY, HISTORY):
        if name in table:
            return table[name][1]
    return name


@dataclass
class Vocabulary:
    itos: list

    @property
    def stoi(self):
        return {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def fit(cls, docs, min_count=MIN_TOKEN_COUNT):
        counts = pd.Series([w for d in docs for w in d]).value_counts()
        return cls(["<pad>", "<unk>"] + sorted(counts[counts >= min_count].index))

    def encode(self, docs, max_len=MAX_TEXT_TOKENS):
        stoi = self.stoi
        ids = np.zeros((len(docs), max_len), dtype=np.int64)
        for i, d in enumerate(docs):
            seq = [stoi.get(w, 1) for w in d][:max_len]
            ids[i, :len(seq)] = seq
        return ids


@dataclass
class Scaler:
    """Robust scaling with training medians/IQRs; missing values stay missing."""
    median: pd.Series
    scale: pd.Series
    missing_cols: list

    @classmethod
    def fit(cls, x: pd.DataFrame):
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        scale = (q3 - q1).where((q3 - q1) > 0, x.std()).replace(0, 1).fillna(1)
        return cls(x.median().fillna(0), scale, list(x.columns[x.isna().any()]))

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        return ((x - self.median) / self.scale).clip(-8, 8)


def dense_matrix(x: pd.DataFrame, scaler: Scaler) -> pd.DataFrame:
    """Imputed (training median) + missing indicators, for linear and MLP models."""
    z = scaler.transform(x)
    miss = x[scaler.missing_cols].isna().astype(float).add_suffix("__missing")
    return pd.concat([z.fillna(0.0), miss], axis=1)
