"""
PHC data preprocessing pipeline, version 2.

    P0 Extract            every check-up, demographics, site, entry source and prescriptions (no names or phone numbers)
    P1 Select records     sequential, counted exclusions (eye camps, unlinked patients, no measurement, invalid age, children)
    P2 Standardise        one vocabulary per categorical item, age from exact dates, estimated-birth-date flags
    P3 Harmonise units    zeros, Celsius, mmol/L, micromol/L, g/L, inches, decimal slips, swapped blood pressure
    P4 Plausibility       hard physiological limits, pulse pressure, within-patient height, recomputed BMI/WHR,
                          B-Logic acceptable range flagged (or removed, range_policy="blogic")
    P5 Consolidate visits exact duplicates dropped; same-day re-measurements merged into one visit (readings averaged)
    P6 Derive             BMI, WHR, MAP, pulse pressure, visit history, recalculated B-Logic colour

Nothing is dropped because of a missing value: missing data are left for the analysis to handle (native handling
or imputation inside cross-validation folds, see modelling.py). Every changed value and every removed record is
written to an audit log, and every stage to the flow table.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from phc_xai import blogic
from phc_xai.config import DB_CONFIG, FEMALE, MALE
from phc_xai.data import fq, qdf

from . import rules

DRUG_CLASSES = {
    "antihypertensive": (r"ARB|ACEI|Beta Blocker|Ca Blocker|Diuretic|Antihypert|Anti-HTM",
                         r"amlo|camlo|losar|osart|angilock|telmi|olmes|bisop|bisoc|bislol|tenoren|atenol|metopro|"
                         r"carvi|nebiv|ramip|enalap|lisinop|nifedip|valsar|frusin|furosem|hydrochlo|indapa"),
    "antidiabetic": (r"Hypo ?Glyc|Insulin",
                     r"comet|secrin|glucomet|sucomet|linatab|linarol|linax|galvus|mixtard|insulin|gliclaz|glimep|"
                     r"diamicron|metformin|sitaglip|linaglip|vildaglip|empagli|dapagli"),
    "lipid_lowering": (r"Lipid", r"atorva|rosuva|simva|statin"),
}
TREATMENTS = ["consulted", *DRUG_CLASSES, "ncd_drug"]


@dataclass
class PipelineConfig:
    snapshot_date: str = None        # keep check-ups before this date (None = all)
    min_age: int = rules.MIN_AGE     # adult NCD screening population
    max_age: int = rules.MAX_AGE
    range_policy: str = "flag"       # "flag": keep values outside the B-Logic acceptable range and flag them;
                                     # "blogic": set them to missing, as the thesis did
    consolidate_same_day: bool = True
    unit_policy: str = "heuristic"   # legacy reproduction; "conservative" removes ambiguous values
    height_history: str = "retrospective"  # "past_only" for prediction studies
    glucose_context_policy: str = "legacy"  # "strict" keeps PBS, FBS, RBS and unknown separate


@dataclass
class PipelineResult:
    data: pd.DataFrame
    audit: pd.DataFrame
    flow: pd.DataFrame
    config: PipelineConfig
    raw: pd.DataFrame = field(repr=False, default=None)


class _Log:
    """Collects changed values, removed records and stage sizes."""

    def __init__(self):
        self.changes, self.stages = [], []

    def values(self, stage, rule, column, ids, old, new):
        if len(ids):
            self.changes.append(pd.DataFrame({"stage": stage, "rule": rule, "column": column, "checkup_id": ids,
                                              "old": np.asarray(old, dtype=object), "new": np.asarray(new, dtype=object)}))

    def records(self, stage, rule, ids):
        self.values(stage, rule, "<record removed>", ids, [None] * len(ids), [None] * len(ids))

    def stage(self, name, df, note="", removed=0):
        self.stages.append({"stage": name, "rows": len(df), "columns": df.shape[1], "removed": removed, "note": note})

    def audit(self):
        return pd.concat(self.changes, ignore_index=True) if self.changes else pd.DataFrame()

    def flow(self):
        return pd.DataFrame(self.stages)


# ----------------------------------------------------------------------------- P0 extract
def extract(snapshot_date: str = None) -> pd.DataFrame:
    schema = DB_CONFIG["schema"]
    measures = ", ".join(f"c.{c}" for c in rules.CONTINUOUS + rules.CATEGORICAL)
    where = "WHERE c.checkup_date < :snapshot" if snapshot_date else ""
    sql = f"""
        SELECT c.checkup_id, c.user_id AS patient_id,
               (p.user_id IS NOT NULL AND ad.account_id IS NOT NULL AND c.user_id <> 0) AS linked_patient,
               c.checkup_for::text AS checkup_for, c.site_id, (s.project_id IS NOT NULL) AS registered_site,
               ad.gender, ad.dateofbirth, c.checkup_date, c.create_user_id,
               {measures}, c.bmi AS bmi_stored, c.waist_hip_ratio AS whr_stored, c.blood_glucose_type, c.color_status
        FROM {fq(schema, "eh_patient_checkup")} c
        LEFT JOIN {fq(schema, "eh_patient")} p ON p.user_id = c.user_id
        LEFT JOIN {fq(schema, "a3m_account_details")} ad ON ad.account_id = c.user_id
        LEFT JOIN {fq(schema, "eh_project_site")} s ON s.project_id = c.site_id
        {where}
        ORDER BY c.checkup_id
    """
    params = {"snapshot": pd.Timestamp(snapshot_date).to_pydatetime()} if snapshot_date else None
    df = qdf(sql, params).set_index("checkup_id")
    return df.join(extract_treatments())


def extract_treatments() -> pd.DataFrame:
    """Per check-up: doctor consultation, and NCD drug classes prescribed (category name or brand/generic name)."""
    schema = DB_CONFIG["schema"]
    flags = ",\n".join(
        f"COALESCE(BOOL_OR(cd.cat_name ~* :{name}_cat OR cn.cat_name ~* :{name}_cat OR n.drug_name ~* :{name}_name), FALSE) AS {name}"
        for name in DRUG_CLASSES)
    sql = f"""
        SELECT c.checkup_id, (p.prescription_id IS NOT NULL) AS consulted, {flags}
        FROM {fq(schema, "eh_patient_checkup")} AS c
        LEFT JOIN {fq(schema, "eh_prescription")} AS p ON p.prescription_id = c.prescription_id
        LEFT JOIN {fq(schema, "rx_prescription_drugs")} AS d ON d.prescription_id = p.prescription_id
        LEFT JOIN {fq(schema, "rx_drug_name")} AS n ON n.drug_id = d.drug_id
        LEFT JOIN {fq(schema, "rx_category")} AS cd ON cd.cat_id = d.cat_id
        LEFT JOIN {fq(schema, "rx_category")} AS cn ON cn.cat_id = n.cat_id
        GROUP BY c.checkup_id, p.prescription_id
    """
    params = {f"{name}_{kind}": pattern for name, (cat, drug) in DRUG_CLASSES.items()
              for kind, pattern in (("cat", cat), ("name", drug))}
    treatments = qdf(sql, params).set_index("checkup_id")
    treatments["ncd_drug"] = treatments[list(DRUG_CLASSES)].any(axis=1)
    return treatments


# ----------------------------------------------------------------------------- P1 select records
def _age(df: pd.DataFrame) -> pd.Series:
    dob = pd.to_datetime(df["dateofbirth"])
    return (df["checkup_date"].dt.normalize() - dob).dt.days / 365.25


def select_records(df: pd.DataFrame, config: PipelineConfig, log: _Log) -> pd.DataFrame:
    measured = df[rules.CONTINUOUS].fillna(0).ne(0).any(axis=1) | df[rules.CATEGORICAL[:4]].apply(
        lambda s: s.astype("string").str.strip().fillna("").ne("")).any(axis=1)
    gender = df["gender"].astype("string").str.strip().str.upper()
    age = _age(df)
    exclusions = [
        ("not linked to a patient record (or placeholder patient 0)", ~df["linked_patient"]),
        ("eye-camp check-up, not NCD screening", df["checkup_for"].eq("Eye")),
        ("no registered project site", ~df["registered_site"]),
        ("no clinical measurement recorded", ~measured),
        ("sex not recorded", ~gender.isin(["M", "F"])),
        (f"birth date missing or invalid (age < 1 or > {config.max_age})", age.isna() | (age < 1) | (age > config.max_age)),
        (f"younger than {config.min_age} (adult NCD screening)", age < config.min_age),
    ]
    keep = pd.Series(True, index=df.index)
    for rule, mask in exclusions:
        removed = keep & mask.fillna(False).astype(bool)
        log.records("P1", rule, removed[removed].index)
        log.stage("P1 select records", df[keep & ~removed], note=rule, removed=int(removed.sum()))
        keep &= ~removed
    return df[keep].copy()


# ----------------------------------------------------------------------------- P2 standardise
def _source(user: pd.Series) -> pd.Series:
    user = user.fillna("").astype(str)
    return np.select([user.str.startswith("Data Migration"), user.str.contains("API", case=False)],
                     ["migrated from earlier system", "PHC app / API"], default="web operator")


def standardise(df: pd.DataFrame, log: _Log) -> pd.DataFrame:
    df = df.copy()
    df["gender"] = df["gender"].astype("string").str.strip().str.upper().map({"M": MALE, "F": FEMALE})
    for col in rules.CATEGORICAL:
        text = df[col].astype("string").str.strip()
        df[col] = text.where(text.notna() & (text != ""), None).astype(object)
    for col in ["urinary_glucose", "urinary_protein", "urinary_urobilinogen"]:
        nil = df[col].astype(str).str.lower().eq("nil")
        log.values("P2", "'Nil' recorded = negative dipstick", col, df.index[nil], df.loc[nil, col], ["-"] * int(nil.sum()))
        df.loc[nil, col] = "-"
        bad = df[col].notna() & ~df[col].isin(rules.DIPSTICK)
        log.values("P2", "not a dipstick reading (number typed into the field)", col, df.index[bad], df.loc[bad, col], [None] * int(bad.sum()))
        df.loc[bad, col] = None
    df["arrhythmia"] = df["arrhythmia"].where(df["arrhythmia"].isin(["Normal", "Abnormal"]))
    df["hbsag"] = df["hbsag"].str.lower().where(df["hbsag"].str.lower().isin(["negative", "positive"]))
    df["smoker"] = df["smoker"].where(df["smoker"].isin(["Yes", "No"]))
    kind = df.pop("blood_glucose_type").astype("string").str.strip().str.upper()
    kind = kind.where(kind.isin(["PBS", "FBS", "RBS"]), "UNKNOWN").astype(object)
    df["glucose_type"] = kind.where(df["blood_glucose"].notna() | kind.ne("UNKNOWN"), None)

    dob = pd.to_datetime(df.pop("dateofbirth"))
    df["age_exact"] = (df["checkup_date"].dt.normalize() - dob).dt.days / 365.25
    df["age_oncheckup"] = np.floor(df["age_exact"])
    df["dob_estimated"] = (dob.dt.month == 1) & (dob.dt.day == 1)
    df["age_heaped"] = df["age_oncheckup"] % 5 == 0
    df["year"] = df["checkup_date"].dt.year
    df["entry_source"] = _source(df.pop("create_user_id"))
    df["final_color"] = df.pop("color_status").replace(0, np.nan) - 1
    return df


# ----------------------------------------------------------------------------- P3 harmonise units
def _set(df, log, stage, rule, column, mask, new):
    mask = mask.fillna(False).astype(bool)
    if mask.any():
        new = pd.Series(new, index=df.index)[mask] if not np.isscalar(new) else pd.Series(new, index=df.index[mask])
        log.values(stage, rule, column, df.index[mask], df.loc[mask, column], new)
        df.loc[mask, column] = new


def harmonise_units(df: pd.DataFrame, log: _Log, unit_policy: str = "heuristic") -> pd.DataFrame:
    df = df.copy()
    if unit_policy not in {"heuristic", "conservative"}:
        raise ValueError("Unknown unit policy")
    for col in rules.CONTINUOUS:
        _set(df, log, "P3", "zero recorded = not measured", col, df[col] == 0, np.nan)
    for col, rule, low, high, factor in rules.UNIT_REPAIRS:
        mask = df[col].ge(low) & df[col].lt(high)
        if unit_policy == "conservative" and col in {"blood_glucose", "cholesterol", "uric_acid", "blood_hemoglobin"}:
            _set(df, log, "P3", "ambiguous laboratory unit; excluded pending source verification", col, mask, np.nan)
            continue
        new = df[col] * 9 / 5 + 32 if col == "temperature" else df[col] * factor
        _set(df, log, "P3", rule, col, mask, new.round(2))
    inches = df["waist"].between(*rules.WAIST_HIP_INCHES, inclusive="left") & df["hip"].between(*rules.WAIST_HIP_INCHES, inclusive="left")
    for col in ["waist", "hip"]:
        _set(df, log, "P3", "waist and hip recorded in inches", col, inches, (df[col] * 2.54).round(1))
    # Diastolic above systolic: a transposition if the swapped pair is plausible, otherwise an unusable reading.
    reversed_ = df["bp_dia"] > df["bp_sys"]
    plausible = (df["bp_dia"].between(*rules.HARD_LIMITS["bp_sys"]) & df["bp_sys"].between(*rules.HARD_LIMITS["bp_dia"])
                 & (df["bp_dia"] - df["bp_sys"] >= rules.MIN_PULSE_PRESSURE))
    sys_, dia = df["bp_sys"].copy(), df["bp_dia"].copy()
    _set(df, log, "P3", "systolic and diastolic transposed", "bp_sys", reversed_ & plausible, dia)
    _set(df, log, "P3", "systolic and diastolic transposed", "bp_dia", reversed_ & plausible, sys_)
    for col in ["bp_sys", "bp_dia"]:
        _set(df, log, "P3", "diastolic above systolic and not a plausible transposition", col, reversed_ & ~plausible, np.nan)
    return df


# ----------------------------------------------------------------------------- P4 plausibility
def plausibility(df: pd.DataFrame, config: PipelineConfig, log: _Log) -> pd.DataFrame:
    df = df.copy()
    for col, (low, high) in rules.HARD_LIMITS.items():
        if col in df:
            _set(df, log, "P4", "outside physiological limits", col, df[col].notna() & ~df[col].between(low, high), np.nan)

    narrow = (df["bp_sys"] - df["bp_dia"]) < rules.MIN_PULSE_PRESSURE
    for col in ["bp_sys", "bp_dia"]:
        _set(df, log, "P4", f"pulse pressure below {rules.MIN_PULSE_PRESSURE:g} mmHg", col, narrow, np.nan)

    adult = df["age_exact"] >= rules.ADULT_HEIGHT_AGE
    heights = df.loc[adult, ["patient_id", "height"]].dropna()
    many = heights.groupby("patient_id")["height"].transform("size") >= 3
    median = heights.groupby("patient_id")["height"].transform("median")
    if config.height_history == "past_only":
        heights = df.loc[adult, ["patient_id", "height", "checkup_date"]].dropna().sort_values(["patient_id", "checkup_date"])
        # Exclude all observations on the current day, including earlier entries.
        daily = heights.assign(day=heights.checkup_date.dt.normalize()).groupby(["patient_id", "day"])["height"].median().reset_index()
        daily["prior_median"] = daily.groupby("patient_id")["height"].transform(lambda s: s.shift().expanding().median())
        daily["prior_n"] = daily.groupby("patient_id").cumcount()
        lookup = daily.set_index(["patient_id", "day"])
        keys = pd.MultiIndex.from_arrays([heights.patient_id, heights.checkup_date.dt.normalize()])
        median = pd.Series(lookup.prior_median.reindex(keys).to_numpy(), index=heights.index)
        many = pd.Series(lookup.prior_n.reindex(keys).to_numpy() >= 3, index=heights.index)
    elif config.height_history != "retrospective":
        raise ValueError("Unknown height history policy")
    off = heights.index[many & ((heights["height"] - median).abs() > rules.HEIGHT_TOLERANCE_CM)]
    _set(df, log, "P4", f"adult height > {rules.HEIGHT_TOLERANCE_CM:g} cm from own median", "height", df.index.isin(off) & df["height"].notna(), np.nan)

    glucose = df.pop("blood_glucose")
    if config.glucose_context_policy not in {"legacy", "strict"}:
        raise ValueError("Unknown glucose context policy")
    pbs_types = ["PBS"] if config.glucose_context_policy == "strict" else ["PBS", "RBS", "UNKNOWN"]
    df["blood_glucose_PBS"] = glucose.where(df["glucose_type"].isin(pbs_types))
    df["blood_glucose_FBS"] = glucose.where(df["glucose_type"].eq("FBS"))
    if config.glucose_context_policy == "strict":
        df["blood_glucose_RBS"] = glucose.where(df["glucose_type"].eq("RBS"))
        df["blood_glucose_UNKNOWN"] = glucose.where(df["glucose_type"].eq("UNKNOWN"))

    if config.range_policy == "blogic":
        flags = soft_flags(df)
        for col in flags:
            _set(df, log, "P4", "outside B-Logic acceptable range (range_policy='blogic')", col, flags[col], np.nan)
    elif config.range_policy != "flag":
        raise ValueError("range_policy must be 'flag' or 'blogic'")
    return df


def soft_flags(df: pd.DataFrame) -> pd.DataFrame:
    """True where a value lies outside the B-Logic human acceptable range (plausible, but unusual)."""
    limits = dict(rules.SOFT_LIMITS)
    glucose = limits.pop("blood_glucose")
    limits["blood_glucose_PBS"] = glucose
    limits["blood_glucose_FBS"] = (glucose[0], blogic.mg_dl(20.0))
    flags = pd.DataFrame({col: df[col].notna() & ~df[col].between(low, high) for col, (low, high) in limits.items()})
    low = df["gender"].map({g: r[0] for g, r in rules.SOFT_WAIST.items()})
    high = df["gender"].map({g: r[1] for g, r in rules.SOFT_WAIST.items()})
    flags["waist"] = df["waist"].notna() & ((df["waist"] < low) | (df["waist"] > high))
    return flags


# ----------------------------------------------------------------------------- P5 consolidate visits
NUMERIC_MEAN = ["height", "weight", "waist", "hip", "temperature", "oxygen_of_blood", "bp_sys", "bp_dia", "pulse_rate",
                "blood_glucose_PBS", "blood_glucose_FBS", "blood_hemoglobin", "cholesterol", "uric_acid", "urinary_ph"]


def consolidate_visits(df: pd.DataFrame, log: _Log) -> pd.DataFrame:
    df = df.sort_values(["patient_id", "checkup_date"], kind="stable").copy()
    numeric = NUMERIC_MEAN + [c for c in ["blood_glucose_RBS", "blood_glucose_UNKNOWN"] if c in df]
    measures = numeric + rules.CATEGORICAL
    # Identical measurements with different clinical/context metadata are not exact duplicates.
    context = [c for c in ["glucose_type", "site_id", "final_color", *TREATMENTS] if c in df]
    exact = df.duplicated(["patient_id", "checkup_date"] + measures + context)
    log.records("P5", "exact duplicate entry", df.index[exact])
    log.stage("P5 consolidate visits", df[~exact], note="exact duplicate entries", removed=int(exact.sum()))
    df = df[~exact]

    day = df["checkup_date"].dt.normalize()
    df["glucose_context_conflict"] = df.groupby([df["patient_id"], day])["glucose_type"].transform("nunique").gt(1)
    df["site_conflict"] = df.groupby([df["patient_id"], day])["site_id"].transform("nunique").gt(1)
    size = df.groupby([df["patient_id"], day])["patient_id"].transform("size")
    single, multi = df[size == 1], df[size > 1].copy()
    if multi.empty:
        return df.assign(records_merged=1)
    multi["visit_day"] = day[size > 1]
    first_id = multi.reset_index().groupby(["patient_id", "visit_day"])["checkup_id"].transform("first").to_numpy()
    multi["visit_id"] = first_id
    agg = {c: "mean" for c in numeric}
    agg.update({c: "last" for c in rules.CATEGORICAL + ["glucose_type"]})  # last non-missing value of the day
    agg.update({c: "max" for c in TREATMENTS + ["final_color"]})
    first_cols = [c for c in multi.columns if c not in agg and c not in ("visit_day", "visit_id")]
    agg.update({c: "first" for c in first_cols})
    merged = multi.groupby("visit_id").agg(agg)
    merged["records_merged"] = multi.groupby("visit_id").size()
    merged.loc[merged.glucose_context_conflict, "glucose_type"] = "MIXED"
    merged.index.name = "checkup_id"
    removed = multi.index.difference(merged.index)
    log.records("P5", "same-day re-measurement merged into the patient's visit", removed)
    log.stage("P5 consolidate visits", pd.concat([single, merged]), note="same-day records merged", removed=len(removed))
    out = pd.concat([single.assign(records_merged=1), merged])
    return out.sort_values(["patient_id", "checkup_date"])


# ----------------------------------------------------------------------------- P6 derive
def derive(df: pd.DataFrame, log: _Log) -> pd.DataFrame:
    df = df.copy()
    bmi = (df["weight"] / (df["height"] / 100) ** 2).round(2)
    whr = (df["waist"] / df["hip"]).round(3)
    for col, new, stored, tol in (("bmi", bmi, df.pop("bmi_stored"), 0.5), ("waist_hip_ratio", whr, df.pop("whr_stored"), 0.02)):
        differs = stored.notna() & new.notna() & (stored - new).abs().gt(tol)
        log.values("P6", "stored value disagrees with its components; recomputed", col, df.index[differs], stored[differs], new[differs])
        low, high = rules.HARD_LIMITS[col]
        outside = new.notna() & ~new.between(low, high)
        log.values("P6", "derived value outside physiological limits", col, df.index[outside], new[outside], [None] * int(outside.sum()))
        df[col] = new.where(~outside)
    df["map"] = ((df["bp_sys"] + 2 * df["bp_dia"]) / 3).round(1)
    df["pulse_pressure"] = df["bp_sys"] - df["bp_dia"]

    df = df.sort_values(["patient_id", "checkup_date"])
    by_patient = df.groupby("patient_id")
    df["visit_number"] = by_patient.cumcount() + 1
    df["n_visits"] = by_patient["checkup_date"].transform("size")
    df["days_since_previous"] = by_patient["checkup_date"].diff().dt.days

    flags = soft_flags(df)
    text = pd.Series("", index=df.index)
    for col in flags:
        text = text.where(~flags[col], text + col + ";")
    df["acceptable_range_flags"] = text.str.rstrip(";")
    df["n_acceptable_range_flags"] = flags.sum(axis=1)

    colors = blogic.item_colors(df)
    df["blogic_items_measured"] = colors.notna().sum(axis=1)
    df["blogic_color"] = colors.max(axis=1)
    df["blogic_unhealthy"] = (df["blogic_color"] >= blogic.ORANGE).astype(float).where(df["blogic_color"].notna())
    for col in TREATMENTS:
        df[col] = df[col].fillna(False).astype(bool)
    return df


# ----------------------------------------------------------------------------- run
def run(config: PipelineConfig = None, keep_raw: bool = False) -> PipelineResult:
    config = config or PipelineConfig()
    log = _Log()
    raw = extract(config.snapshot_date)
    log.stage("P0 extract", raw, note="all check-ups" + (f" before {config.snapshot_date}" if config.snapshot_date else ""))
    df = select_records(raw, config, log)
    df = standardise(df, log)
    log.stage("P2 standardise", df)
    df = harmonise_units(df, log, config.unit_policy)
    log.stage("P3 harmonise units", df)
    df = plausibility(df, config, log)
    log.stage("P4 plausibility", df)
    if config.consolidate_same_day:
        df = consolidate_visits(df, log)
    df = derive(df, log)
    log.stage("P6 derive", df, note="analysis-ready visits")
    return PipelineResult(data=df, audit=log.audit(), flow=log.flow(), config=config, raw=raw if keep_raw else None)
