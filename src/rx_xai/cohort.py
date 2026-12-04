"""
Consultation cohort.

One row per adult screening visit that produced a remote-doctor prescription. Visits come from the audited cleaning
pipeline (phc_pipeline, same-day records merged, prediction-safe height history, glucose contexts kept separate);
prescriptions are linked through their check-up to the patient's visit of that day. Several prescriptions written for
one visit are merged (union of drug classes, complaints concatenated, first prescriber kept).

Labels come only from drug lines with a supported class (name rule or stored category). A consultation that also has
an unresolved line (complaint-inferred, unmapped or blank name) keeps its supported positives, and its other classes
are unknown rather than negative (`label_unknown`).

Stable patient attributes missing at a visit are completed from the same patient's earlier visits only (adult height,
smoking status; BMI recomputed from the completed height), so nothing recorded later enters a visit. Medication history
uses consultations on earlier calendar days whose prescriptions were created before the index check-up.
"""
import numpy as np
import pandas as pd

from phc_pipeline import PipelineConfig
from phc_pipeline import run as run_pipeline
from phc_pipeline.rules import ADULT_HEIGHT_AGE, HARD_LIMITS
from phc_xai.config import DB_CONFIG
from phc_xai.data import fq, qdf

from . import drugs
from .config import (LABEL_SOURCE, MIN_TRAIN_POSITIVES, MIN_VALID_POSITIVES, PRIVATE, TRAIN_END, UNRESOLVED_BASES,
                     VALID_END)

PIPELINE = PipelineConfig(glucose_context_policy="strict", height_history="past_only")
LABELS_ALL = [c for c in drugs.CLASSES if c != "other"]


def _prescriptions() -> pd.DataFrame:
    s = DB_CONFIG["schema"]
    rx = qdf(f"""
        SELECT p.prescription_id, p.checkup_id AS rx_checkup_id, p.create_user_id AS doctor, p.create_date AS rx_date,
               p.extra_symptom, p.ref_hospital_id, c.user_id AS patient_id, c.checkup_date AS rx_checkup_date
        FROM {fq(s, "eh_prescription")} p
        LEFT JOIN {fq(s, "eh_patient_checkup")} c ON c.checkup_id = p.checkup_id
    """)
    cc = qdf(f"""
        SELECT x.prescription_id, string_agg(t.cc_name, ' ; ' ORDER BY t.cc_name) AS complaints_selected,
               count(*) AS n_complaints_selected
        FROM {fq(s, "eh_prescription_cc")} x JOIN {fq(s, "eh_prescription_cc_template")} t ON t.id = x.cc_id
        GROUP BY x.prescription_id
    """)
    tests = qdf(f"""
        SELECT x.prescription_id, string_agg(DISTINCT x.test_id, ';') AS tests, count(*) AS n_tests
        FROM {fq(s, "eh_prescription_test")} x GROUP BY x.prescription_id
    """)
    advice = qdf(f"""
        SELECT x.prescription_id, string_agg(DISTINCT x.advice_id::text, ';') AS advice, count(*) AS n_advice
        FROM {fq(s, "eh_prescription_advice")} x GROUP BY x.prescription_id
    """)
    return rx.merge(cc, how="left").merge(tests, how="left").merge(advice, how="left")


def complete_from_earlier_visits(visits: pd.DataFrame):
    """Fill adult height and smoking status missing at a visit with the patient's last earlier value; recompute BMI
    where weight was measured. Returns (visits, completion table). Values are never taken from later visits."""
    v = visits.sort_values(["patient_id", "checkup_date"]).copy()
    rows = []
    adult_height = v["height"].where(v["age_exact"] >= ADULT_HEIGHT_AGE)
    earlier = adult_height.groupby(v["patient_id"]).transform(lambda s: s.shift().ffill())
    fill = v["height"].isna() & (v["age_exact"] >= ADULT_HEIGHT_AGE) & earlier.notna()
    v["height_completed"] = fill
    v.loc[fill, "height"] = earlier[fill]
    rows.append({"item": "adult height (cm)", "missing_before": int(fill.sum() + v["height"].isna().sum()),
                 "completed": int(fill.sum()), "missing_after": int(v["height"].isna().sum())})

    bmi = (v["weight"] / (v["height"] / 100) ** 2).round(2)
    low, high = HARD_LIMITS["bmi"]
    bmi_fill = v["bmi"].isna() & bmi.notna() & bmi.between(low, high)
    v["bmi_completed"] = bmi_fill
    v.loc[bmi_fill, "bmi"] = bmi[bmi_fill]
    rows.append({"item": "BMI (kg/m2), from completed height", "missing_before": int(bmi_fill.sum() + v["bmi"].isna().sum()),
                 "completed": int(bmi_fill.sum()), "missing_after": int(v["bmi"].isna().sum())})

    earlier = v["smoker"].groupby(v["patient_id"]).transform(lambda s: s.shift().ffill())
    fill = v["smoker"].isna() & earlier.notna()
    v["smoker_completed"] = fill
    v.loc[fill, "smoker"] = earlier[fill]
    rows.append({"item": "smoking status", "missing_before": int(fill.sum() + v["smoker"].isna().sum()),
                 "completed": int(fill.sum()), "missing_after": int(v["smoker"].isna().sum())})
    table = pd.DataFrame(rows).assign(visits=len(v), source="same patient's earlier visits only")
    return v.loc[visits.index], table


def atc_lines(lines: pd.DataFrame) -> pd.DataFrame:
    """Replace the legacy classes with the reviewed ATC-derived classes (outputs/drug_identity). Lines whose product
    was not verified and classified become unresolved ("unverified"); the legacy class is kept for comparison."""
    from .drug_identity import line_classes
    atc = line_classes().drop_duplicates("line_id").set_index("line_id")["atc_class"]
    cls = lines["line_id"].map(atc).fillna("")
    return lines.assign(legacy_class=lines["drug_class"], legacy_basis=lines["basis"],
                        drug_class=cls.where(cls.ne(""), "other"), basis=np.where(cls.ne(""), "atc", "unverified"))


def build():
    """Returns (consultations, visits, drug_lines, flow, completion)."""
    visits, completion = complete_from_earlier_visits(run_pipeline(PIPELINE).data)
    lines = drugs.drug_lines()
    if LABEL_SOURCE == "atc":
        lines = atc_lines(lines)
    rx = _prescriptions()
    flow = [("prescriptions in database", len(rx), rx["patient_id"].nunique())]

    rx = rx[rx["patient_id"].notna()].astype({"patient_id": "int64"})
    flow.append(("linked to a check-up", len(rx), rx["patient_id"].nunique()))

    # Link to the cleaned visit of the same patient and day (same-day records were merged into the first check-up).
    key = visits.reset_index()[["checkup_id", "patient_id", "checkup_date"]]
    key = key.assign(day=key["checkup_date"].dt.normalize()).drop(columns="checkup_date")
    rx["day"] = pd.to_datetime(rx["rx_checkup_date"]).dt.normalize()
    rx = rx.merge(key, on=["patient_id", "day"], how="inner")
    flow.append(("check-up is an eligible adult NCD screening visit", len(rx), rx["patient_id"].nunique()))

    supported = lines[~lines["basis"].isin(UNRESOLVED_BASES)]
    classes = (supported.assign(v=1).pivot_table(index="prescription_id", columns="drug_class", values="v", aggfunc="max",
                                                  fill_value=0).reindex(columns=list(drugs.CLASSES), fill_value=0))
    n_lines = lines.groupby("prescription_id").size().rename("n_drugs")
    n_unresolved = lines[lines["basis"].isin(UNRESOLVED_BASES)].groupby("prescription_id").size().rename("n_unresolved")
    rx = rx.join(classes, on="prescription_id").join(n_lines, on="prescription_id").join(n_unresolved, on="prescription_id")
    rx[list(drugs.CLASSES)] = rx[list(drugs.CLASSES)].fillna(0).astype(int)
    rx[["n_drugs", "n_unresolved"]] = rx[["n_drugs", "n_unresolved"]].fillna(0).astype(int)
    for col in ["extra_symptom", "complaints_selected"]:
        rx[col] = rx[col].fillna("").astype(str).str.strip()

    rx = rx.sort_values(["checkup_id", "rx_date"])
    rx["rx_last"] = rx["rx_date"]
    agg = {c: "max" for c in drugs.CLASSES}
    agg.update(n_drugs="sum", n_unresolved="sum", n_tests="sum", n_advice="sum", n_complaints_selected="sum",
               doctor="first", rx_date="first", rx_last="max", prescription_id="first", patient_id="first", day="first",
               ref_hospital_id="max",
               extra_symptom=lambda s: " ; ".join(x for x in s if x),
               complaints_selected=lambda s: " ; ".join(x for x in s if x),
               tests=lambda s: ";".join(x for x in s.dropna() if x),
               advice=lambda s: ";".join(x for x in s.dropna() if x))
    n_rx = rx.groupby("checkup_id").size().rename("n_prescriptions")
    cons = rx.groupby("checkup_id").agg(agg).join(n_rx)
    flow.append(("one consultation per visit (same-visit prescriptions merged)", len(cons), cons["patient_id"].nunique()))

    measures = visits.drop(columns=[c for c in ["patient_id", "consulted", "antihypertensive", "antidiabetic",
                                                "lipid_lowering", "ncd_drug"] if c in visits])
    cons = cons.join(measures, how="left")
    cons["referred"] = cons["ref_hospital_id"].fillna(0).gt(0).astype(int)
    cons["any_drug"] = cons["n_drugs"].gt(0).astype(int)
    cons["label_unknown"] = cons["n_unresolved"].gt(0)
    cons["complaint_text"] = (cons["complaints_selected"] + " ; " + cons["extra_symptom"]).str.strip(" ;")
    cons = _history(cons)
    cons["period"] = np.select([cons["day"] < pd.Timestamp(TRAIN_END), cons["day"] < pd.Timestamp(VALID_END)],
                               ["train", "valid"], default="test")
    flow.append(("  of which with an unresolved drug line (labels unknown unless positive)", int(cons["label_unknown"].sum()),
                 cons.loc[cons["label_unknown"], "patient_id"].nunique()))
    late = cons["history_excluded_late"].gt(0)
    flow.append(("  of which an earlier-day order created after the index check-up (excluded from history)",
                 int(late.sum()), cons.loc[late, "patient_id"].nunique()))
    flow_df = pd.DataFrame(flow, columns=["step", "records", "patients"])
    return cons.sort_values("day"), visits, lines, flow_df, completion


def _history(cons: pd.DataFrame) -> pd.DataFrame:
    """Classes prescribed at the patient's consultations on earlier days (strictly before the index day) whose
    prescriptions were created before the index check-up, when both times are recorded."""
    cons = cons.sort_values(["patient_id", "day"]).copy()
    timed = {"rx_last", "checkup_date"} <= set(cons.columns)
    labels = cons[LABELS_ALL].to_numpy()
    hist = np.zeros((len(cons), len(LABELS_ALL)), dtype=int)
    prior_n = np.zeros(len(cons), dtype=int)
    late = np.zeros(len(cons), dtype=int)
    gap = np.full(len(cons), np.nan)
    pos = pd.Series(np.arange(len(cons)), index=cons.index)
    for _, g in cons.groupby("patient_id", sort=False):
        if len(g) == 1:
            continue
        rows = pos[g.index].to_numpy()
        days = g["day"].to_numpy()
        if timed:
            created = pd.to_datetime(g["rx_last"]).to_numpy()
            seen_at = pd.to_datetime(g["checkup_date"]).to_numpy()
        for a, i in enumerate(rows):
            earlier = days < days[a]
            if timed:
                after = earlier & (created > seen_at[a])      # NaT compares False: a missing time keeps the order
                late[i] = int(after.sum())
                earlier &= ~after
            if earlier.any():
                hist[i] = labels[rows[earlier]].max(axis=0)
                prior_n[i] = int(earlier.sum())
                gap[i] = (days[a] - days[earlier].max()) / np.timedelta64(1, "D")
    hist = pd.DataFrame(hist, index=cons.index, columns=[f"prior_{c}" for c in LABELS_ALL])
    return cons.join(hist).assign(prior_consultations=prior_n, days_since_prior_consultation=gap,
                                  history_excluded_late=late)


def save(cons, visits, lines, flow, completion):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"consultations": cons, "visits": visits, "lines": lines, "flow": flow, "completion": completion},
                 PRIVATE / "cohort.pkl")


def load():
    path = PRIVATE / "cohort.pkl"
    if not path.exists():
        save(*build())
    data = pd.read_pickle(path)
    return data["consultations"], data["visits"], data["lines"], data["flow"]


def doctor_codes(cons: pd.DataFrame) -> dict:
    """Stable pseudonyms (D01, D02, ...) ordered by each doctor's first consultation; outputs never show usernames."""
    first = cons.groupby("doctor")["day"].min().sort_values(kind="stable")
    return {d: f"D{i + 1:02d}" for i, d in enumerate(first.index)}


def model_labels(cons: pd.DataFrame, min_train=MIN_TRAIN_POSITIVES, min_valid=MIN_VALID_POSITIVES) -> list:
    """Classes with enough training-period prescriptions to be learned and validation-period prescriptions for early
    stopping and thresholds. Test-period counts are not consulted."""
    counts = cons.groupby("period")[LABELS_ALL].sum()
    return [c for c in LABELS_ALL if counts.loc["train", c] >= min_train and counts.loc["valid", c] >= min_valid]


def label_matrix(cons: pd.DataFrame, labels) -> np.ndarray:
    """Float labels: 1 prescribed, 0 not prescribed, NaN unknown (unresolved drug line and not otherwise positive)."""
    y = cons[labels].to_numpy(dtype=np.float32, copy=True)
    if "label_unknown" in cons:
        y[cons["label_unknown"].to_numpy()[:, None] & (y == 0)] = np.nan
    return y
