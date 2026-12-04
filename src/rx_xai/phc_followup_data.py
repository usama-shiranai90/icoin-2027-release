"""Freeze the local PHC cohort for the follow-up prescribing experiments."""

import hashlib
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

from . import dataset, features
from .config import ROOT, TRAIN_END, VALID_END


PRIVATE_ROOT = ROOT / "outputs" / "research_private"
ARCHIVED_SNAPSHOT = PRIVATE_ROOT / "rx_v2_atc"
TIMING = PRIVATE_ROOT / "prescription_timing" / "prescription_timing_private.csv"
RELEASE = os.getenv("PHC_MEDICATION_RELEASE", "")
if RELEASE and not re.fullmatch(r"v[1-9]\d*", RELEASE):
    raise ValueError("PHC_MEDICATION_RELEASE must be a version such as v1")
# strict: drop training and validation consultations whose last recorded order was created in a later partition
# period than the check-up (the chronology boundary cases), in a separate namespace beside the main run.
CHRONOLOGY = os.getenv("PHC_CHRONOLOGY", "")
if CHRONOLOGY not in ("", "strict"):
    raise ValueError("PHC_CHRONOLOGY must be empty or strict")
if RELEASE:
    PRIVATE = PRIVATE_ROOT / "phc_medication_normalization" / RELEASE
    SNAPSHOT = PRIVATE
    OUT = ROOT / "outputs" / "phc_followup" / "medication_normalization" / RELEASE / "model_data"
else:
    PRIVATE = PRIVATE_ROOT / "phc_followup"
    OUT = ROOT / "outputs" / "phc_followup"
    SNAPSHOT = ARCHIVED_SNAPSHOT
if CHRONOLOGY:
    PRIVATE = PRIVATE.parent / f"{PRIVATE.name}_strict_chronology"
    OUT = OUT / "strict_chronology"
PERIODS = ("train", "valid", "test")
LATIN_WORDS = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
BENGALI = re.compile(r"[\u0980-\u09ff]")
ENGLISH_CUES = frozenset(
    "pain fever cough swelling headache dizziness weakness appetite breath nausea vomiting loose stool "
    "burning sleep abdominal chest back neck urine constipation palpitation asthma hypertension diabetes "
    "weakness numbness difficulty dyspepsia itching tired fatigue ache allergy chronic joint".split()
)
ROMANIZED_CUES = frozenset(
    "betha byatha batha matha petbyatha bomi jor jhor kashi mathabyatha ghum shash shwas khabar komor "
    "hatu hatuval gola bukbyatha durbolota oshud osudh".split()
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, content):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(content, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    pending.replace(path)


def temporal_partitions(consultations):
    """Preserve the latest observed period for each patient, discarding their earlier-period rows."""
    day = pd.to_datetime(consultations["checkup_date"], errors="raise")
    if day.isna().any() or consultations["patient_id"].isna().any() or not consultations.index.is_unique:
        raise ValueError("The snapshot needs unique encounters, a patient key and a date.")
    sequence = pd.Series(
        np.searchsorted(pd.to_datetime([TRAIN_END, VALID_END]), day, side="right"),
        index=consultations.index,
    )
    latest = sequence.groupby(consultations["patient_id"]).transform("max")
    return sequence.map(dict(enumerate(PERIODS))), sequence.eq(latest)


def order_crosses_period(consultations):
    """The last recorded order of the consultation was created in a later partition period than its check-up."""
    cutoffs = pd.to_datetime([TRAIN_END, VALID_END])
    checkup = np.searchsorted(cutoffs, pd.to_datetime(consultations["checkup_date"]), side="right")
    last = pd.to_datetime(consultations["rx_last"])
    if last.isna().any():
        raise ValueError("Every consultation needs its last order timestamp for the chronology check.")
    return pd.Series(np.searchsorted(cutoffs, last, side="right") != checkup, index=consultations.index)


def training_lines(lines, metadata, train):
    """Use only orders linked to the retained training patient and encounter day."""
    keys = pd.MultiIndex.from_arrays((train["patient_id"], pd.to_datetime(train["checkup_date"]).dt.normalize()))
    source_keys = pd.MultiIndex.from_arrays((metadata["patient_id"], metadata["checkup_date"].dt.normalize()))
    ids = metadata.loc[source_keys.isin(keys), "prescription_id"]
    return lines.loc[lines["prescription_id"].isin(ids)]


def clean_unicode(value, drug_words):
    clean = unicodedata.normalize("NFC", value)
    spelled = LATIN_WORDS.sub(
        lambda match: "drugname" if match[0].casefold() in drug_words else match[0], clean,
    )
    return " ".join(spelled.split())


def language_profile(frame):
    rows = []
    for field in ("complaints_selected", "extra_symptom", "complaint_text"):
        text = frame[field].fillna("").astype(str).str.strip()
        words = [set(LATIN_WORDS.findall(value.casefold())) for value in text]
        en = np.array([bool(wordset & ENGLISH_CUES) for wordset in words])
        roman = np.array([bool(wordset & ROMANIZED_CUES) for wordset in words])
        rows.append({
            "field": field,
            "nonblank": int(text.ne("").sum()),
            "bengali_script": int(text.str.contains(BENGALI).sum()),
            "english_cue": int(en.sum()),
            "romanized_bangla_cue": int(roman.sum()),
            "both_cues": int((en & roman).sum()),
            "no_cue_nonblank": int((text.ne("") & ~(en | roman)).sum()),
        })
    return pd.DataFrame(rows)


def availability(consultations, metadata):
    created = metadata["prescription_created_at"]
    update = metadata["prescription_updated_at"]
    checkup = metadata["checkup_date"]
    if metadata["prescription_id"].duplicated().any():
        raise ValueError("Timing source has repeated prescription identifiers.")
    first = metadata.set_index("prescription_id").reindex(consultations["prescription_id"].to_numpy())
    notes = consultations["complaint_text"].fillna("").str.strip().ne("").to_numpy()
    return {
        "source_prescriptions": len(metadata),
        "source_with_linked_checkup": int(checkup.notna().sum()),
        "source_creation_after_checkup": int(created.gt(checkup).sum()),
        "source_creation_before_checkup": int(created.lt(checkup).sum()),
        "source_missing_edit_timestamp": int(update.isna().sum()),
        "cohort_consultations": len(consultations),
        "cohort_first_prescription_metadata_matches": int(first["prescription_created_at"].notna().sum()),
        "cohort_nonblank_complaints": int(notes.sum()),
        "cohort_nonblank_first_prescription_with_edit_timestamp": int(
            (notes & first["prescription_updated_at"].notna().to_numpy()).sum()
        ),
        "cohort_complaints_verified_available_before_order": 0,
        "clock_and_edit_tracking_verified": False,
        "text_view": "analysis of completed consultations",
        "no_text_view": "recorded screening context and temporally filtered prior history",
    }


def run():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cohort_path = SNAPSHOT / "cohort.pkl"
    saved = pd.read_pickle(cohort_path)
    source = saved["consultations"]
    metadata = pd.read_csv(
        TIMING,
        usecols=["prescription_id", "patient_id", "checkup_date", "prescription_created_at", "prescription_updated_at"],
        parse_dates=["checkup_date", "prescription_created_at", "prescription_updated_at"],
    )
    period, keep = temporal_partitions(source)
    crosses = order_crosses_period(source) & keep
    boundary = {split: int((crosses & period.eq(split)).sum()) for split in PERIODS}
    if CHRONOLOGY:
        keep = keep & ~crosses
    cons = source.loc[keep].copy()
    cons["period"] = period.loc[keep]
    archived_labels_path = ARCHIVED_SNAPSHOT / "data.pkl"
    archived_labels = pd.read_pickle(archived_labels_path).labels
    counts, support, coverage = [], [], []
    for split in PERIODS:
        group = cons.loc[cons["period"].eq(split)]
        counts.append({
            "split": split, "original_consultations": int(period.eq(split).sum()),
            "retained_consultations": len(group), "patients": group["patient_id"].nunique(),
            "first_date": str(group["checkup_date"].min().date()), "last_date": str(group["checkup_date"].max().date()),
            "has_nonblank_text": int(group["complaint_text"].fillna("").str.strip().ne("").sum()),
            "unresolved_medication": int(group["label_unknown"].sum()),
        })
    if cons.groupby("patient_id")["period"].nunique().ne(1).any():
        raise AssertionError("Patient overlap across periods.")
    train = cons.loc[cons["period"].eq("train")]
    local_lines = training_lines(saved["lines"], metadata, train)
    names = features.brand_tokens(local_lines) | features.GENERIC_NAMES
    docs = cons["complaint_text"].fillna("").astype(str).map(lambda value: clean_unicode(value, names))
    data = dataset.build(cons.assign(complaint_text=docs), local_lines, archived_labels)
    for split in PERIODS:
        rows = data[split]
        for index, label in enumerate(data.labels):
            y = rows.y[:, index]
            support.append({
                "split": split, "class": label, "known": int(np.isfinite(y).sum()),
                "positive": int((y == 1).sum()), "negative": int((y == 0).sum()),
            })
        coverage.extend(
            {"split": split, "feature": feature, "observed": int(rows.raw[feature].notna().sum())}
            for feature in rows.raw.columns
        )
    for split in ("train", "valid"):
        if any(row["positive"] == 0 or row["negative"] == 0 for row in support if row["split"] == split):
            raise ValueError(f"A fixed study class has no support in {split}.")

    quality = availability(source, metadata)
    lang = language_profile(train)
    combined = lang.set_index("field").loc["complaint_text"]
    # This is a candidate selection rule using training-set cues, not a language reference.
    candidate = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    if combined["romanized_bangla_cue"] + combined["bengali_script"] >= combined["english_cue"]:
        candidate = "google/muril-base-cased"

    draft = PRIVATE / "frozen.pending.pkl"
    cache = PRIVATE / "frozen.pkl"
    pd.to_pickle(
        {"data": data, "unicode_notes": {split: docs.loc[data[split].index].tolist() for split in PERIODS}},
        draft,
    )
    draft.replace(cache)
    pd.DataFrame(counts).to_csv(OUT / "splits.csv", index=False)
    pd.DataFrame(support).to_csv(OUT / "label_support.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUT / "feature_coverage.csv", index=False)
    lang.to_csv(OUT / "language_cues.csv", index=False)
    write_json(OUT / "availability.json", quality)
    write_json(OUT / "data_manifest.json", {
        "study": "PHC-only follow-up",
        "source_hashes": {
            path.relative_to(ROOT).as_posix(): sha256(path) for path in (cohort_path, archived_labels_path, TIMING)
        },
        "frozen_cache_sha256": sha256(cache),
        "split_cutoffs": [TRAIN_END, VALID_END], "split_patient_rule": "retain encounters in latest observed period",
        "chronology": {"mode": CHRONOLOGY or "check-up date only",
                       "last_order_crosses_partition_period": boundary,
                       "boundary_consultations_excluded": bool(CHRONOLOGY)},
        "partitions": counts,
        "prior_access_to_evaluation_period": True,
        "classes": list(data.labels),
        "redaction_training_prescriptions": int(local_lines["prescription_id"].nunique()),
        "redaction_terms": len(names),
        "encoder_candidate": candidate,
        "candidate_basis": "English clinical and Romanized Bangla cue counts on training complaints; manual language labels pending",
        "note_timing": quality,
    })
    print(pd.DataFrame(counts).to_string(index=False), flush=True)
    print(f"Verified pre-order complaint text: {quality['cohort_complaints_verified_available_before_order']}", flush=True)
    print(f"Frozen encoder candidate: {candidate}", flush=True)


if __name__ == "__main__":
    run()
