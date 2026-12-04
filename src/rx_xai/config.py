"""Paths, split dates and shared settings for the prescribing study."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Output namespace. "rx_v2" is the corrected analysis (training-only class list, unknown labels masked, history by
# creation time); the historical "rx_study" outputs are kept unchanged for traceability of the earlier drafts.
TAG = os.getenv("RX_TAG", "rx_v2")
OUT = ROOT / "outputs" / TAG                                  # aggregate results only
TABLES, FIGURES = OUT / "tables", OUT / "figures"
PRIVATE = ROOT / "outputs" / "research_private" / TAG         # patient-level data and fitted models (git-ignored)

SEED = 2026

# Chronological split on consultation date: develop on the early programme, select on 2016, test on 2017 onwards.
# Most doctors in the test period never prescribed in the training period, so the test also measures transfer to
# new prescribers.
TRAIN_END = "2016-01-01"
VALID_END = "2017-01-01"

# A class is modelled when the training period has enough prescriptions to learn it and the validation period enough
# for early stopping and thresholds. Test-period counts are never consulted; rare test classes are kept and reported
# with their support.
MIN_TRAIN_POSITIVES = 100
MIN_VALID_POSITIVES = 10
MIN_EVAL_EVENTS = 100     # below this many test events a class estimate is flagged as imprecise (Collins et al., 2016)
# Drug lines whose class is not supported by a name rule or a stored category. A consultation with such a line has an
# unknown (not negative) label for every class it was not already positive for. With ATC labels, a line whose product
# was not verified and classified is "unverified".
UNRESOLVED_BASES = ("inferred", "unmapped", "blank name", "unverified")
# Label source: "legacy" (brand-name rules, then stored category) or "atc" (reviewed ATC classification of the
# verified product, outputs/drug_identity). The ATC run is a sensitivity analysis written to its own namespace.
LABEL_SOURCE = os.getenv("RX_LABELS", "legacy")
MAX_TEXT_TOKENS = 40
MIN_TOKEN_COUNT = 3       # training-set frequency for a complaint word to enter the vocabulary
BOOTSTRAP = 1000


def ensure_dirs():
    for path in (TABLES, FIGURES, PRIVATE):
        path.mkdir(parents=True, exist_ok=True)
