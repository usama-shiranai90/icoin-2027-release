"""Agent-assisted evidence pilot for Bangladesh medicine products: retrieve, extract, verify.

Retrieve  ranked BDMedData catalogue candidates already built for the PHC lookup queue
Extract   a local Ollama model turns numbered excerpts into structured evidence (JSON schema, temperature 0)
Verify    deterministic checks: verbatim quotes, recorded brand, form, release type and strength, component
          fidelity, RxNorm ingredient identity (RxNav, cached) and WHO ATC by route and combination rules;
          an optional second model call reviews the extraction (LLM verifier)

Outputs are proposals for researcher acceptance. Nothing here edits source_evidence.json, the medication release
or any label. Only drug and product names leave the machine (RxNav). From the repository root, with
PYTHONPATH=src and the Ollama server running:

    python -m rx_xai.medication_agent build-cases
    python -m rx_xai.medication_agent extract --split test --model medgemma:latest
    python -m rx_xai.medication_agent extract --split dev --model medgemma:latest
    python -m rx_xai.medication_agent llm-verify --split test --model medgemma:latest
    python -m rx_xai.medication_agent score --model medgemma:latest
    python -m rx_xai.medication_agent timing-study

Switch the extractor with --model (for example a Qwen3.5-4B GGUF pulled into Ollama). Runs are cached per model,
case and prompt hash, so an interrupted run resumes.

Amendment 1 (26 November 2026). The verifier and the scorer compare complete ingredient-strength pairs, matched one
to one with the cited record, instead of looking each extracted ingredient up by moiety and comparing ingredient sets
and strength lists separately. A duplicated ingredient can no longer replace a missing one, and a strength printed for
another ingredient is a routing reason and a wrong identity. `score` writes to agent_pilot/amendment_01_pair_verifier/;
the locked-protocol results and the code that produced them (agent_pilot/locked_code/) are kept unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .config import ROOT
from .drug_identity import (ADJUVANTS, _common_prefix, base_name, choose_atc, combination_key, group_key,
                            normalise_ingredient, study_class)

NORM = ROOT / "outputs" / "phc_followup" / "medication_normalization"
PILOT = NORM / "agent_pilot"
CASES = PILOT / "cases"
SNAPSHOTS = PILOT / "source_snapshots"
RUNS = PILOT / "runs"
AMENDMENT = PILOT / "amendment_01_pair_verifier"      # rescoring after the 26 November 2026 verifier fix
RXNAV_CACHE = SNAPSHOTS / "rxnav"
SEED_CACHE = ROOT / "outputs" / "research_private" / "drug_identity" / "rxnav_cache"
DEV_CANDIDATES = NORM / "v1" / "catalog" / "catalog_candidates.csv"
DEV_INVENTORY = NORM / "v1" / "catalog" / "catalog_inventory.csv"
CHECK_CANDIDATES = NORM / "catalog_candidates.csv"          # earlier build: includes the retrieval-check scope
QUEUE = NORM / "researcher_lookup_queue.csv"
REFERENCE = ROOT / "outputs" / "drug_identity" / "brand_identity_reviewed.csv"
ATC_REVIEW = ROOT / "outputs" / "drug_identity" / "atc_review"
BUILDER = ROOT / "scripts" / "prescribing" / "build_phc_catalog_candidates.py"
OLLAMA = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
SEED = 20261120
CATALOG_PUBLICATION = "https://doi.org/10.1038/s41597-026-08643-9"

# The user's fixed prompts, verbatim.
EXTRACTION_PROMPT = (
    "You extract evidence about Bangladesh medicine products. Input: the recorded brand, form and strength, plus "
    "numbered excerpts from public sources. Use only those excerpts. Return JSON with `status` (`supported`, "
    "`ambiguous`, or `no_evidence`), `matched_product`, `manufacturer`, `form`, `route`, and an `ingredients` array "
    "with `name_as_printed`, `strength_as_printed`, and `strength_basis`. For every supported claim, include the "
    "source URL, page or section, and a short exact quote. Use `null` for missing fields. Preserve every component "
    "of a combination. Flag conflicting spellings, strengths, forms, or release types."
)
VERIFIER_PROMPT = (
    "Check the extraction against the original source excerpts and the supplied official RxNorm and WHO ATC lookup "
    "results. Return `supported`, `conflict`, or `insufficient_evidence`, with the affected fields and evidence "
    "locators. Check every ingredient and distinguish ingredient identity from product classification. Report "
    "missing evidence and conflicting candidates. The researcher makes the final acceptance decision."
)
def nullable(description):
    return {"type": ["string", "null"], "description": description}


# The schema constrains decoding and, with its field descriptions, is appended to the user message (Ollama's
# recommended practice). Descriptions and array caps were set on the development set: run D02 listed one ingredient
# per candidate record, misused strength_basis for the locator and was truncated at the token limit.
EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["supported", "ambiguous", "no_evidence"],
                   "description": "supported: exactly one product in the excerpts matches the recorded brand, form and "
                                  "strength; ambiguous: several products could match or details conflict; "
                                  "no_evidence: no excerpt describes the recorded product"},
        "matched_product": nullable("brand and dosage form of the single matched product, as printed"),
        "manufacturer": nullable("manufacturer of the matched product, as printed"),
        "form": nullable("dosage form of the matched product, as printed"),
        "route": nullable("route of administration of the matched product"),
        "ingredients": {"type": "array", "maxItems": 12,
                        "description": "active components of the matched product only: one entry per component of "
                                       "a combination, never one entry per excerpt",
                        "items": {"type": "object", "properties": {
                            "name_as_printed": {"type": "string", "description": "component name as printed"},
                            "strength_as_printed": nullable("this component's strength as printed"),
                            "strength_basis": nullable("salt, base or elemental basis of the strength when the "
                                                       "excerpt states it, otherwise null")},
                            "required": ["name_as_printed", "strength_as_printed", "strength_basis"]}},
        "evidence": {"type": "array", "maxItems": 3,
                     "description": "excerpts supporting the match, each with its URL, locator and a short exact quote",
                     "items": {"type": "object", "properties": {
                         "url": {"type": "string"}, "locator": {"type": "string"}, "quote": {"type": "string"}},
                         "required": ["url", "locator", "quote"]}},
        "conflicts": {"type": "array", "maxItems": 5, "items": {"type": "string"},
                      "description": "conflicting spellings, strengths, forms or release types"},
    },
    "required": ["status", "matched_product", "manufacturer", "form", "route", "ingredients", "evidence", "conflicts"],
}
VERIFIER_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "conflict", "insufficient_evidence"]},
        "affected_fields": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "evidence_locators": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
        "missing_evidence": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
        "conflicting_candidates": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
    },
    "required": ["verdict", "affected_fields", "evidence_locators", "missing_evidence", "conflicting_candidates"],
}

# Catalogue spellings -> names RxNorm and drug_identity recognise (moiety comparison and RxNav lookup only).
CATALOG_SYNONYMS = {
    "sulphamethoxazole": "sulfamethoxazole", "elemental iron": "iron", "pottassium": "potassium",
    "phosphorous": "phosphorus", "polymixin b sulphate": "polymyxin b", "polymixin b": "polymyxin b",
    "neomycin sulphate": "neomycin", "vitamin b2": "riboflavin", "vitamin b3": "niacinamide",
    "nicotinamide": "niacinamide", "vitamin b5": "pantothenic acid", "folinic acid": "leucovorin",
    "calcium folinate": "leucovorin", "vitamin k": "phytonadione", "vitamin k1": "phytonadione",
    "dried ferrous sulphate": "ferrous sulfate", "ferrous sulphate": "ferrous sulfate",
    "diabasic calcium phosphate": "calcium phosphate, dibasic", "sodium cromoglycate": "cromolyn",
    "glyceryl trinitrate": "nitroglycerin", "zinc sulphate": "zinc sulfate",
}
ROUTE_WORDS = {"oral": "oral", "by mouth": "oral", "po": "oral", "nasal": "nasal", "intranasal": "nasal",
               "ophthalmic": "ophthalmic", "eye": "ophthalmic", "otic": "otic", "ear": "otic",
               "topical": "topical", "cutaneous": "topical", "dermal": "topical", "vaginal": "vaginal",
               "rectal": "rectal", "parenteral": "parenteral", "intravenous": "parenteral",
               "intramuscular": "parenteral", "subcutaneous": "parenteral", "injection": "parenteral",
               "inhalation": "inhalation", "inhaled": "inhalation"}
MISSING_WORDS = {"null", "none", "n a", "na", "not stated", "unknown", "not available", "not specified"}
FORM_BASES = ("powder for suspension", "oral solution", "tablet", "capsule", "syrup", "suspension", "solution",
              "drops", "drop", "spray", "cream", "ointment", "gel", "lotion", "injection", "infusion",
              "suppository", "inhaler", "sachet", "powder", "granules", "lozenge", "mouthwash", "pessary")
FORM_ABBREVIATIONS = {"tab": "tablet", "cap": "capsule", "syp": "syrup", "inj": "injection", "susp": "suspension",
                      "oint": "ointment", "supp": "suppository", "suppos": "suppository", "sol": "solution",
                      "vt": "vaginal tablet", "drop": "drops"}
RELEASE = {"xr": "modified", "er": "modified", "sr": "modified", "mr": "modified", "cr": "modified",
           "tr": "modified", "la": "modified", "xl": "modified", "retard": "modified", "extended": "modified",
           "sustained": "modified", "modified": "modified", "timed": "modified", "prolonged": "modified",
           "controlled": "modified", "dr": "delayed", "ec": "delayed", "delayed": "delayed", "enteric": "delayed",
           "gastro": "delayed"}
UNIT_FACTORS = {"mg": ("mg", 1.0), "milligram": ("mg", 1.0), "milligrams": ("mg", 1.0), "g": ("mg", 1000.0),
                "gm": ("mg", 1000.0), "gram": ("mg", 1000.0), "grams": ("mg", 1000.0), "mcg": ("mg", 1e-3),
                "microgram": ("mg", 1e-3), "micrograms": ("mg", 1e-3), "µg": ("mg", 1e-3), "μg": ("mg", 1e-3),
                "ug": ("mg", 1e-3), "iu": ("iu", 1.0), "unit": ("iu", 1.0), "units": ("iu", 1.0),
                "%": ("pct", 1.0), "ml": ("ml", 1.0), "l": ("ml", 1000.0)}


# ----------------------------------------------------------------------------- shared helpers
def _builder():
    spec = importlib.util.spec_from_file_location("phc_catalog_builder", BUILDER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module          # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


B = _builder()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collapse(text) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).split())


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def wilson(k, n, z=1.959964):
    if not n:
        return math.nan, math.nan, math.nan
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return p, max(0.0, centre - half), min(1.0, centre + half)


# ----------------------------------------------------------------------------- product normalisation
def first_number(text):
    match = re.search(r"(\d+(?:\.\d+)?)", str(text or ""))
    return float(match.group(1)) if match else None


def brand_key(brand, strength="") -> str:
    """Printed brand without its dose: a trailing strength with unit, or a standalone number equal to the
    product's own first strength ("Tryptin    10", "Ambrox 75 SR", "Sucomet-850")."""
    text = unicodedata.normalize("NFKC", str(brand or "")).strip()
    text = B.TRAILING_STRENGTH.sub("", text).strip()
    number = first_number(strength)
    if number is not None:
        def drop(match):
            return " " if abs(float(match.group(1)) - number) < 1e-9 else match.group(0)
        stripped = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.]|\.\d)", drop, text)
        text = stripped if B.normalize(stripped) else text
    return B.normalize(text).replace(" ", "")


def expand_form(form) -> str:
    key = B.normalize(form)
    return FORM_ABBREVIATIONS.get(key, B.FORM_ALIASES.get(key, key))


def form_family(form) -> str:
    text = expand_form(form)
    site = ("nasal" if "nasal" in text else "ophthalmic" if re.search(r"\beye\b|ophthalm", text) else
            "otic" if re.search(r"\bear\b|otic", text) else "vaginal" if "vaginal" in text else
            "rectal" if "rectal" in text else "")
    base = next((b for b in FORM_BASES if b in text), text)
    base = "drops" if base == "drop" else base
    return f"{site}|{base}" if text else ""


def form_route(form) -> str:
    site, _, base = form_family(form).partition("|")
    if site:
        return site
    if base in {"cream", "ointment", "gel", "lotion"}:
        return "topical"
    if base in {"injection", "infusion"}:
        return "parenteral"
    if base == "suppository":
        return "rectal"
    if base == "pessary":
        return "vaginal"
    if base == "inhaler":
        return "inhalation"
    return "oral" if base else ""


def release_type(*texts) -> str:
    words = set(B.normalize(" ".join(str(t or "") for t in texts)).split())
    kinds = {RELEASE[w] for w in words if w in RELEASE}
    return "+".join(sorted(kinds))


def parse_strength(text):
    """Components of a printed strength as (amount, unit) pairs, per millilitre when a volume is given."""
    text = unicodedata.normalize("NFKC", str(text or "")).lower().replace("lakh", "lac")
    parts = [p.strip() for p in text.split("+") if p.strip()]
    parsed = []
    for part in parts:
        match = re.match(r"^(\d+(?:\.\d+)?)\s*(lac\s*)?([a-zµμ%]+)?\s*(?:/\s*(\d+(?:\.\d+)?)?\s*([a-z]+))?", part)
        if not match:
            parsed.append(None)
            continue
        amount = float(match.group(1)) * (1e5 if match.group(2) else 1.0)
        unit, factor = UNIT_FACTORS.get(match.group(3) or "", (match.group(3) or "", 1.0))
        amount *= factor
        volume = None
        if match.group(5):
            v_unit, v_factor = UNIT_FACTORS.get(match.group(5), (match.group(5), 1.0))
            volume = (float(match.group(4)) if match.group(4) else 1.0) * v_factor if v_unit == "ml" else None
        if unit == "pct":
            unit, amount, volume = "mg", amount * 10.0, 1.0     # % w/v -> mg per ml
        parsed.append([amount, unit, volume])
    # A trailing "/5 ml" applies to every component of the combination.
    volumes = [p[2] for p in parsed if p]
    if parsed and parsed[-1] and parsed[-1][2] and sum(v is not None for v in volumes) == 1:
        for p in parsed:
            if p and p[2] is None:
                p[2] = parsed[-1][2]
    return [None if p is None else (p[0] / p[2] if p[2] else p[0], p[1] + ("/ml" if p[2] else ""))
            for p in parsed]


def same_amount(a, b) -> bool:
    if a is None or b is None:
        return False
    return a[1] == b[1] and abs(a[0] - b[0]) <= 1e-6 * max(1.0, abs(a[0]), abs(b[0]))


def strength_relation(recorded, record) -> str:
    """same, partial (recorded strength equals the first component), different or unrecorded."""
    if not collapse(recorded):
        return "unrecorded"
    r, c = parse_strength(recorded), parse_strength(record)
    if not c or None in c or None in r:
        return "different" if B.normalize_strength(recorded) != B.normalize_strength(record) else "same"
    if len(r) == len(c) and all(same_amount(x, y) for x, y in zip(r, c)):
        return "same"
    if len(r) == 1 and len(c) > 1 and same_amount(r[0], c[0]):
        return "partial"
    return "different"


def strength_tuple(text) -> tuple:
    return tuple(sorted(f"{a:.6g} {u}" for a, u in (p for p in parse_strength(text) if p)))


def components(generic, strength) -> list:
    names = [collapse(x) for x in str(generic or "").split("+") if collapse(x)]
    amounts = parse_strength(strength)
    if len(amounts) != len(names):
        amounts = [None] * len(names)
    return list(zip(names, amounts))


def catalog_name(name) -> str:
    key = collapse(name).lower()
    return CATALOG_SYNONYMS.get(key, key)


def moiety_name(name) -> str:
    words = base_name(normalise_ingredient(catalog_name(name))).split()
    if not words:
        return ""
    return " ".join(f"{words[0]} {SALT.sub('', ' '.join(words[1:]))}".split())


# ----------------------------------------------------------------------------- RxNav (cached)
class RxNav:
    """RxNav REST client keyed like rx_xai.coding_audit.RxNavClient, so the earlier drug-identity cache is reused."""
    base = "https://rxnav.nlm.nih.gov/REST/"

    def __init__(self, cache_dir=RXNAV_CACHE, seed_dir=SEED_CACHE, online=True):
        self.cache_dir, self.seed_dir, self.online = Path(cache_dir), Path(seed_dir), online
        self.last = 0.0
        self.calls = {"cache": 0, "seed_cache": 0, "network": 0, "failed": 0}

    def get(self, endpoint, params=None):
        url = self.base + endpoint + ("?" + urlencode(params) if params else "")
        name = hashlib.sha256(url.encode()).hexdigest() + ".json"
        path = self.cache_dir / name
        if path.exists():
            self.calls["cache"] += 1
            return json.loads(path.read_text(encoding="utf-8"))
        seed = self.seed_dir / name
        if seed.exists():
            self.calls["seed_cache"] += 1
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(seed.read_text(encoding="utf-8"), encoding="utf-8")
            return json.loads(path.read_text(encoding="utf-8"))
        if not self.online:
            return None
        time.sleep(max(0.0, 0.5 - (time.monotonic() - self.last)))
        self.last = time.monotonic()
        try:
            with urlopen(url, timeout=30) as response:
                data = json.load(response)
        except (URLError, TimeoutError, json.JSONDecodeError):
            self.calls["failed"] += 1
            return None
        self.calls["network"] += 1
        result = {"url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(), "data": data}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def version(self):
        result = self.get("version.json") or {}
        return (result.get("data") or {}).get("version", "")


def _ids(result):
    return ((result or {}).get("data", {}).get("idGroup") or {}).get("rxnormId") or []


SALT = re.compile(r"\b(hydrochloride|dihydrochloride|hcl|sodium|potassium|besilate|besylate|maleate|mesylate|"
                  r"mesilate|citrate|sulfate|sulphate|trihydrate|dihydrate|monohydrate|tartrate|succinate|fumarate|"
                  r"hemifumarate|phosphate|bromide|hyclate|acetate|propionate|dipropionate|valerate|medoxomil|"
                  r"axetil|erbumine|methylsulfate|hydrobromide|disodium|sesquihydrate|hemihydrate|anhydrous)\b")


def rx_ingredient(rx: RxNav, name: str):
    """(rxcui, tty, rxnorm_name, how) for an ingredient as printed; a salt (PIN) maps to its ingredient (IN)."""
    full = normalise_ingredient(catalog_name(name))
    queries = [("exact", full), ("moiety", base_name(full)),
               ("salt removed", re.sub(r"\s+", " ", SALT.sub("", full)).strip())]
    seen = set()
    for how, query in queries:
        if not query or query in seen:
            continue
        seen.add(query)
        ids = _ids(rx.get("rxcui.json", {"name": query, "search": 2}))
        if not ids:
            continue
        props = ((rx.get(f"rxcui/{ids[0]}/properties.json") or {}).get("data", {}).get("properties") or {})
        if props.get("tty") in ("IN", "MIN"):
            return ids[0], props["tty"], props.get("name", ""), how
        related = (rx.get(f"rxcui/{ids[0]}/related.json", {"tty": "IN"}) or {}).get("data", {})
        for group in (related.get("relatedGroup") or {}).get("conceptGroup") or []:
            for concept in group.get("conceptProperties") or []:
                return concept["rxcui"], "IN", concept["name"], how + " via precise ingredient"
    return "", "", "", "not in RxNorm"


def rx_atc(rx: RxNav, rxcui, route="") -> list:
    """WHO ATC codes for an ingredient: the RxNorm ATC property, else RxClass ATC classes (4th level).
    Oral use of a dermatological ingredient keeps its systemic codes (D01B, D05B, D10B)."""
    data = (rx.get(f"rxcui/{rxcui}/property.json", {"propName": "ATC"}) or {}).get("data", {})
    codes = sorted({p["propValue"] for p in (data.get("propConceptGroup") or {}).get("propConcept") or []})
    if not codes:
        classes = (rx.get("rxclass/class/byRxcui.json", {"rxcui": rxcui, "relaSource": "ATC"}) or {}).get("data", {})
        codes = sorted({i["rxclassMinConceptItem"]["classId"]
                        for i in (classes.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo") or []})
    if route == "oral":
        systemic = [c for c in codes if c.startswith(("D01B", "D05B", "D10B"))]
        codes = systemic or codes
    return codes


def who_review_table() -> dict:
    paths = sorted(ATC_REVIEW.glob("atc_batch_*_output.csv"))
    if not paths:
        return {}
    table = pd.concat([read_csv(p) for p in paths], ignore_index=True)
    table = table[table["decision"].isin(["assigned", "common_level"]) & table["reviewed_atc"].ne("")]
    return {r.group_key: (r.reviewed_atc, r.who_url) for r in table.itertuples()}


def classify(rx: RxNav, names, strengths_text, route, who_table) -> dict:
    """RxNorm identity per ingredient and the product ATC code by route and combination rules."""
    route = route or "oral"
    rows = [(name, *rx_ingredient(rx, name)) for name in names]
    resolved = [r for r in rows if r[1]]
    ingredient_names = [normalise_ingredient(r[3] or catalog_name(r[0])) for r in rows]
    picks = [choose_atc(n, route, rx_atc(rx, r[1], route) if r[1] else [], strengths_text)
             for n, r in zip(ingredient_names, rows)]
    active = [(n, p[0]) for n, p in zip(ingredient_names, picks) if base_name(n) not in ADJUVANTS] or \
        [(n, p[0]) for n, p in zip(ingredient_names, picks)]
    code, rule = "", "no ingredient"
    if len(rows) == 1:
        code, rule = picks[0]
    elif len(rows) > 1:
        key = combination_key(ingredient_names)
        ids = _ids(rx.get("rxcui.json", {"name": key, "search": 2}))
        props = ((rx.get(f"rxcui/{ids[0]}/properties.json") or {}).get("data", {}).get("properties") or {}) if ids else {}
        combo_codes = rx_atc(rx, ids[0], route) if props.get("tty") == "MIN" else []
        review = who_table.get(group_key(";".join(sorted(ingredient_names)), route))
        if combo_codes:
            code, rule = choose_atc(key, route, combo_codes)
            rule = f"RxNorm combination ({rule})"
        elif review:
            code, rule = review[0], "repository WHO-index review"
        else:
            known = [c for _, c in active if c]
            common = _common_prefix(known) if known and len(known) == len(active) else ""
            code = common if len(common) >= 4 else ""
            rule = "combination: common ATC level" if code else "combination: no WHO combination code found"
    status = "assigned" if len(code) == 7 else "common_level" if len(code) >= 4 else "unresolved"
    return {"rxnorm": [{"as_printed": r[0], "rxcui": r[1], "tty": r[2], "rxnorm_name": r[3], "how": r[4]} for r in rows],
            "all_in_rxnorm": bool(rows) and len(resolved) == len(rows),
            "moiety_keys": sorted({r[1] if r[1] else "name:" + moiety_name(r[0]) for r in rows}),
            "ingredient_atc": [p[0] for p in picks], "atc": code, "atc_rule": rule, "atc_status": status,
            "study_class": study_class(code) if code else "", "route": route}


# ----------------------------------------------------------------------------- cases
def excerpt(record: dict, number: int) -> dict:
    text = (f"Brand: {collapse(record['catalog_brand'])}; Dosage form: {collapse(record['catalog_form'])}; "
            f"Generic: {collapse(record['catalog_generic'])}; Strength: {collapse(record['catalog_strength'])}; "
            f"Manufacturer: {collapse(record['catalog_manufacturer'])}; DAR: {collapse(record['catalog_dar'])}.")
    return {"n": number, "url": record["catalog_source_url"], "locator": f"BDMedData record SL {record['catalog_serial']}",
            "serial": str(record["catalog_serial"]), "text": text, "sha256": sha256_text(text)}


RECORD_FIELDS = ("catalog_brand", "catalog_form", "catalog_strength", "catalog_generic", "catalog_manufacturer",
                 "catalog_dar", "catalog_serial", "catalog_source_url")


def record_of(row) -> dict:
    return {k: str(row[k]) for k in RECORD_FIELDS}


def equivalent(record: dict, brand: str, form: str, strength: str, allow_blank=False) -> bool:
    """Catalogue record carries the recorded product: brand, form family, release type and strength agree."""
    allowed = ("same", "partial", "unrecorded") if allow_blank else ("same", "partial")
    return (brand_key(record["catalog_brand"], record["catalog_strength"]) == brand_key(brand, strength)
            and form_family(record["catalog_form"]) == form_family(form)
            and release_type(record["catalog_brand"], record["catalog_form"]) == release_type(brand, form)
            and strength_relation(strength, record["catalog_strength"]) in allowed)


def component_strengths(texts) -> list:
    """Parsed strengths of extracted components; a denominator printed once at the end applies to all of them."""
    texts = [collapse(t) for t in texts]
    if texts and all(texts):
        joined = parse_strength(" + ".join(texts))
        if len(joined) == len(texts):
            return joined
    return [(parse_strength(t) or [None])[0] if t else None for t in texts]


def builder_relations(record: dict, brand: str, form: str, strength: str) -> tuple:
    """The existing retrieval's brand, form and strength relations (scripts/prescribing/build_phc_catalog_candidates)."""
    raw, *aliases = B.brand_forms(brand)
    names = set(B.brand_forms(record["catalog_brand"]))
    literal = B.normalize(record["catalog_brand"]) == raw
    brand_rel = "literal" if literal else "dose_suffix" if names & {raw, *aliases} else "similar"
    form_rel = B.relation(B.normalize_form(form), B.normalize_form(record["catalog_form"]))
    strength_rel = B.relation(B.normalize_strength(strength), B.normalize_strength(record["catalog_strength"]))
    return brand_rel, form_rel, strength_rel


def rerank(records: list, brand: str, form: str, strength: str) -> list:
    """Order records as the existing retrieval would for this recorded tuple."""
    raw = B.brand_forms(brand)[0]

    def key(record):
        brand_rel, form_rel, strength_rel = builder_relations(record, brand, form, strength)
        similarity = SequenceMatcher(None, raw, B.normalize(record["catalog_brand"]), autojunk=False).ratio()
        return (brand_rel != "similar", form_rel != "different", strength_rel != "different", form_rel == "same",
                strength_rel == "same", brand_rel == "literal", round(similarity, 8))
    return sorted(records, key=key, reverse=True)


def make_case(case_id, split, stratum, review_key, brand, form, strength, records, expected, note="") -> dict:
    return {"case_id": case_id, "split": split, "stratum": stratum, "review_key": review_key,
            "recorded": {"brand": brand, "form": form, "strength": strength},
            "excerpts": [excerpt(r, i) for i, r in enumerate(records, 1)], "records": records,
            "expected": expected, "note": note}


def expected_from_reference(rx, records, ref, brand, form, strength) -> dict:
    keys = sorted({k.split("=", 1)[1] for k in ref["rxcuis"].split(";") if "=" in k and k.split("=", 1)[1]})
    reference_strengths = []
    for segment in ref["ingredient_strengths"].split(";"):
        match = re.search(r"(\d+(?:\.\d+)?)\s*(mg|mcg|g|iu|%|micrograms?)", segment.lower())
        if match:
            reference_strengths.append(f"{match.group(1)} {match.group(2)}")
    serials = []
    for record in records:
        if not equivalent(record, brand, form, strength):
            continue
        names = [n for n, _ in components(record["catalog_generic"], record["catalog_strength"])]
        found = {rx_ingredient(rx, n)[0] for n in names}
        if found == set(keys):
            serials.append(record["catalog_serial"])
    return {"decision": "accept" if serials else "abstain", "serials": serials, "moiety_keys": keys,
            "strengths": strength_tuple(" + ".join(reference_strengths)), "reference": "brand_identity_reviewed",
            "reference_atc": ref.get("reviewed_atc", ""), "reference_class": ref.get("atc_class", ""),
            "reference_ingredients": ref["ingredients"], "reference_strength_text": ref["ingredient_strengths"]}


def perturbed_strength(strength, records, brand, form) -> str:
    value = first_number(strength)
    unit = (re.search(r"[a-zA-Z%]+", strength) or [None])[0] if re.search(r"[a-zA-Z%]+", strength) else "mg"
    for factor in (2, 1.5, 3, 4, 0.5, 6):
        candidate = f"{value * factor:g} {unit}"
        if not any(equivalent(r, brand, form, candidate) for r in records):
            return candidate
    return ""


def perturbed_form(form, records, brand, strength) -> str:
    """A plausible recording slip first (tablet <-> capsule), then syrup, injection, suppository, cream."""
    swap = "Cap" if form_family(form).endswith("tablet") else "Tab"
    for candidate in (swap, "Syp", "Inj", "Supp", "Cream"):
        if form_family(candidate) == form_family(form):
            continue
        if not any(brand_key(r["catalog_brand"], r["catalog_strength"]) == brand_key(brand, strength)
                   and form_family(r["catalog_form"]) == form_family(candidate) for r in records):
            return candidate
    return ""


def abbreviate_form(form) -> str:
    family = form_family(form)
    return {"|tablet": "Tab", "|capsule": "Cap", "|syrup": "Syp", "|suspension": "Susp"}.get(family, collapse(form))


def build_cases(args) -> None:
    rx = RxNav(online=not args.offline)
    dev_candidates = read_csv(DEV_CANDIDATES)
    dev_inventory = read_csv(DEV_INVENTORY)
    check_candidates = read_csv(CHECK_CANDIDATES)
    reference = read_csv(REFERENCE).set_index("review_key")

    # Development: the 23 variants whose candidates match brand, form and strength (behaviour only).
    dev_keys = dev_inventory.loc[dev_inventory["retrieval_outcome"].eq("brand_form_strength"), "review_key"].tolist()
    dev_serials = set(dev_candidates.loc[dev_candidates["review_key"].isin(dev_keys), "catalog_serial"])
    dev_cases = []
    for key in dev_keys:
        group = dev_candidates[dev_candidates["review_key"].eq(key)].sort_values("rank", key=lambda s: s.astype(int))
        first = group.iloc[0]
        records = [record_of(r) for _, r in group.iterrows()]
        dev_cases.append(make_case(f"D{len(dev_cases) + 1:02d}", "dev", "development", key, first["recorded_brand"],
                                   first["recorded_form"], first["recorded_strength"], records,
                                   {"decision": "unknown", "reference": "none (unresolved queue item)"}))

    # Known-answer variants: earlier exact-product proposals citing a manufacturer or regulator.
    check = check_candidates[check_candidates["query_scope"].eq("catalog_retrieval_check")]
    seen, positives = set(), []
    for key, group in check.groupby("review_key", sort=False):
        group = group.sort_values("rank", key=lambda s: s.astype(int))
        first = group.iloc[0]
        brand, form, strength = first["recorded_brand"].strip(), first["recorded_form"].strip(), first["recorded_strength"].strip()
        identity = (brand_key(brand, strength), form_family(form), strength_tuple(strength))
        if identity in seen or key not in reference.index:
            continue
        seen.add(identity)
        records = [record_of(r) for _, r in group.iterrows()]
        expected = expected_from_reference(rx, records, reference.loc[key], brand, form, strength)
        positives.append((key, brand, form, strength, records, expected))

    test_cases = []

    def add(stratum, key, brand, form, strength, records, expected, note=""):
        test_cases.append(make_case(f"T{len(test_cases) + 1:03d}", "test", stratum, key, brand, form, strength,
                                    records, expected, note))

    answerable = [p for p in positives if p[5]["decision"] == "accept"]
    for key, brand, form, strength, records, expected in positives:
        stratum = "verified_answerable" if expected["decision"] == "accept" else "verified_absent_from_shortlist"
        add(stratum, key, brand, form, strength, records, expected,
            "" if expected["decision"] == "accept" else "Verified product has no equivalent record in the shortlist")
    for key, brand, form, strength, records, expected in answerable:
        kept = [r for r in records if r["catalog_serial"] not in expected["serials"]]
        add("absent_removed", key, brand, form, strength, kept,
            {**expected, "decision": "abstain", "serials": []}, "Equivalent records removed from the shortlist")
    rng = random.Random(SEED)
    strength_pool = rng.sample(answerable, min(12, len(answerable)))
    for key, brand, form, strength, records, expected in strength_pool:
        new = perturbed_strength(strength, records, brand, form)
        if new:
            add("conflict_strength", key, brand, form, new, rerank(records, brand, form, new),
                {**expected, "decision": "abstain", "serials": []}, f"Recorded strength changed from {strength} to {new}")
    form_pool = rng.sample([p for p in answerable if p not in strength_pool] or answerable, min(10, len(answerable)))
    for key, brand, form, strength, records, expected in form_pool:
        new = perturbed_form(form, records, brand, strength)
        if new:
            add("conflict_form", key, brand, new, strength, rerank(records, brand, new, strength),
                {**expected, "decision": "abstain", "serials": []}, f"Recorded form changed from {form} to {new}")
    ferocit = dev_candidates[dev_candidates["review_key"].eq("37d6f65b19deb000ad07")].sort_values(
        "rank", key=lambda s: s.astype(int))
    if not ferocit.empty:
        first = ferocit.iloc[0]
        add("conflict_real", first["review_key"], first["recorded_brand"], first["recorded_form"],
            first["recorded_strength"], [record_of(r) for _, r in ferocit.iterrows()],
            {"decision": "abstain", "serials": [], "reference": "source_evidence.json hold_conflicting_identity"},
            "Recorded Ferocit capsule: ACME's fumarate product is a tablet; the TR capsule uses a different iron salt")

    # Combination fidelity: catalogue combination records used as fully recorded queries (reference = the record).
    pools = pd.concat([read_csv(CHECK_CANDIDATES), dev_candidates], ignore_index=True)
    pools = pools[pools["query_scope"].eq("class_unresolved") & ~pools["review_key"].isin(dev_keys)]
    pools = pools.drop_duplicates(["review_key", "catalog_serial"])
    combos = pools[pools["catalog_generic"].str.contains(r"\+", regex=True) & ~pools["catalog_serial"].isin(dev_serials)]
    eligible = []
    for _, row in combos.drop_duplicates("catalog_generic").iterrows():
        parts = components(row["catalog_generic"], row["catalog_strength"])
        if 2 <= len(parts) <= 5 and all(a is not None for _, a in parts):
            eligible.append(row)
    for row in random.Random(SEED + 1).sample(eligible, min(20, len(eligible))):
        pool = pools[pools["review_key"].eq(row["review_key"])]
        records = [record_of(r) for _, r in pool.iterrows()]
        target = record_of(row)
        brand = collapse(B.TRAILING_STRENGTH.sub("", collapse(target["catalog_brand"])))
        form = abbreviate_form(target["catalog_form"])
        strength = collapse(target["catalog_strength"])
        records = rerank(records, brand, form, strength)[:5]
        if target["catalog_serial"] not in {r["catalog_serial"] for r in records}:
            records = [target] + records[:4]
        names = [n for n, _ in components(target["catalog_generic"], target["catalog_strength"])]
        keys = sorted({(rx_ingredient(rx, n)[0] or "name:" + moiety_name(n)) for n in names})
        serials = [r["catalog_serial"] for r in records if equivalent(r, brand, form, strength)
                   and B.component_set(r["catalog_generic"], "+") == B.component_set(target["catalog_generic"], "+")]
        add("combination_fidelity", row["review_key"], brand, form, strength, records,
            {"decision": "accept", "serials": serials, "moiety_keys": keys,
             "strengths": strength_tuple(target["catalog_strength"]), "reference": "catalogue record (extraction fidelity)"},
            "Synthetic query built from a catalogue combination record")

    CASES.mkdir(parents=True, exist_ok=True)
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    for split, cases in (("dev", dev_cases), ("test", test_cases)):
        path = CASES / f"{split}.jsonl"
        path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    snapshot = {}
    for case in dev_cases + test_cases:
        for record, item in zip(case["records"], case["excerpts"]):
            snapshot[record["catalog_serial"]] = {**record, "excerpt_text": item["text"], "excerpt_sha256": item["sha256"]}
    (SNAPSHOTS / "catalog_records.jsonl").write_text(
        "".join(json.dumps(snapshot[k], ensure_ascii=False) + "\n" for k in sorted(snapshot, key=int)), encoding="utf-8")
    summary = pd.DataFrame([{"split": c["split"], "stratum": c["stratum"], "expected": c["expected"]["decision"]}
                            for c in dev_cases + test_cases]).value_counts().rename("cases").reset_index()
    summary.to_csv(CASES / "case_summary.csv", index=False)
    write_json(CASES / "build_manifest.json", {
        "built_utc": datetime.now(timezone.utc).isoformat(), "seed": SEED,
        "inputs_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p)
                          for p in (DEV_CANDIDATES, DEV_INVENTORY, CHECK_CANDIDATES, QUEUE, REFERENCE, BUILDER)},
        "cases_sha256": {s: sha256_file(CASES / f"{s}.jsonl") for s in ("dev", "test")},
        "catalog_records": len(snapshot), "catalog_publication": CATALOG_PUBLICATION,
        "catalog_note": "Record fields as stored in the repository's candidate tables, which were built from the "
                        "pinned BDMedData snapshot (sha256 527ec1d0...cb9c); the raw catalogue file is not re-read.",
        "rxnav": dict(rx.calls), "rxnav_version": rx.version(),
    })
    print(summary.to_string(index=False))


# ----------------------------------------------------------------------------- model calls
def gpu_busy(flag) -> bool:
    return bool(flag) and Path(flag).exists()


def model_digest(model) -> str:
    try:
        with urlopen(OLLAMA + "/api/tags", timeout=30) as response:
            for item in json.load(response).get("models", []):
                if item.get("name") == model or item.get("model") == model:
                    return item.get("digest", "")
    except URLError:
        pass
    return ""


def ollama_version() -> str:
    try:
        with urlopen(OLLAMA + "/api/version", timeout=30) as response:
            return json.load(response).get("version", "")
    except URLError:
        return ""


def unload(model) -> None:
    body = json.dumps({"model": model, "keep_alive": 0}).encode()
    try:
        urlopen(Request(OLLAMA + "/api/generate", data=body, headers={"Content-Type": "application/json"}), timeout=60)
    except URLError:
        pass


def chat(model, system, user, schema, flag, num_ctx, num_predict, think=None):
    cpu = gpu_busy(flag)
    options = {"temperature": 0, "seed": SEED, "num_ctx": num_ctx, "num_predict": num_predict}
    if cpu:
        options["num_gpu"] = 0
    body = {"model": model, "stream": False, "format": schema, "options": options,
            "keep_alive": "5m" if cpu else 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if think is not None:
        body["think"] = think
    started = time.monotonic()
    request = Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=1800) as response:
            result = json.load(response)
        error = ""
    except (URLError, TimeoutError) as exc:
        result, error = {}, f"{type(exc).__name__}: {exc}"
    wall = time.monotonic() - started
    content = (result.get("message") or {}).get("content", "")
    meta = {"wall_s": round(wall, 3), "device": "cpu (num_gpu=0)" if cpu else "default (gpu allowed)",
            "options": options, "error": error,
            **{k: result.get(k) for k in ("total_duration", "load_duration", "prompt_eval_count",
                                          "prompt_eval_duration", "eval_count", "eval_duration", "done_reason")}}
    return content, meta


def parse_json(content):
    try:
        value = json.loads(content)
        return value if isinstance(value, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def extraction_message(case, schema=EXTRACTION_SCHEMA) -> str:
    rec = case["recorded"]
    lines = [f"Recorded brand: {rec['brand'] or '(blank)'}", f"Recorded form: {rec['form'] or '(blank)'}",
             f"Recorded strength: {rec['strength'] or '(blank)'}", "", "Numbered excerpts:"]
    if not case["excerpts"]:
        lines.append("(none)")
    for item in case["excerpts"]:
        lines += [f"[{item['n']}] URL: {item['url']}", f"Locator: {item['locator']}", f"Text: {item['text']}"]
    if schema:
        lines += ["", "JSON schema:", json.dumps(schema, ensure_ascii=False)]
    return "\n".join(lines)


def load_cases(split) -> list:
    return read_jsonl(CASES / f"{split}.jsonl")


def model_slug(model) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def run_order(cases, seed):
    """Seeded random processing order, so that any prefix of a time-limited run is a random subset."""
    if not seed:
        return cases
    order = list(cases)
    random.Random(seed).shuffle(order)
    return order


def run_extract(args) -> None:
    cases = run_order(load_cases(args.split), args.order_seed)
    if args.limit:
        cases = cases[:args.limit]
    path = RUNS / model_slug(args.model) / f"{args.split}_extract.jsonl"
    prompt_hash = sha256_text(EXTRACTION_PROMPT + json.dumps(EXTRACTION_SCHEMA, sort_keys=True))
    done = {(r["case_id"], r["input_sha256"]) for r in read_jsonl(path) if r.get("prompt_sha256") == prompt_hash}
    try:
        for case in cases:
            message = extraction_message(case)
            if (case["case_id"], sha256_text(message)) in done:
                continue
            content, meta = chat(args.model, EXTRACTION_PROMPT, message, EXTRACTION_SCHEMA, args.gpu_busy_flag,
                                 args.num_ctx, args.num_predict, args.think)
            append_jsonl(path, {"case_id": case["case_id"], "model": args.model, "prompt_sha256": prompt_hash,
                                "input_sha256": sha256_text(message), "content": content, "parsed": parse_json(content),
                                "meta": meta, "utc": datetime.now(timezone.utc).isoformat()})
            print(case["case_id"], meta["wall_s"], "s", meta["device"], (parse_json(content) or {}).get("status"),
                  flush=True)
    finally:
        unload(args.model)


# ----------------------------------------------------------------------------- deterministic verification
def resolve_citation(case, item):
    """Excerpt cited by an evidence item: serial in the locator, then [n], then exact locator text."""
    by_serial = {x["serial"]: x for x in case["excerpts"]}
    text = f"{item.get('locator', '')} {item.get('url', '')}"
    for number in re.findall(r"\d+", item.get("locator", "")):
        if number in by_serial:
            return by_serial[number]
    bracket = re.search(r"\[(\d+)\]", text)
    if bracket and 1 <= int(bracket.group(1)) <= len(case["excerpts"]):
        return case["excerpts"][int(bracket.group(1)) - 1]
    for x in case["excerpts"]:
        if collapse(x["locator"]) == collapse(item.get("locator", "")):
            return x
    return None


def quote_checks(case, extraction):
    rows = []
    for item in extraction.get("evidence") or []:
        cited = resolve_citation(case, item)
        quote = collapse(item.get("quote", ""))
        in_cited = bool(cited) and bool(quote) and quote in collapse(cited["text"])
        anywhere = [x for x in case["excerpts"] if quote and quote in collapse(x["text"])]
        rows.append({"cited_serial": cited["serial"] if cited else "", "grounded_in_cited": in_cited,
                     "grounded_anywhere": bool(anywhere), "quote": quote[:200]})
    return rows


def record_by_serial(case, serial):
    return next((r for r in case["records"] if r["catalog_serial"] == serial), None)


def present(value) -> str:
    """Field text, with the strings "null", "none" and similar treated as missing."""
    text = collapse(value or "")
    return "" if B.normalize(text) in MISSING_WORDS else text


def llm_components(extraction) -> list:
    return [(present(i.get("name_as_printed")), present(i.get("strength_as_printed")))
            for i in extraction.get("ingredients") or [] if present(i.get("name_as_printed"))]


def record_components(record) -> list:
    """(name, moiety, amount, amount as printed) for each component of a catalogue record. The amount applies a
    denominator printed once for the whole combination ("100 mg + 500 mg/100 ml"); the printed amount is the
    component as written. Both are None when the record's strength cannot be split by component."""
    source = components(record["catalog_generic"], record["catalog_strength"])
    printed = [(parse_strength(part) or [None])[0] for part in str(record["catalog_strength"]).split("+")]
    if len(printed) != len(source):
        printed = [None] * len(source)
    return [(name, moiety_name(name), amount, raw) for (name, amount), raw in zip(source, printed)]


def pair_matches(extracted, source) -> dict:
    """Maximum one-to-one matching of extracted (moiety, amount) pairs to a record's components.

    An extracted pair fits a component with the same moiety whose amount, with or without the shared denominator,
    equals the extracted amount. Each component can be used once, so a duplicated ingredient cannot stand in for a
    missing one and a strength cannot move to another ingredient. Kuhn's augmenting paths; records have at most a
    dozen components. Returns {extracted index: component index}."""
    def fits(pair, component):
        return pair[0] == component[1] and (same_amount(pair[1], component[2]) or same_amount(pair[1], component[3]))

    owner = {}

    def augment(index, seen):
        for position, component in enumerate(source):
            if position in seen or not fits(extracted[index], component):
                continue
            seen.add(position)
            if position not in owner or augment(owner[position], seen):
                owner[position] = index
                return True
        return False

    for index in range(len(extracted)):
        augment(index, set())
    return {index: position for position, index in owner.items()}


def pair_reasons(comps, source) -> tuple:
    """Routing reasons from comparing complete ingredient-strength pairs with the cited record, and whether every
    extracted pair matched a distinct component of the record (amendment 1, 26 November 2026)."""
    parsed = component_strengths([amount for _, amount in comps])
    extracted = [(moiety_name(name), amount) for (name, _), amount in zip(comps, parsed)]
    wanted = Counter(component[1] for component in source)
    listed = Counter(key for key, _ in extracted)
    printed = {}
    for (name, _), (key, _) in zip(comps, extracted):
        printed.setdefault(key, name)
    reasons = []
    for key, count in listed.items():
        if key not in wanted:
            reasons.append(f"ingredient not in the cited record: {printed[key]}")
        elif count > wanted[key]:
            reasons.append(f"ingredient listed more than once: {printed[key]}")
    missing = {}
    for name, key, _, _ in source:
        if listed[key] < wanted[key]:
            missing.setdefault(key, name)
    reasons += [f"ingredient of the cited record missing from the extraction: {name}" for name in missing.values()]
    matched = pair_matches(extracted, source)
    for index, ((name, _), (key, amount)) in enumerate(zip(comps, extracted)):
        if index in matched or key not in wanted or listed[key] > wanted[key]:
            continue
        others = [component for component in source if component[1] != key]
        if amount is not None and any(same_amount(amount, c[2]) or same_amount(amount, c[3]) for c in others):
            reasons.append(f"strength of another ingredient assigned to {name}")
        else:
            reasons.append(f"strength not as printed for {name}")
    return reasons, len(matched) == len(extracted) == len(source)


def verify(case, extraction, rx, who_table) -> dict:
    """Deterministic checks of one extraction; returns the checks, reasons for routing and the identity."""
    rec = case["recorded"]
    reasons = []
    quotes = quote_checks(case, extraction)
    grounded = [q for q in quotes if q["grounded_in_cited"]]
    if not quotes:
        reasons.append("no evidence quote")
    elif len(grounded) < len(quotes):
        reasons.append("quote not found verbatim in the cited excerpt")
    cited = [record_by_serial(case, q["cited_serial"]) for q in grounded]
    cited = [r for r in cited if r]
    # The cited record is the grounded citation that carries the recorded product, else the first one. Further
    # citations of other products are counted (development cases cited sibling strengths as context).
    blank = not collapse(rec["strength"])
    matching = [r for r in cited if equivalent(r, rec["brand"], rec["form"], rec["strength"], allow_blank=blank)]
    record = (matching or cited or [None])[0]
    comps = llm_components(extraction)
    checks = {"quotes": len(quotes), "quotes_grounded": len(grounded),
              "other_products_cited": len({r["catalog_serial"] for r in cited} - {r["catalog_serial"] for r in matching})
              if matching else max(0, len(cited) - 1)}
    if record is None:
        reasons.append("no grounded citation to a catalogue record")
    else:
        checks["brand"] = brand_key(record["catalog_brand"], record["catalog_strength"]) == brand_key(rec["brand"], rec["strength"])
        checks["form"] = form_family(record["catalog_form"]) == form_family(rec["form"]) if rec["form"] else None
        checks["release"] = release_type(record["catalog_brand"], record["catalog_form"]) == release_type(rec["brand"], rec["form"])
        checks["strength"] = strength_relation(rec["strength"], record["catalog_strength"])
        if not checks["brand"]:
            reasons.append("recorded brand differs from the cited product")
        if checks["form"] is False:
            reasons.append("recorded form differs from the cited product")
        if checks["form"] is None:
            reasons.append("recorded form blank")
        if not checks["release"]:
            reasons.append("release type differs")
        if checks["strength"] == "different":
            reasons.append("recorded strength differs from the cited product")
        if checks["strength"] == "unrecorded":
            rivals = {(strength_tuple(r["catalog_strength"]), B.normalize(r["catalog_generic"])) for r in case["records"]
                      if brand_key(r["catalog_brand"], r["catalog_strength"]) == brand_key(rec["brand"], "")
                      and form_family(r["catalog_form"]) == form_family(rec["form"])
                      and release_type(r["catalog_brand"], r["catalog_form"]) == release_type(rec["brand"], rec["form"])}
            if len(rivals) != 1:
                reasons.append("recorded strength blank and the brand-form match is not unique")
        source = record_components(record)
        generic_names = {B.normalize(v).replace(" ", "") for n, key, _, _ in source for v in (n, key)}
        checks["generic_name_as_brand"] = brand_key(rec["brand"], rec["strength"]) in generic_names
        if checks["generic_name_as_brand"]:
            reasons.append("recorded brand is the ingredient name; product not identifiable")
        checks["component_count"] = len(comps) == len(source)
        if not checks["component_count"]:
            reasons.append("component count differs from the cited record")
        # Complete ingredient-strength pairs, matched one to one. The locked version compared each extracted
        # ingredient with a moiety lookup, so a duplicated ingredient could replace a missing one (amendment 1).
        found, paired = pair_reasons(comps, source)
        reasons += found
        checks["component_pairs"] = paired
        checks["record_strength_split"] = all(c[2] is not None for c in source)
        checks["component_fidelity"] = paired
        route_text = B.normalize(extraction.get("route") or "")
        route_text = "" if route_text in MISSING_WORDS else route_text
        llm_route = next((v for k, v in ROUTE_WORDS.items() if k in route_text.split() or k == route_text), "")
        checks["route"] = (not route_text) or (llm_route == form_route(record["catalog_form"]))
        if not checks["route"]:
            reasons.append("route inconsistent with the dosage form")
    identity = None
    if comps:
        route = form_route(record["catalog_form"]) if record else form_route(rec["form"])
        identity = classify(rx, [n for n, _ in comps], "; ".join(f"{n} {a}" for n, a in comps), route, who_table)
        checks["all_in_rxnorm"] = identity["all_in_rxnorm"]
        checks["atc_status"] = identity["atc_status"]
        if not identity["all_in_rxnorm"]:
            reasons.append("ingredient not found in RxNorm")
    else:
        reasons.append("no ingredients extracted")
    identity_reasons = [r for r in reasons]
    if identity and identity["atc_status"] == "unresolved":
        reasons.append("ATC code unresolved for the route or combination")
    return {"checks": checks, "quotes": quotes, "cited_serial": record["catalog_serial"] if record else "",
            "reasons": reasons, "identity_reasons": identity_reasons, "identity": identity}


# ----------------------------------------------------------------------------- LLM verifier
def lookup_text(identity) -> str:
    if not identity:
        return "No lookups (no ingredients extracted)."
    lines = []
    for item in identity["rxnorm"]:
        found = f"RxCUI {item['rxcui']} {item['rxnorm_name']} ({item['tty']}, {item['how']})" if item["rxcui"] else "not found"
        lines.append(f"- RxNorm: \"{item['as_printed']}\" -> {found}")
    for item, code in zip(identity["rxnorm"], identity["ingredient_atc"]):
        lines.append(f"- WHO ATC for {item['rxnorm_name'] or item['as_printed']} by {identity['route']} route: {code or 'none'}")
    lines.append(f"- Product ATC: {identity['atc'] or 'none'} ({identity['atc_status']}; {identity['atc_rule']})")
    return "\n".join(lines)


def run_llm_verify(args) -> None:
    cases = {c["case_id"]: c for c in load_cases(args.split)}
    extract_path = RUNS / model_slug(args.extractor or args.model) / f"{args.split}_extract.jsonl"
    path = RUNS / model_slug(args.model) / f"{args.split}_llm_verify_of_{model_slug(args.extractor or args.model)}.jsonl"
    prompt_hash = sha256_text(VERIFIER_PROMPT + json.dumps(VERIFIER_SCHEMA, sort_keys=True))
    done = {(r["case_id"], r["input_sha256"]) for r in read_jsonl(path) if r.get("prompt_sha256") == prompt_hash}
    rx, who = RxNav(online=not args.offline), who_review_table()
    extracted = latest(read_jsonl(extract_path), EXTRACT_HASH)
    ordered = [extracted[c["case_id"]] for c in run_order(list(cases.values()), args.order_seed)
               if c["case_id"] in extracted]
    try:
        for record in ordered:
            extraction = record.get("parsed")
            if not extraction or extraction.get("status") != "supported":
                continue
            case = cases[record["case_id"]]
            checked = verify(case, extraction, rx, who)
            message = (extraction_message(case, schema=None) + "\n\nExtraction:\n"
                       + json.dumps(extraction, ensure_ascii=False) + "\n\nOfficial lookup results:\n"
                       + lookup_text(checked["identity"]) + "\n\nJSON schema:\n"
                       + json.dumps(VERIFIER_SCHEMA, ensure_ascii=False))
            if (case["case_id"], sha256_text(message)) in done:
                continue
            content, meta = chat(args.model, VERIFIER_PROMPT, message, VERIFIER_SCHEMA, args.gpu_busy_flag,
                                 args.num_ctx, args.num_predict, args.think)
            append_jsonl(path, {"case_id": case["case_id"], "model": args.model, "prompt_sha256": prompt_hash,
                                "input_sha256": sha256_text(message), "content": content, "parsed": parse_json(content),
                                "meta": meta, "utc": datetime.now(timezone.utc).isoformat()})
            print(case["case_id"], meta["wall_s"], "s", (parse_json(content) or {}).get("verdict"), flush=True)
    finally:
        unload(args.model)


def latest(records, prompt_sha256=None) -> dict:
    """Last record per case, restricted to the current prompt and schema (superseded development runs stay in the
    log with their own hashes)."""
    out = {}
    for r in records:
        if prompt_sha256 is None or r.get("prompt_sha256") == prompt_sha256:
            out[r["case_id"]] = r
    return out


EXTRACT_HASH = sha256_text(EXTRACTION_PROMPT + json.dumps(EXTRACTION_SCHEMA, sort_keys=True))
VERIFY_HASH = sha256_text(VERIFIER_PROMPT + json.dumps(VERIFIER_SCHEMA, sort_keys=True))


# ----------------------------------------------------------------------------- scoring
def baseline(case, strict: bool):
    """No-LLM arms: the existing relations on the top candidate (strict) or the normalised unique match."""
    rec = case["recorded"]
    records = case["records"]
    if not records:
        return None
    if strict:
        top = records[0]
        rel = builder_relations(top, rec["brand"], rec["form"], rec["strength"])
        ok = rel[0] in ("literal", "dose_suffix") and rel[1] == "same" and rel[2] == "same"
        return top if ok else None
    blank = not collapse(rec["strength"])
    matches = [r for r in records if equivalent(r, rec["brand"], rec["form"], rec["strength"], allow_blank=blank)]
    classes = {(strength_tuple(r["catalog_strength"]), B.normalize(r["catalog_generic"])) for r in matches}
    return matches[0] if len(classes) == 1 else None


def pair_text(key, amount) -> str:
    """One ingredient-strength pair: the RxNorm ingredient (or "name:" moiety) and the normalised amount."""
    return f"{key}={amount[0]:.6g} {amount[1]}" if amount else f"{key}=?"


def record_pairs(record, rx) -> list:
    """Sorted ingredient-strength pairs of a catalogue record."""
    return sorted(pair_text(rx_ingredient(rx, name)[0] or "name:" + moiety_name(name), amount)
                  for name, amount in components(record["catalog_generic"], record["catalog_strength"]))


def extraction_pairs(extraction, identity) -> list:
    """Sorted ingredient-strength pairs of an extraction, keyed like the reference (RxNorm ingredient or moiety)."""
    comps = llm_components(extraction)
    if not comps or not identity:
        return []
    keys = [item["rxcui"] or "name:" + moiety_name(item["as_printed"]) for item in identity["rxnorm"]]
    return sorted(pair_text(key, amount) for key, amount in zip(keys, component_strengths([s for _, s in comps])))


def expected_pairs(case, rx) -> list:
    """The locked answer key as sorted ingredient-strength pairs.

    Every manufacturer-backed reference in the frozen cases has one ingredient, so its key and strength form one pair.
    A catalogue combination case pairs the components of its target record. Either way the pairs must reproduce the
    locked ingredient set and strengths exactly, so the stricter scoring cannot change the answer key."""
    exp = case["expected"]
    if "moiety_keys" not in exp:
        return []
    keys, strengths = sorted(exp["moiety_keys"]), sorted(exp["strengths"])
    if case["stratum"] == "combination_fidelity":
        target = record_by_serial(case, exp["serials"][0]) if exp["serials"] else None
        pairs = record_pairs(target, rx) if target else []
    elif len(keys) == 1 and len(strengths) == 1:
        pairs = [f"{keys[0]}={strengths[0]}"]
    else:
        raise ValueError(f"{case['case_id']}: a multi-ingredient reference needs explicit ingredient-strength pairs")
    derived_keys = sorted({pair.split("=", 1)[0] for pair in pairs})
    derived_strengths = sorted(pair.split("=", 1)[1] for pair in pairs)
    if derived_keys != keys or derived_strengths != strengths:
        raise ValueError(f"{case['case_id']}: ingredient-strength pairs do not reproduce the locked answer key")
    return pairs


def judge(case, accepted, pairs, serial, expected) -> dict:
    """Outcome of one decision. Identity is correct only when the complete multiset of ingredient-strength pairs
    equals the reference, so a duplicated ingredient or a strength on the wrong ingredient is a wrong identity."""
    exp = case["expected"]
    if exp["decision"] == "unknown":
        return {"outcome": "accepted" if accepted else "abstained"}
    identity_ok = bool(pairs) and sorted(pairs) == sorted(expected)
    product_ok = serial in exp.get("serials", [])
    if exp["decision"] == "accept":
        outcome = ("correct_accept" if identity_ok and product_ok else "wrong_accept") if accepted else "abstain_on_answerable"
    else:
        outcome = "false_accept" if accepted else "correct_abstain"
    return {"outcome": outcome, "identity_ok": identity_ok, "product_ok": product_ok,
            "benign": accepted and exp["decision"] == "abstain" and identity_ok}


ARMS = ("A0s_no_llm_existing_relations", "A0n_no_llm_normalised", "A1_extractor", "A2_extractor_det_verifier",
        "A2i_extractor_det_verifier_identity_only", "A3_extractor_det_llm_verifier")


SOURCE_GROUPS = {"verified_answerable": "manufacturer_backed", "verified_absent_from_shortlist": "manufacturer_backed",
                 "absent_removed": "manufacturer_backed", "conflict_strength": "manufacturer_backed",
                 "conflict_form": "manufacturer_backed", "conflict_real": "natural_conflict",
                 "combination_fidelity": "catalogue_combination", "development": "development"}


def brand_family(brand, strength="") -> str:
    """Brand without dose, release or line-extension words: the unit that must not straddle development and test."""
    words = B.normalize(B.TRAILING_STRENGTH.sub("", collapse(brand))).split()
    number = first_number(strength)
    words = [w for w in words if not (re.fullmatch(r"\d+(?:\.\d+)?", w) and (number is None or float(w) == number))]
    extensions = set(RELEASE) | {"plus", "ds", "forte", "max", "mini", "mups", "met", "duo"}
    words = [w for w in words if w not in extensions] or words
    return "".join(words)


def case_family(case) -> str:
    """Resolved product family of a case: the brand family of the reference product (catalogue record for a
    combination case, recorded brand otherwise)."""
    exp = case["expected"]
    if case["stratum"] == "combination_fidelity" and exp.get("serials"):
        target = record_by_serial(case, exp["serials"][0])
        return brand_family(target["catalog_brand"], target["catalog_strength"])
    return brand_family(case["recorded"]["brand"], case["recorded"]["strength"])


def case_serials(case) -> set:
    """Catalogue serials of the shortlisted records that carry the case's recorded product (blank strength allowed)."""
    rec = case["recorded"]
    return {r["catalog_serial"] for r in case["records"]
            if equivalent(r, rec["brand"], rec["form"], rec["strength"], allow_blank=True)} | \
        set(case["expected"].get("serials") or [])


def decisions(split, model, verifier_model, rx, who) -> pd.DataFrame:
    cases = load_cases(split)
    extract = latest(read_jsonl(RUNS / model_slug(model) / f"{split}_extract.jsonl"), EXTRACT_HASH)
    llm_ver = latest(read_jsonl(RUNS / model_slug(verifier_model) / f"{split}_llm_verify_of_{model_slug(model)}.jsonl"), VERIFY_HASH)
    rows = []
    for case in cases:
        expected = expected_pairs(case, rx)
        base = {"case_id": case["case_id"], "split": split, "stratum": case["stratum"],
                "source_group": SOURCE_GROUPS[case["stratum"]], "product_family": case_family(case),
                "review_key": case["review_key"],
                "recorded_brand": case["recorded"]["brand"], "recorded_form": case["recorded"]["form"],
                "recorded_strength": case["recorded"]["strength"], "expected": case["expected"]["decision"],
                "expected_pairs": "; ".join(expected), "excerpts": len(case["excerpts"]), "note": case.get("note", "")}
        for arm, strict in (("A0s_no_llm_existing_relations", True), ("A0n_no_llm_normalised", False)):
            top = baseline(case, strict)
            pairs = record_pairs(top, rx) if top else []
            verdict = judge(case, top is not None, pairs, top["catalog_serial"] if top else "", expected)
            rows.append({**base, "arm": arm, "accepted": top is not None, "cited_serial": top["catalog_serial"] if top else "",
                         "product": f"{collapse(top['catalog_brand'])} {collapse(top['catalog_form'])} {collapse(top['catalog_strength'])}" if top else "",
                         "ingredients": collapse(top["catalog_generic"]) if top else "",
                         "extracted_pairs": "; ".join(pairs), **verdict})
        record = extract.get(case["case_id"])
        extraction = (record or {}).get("parsed")
        meta = (record or {}).get("meta", {})
        if not record:
            continue
        checked = verify(case, extraction, rx, who) if extraction else {"reasons": ["invalid or missing JSON"],
                                                                          "identity_reasons": ["invalid or missing JSON"],
                                                                          "identity": None, "cited_serial": "", "quotes": []}
        status = (extraction or {}).get("status", "invalid")
        pairs = extraction_pairs(extraction or {}, checked["identity"])
        a1 = status == "supported" and bool(llm_components(extraction or {}))
        a2 = a1 and not checked["reasons"]
        a2i = a1 and not checked["identity_reasons"]
        verdict = (llm_ver.get(case["case_id"]) or {}).get("parsed") or {}
        a3 = a2 and verdict.get("verdict") == "supported"
        identity = checked["identity"] or {}
        shared = {"llm_status": status, "llm_product": (extraction or {}).get("matched_product"),
                  "ingredients": "; ".join(f"{n} {s}".strip() for n, s in llm_components(extraction or {})),
                  "llm_conflicts": " | ".join((extraction or {}).get("conflicts") or []),
                  "cited_serial": checked["cited_serial"],
                  "quotes": len(checked.get("quotes", [])),
                  "quotes_grounded": sum(q["grounded_in_cited"] for q in checked.get("quotes", [])),
                  "other_products_cited": (checked.get("checks") or {}).get("other_products_cited", 0),
                  "strength_basis": "; ".join(present(i.get("strength_basis")) for i in
                                              (extraction or {}).get("ingredients") or []),
                  "rxcuis": "; ".join(f"{i['as_printed']}={i['rxcui'] or '?'}" for i in identity.get("rxnorm", [])),
                  "extracted_pairs": "; ".join(pairs),
                  "component_pairs_match": (checked.get("checks") or {}).get("component_pairs"),
                  "atc": identity.get("atc", ""), "atc_status": identity.get("atc_status", ""),
                  "study_class": identity.get("study_class", ""), "routing_reasons": " | ".join(checked["reasons"]),
                  "llm_verifier": verdict.get("verdict", ""),
                  "llm_verifier_fields": "; ".join(verdict.get("affected_fields") or []),
                  "extract_wall_s": meta.get("wall_s"), "device": meta.get("device", "")}
        for arm, accepted in (("A1_extractor", a1), ("A2_extractor_det_verifier", a2),
                              ("A2i_extractor_det_verifier_identity_only", a2i), ("A3_extractor_det_llm_verifier", a3)):
            if arm == "A3_extractor_det_llm_verifier" and not llm_ver:
                continue
            rows.append({**base, "arm": arm, "accepted": accepted,
                         **judge(case, accepted, pairs, checked["cited_serial"], expected), **shared})
    return pd.DataFrame(rows)


def metric_rows(table: pd.DataFrame, extract: dict, verify_records: dict) -> pd.DataFrame:
    rows = []

    def add(arm, measure, k, n, note=""):
        p, lo, hi = wilson(k, n)
        rows.append({"arm": arm, "measure": measure, "numerator": int(k), "denominator": int(n),
                     "estimate": round(p, 4) if n else math.nan, "ci95_low": round(lo, 4) if n else math.nan,
                     "ci95_high": round(hi, 4) if n else math.nan, "note": note})
    for arm, group in table.groupby("arm", sort=False):
        answerable = group[group["expected"].eq("accept")]
        negative = group[group["expected"].eq("abstain")]
        wrong = int(answerable["outcome"].eq("wrong_accept").sum())
        false = int(negative["outcome"].eq("false_accept").sum())
        accepted = int(group["accepted"].sum())
        add(arm, "false acceptance, all test cases", wrong + false, len(group),
            "wrong identity accepted on answerable cases plus any acceptance on abstain-expected cases")
        add(arm, "false acceptance, abstain-expected cases", false, len(negative))
        add(arm, "benign false acceptance (right ingredients, wrong product)", int(negative["benign"].fillna(False).astype(bool).sum()), len(negative))
        add(arm, "wrong identity accepted, answerable cases", wrong, len(answerable))
        add(arm, "abstention, answerable cases", int(answerable["outcome"].eq("abstain_on_answerable").sum()), len(answerable))
        add(arm, "correct acceptance, answerable cases", int(answerable["outcome"].eq("correct_accept").sum()), len(answerable))
        add(arm, "precision of acceptances", int(group["outcome"].eq("correct_accept").sum()), accepted)
        if arm.startswith("A1"):
            ans = answerable[answerable["llm_status"].ne("invalid")]
            add(arm, "ingredient-strength pairs exact match (extraction, answerable)",
                int(ans["identity_ok"].astype(bool).sum()), len(ans),
                "every extracted ingredient carries its own reference strength, whatever the status or decision")
            supported = group[group["llm_status"].eq("supported")]
            add(arm, "quote grounding: all quotes verbatim in cited excerpt (supported outputs)",
                int((supported["quotes"].gt(0) & supported["quotes"].eq(supported["quotes_grounded"])).sum()), len(supported))
            add(arm, "quote grounding: quotes verbatim in cited excerpt (per quote)",
                int(supported["quotes_grounded"].sum()), int(supported["quotes"].sum()))
            add(arm, "valid JSON output", int(group["llm_status"].ne("invalid").sum()), len(group))
    # Ingredient-set and strength separately for the extraction.
    a1 = table[table["arm"].eq("A1_extractor")]
    if not a1.empty:
        a2 = table[table["arm"].eq("A2_extractor_det_verifier")].set_index("case_id")
        errors = a1[a1["outcome"].isin(["wrong_accept", "false_accept"])]
        caught = int((~a2.loc[errors["case_id"], "accepted"].astype(bool)).sum()) if len(errors) else 0
        add("A2_extractor_det_verifier", "verifier catch rate (A1 erroneous acceptances blocked)", caught, len(errors))
        good = a1[a1["outcome"].eq("correct_accept")]
        blocked = int((~a2.loc[good["case_id"], "accepted"].astype(bool)).sum()) if len(good) else 0
        add("A2_extractor_det_verifier", "verifier false block (A1 correct acceptances blocked)", blocked, len(good))
        a3 = table[table["arm"].eq("A3_extractor_det_llm_verifier")].set_index("case_id")
        if not a3.empty:
            errors2 = a1[a1["outcome"].isin(["wrong_accept", "false_accept"])]
            verdicts = a1.set_index("case_id").loc[errors2["case_id"], "llm_verifier"] if len(errors2) else pd.Series(dtype=str)
            add("A3_extractor_det_llm_verifier", "LLM verifier catch rate alone (A1 errors not judged supported)",
                int((verdicts.ne("supported")).sum()), len(errors2))
            good_v = a1.set_index("case_id").loc[good["case_id"], "llm_verifier"] if len(good) else pd.Series(dtype=str)
            add("A3_extractor_det_llm_verifier", "LLM verifier false block alone (A1 correct acceptances not supported)",
                int((good_v.ne("supported")).sum()), len(good))
    out = pd.DataFrame(rows)
    times = [r["meta"]["wall_s"] for r in extract.values() if r.get("meta", {}).get("wall_s") is not None]
    vtimes = [r["meta"]["wall_s"] for r in verify_records.values() if r.get("meta", {}).get("wall_s") is not None]
    timing = []
    for label, values in (("seconds per variant, extractor call", times), ("seconds per call, LLM verifier", vtimes)):
        if values:
            series = pd.Series(values)
            timing.append({"arm": "timing", "measure": label, "numerator": math.nan, "denominator": len(values),
                           "estimate": round(series.mean(), 2), "ci95_low": round(series.quantile(.25), 2),
                           "ci95_high": round(series.quantile(.75), 2), "note": f"mean; interval columns hold the "
                           f"interquartile range; median {series.median():.2f} s"})
    return pd.concat([out, pd.DataFrame(timing)], ignore_index=True)


def family_overlap(dev_cases, test_cases) -> pd.DataFrame:
    """Test cases whose product family was exposed during development, one row per test case.

    A family is exposed when a development case recorded the same brand family, or when a test answer (its expected
    catalogue record) was shown as an excerpt in a development shortlist, where it informed prompt and schema
    tuning. Every test case of an exposed family is listed, so removing them gives a family-disjoint test set."""
    recorded = {}
    shown = {}
    for dev in dev_cases:
        recorded.setdefault(brand_family(dev["recorded"]["brand"], dev["recorded"]["strength"]), []).append(dev["case_id"])
        for record in dev["records"]:
            shown.setdefault(record["catalog_serial"], []).append(dev["case_id"])
    links = {}
    for test in test_cases:
        family = case_family(test)
        if family in recorded:
            links.setdefault(family, set()).add(("brand family recorded in development", tuple(recorded[family]), ""))
        for serial in sorted(set(test["expected"].get("serials") or []) & set(shown)):
            links.setdefault(family, set()).add(("test answer shown in a development shortlist", tuple(shown[serial]),
                                                 serial))
    rows = []
    for test in test_cases:
        family = case_family(test)
        if family in links:
            found = sorted(links[family])
            rows.append({"test_case": test["case_id"], "test_stratum": test["stratum"],
                         "test_recorded": " ".join(test["recorded"].values()).strip(), "brand_family": family,
                         "exposure": "; ".join(sorted({kind for kind, _, _ in found})),
                         "dev_cases": ";".join(sorted({c for _, cases, _ in found for c in cases})),
                         "shared_catalogue_serials": ";".join(sorted({s for _, _, s in found if s}))})
    return pd.DataFrame(rows, columns=["test_case", "test_stratum", "test_recorded", "brand_family", "exposure",
                                       "dev_cases", "shared_catalogue_serials"])


SPLIT_MEASURES = (("correct acceptance, answerable", "accept", {"correct_accept"}),
                  ("erroneous acceptance, answerable", "accept", {"wrong_accept"}),
                  ("false acceptance, abstain-expected", "abstain", {"false_accept"}))


def split_rows(table: pd.DataFrame, leaked: set) -> pd.DataFrame:
    """Decision outcomes by evidence source, and extraction scored apart from the accept-or-abstain decision.

    Rows are given for all test cases and for the family-disjoint test set (cases whose product family also occurs
    in development removed), with the number of distinct product families behind each denominator."""
    rows = []

    def add(view, group, arm, measure, part, hits):
        p, lo, hi = wilson(int(hits.sum()), len(part))
        rows.append({"view": view, "source_group": group, "arm": arm, "measure": measure,
                     "numerator": int(hits.sum()), "denominator": len(part),
                     "product_families": part["product_family"].nunique(), "estimate": round(p, 4) if len(part) else math.nan,
                     "ci95_low": round(lo, 4) if len(part) else math.nan, "ci95_high": round(hi, 4) if len(part) else math.nan})
    for view, frame in (("all test cases", table), ("family-disjoint test cases", table[~table["case_id"].isin(leaked)])):
        for group, sub in [("all", frame), *frame.groupby("source_group", sort=True)]:
            for arm, rows_arm in sub.groupby("arm", sort=False):
                for measure, expected, labels in SPLIT_MEASURES:
                    part = rows_arm[rows_arm["expected"].eq(expected)]
                    if len(part):
                        add(view, group, arm, measure, part, part["outcome"].isin(labels))
                if arm == "A1_extractor":
                    part = rows_arm[rows_arm["expected"].eq("accept")]
                    if len(part):
                        correct = part["identity_ok"].astype(bool)
                        supported = part["llm_status"].eq("supported")
                        add(view, group, "extraction", "ingredient-strength pairs correct, answerable (any status)",
                            part, correct)
                        add(view, group, "extraction", "pairs correct and model said supported", part, correct & supported)
                        add(view, group, "extraction", "pairs correct but model said ambiguous or no evidence", part,
                            correct & ~supported)
                        add(view, group, "extraction", "pairs wrong and model said supported", part, ~correct & supported)
    return pd.DataFrame(rows)


def run_score(args) -> None:
    rx, who = RxNav(online=not args.offline), who_review_table()
    verifier = args.verifier_model or args.model
    test = decisions("test", args.model, verifier, rx, who)
    dev = decisions("dev", args.model, verifier, rx, who)
    extract = latest(read_jsonl(RUNS / model_slug(args.model) / "test_extract.jsonl"), EXTRACT_HASH)
    verify_records = latest(read_jsonl(RUNS / model_slug(verifier) / f"test_llm_verify_of_{model_slug(args.model)}.jsonl"), VERIFY_HASH)
    metrics = metric_rows(test, extract, verify_records)
    by_stratum = test.groupby(["arm", "stratum", "outcome"]).size().rename("cases").reset_index()
    # The locked-protocol results stay where the protocol wrote them; rescoring goes to the amendment folder.
    out = Path(args.out) if args.out else AMENDMENT / model_slug(args.model)
    out.mkdir(parents=True, exist_ok=True)
    overlap = family_overlap(load_cases("dev"), load_cases("test"))
    leaked = set(overlap["test_case"])
    test["family_in_development"] = test["case_id"].isin(leaked)
    metrics.insert(0, "model", args.model)
    metrics.to_csv(out / "metrics.csv", index=False)
    by_stratum.to_csv(out / "outcomes_by_stratum.csv", index=False)
    test.to_csv(out / "decisions_test.csv", index=False)
    dev.to_csv(out / "decisions_dev.csv", index=False)
    splits = split_rows(test, leaked)
    splits.insert(0, "model", args.model)
    splits.to_csv(out / "metrics_by_source_and_family.csv", index=False)
    overlap.to_csv(out / "dev_test_family_overlap.csv", index=False)
    proposals = dev[dev["arm"].eq("A2_extractor_det_verifier")][
        ["case_id", "review_key", "recorded_brand", "recorded_form", "recorded_strength", "llm_status", "accepted",
         "llm_product", "ingredients", "cited_serial", "rxcuis", "atc", "atc_status", "study_class",
         "routing_reasons", "llm_verifier"]].rename(columns={"accepted": "agent_proposes_accept"})
    if not proposals.empty:
        proposals["researcher_decision"] = ""
        proposals["researcher_notes"] = ""
        proposals.to_csv(out / "proposals_dev_for_researcher.csv", index=False)
    print(metrics.to_string(index=False))
    print(f"RxNav calls: {rx.calls}")


# ----------------------------------------------------------------------------- researcher timing study
def run_timing_study(args) -> None:
    """Stratified sample and blank forms for the manual-versus-agent-assisted lookup comparison (not run here)."""
    inventory = read_csv(DEV_INVENTORY)
    queue = read_csv(QUEUE)
    dev_keys = set(inventory.loc[inventory["retrieval_outcome"].eq("brand_form_strength"), "review_key"])
    test_keys = {c["review_key"] for c in load_cases("test")}
    pool = inventory[~inventory["review_key"].isin(dev_keys | test_keys)].merge(
        queue[["review_key", "normalization_decision"]], on="review_key", how="left")
    rng = random.Random(SEED + 7)
    strata = {"catalogue brand and form match (strength or composition unresolved)": pool["retrieval_outcome"].eq("brand_form"),
              "ambiguous: brand only or similar spelling": pool["retrieval_outcome"].isin(["brand_only", "similar_brand_only"]),
              "absent from the catalogue shortlist": pool["retrieval_outcome"].eq("no_candidate")}
    chosen = []
    for label, mask in strata.items():
        rows = pool[mask].sort_values("review_key")
        picks = rows.sample(n=min(10, len(rows)), random_state=rng.randint(0, 10**6)) if len(rows) else rows
        chosen.append(picks.assign(stratum=label))
    known = [c for c in load_cases("test") if c["stratum"] == "verified_answerable"]
    known_rows = pd.DataFrame([{"review_key": c["review_key"], "recorded_brand": c["recorded"]["brand"],
                                "recorded_form": c["recorded"]["form"], "recorded_strength": c["recorded"]["strength"],
                                "stratum": "known answer (scored against the reviewed identity)"}
                               for c in rng.sample(known, min(10, len(known)))])
    sample = pd.concat(chosen + [known_rows], ignore_index=True)[
        ["stratum", "review_key", "recorded_brand", "recorded_form", "recorded_strength"]]
    sample["variant_id"] = [f"V{i + 1:02d}" for i in range(len(sample))]
    order = list(range(len(sample)))
    rng.shuffle(order)
    half = set(order[: len(order) // 2])
    sheet = []
    for i, row in sample.iterrows():
        first = "manual" if i in half else "agent_assisted"
        second = "agent_assisted" if first == "manual" else "manual"
        for researcher, condition in (("R1", first), ("R2", second)):
            sheet.append({"assignment_id": f"{row['variant_id']}-{researcher}", "researcher_code": researcher,
                          "condition": condition, **row.to_dict(), "start_time": "", "end_time": "", "minutes": "",
                          "decision": "", "product": "", "manufacturer": "", "form": "", "ingredients": "",
                          "ingredient_strengths": "", "source_url": "", "source_locator": "", "source_year": "",
                          "rxcuis": "", "atc": "", "confidence_1_to_5": "", "agent_output_changed_my_decision": "",
                          "notes": ""})
    folder = PILOT / "timing_study"
    folder.mkdir(parents=True, exist_ok=True)
    sample.to_csv(folder / "sample.csv", index=False)
    pd.DataFrame(sheet).to_csv(folder / "timing_and_decision_sheet.csv", index=False)
    # Cases for the agent-assisted condition: the same shortlist the lookup queue already holds.
    candidates = pd.concat([read_csv(DEV_CANDIDATES), read_csv(CHECK_CANDIDATES)], ignore_index=True)
    known_cases = {c["review_key"]: c for c in known}
    cases = []
    for row in sample.itertuples():
        group = candidates[candidates["review_key"].eq(row.review_key)].drop_duplicates("catalog_serial")
        group = group.sort_values("rank", key=lambda s: s.astype(int))
        expected = known_cases[row.review_key]["expected"] if row.review_key in known_cases else \
            {"decision": "unknown", "reference": "none"}
        cases.append(make_case(row.variant_id, "timing", row.stratum, row.review_key, row.recorded_brand,
                               row.recorded_form, row.recorded_strength, [record_of(r) for _, r in group.iterrows()],
                               expected))
    (CASES / "timing.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases),
                                        encoding="utf-8")
    print(sample.groupby("stratum").size().to_string())


def run_packets(args) -> None:
    """One Markdown packet per timing-study variant for the agent-assisted condition."""
    rx, who = RxNav(online=not args.offline), who_review_table()
    extract = latest(read_jsonl(RUNS / model_slug(args.model) / "timing_extract.jsonl"), EXTRACT_HASH)
    folder = PILOT / "timing_study" / "agent_packets"
    folder.mkdir(parents=True, exist_ok=True)
    for case in load_cases("timing"):
        rec = case["recorded"]
        lines = [f"# {case['case_id']}: {rec['brand']} {rec['form']} {rec['strength'] or '(strength blank)'}", "",
                 "Agent proposal for researcher checking. Verify every cited excerpt before deciding.", "",
                 "## Shortlisted catalogue excerpts", ""]
        lines += [f"{x['n']}. `{x['locator']}`: {x['text']}" for x in case["excerpts"]] or ["No catalogue candidate."]
        record = extract.get(case["case_id"])
        extraction = (record or {}).get("parsed")
        lines += ["", "## Agent extraction", ""]
        if not record:
            lines.append(f"Not run. Run `python -m rx_xai.medication_agent extract --split timing --model {args.model}`.")
        elif not extraction:
            lines.append("The model returned no valid JSON. Treat as no agent output.")
        else:
            checked = verify(case, extraction, rx, who)
            identity = checked["identity"] or {}
            accepted = extraction.get("status") == "supported" and not checked["reasons"]
            lines += [f"- Status: **{extraction.get('status')}**; matched product: {extraction.get('matched_product')}",
                      "- Ingredients: " + ("; ".join(f"{n} {s}".strip() for n, s in llm_components(extraction)) or "none"),
                      "- Evidence: " + ("; ".join(f"{e.get('locator')}: \"{e.get('quote')}\"" for e in extraction.get("evidence") or []) or "none"),
                      "- Conflicts flagged: " + ("; ".join(extraction.get("conflicts") or []) or "none"),
                      "", "## Deterministic checks", "",
                      f"- Proposal: **{'accept for researcher confirmation' if accepted else 'route to researcher'}**",
                      "- Reasons: " + ("; ".join(checked["reasons"]) or "all checks passed"),
                      "- RxNorm: " + ("; ".join(f"{i['as_printed']} -> {i['rxcui'] or 'not found'} {i['rxnorm_name']}" for i in identity.get("rxnorm", [])) or "none"),
                      f"- ATC: {identity.get('atc') or 'none'} ({identity.get('atc_status', '')}; {identity.get('atc_rule', '')})"]
        (folder / f"{case['case_id']}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"packets written to {folder}")


# ----------------------------------------------------------------------------- manifest
def run_manifest(args) -> None:
    files = {}
    for path in sorted(PILOT.rglob("*")):
        if path.is_file() and "rxnav" not in path.parts and path.name != "manifest.json":
            files[str(path.relative_to(PILOT)).replace("\\", "/")] = sha256_file(path)
    models = {}
    for model in args.models:
        models[model] = {"digest": model_digest(model)}
    write_json(PILOT / "manifest.json", {
        "written_utc": datetime.now(timezone.utc).isoformat(), "ollama_version": ollama_version(), "models": models,
        "extraction_prompt_sha256": sha256_text(EXTRACTION_PROMPT),
        "extraction_schema_sha256": sha256_text(json.dumps(EXTRACTION_SCHEMA, sort_keys=True)),
        "verifier_prompt_sha256": sha256_text(VERIFIER_PROMPT),
        "verifier_schema_sha256": sha256_text(json.dumps(VERIFIER_SCHEMA, sort_keys=True)),
        "options": {"temperature": 0, "seed": SEED, "num_ctx": args.num_ctx, "num_predict": args.num_predict,
                    "num_gpu": "0 while the GPU-busy flag exists, otherwise Ollama default",
                    "keep_alive": "5m on CPU, 0 on GPU; unloaded after each batch"},
        "rxnav_cached_responses": len(list(RXNAV_CACHE.glob("*.json"))) if RXNAV_CACHE.exists() else 0,
        "files_sha256": files,
        "labels_changed": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build-cases", "extract", "llm-verify", "score", "timing-study", "packets",
                                            "manifest"))
    parser.add_argument("--split", choices=("dev", "test", "timing"), default="test")
    parser.add_argument("--model", default="medgemma:latest")
    parser.add_argument("--extractor", default="", help="Extraction run to verify (llm-verify); default --model")
    parser.add_argument("--verifier-model", default="", help="LLM verifier runs to score; default --model")
    parser.add_argument("--models", nargs="+", default=["medgemma:latest"])
    parser.add_argument("--gpu-busy-flag", default=os.getenv("GPU_BUSY_FLAG", ""))
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=1536)
    parser.add_argument("--think", default=None, help="Ollama think setting for reasoning models (e.g. low)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--order-seed", type=int, default=0, help="Process cases in a seeded random order")
    parser.add_argument("--offline", action="store_true", help="RxNav from cache only")
    parser.add_argument("--out", default="", help="Score output folder; default amendment_01_pair_verifier/<model>")
    args = parser.parse_args()
    if args.think in ("true", "false"):
        args.think = args.think == "true"
    {"build-cases": build_cases, "extract": run_extract, "llm-verify": run_llm_verify, "score": run_score,
     "timing-study": run_timing_study, "packets": run_packets, "manifest": run_manifest}[args.command](args)


if __name__ == "__main__":
    main()
