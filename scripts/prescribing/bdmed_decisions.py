"""Select or defer a BDMedData registration using locally supplied catalogue evidence."""
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata

from rx_xai import medication_agent as A
from verify_local_medical_models import ollama


MODEL = "hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat"
DEFER = "DEFER"
PROMPT = (
    "Identify the exact medicine registration named in the input using only the supplied records. "
    "Compare the brand, dosage form, release type, and all printed strengths. A similar spelling alone "
    "does not establish identity. Return one supplied serial only when the input distinguishes one "
    "registration. Choose DEFER for missing evidence, conflicting evidence, or several possible registrations. "
    "Return JSON with the single field serial."
)
# Express comparable masses, volumes and activity in fixed units. A percentage has an unspecified basis.
UNITS = {
    "mcg": ("mass", 1), "ug": ("mass", 1), "μg": ("mass", 1),
    "mg": ("mass", 1000), "g": ("mass", 1000000), "gm": ("mass", 1000000),
    "ml": ("volume", 1), "l": ("volume", 1000), "iu": ("iu", 1), "%": ("percent", 1),
}
MEASURE = re.compile(r"(?P<n>\d+(?:\.\d+)?)\s*(?P<u>[a-zμ]+|%)(?:\s*/\s*(?P<d>\d+(?:\.\d+)?)?\s*(?P<v>[a-zμ]+))?")
PRIVATE = A.ROOT / "outputs" / "research_private" / "bdmed_rag"


def amounts(text):
    """Preserve component order and denominator dimensions. Reject uncertain syntax."""
    parts = unicodedata.normalize("NFKC", text).casefold().strip().split("+")
    values = []
    for part in parts:
        match = MEASURE.fullmatch(part.strip())
        if not match or match["u"] not in UNITS or (match["v"] and match["v"] not in UNITS):
            return None
        dimension, scale = UNITS[match["u"]]
        numerator = Fraction(match["n"]) * scale
        if numerator <= 0:
            return None
        denominator = None
        if match["v"]:
            unit, scale = UNITS[match["v"]]
            value = Fraction(match["d"] or "1") * scale
            if value <= 0 or unit not in {"mass", "volume"}:
                return None
            denominator = (unit, value)
        values.append((dimension, numerator, denominator))
    # BDMedData commonly prints one shared denominator at the end of a combination.
    if values[-1][2] and all(d is None for _, _, d in values[:-1]):
        values = [(dim, value, values[-1][2]) for dim, value, _ in values]
    return tuple((dim, denom[0] if denom else "", value / denom[1] if denom else value)
                 for dim, value, denom in values)


def supported(query, record):
    strength = amounts(query["strength"])
    brand = A.brand_key(query["brand"], query["strength"])
    return bool(
        brand and query["form"].strip() and strength
        and len(strength) == len(record["catalog_generic"].split("+"))
        and strength == amounts(record["catalog_strength"])
        and brand == A.brand_key(record["catalog_brand"], record["catalog_strength"])
        and A.expand_form(query["form"]) == A.expand_form(record["catalog_form"])
        and A.release_type(query["brand"], query["form"]) ==
            A.release_type(record["catalog_brand"], record["catalog_form"])
    )


def unique_registration(query, evidence):
    matches = {r["catalog_serial"] for r in evidence if supported(query, r)}
    return next(iter(matches)) if len(matches) == 1 else DEFER


def decision_reason(query, evidence, selected):
    if not all(query[k].strip() for k in ("brand", "form", "strength")):
        return "The recorded brand, dosage form or strength is missing."
    matches = {r["catalog_serial"] for r in evidence if supported(query, r)}
    if not matches:
        return "No registration in the matching brand family supports all recorded fields."
    if len(matches) > 1:
        return "Several registrations support the recorded fields."
    if selected == DEFER:
        return "The model deferred after reading the supplied registrations."
    if selected not in matches:
        return "The model selected a different registration from the one supported by the recorded fields."
    return "The selected source record uniquely matches the recorded brand, dosage form, release and strength."


def packet(query, records):
    return {"input": {key: query[key] for key in ("brand", "form", "strength")},
            "records": [{"serial": r["catalog_serial"], "brand": r["catalog_brand"],
                         "form": r["catalog_form"], "strength": r["catalog_strength"],
                         "ingredients": r["catalog_generic"], "manufacturer": r["catalog_manufacturer"]}
                        for r in records]}


class LocalSelector:
    def __init__(self, model=MODEL, cache=PRIVATE / "decisions"):
        self.model = model
        self.tag = next(t for t in ollama("tags")["models"] if t["name"].casefold() == model.casefold())
        self.thinking = "thinking" in ollama("show", {"model": model}).get("capabilities", [])
        self.cache = Path(cache)
        self.cache.mkdir(parents=True, exist_ok=True)

    def __call__(self, query, records):
        if not records:
            return {"serial": DEFER, "seconds": 0, "called": False}
        choices = [DEFER] + [r["catalog_serial"] for r in records]
        body = {"model": self.model, "stream": False, "keep_alive": "10m",
                "format": {"type": "object", "properties": {"serial": {"type": "string", "enum": choices}},
                           "required": ["serial"], "additionalProperties": False},
                "messages": [{"role": "system", "content": PROMPT},
                             {"role": "user", "content": json.dumps(packet(query, records), ensure_ascii=False)}],
                "options": {"temperature": 0, "seed": 20261120, "num_ctx": 3072, "num_predict": 64}}
        if self.thinking:
            body["think"] = False
        key = hashlib.sha256(json.dumps([self.tag["digest"], body], sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{key}.json"
        if path.exists():
            answer = json.loads(path.read_text())
            if answer["serial"] not in choices:
                raise ValueError("Cached selection fell outside the supplied source records")
            return answer
        response = ollama("chat", body)
        serial = json.loads(response["message"]["content"])["serial"]
        if serial not in choices:
            raise ValueError("Model output fell outside the supplied source records")
        answer = {"serial": serial, "seconds": round(response["total_duration"] / 1e9, 3), "called": True}
        with NamedTemporaryFile("w", encoding="utf-8", dir=self.cache, delete=False) as tmp:
            json.dump(answer, tmp)
        os.replace(tmp.name, path)
        return answer
