"""RxNav helpers used by drug_identity. The separate ICD workbench is omitted."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

ATC_SYNTAX = re.compile(r"^[A-Z][0-9]{2}[A-Z](?:[A-Z](?:[0-9]{2})?)?$")

def atc3(code):
    code = str(code).strip().upper()
    return code[:4] if ATC_SYNTAX.fullmatch(code) else ""


class RxNavClient:
    """Cached opt-in public-terminology queries, at most two requests per second."""
    base = "https://rxnav.nlm.nih.gov/REST/"

    def __init__(self, cache_dir, enabled=False):
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.last_request = 0.0

    def get(self, endpoint, params=None):
        url = self.base + endpoint + ("?" + urlencode(params) if params else "")
        path = self.cache_dir / (hashlib.sha256(url.encode()).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if not self.enabled:
            return None
        time.sleep(max(0, .5 - (time.monotonic() - self.last_request)))
        self.last_request = time.monotonic()
        with urlopen(url, timeout=20) as response:
            data = json.load(response)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        result = {"url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(), "data": data}
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def ingredient_candidates(self, ingredient):
        # Only call on independently verified ingredient names. Never pass notes.
        result = self.get("rxcui.json", {"name": ingredient, "search": 0, "allsrc": 0})
        columns = ["ingredient", "rxcui", "rxnorm_name", "tty", "candidate_status", "retrieved_utc", "source_url"]
        if result is None:
            return pd.DataFrame(columns=columns)
        ids = (result["data"].get("idGroup") or {}).get("rxnormId") or []
        rows = []
        for rxcui in ids:
            props = self.get(f"rxcui/{rxcui}/properties.json")
            item = (props or {}).get("data", {}).get("properties") or {}
            rows.append({"ingredient": ingredient, "rxcui": str(rxcui), "rxnorm_name": item.get("name", ""),
                "tty": item.get("tty", ""), "candidate_status": "exact_name_candidate_not_approved",
                "retrieved_utc": result["retrieved_utc"], "source_url": result["url"]})
        return pd.DataFrame(rows, columns=columns)

    def atc_candidates(self, rxcui):
        if not str(rxcui).isdigit():
            raise ValueError("RxCUI must be a numeric identifier")
        result = self.get("rxclass/class/byRxcui.json", {"rxcui": rxcui, "relaSource": "ATC"})
        rows = []
        if result is not None:
            for item in (result["data"].get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo") or []:
                cls = item.get("rxclassMinConceptItem", {})
                member = item.get("minConcept", {})
                code = cls.get("classId", "")
                if not atc3(code):
                    continue
                rows.append({"requested_rxcui": str(rxcui), "member_rxcui": member.get("rxcui", ""),
                    "member_name": member.get("name", ""), "member_tty": member.get("tty", ""),
                    "same_member_as_requested": str(member.get("rxcui", "")) == str(rxcui),
                    "class_id": code, "class_name": cls.get("className", ""), "atc3_candidate": atc3(code),
                    "relation_source": item.get("relaSource", ""), "relation": item.get("rela", ""),
                    "scope": "ingredient_class_candidate_not_product_assignment", "source_url": result["url"],
                    "retrieved_utc": result["retrieved_utc"]})
        return pd.DataFrame(rows, columns=["requested_rxcui", "member_rxcui", "member_name", "member_tty",
            "same_member_as_requested", "class_id", "class_name", "atc3_candidate",
            "relation_source", "relation", "scope", "source_url", "retrieved_utc"])
