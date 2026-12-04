"""Local inference helpers for the lookup benchmark."""
import json
from urllib.request import Request, urlopen

TEXT_MODELS = ("medgemma1.5:4b", "hf.co/qvac/MedPsy-4B-GGUF:q4_k_m-imat")
VISION_MODEL = "hf.co/mradermacher/HuatuoGPT-Vision-2-8B-GGUF:Q4_K_M"
RETRIEVER = "OpenMed/EmbeddingGemma2-BiomedicalEvidence-270M-v2"
REVISION = "c9e03f5227e76c3c864c694dec08306aa7f94273"
BASE = "http://127.0.0.1:11434/api/"

def ollama(endpoint, body=None):
    encoded = None if body is None else json.dumps(body).encode()
    req = Request(BASE + endpoint, data=encoded, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=420) as response:
        return json.load(response)
