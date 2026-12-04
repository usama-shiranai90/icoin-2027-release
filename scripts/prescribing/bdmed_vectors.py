"""Build the local OpenMed / FAISS index of public BDMedData registration records."""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import faiss
import numpy as np

from build_phc_catalog_candidates import CATALOG_SHA256, read_catalog
from verify_local_medical_models import RETRIEVER, REVISION


CACHE = Path.home() / ".cache" / "phc-bdmeddata"
CATALOG = CACHE / "allopathic.json"
DOCUMENT_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "


def passage(product):
    return " | ".join(" ".join(field.split()) for field in (
        product.brand, product.dosage_form, product.strength, product.generic
    ))


def load_encoder(threads):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    return SentenceTransformer(RETRIEVER, revision=REVISION, local_files_only=True,
                               trust_remote_code=False, device="cpu", model_kwargs={"dtype": torch.float32})


def encode(encoder, texts, prefix):
    vectors = encoder.encode([prefix + text for text in texts], normalize_embeddings=True,
                             batch_size=32, show_progress_bar=False, convert_to_numpy=True)
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("Medical encoder returned invalid embeddings")
    return vectors


def catalogue_index(products, encoder, cache=CACHE):
    # Bind positions in the FAISS index to the ordered serials and the precise text actually encoded.
    docs = [passage(p) for p in products]
    digest = hashlib.sha256(f"{CATALOG_SHA256}|{REVISION}|{DOCUMENT_PREFIX}".encode())
    for p, doc in zip(products, docs):
        digest.update(f"\n{p.serial}\t{doc}".encode())
    directory = cache / digest.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "products.faiss"
    if target.exists():
        index = faiss.read_index(str(target))
        if index.ntotal != len(docs) or index.d != 768:
            raise ValueError("Cached index dimensions disagree with the catalogue")
        return index
    index = faiss.IndexFlatIP(768)
    for start in range(0, len(docs), 512):
        batch = docs[start:start + 512]
        chunk = directory / f"{start:06d}.npy"
        if not chunk.exists():
            vectors = encode(encoder, batch, DOCUMENT_PREFIX)
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                np.save(temp, vectors, allow_pickle=False)
            os.replace(temp.name, chunk)
        vectors = np.load(chunk, allow_pickle=False)
        if vectors.shape != (len(batch), 768):
            raise ValueError(f"Invalid embedding block at catalogue position {start}")
        index.add(vectors)
        if start % 4096 == 0 or index.ntotal == len(docs):
            print(f"Indexed {index.ntotal:,}/{len(docs):,} public records", flush=True)
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        temp_path = temp.name
    faiss.write_index(index, temp_path)
    os.replace(temp_path, target)
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=CATALOG)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    products, _ = read_catalog(args.catalog)
    index = catalogue_index(products, load_encoder(args.threads))
    print(f"FAISS registrations={index.ntotal} dimensions={index.d}")
