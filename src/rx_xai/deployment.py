"""
Deployment cost of the audit service on the PHC server.

The audit runs server-side on stored records (after the prescription is saved), so the field kit sends nothing extra.
This module measures, on the current machine and CPU only:
    D1  model size (parameters, serialised bytes), single-consultation latency (median and 95th percentile over
        200 test consultations, one thread) and batch throughput for RxFormer (one model and the five-seed ensemble),
        tuned LightGBM, EBM and logistic regression, plus the explicit-criteria rules
    D2  payload of one consultation record (tabular inputs + complaint text, JSON, raw and gzip)

    PYTHONPATH=src python -m rx_xai.deployment      # uses config.TAG (RX_TAG) for the run to measure
"""
import ctypes
import gzip
import io
import json
import pickle
import platform
import time

import numpy as np
import pandas as pd
import torch

from . import cohort, deep, eda
from .config import PRIVATE, TABLES

N_SINGLE = 200


def _working_set_mb():
    """Current process working set (Windows) or max RSS (POSIX), MB."""
    try:
        class Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.WorkingSetSize / 2 ** 20
    except AttributeError:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _timed(fn, rows):
    times = []
    for i in rows:
        t = time.perf_counter()
        fn(i)
        times.append(1000 * (time.perf_counter() - t))
    return np.median(times), np.percentile(times, 95)


def _throughput(fn, n):
    t = time.perf_counter()
    fn()
    return n / (time.perf_counter() - t)


def measure():
    data = pd.read_pickle(PRIVATE / "data.pkl")
    test = data["test"]
    n = len(test.y)
    rng = np.random.default_rng(0)
    rows = rng.choice(n, size=min(N_SINGLE, n), replace=False)
    out = []
    torch.set_num_threads(1)

    base = _working_set_mb()
    states = pd.read_pickle(PRIVATE / "rxformer_states.pkl")
    models = [deep.build(data, s, num_emb="linear") for s in states]
    num, mask, text, _ = deep.tensors(test)
    for name, ms in [("RxFormer, 1 seed", models[:1]), ("RxFormer, 5 seeds", models)]:
        params = sum(p.numel() for m in ms for p in m.parameters())
        size = sum(len(_torch_bytes(m)) for m in ms)
        p50, p95 = _timed(lambda i: deep.logits(ms, num[i:i + 1], mask[i:i + 1], text[i:i + 1]), rows)
        tp = _throughput(lambda: deep.logits(ms, num, mask, text), n)
        out.append({"component": name, "parameters": params, "size_mb": size / 2 ** 20, "latency_ms_p50": p50,
                    "latency_ms_p95": p95, "throughput_per_s": tp})
    rx_mem = _working_set_mb() - base
    bilstm = [deep.build(data, s, kind="bilstm") for s in pd.read_pickle(PRIVATE / "bilstm_states.pkl")]
    for name, ms in [("BiLSTM hybrid, 1 seed", bilstm[:1]), ("BiLSTM hybrid, 5 seeds", bilstm)]:
        p50, p95 = _timed(lambda i: deep.logits(ms, num[i:i + 1], mask[i:i + 1], text[i:i + 1]), rows)
        out.append({"component": name, "parameters": sum(p.numel() for m in ms for p in m.parameters()),
                    "size_mb": sum(len(_torch_bytes(m)) for m in ms) / 2 ** 20, "latency_ms_p50": p50,
                    "latency_ms_p95": p95, "throughput_per_s": _throughput(lambda: deep.logits(ms, num, mask, text), n)})

    lgbm = pd.read_pickle(PRIVATE / "lightgbm_models.pkl")
    X = data.sparse_inputs("test")
    size = sum(len(m.booster_.model_to_string().encode()) for m in lgbm)
    nodes = sum(int(m.booster_.trees_to_dataframe().shape[0]) for m in lgbm)
    p50, p95 = _timed(lambda i: [m.predict_proba(X[i:i + 1]) for m in lgbm], rows)
    tp = _throughput(lambda: [m.predict_proba(X) for m in lgbm], n)
    out.append({"component": "LightGBM, tuned (18 models)", "parameters": nodes, "size_mb": size / 2 ** 20,
                "latency_ms_p50": p50, "latency_ms_p95": p95, "throughput_per_s": tp})

    ebms = pd.read_pickle(PRIVATE / "ebm_models.pkl")
    Xc = data.concept_inputs("test")
    size = len(pickle.dumps(ebms))
    p50, p95 = _timed(lambda i: [m.predict_proba(Xc.iloc[i:i + 1]) for m in ebms], rows[:50])
    tp = _throughput(lambda: [m.predict_proba(Xc) for m in ebms], n)
    out.append({"component": "EBM (18 models)", "parameters": np.nan, "size_mb": size / 2 ** 20,
                "latency_ms_p50": p50, "latency_ms_p95": p95, "throughput_per_s": tp})

    cons, *_ = cohort.load()
    t = time.perf_counter()
    eda.criteria(cons)
    rules_ms = 1000 * (time.perf_counter() - t)
    out.append({"component": "explicit criteria (14 rules, whole cohort)", "parameters": np.nan, "size_mb": np.nan,
                "latency_ms_p50": rules_ms / len(cons), "latency_ms_p95": np.nan,
                "throughput_per_s": len(cons) / (rules_ms / 1000)})
    table = pd.DataFrame(out)
    table["rxformer_working_set_mb"] = rx_mem
    table["cpu"] = platform.processor()
    table["threads_single_request"] = 1
    return table, payload(cons, data)


def _torch_bytes(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def payload(cons, data):
    """Bytes of one consultation record as JSON: the tabular inputs (before history, which the server derives) and
    the complaint text."""
    raw = data["test"].raw
    tab = [c for c in data.tab_names if not c.startswith("prior_") and not c.startswith("log_")]
    sizes, zipped = [], []
    for idx in raw.index:
        rec = {c: (None if pd.isna(v) else round(float(v), 2)) for c, v in raw.loc[idx, tab].items()}
        rec["complaint_text"] = cons.loc[idx, "complaint_text"]
        b = json.dumps(rec, ensure_ascii=False).encode()
        sizes.append(len(b))
        zipped.append(len(gzip.compress(b)))
    return pd.DataFrame([{"record": "one consultation (JSON)", "fields": len(tab) + 1,
                          "bytes_median": float(np.median(sizes)), "bytes_p95": float(np.percentile(sizes, 95)),
                          "gzip_bytes_median": float(np.median(zipped))}])


def main():
    table, pay = measure()
    table.to_csv(TABLES / "c2_deployment.csv", index=False)
    pay.to_csv(TABLES / "c3_payload.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(pay.to_string(index=False))


if __name__ == "__main__":
    main()
