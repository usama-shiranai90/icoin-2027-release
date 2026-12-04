"""
Explanations of the RxFormer ensemble (and of LightGBM for agreement).

    X1 integrated gradients (IG) over token content embeddings, baseline = every group withheld; completeness checked
    X2 exact Shapley values of the five input groups (32 coalitions, withheld = in-distribution "not known" state)
    X3 faithfulness: deletion (comprehensiveness) and keep-only (sufficiency) curves for IG, label cross-attention,
       and random token rankings
    X4 parameter-randomisation sanity check (Adebayo et al., 2018)
    X5 learned prescribing thresholds: individual conditional expectation over blood pressure and glucose, the reading
       at which each patient's predicted probability crosses the operating threshold
    X6 counterfactual probes: sex swapped, age +10 years
    X7 TreeSHAP of LightGBM and agreement with IG (feature ranks, group shares, complaint lexicon)
"""
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import torch
from scipy import stats

from . import deep, features as F
from .config import SEED


def _inputs(split):
    num, mask, text, _ = deep.tensors(split)
    return num, mask, text


def token_names(data, split):
    """Per-sample token labels: tabular feature names, then the words at each text position ('' = padding)."""
    itos = data.vocab.itos
    words = np.array([[itos[i] if i else "" for i in row] for row in split.text], dtype=object)
    return data.tab_names, words


# ----------------------------------------------------------------------------- X1 integrated gradients
def integrated_gradients(models, split, tab_groups, steps=24, batch=48, label_idx=None):
    """Returns attr [N, S, K] (logit units, ensemble mean) and delta [N, K] = f(x) - f(baseline)."""
    num, mask, text = _inputs(split)
    n, K = len(num), models[0].out_b.shape[0]
    label_idx = list(range(K)) if label_idx is None else list(label_idx)
    S = num.shape[1] + text.shape[1]
    attr = np.zeros((n, S, K), np.float32)
    delta = np.zeros((n, K), np.float32)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    for m in models:
        m.eval()
        for i in range(0, n, batch):
            sl = slice(i, i + batch)
            nb, mb, tb = num[sl], mask[sl], deep.trim(text[sl])
            Sb = nb.shape[1] + tb.shape[1]
            _, m0, t0 = deep.withhold(nb, mb, tb, F.GROUPS, tab_groups, m.mask_id)
            with torch.no_grad():
                E, E0 = m.content(nb, mb, tb), m.content(nb, m0, t0)
                delta[sl] += ((m.from_content(E, tb) - m.from_content(E0, tb)).numpy() / len(models))
            diff = E - E0
            b, d = len(nb), E.shape[-1]
            path = (E0.unsqueeze(0) + alphas.view(-1, 1, 1, 1) * diff.unsqueeze(0)).reshape(-1, Sb, d).requires_grad_(True)
            out = m.from_content(path, tb.repeat(steps, 1))
            for j, k in enumerate(label_idx):
                g = torch.autograd.grad(out[:, k].sum(), path, retain_graph=j < len(label_idx) - 1)[0]
                g = g.view(steps, b, Sb, d).mean(0)
                attr[sl, :Sb, k] += ((diff * g).sum(-1)).numpy() / len(models)
    return attr, delta


def _ig_worker(args):
    data_path, state, arch, split_key, steps, threads = args
    torch.set_num_threads(threads)
    data = pd.read_pickle(data_path)
    model = deep.build(data, state, **arch)
    return integrated_gradients([model], data[split_key], data.tab_groups, steps=steps)


def integrated_gradients_parallel(data_path, states, arch, split_key="test", steps=24, threads=4):
    """IG of the ensemble mean logit = mean of per-member IG (each member computed in its own process)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(str(data_path), st, dict(arch), split_key, steps, threads) for st in states]
    with ProcessPoolExecutor(max_workers=len(jobs), mp_context=mp.get_context("spawn")) as ex:
        results = list(ex.map(_ig_worker, jobs))
    attr = np.mean([r[0] for r in results], axis=0)
    delta = np.mean([r[1] for r in results], axis=0)
    return attr, delta


def completeness(attr, delta, label_idx=None):
    k = slice(None) if label_idx is None else label_idx
    total = attr[:, :, k].sum(1)
    err = np.abs(total - delta[:, k])
    return {"mean_abs_delta": float(np.abs(delta[:, k]).mean()), "mean_abs_error": float(err.mean()),
            "relative_error": float(err.mean() / np.abs(delta[:, k]).mean())}


def ig_tables(data, split, attr, labels):
    """Global IG summaries: tabular features, words, groups."""
    n_tab = len(data.tab_names)
    tab = attr[:, :n_tab, :]
    rows = []
    for k, c in enumerate(labels):
        for j, f in enumerate(data.tab_names):
            obs = split.mask[:, j] > 0
            rows.append({"class": c, "feature": f, "group": data.tab_groups[j], "mean_abs": float(np.abs(tab[:, j, k]).mean()),
                         "mean_signed_observed": float(tab[obs, j, k].mean()) if obs.any() else np.nan})
    feats = pd.DataFrame(rows)

    _, words = token_names(data, split)
    text_attr = attr[:, n_tab:, :]
    flat_w = words.ravel()
    keep = flat_w != ""
    wrows = []
    df = pd.DataFrame({"word": flat_w[keep]})
    for k, c in enumerate(labels):
        df["a"] = text_attr[:, :, k].ravel()[keep]
        g = df.groupby("word")["a"].agg(["mean", "count", "sum"])
        g = g[g["count"] >= 10]
        for w, r in g.iterrows():
            wrows.append({"class": c, "word": w, "mean_ig": r["mean"], "occurrences": int(r["count"]), "total_ig": r["sum"]})
    words_df = pd.DataFrame(wrows)

    groups = group_sums(data, attr)
    grows = []
    for k, c in enumerate(labels):
        for gi, g in enumerate(F.GROUPS):
            grows.append({"class": c, "group": g, "mean_abs": float(np.abs(groups[:, gi, k]).mean()),
                          "mean_signed": float(groups[:, gi, k].mean())})
    return feats, words_df, pd.DataFrame(grows)


def group_sums(data, attr):
    """IG summed within each explanation group: [N, G, K]."""
    n_tab = len(data.tab_names)
    out = np.zeros((attr.shape[0], len(F.GROUPS), attr.shape[2]), np.float32)
    for gi, g in enumerate(F.GROUPS):
        if g == "complaints":
            out[:, gi] = attr[:, n_tab:].sum(1)
        else:
            cols = [j for j, tg in enumerate(data.tab_groups) if tg == g]
            out[:, gi] = attr[:, cols].sum(1)
    return out


# ----------------------------------------------------------------------------- X2 group Shapley
def group_coalitions(models, split, tab_groups, groups=tuple(F.GROUPS)):
    """Evaluate logits for each subset of observable input groups."""
    num, mask, text = _inputs(split)
    value = {}
    for r in range(len(groups) + 1):
        for coal in combinations(range(len(groups)), r):
            withheld = [name for j, name in enumerate(groups) if j not in coal]
            nm, mm, tm = deep.withhold(num, mask, text, withheld, tab_groups, models[0].mask_id)
            value[coal] = deep.logits(models, nm, mm, tm)
    return value


def shapley_from_coalitions(value, groups):
    """Exact logit and probability attributions for a complete coalition table."""
    G = len(groups)
    phi_logit = np.zeros((*value[()].shape, G), np.float32)
    phi_prob = np.zeros_like(phi_logit)
    sig = lambda z: 1 / (1 + np.exp(-z))
    for g in range(G):
        for coal, v in value.items():
            if g in coal:
                continue
            w = factorial(len(coal)) * factorial(G - len(coal) - 1) / factorial(G)
            with_g = value[tuple(sorted(coal + (g,)))]
            phi_logit[:, :, g] += w * (with_g - v)
            phi_prob[:, :, g] += w * (sig(with_g) - sig(v))
    return phi_logit, phi_prob, value[()], value[tuple(range(G))]


def group_shapley(models, split, tab_groups, groups=tuple(F.GROUPS)):
    """Exact Shapley values of input groups on the logit and probability scales: [N, K, G] each."""
    return shapley_from_coalitions(group_coalitions(models, split, tab_groups, groups), groups)


# ----------------------------------------------------------------------------- X3 faithfulness
def _remove(num, mask, text, remove, mask_id, n_tab):
    """remove: bool [N, S] tokens to withhold."""
    r = torch.as_tensor(remove)
    mask = mask * (~r[:, :n_tab]).float()
    text = torch.where(r[:, n_tab:] & text.ne(0), torch.full_like(text, mask_id), text)
    return num, mask, text


@torch.no_grad()
def cross_attention(models, split, batch=512):
    num, mask, text = _inputs(split)
    S = num.shape[1] + text.shape[1]
    out = []
    for i in range(0, len(num), batch):
        sl = slice(i, i + batch)
        tb = deep.trim(text[sl])
        a = torch.stack([m(num[sl], mask[sl], tb, return_attn=True)[1] for m in models]).mean(0)
        out.append(torch.nn.functional.pad(a, (0, S - a.shape[-1])))
    return torch.cat(out).numpy()  # [N, K, S]


def faithfulness(models, split, attr, attn, labels, ks=(1, 2, 3, 5, 8), n_random=5, positives_only=True):
    num, mask, text = _inputs(split)
    n_tab = num.shape[1]
    candidate = np.concatenate([split.mask > 0, split.text != 0], axis=1)
    full = deep.logits(models, num, mask, text)
    rng = np.random.default_rng(SEED)
    rows = []
    for k, c in enumerate(labels):
        rows_k = np.where(split.y[:, k] == 1)[0] if positives_only else np.arange(len(num))
        if len(rows_k) == 0:
            continue
        cand = candidate[rows_k]
        scores = {"Integrated gradients": attr[rows_k, :, k], "Cross-attention": attn[rows_k, k, :]}
        scores.update({f"random_{r}": rng.random(cand.shape) for r in range(n_random)})
        sub = (num[rows_k], mask[rows_k], text[rows_k])
        base = full[rows_k, k]
        for method, s in scores.items():
            s = np.where(cand, s, -np.inf)
            order = np.argsort(-s, axis=1)
            n_cand = cand.sum(1)
            for kk in ks:
                top = np.zeros_like(cand)
                np.put_along_axis(top, order[:, :kk], True, axis=1)
                top &= cand
                comp = deep.logits(models, *_remove(*sub, top, models[0].mask_id, n_tab))[:, k]
                suff = deep.logits(models, *_remove(*sub, cand & ~top, models[0].mask_id, n_tab))[:, k]
                rows.append({"class": c, "method": "Random" if method.startswith("random") else method, "k": kk,
                             "comprehensiveness": float(np.mean(base - comp)), "sufficiency": float(np.mean(base - suff)),
                             "n": len(rows_k), "mean_candidates": float(n_cand.mean())})
    df = pd.DataFrame(rows)
    return df.groupby(["class", "method", "k"], as_index=False).mean(numeric_only=True)


# ----------------------------------------------------------------------------- X4 sanity check
def randomisation_check(trained, data, split, label_idx, n=400):
    """Spearman correlation between IG of the trained model and IG of an untrained (re-initialised) model."""
    sub = _subset(split, np.arange(min(n, len(split.y))))
    a, _ = integrated_gradients([trained], sub, data.tab_groups, label_idx=[label_idx])
    torch.manual_seed(SEED + 99)
    rand = deep.RxFormer(data.tab_groups, len(data.vocab.itos), len(data.labels), num_emb=trained.num_emb)
    rand.eval()
    b, _ = integrated_gradients([rand], sub, data.tab_groups, label_idx=[label_idx])
    cand = np.concatenate([sub.mask > 0, sub.text != 0], axis=1)
    rhos = [stats.spearmanr(a[i, cand[i], label_idx], b[i, cand[i], label_idx])[0] for i in range(len(sub.y)) if cand[i].sum() > 3]
    rhos_abs = [stats.spearmanr(np.abs(a[i, cand[i], label_idx]), np.abs(b[i, cand[i], label_idx]))[0]
                for i in range(len(sub.y)) if cand[i].sum() > 3]
    return {"median_spearman_signed": float(np.nanmedian(rhos)), "median_spearman_abs": float(np.nanmedian(rhos_abs))}


def _subset(split, idx):
    import copy
    s = copy.copy(split)
    s.index, s.y, s.raw, s.num, s.mask, s.text = split.index[idx], split.y[idx], split.raw.iloc[idx], split.num[idx], split.mask[idx], split.text[idx]
    s.tfidf, s.dense, s.patient, s.doctor = split.tfidf[idx], split.dense.iloc[idx], split.patient[idx], split.doctor[idx]
    s.docs = [split.docs[i] for i in idx]
    return s


# ----------------------------------------------------------------------------- X5 learned thresholds
def _set_feature(data, num, mask, name, raw_values):
    j = data.tab_names.index(name)
    z = (raw_values - data.scaler.median[name]) / data.scaler.scale[name]
    num, mask = num.clone(), mask.clone()
    num[:, j] = torch.as_tensor(np.clip(z, -8, 8), dtype=torch.float32)
    mask[:, j] = 1.0
    return num, mask


def ice_curves(models, data, split, label, spec, rows=None):
    """spec: list of (feature, function(grid_value, raw_row_frame) -> raw value array). Returns grid, prob [N, G]."""
    num, mask, text = _inputs(split)
    rows = np.arange(len(num)) if rows is None else rows
    num, mask, text = num[rows], mask[rows], text[rows]
    raw = split.raw.iloc[rows]
    k = data.labels.index(label)
    grid, setters = spec
    probs = np.zeros((len(rows), len(grid)), np.float32)
    for gi, gval in enumerate(grid):
        nm, mm = num, mask
        for name, fn in setters:
            nm, mm = _set_feature(data, nm, mm, name, fn(gval, raw))
        probs[:, gi] = 1 / (1 + np.exp(-deep.logits(models, nm, mm, text)[:, k]))
    return probs


def crossing(grid, probs, threshold):
    """First grid value at which the probability reaches the threshold (NaN if never); monotonicity flag."""
    above = probs >= threshold
    first = np.where(above.any(1), np.asarray(grid)[above.argmax(1)], np.nan)
    first = np.where(above[:, 0], grid[0], first)
    monotone = (np.diff(probs, axis=1) >= -0.02).all(1)
    return first, monotone


# ----------------------------------------------------------------------------- X6 counterfactual probes
def probe(models, data, split, edit):
    """Change in predicted probability when `edit(num, mask)` is applied: [N, K]."""
    num, mask, text = _inputs(split)
    base = 1 / (1 + np.exp(-deep.logits(models, num, mask, text)))
    nm, mm = edit(num.clone(), mask.clone())
    new = 1 / (1 + np.exp(-deep.logits(models, nm, mm, text)))
    return new - base


def sex_swap(data):
    j = data.tab_names.index("male")
    z1 = (1 - data.scaler.median["male"]) / data.scaler.scale["male"]
    z0 = (0 - data.scaler.median["male"]) / data.scaler.scale["male"]

    def edit(num, mask):
        is_male = torch.isclose(num[:, j], torch.tensor(float(z1)))
        num[:, j] = torch.where(is_male, torch.tensor(float(z0)), torch.tensor(float(z1)))
        return num, mask
    return edit


def age_shift(data, years=10):
    j = data.tab_names.index("age_exact")
    step = years / data.scaler.scale["age_exact"]

    def edit(num, mask):
        num[:, j] = torch.clamp(num[:, j] + float(step), -8, 8)
        return num, mask
    return edit


# ----------------------------------------------------------------------------- X7 TreeSHAP agreement
def tree_shap(lgbm_models, X, names, tab_groups, labels):
    from scipy import sparse
    n_tab = len(tab_groups)
    feat_rows, group_rows, per_sample_groups = [], [], []
    for k, (m, c) in enumerate(zip(lgbm_models, labels)):
        contrib = m.booster_.predict(X, pred_contrib=True)
        contrib = contrib.toarray() if sparse.issparse(contrib) else np.asarray(contrib)
        contrib = contrib[:, :-1]
        mean_abs = np.abs(contrib).mean(0)
        for j, f in enumerate(names):
            if mean_abs[j] > 0 or j < n_tab:
                feat_rows.append({"class": c, "feature": f, "group": tab_groups[j] if j < n_tab else "complaints",
                                  "mean_abs": float(mean_abs[j])})
        g = np.zeros((X.shape[0], len(F.GROUPS)))
        for gi, grp in enumerate(F.GROUPS):
            cols = [j for j in range(n_tab) if tab_groups[j] == grp] if grp != "complaints" else list(range(n_tab, X.shape[1]))
            g[:, gi] = contrib[:, cols].sum(1)
        per_sample_groups.append(g)
        for gi, grp in enumerate(F.GROUPS):
            group_rows.append({"class": c, "group": grp, "mean_abs": float(np.abs(g[:, gi]).mean())})
    return pd.DataFrame(feat_rows), pd.DataFrame(group_rows), np.stack(per_sample_groups, axis=2)  # [N, G, K]


def rank_agreement(a: pd.DataFrame, b: pd.DataFrame, key="feature", value="mean_abs", top=10):
    """Per class: Spearman rho of tabular-feature importance and top-k overlap between two explanation tables."""
    rows = []
    for c in a["class"].unique():
        x = a[a["class"] == c].set_index(key)[value]
        y = b[b["class"] == c].set_index(key)[value]
        common = x.index.intersection(y.index)
        if len(common) < 5:
            continue
        rho = stats.spearmanr(x[common], y[common])[0]
        tx, ty = set(x[common].nlargest(top).index), set(y[common].nlargest(top).index)
        rows.append({"class": c, "spearman": rho, f"top{top}_overlap": len(tx & ty) / top, "features": len(common)})
    return pd.DataFrame(rows)
