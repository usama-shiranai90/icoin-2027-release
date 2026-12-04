"""
RxFormer: a multimodal transformer for multi-label prescription prediction.

Every input becomes a token in one sequence:
    tabular feature j   value-aware embedding  b_j + x_j * w_j   (a learned "not recorded" embedding m_j if missing)
    complaint word t    word embedding + position              ([MASK] embedding when the text is withheld)
Each token also carries an embedding of its explanation group (demographics, vitals, labs, complaints, history).
A pre-norm transformer encoder mixes the tokens; a label decoder (one learned query per drug class, self-attention
between the queries for co-prescription, cross-attention to the encoded tokens) produces one logit per class.

"Withholding" a group (missing embeddings for its features, [MASK] for its words) is the reference state used for
modality dropout during training, for the retrained ablations, for exact group Shapley values and as the baseline of
integrated gradients, so every explanation compares the patient with an in-distribution "not known" input.
"""
import copy
import math
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import features as F
from .config import SEED
from .metrics import summary

torch.set_num_threads(12)
GROUP_ID = {g: i for i, g in enumerate(F.GROUPS)}


class LabelDecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, q, memory, pad):
        h = self.n1(q)
        q = q + self.drop(self.self_attn(h, h, h, need_weights=False)[0])
        h = self.n2(q)
        out, attn = self.cross_attn(h, memory, memory, key_padding_mask=pad, need_weights=True, average_attn_weights=True)
        q = q + self.drop(out)
        q = q + self.drop(self.ff(self.n3(q)))
        return q, attn


class RxFormer(nn.Module):
    def __init__(self, tab_groups, vocab_size, n_labels, d=64, heads=4, enc_layers=2, dec_layers=1, ff=128,
                 dropout=0.15, max_len=40, num_emb="plr", n_freq=12, sigma=0.5):
        super().__init__()
        n_tab = len(tab_groups)
        self.n_tab, self.mask_id, self.num_emb = n_tab, vocab_size, num_emb
        self.tab_w = nn.Parameter(torch.randn(n_tab, d) * 0.1)
        self.tab_b = nn.Parameter(torch.randn(n_tab, d) * 0.1)
        if num_emb == "plr":  # periodic embeddings followed by a per-feature linear map and ReLU (Gorishniy et al., 2022)
            self.freq = nn.Parameter(torch.randn(n_tab, n_freq) * sigma)
            self.plr_w = nn.Parameter(torch.randn(n_tab, 2 * n_freq, d) / math.sqrt(2 * n_freq))
            self.plr_b = nn.Parameter(torch.zeros(n_tab, d))
        self.tab_missing = nn.Parameter(torch.randn(n_tab, d) * 0.1)
        self.word = nn.Embedding(vocab_size + 1, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(max_len, d) * 0.02)
        self.group_emb = nn.Embedding(len(F.GROUPS), d)
        self.register_buffer("tab_type", torch.tensor([GROUP_ID[g] for g in tab_groups]))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d)
        self.queries = nn.Parameter(torch.randn(n_labels, d) * 0.1)
        self.decoder = nn.ModuleList([LabelDecoderLayer(d, heads, ff, dropout) for _ in range(dec_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_w = nn.Parameter(torch.randn(n_labels, d) * 0.05)
        self.out_b = nn.Parameter(torch.zeros(n_labels))

    def content(self, num, mask, text):
        """Group-free token content embeddings [N, S, d] (the quantity integrated gradients interpolates)."""
        m = mask.unsqueeze(-1)
        if self.num_emb == "plr":
            v = 2 * math.pi * num.unsqueeze(-1) * self.freq
            value = torch.relu(torch.einsum("npk,pkd->npd", torch.cat([torch.sin(v), torch.cos(v)], -1), self.plr_w) + self.plr_b)
        else:
            value = num.unsqueeze(-1) * self.tab_w
        tab = m * (self.tab_b + value) + (1 - m) * self.tab_missing
        return torch.cat([tab, self.word(text)], dim=1)

    def from_content(self, content, text, return_attn=False):
        n, L = text.shape
        types = torch.cat([self.tab_type.expand(n, -1), torch.full((n, L), GROUP_ID["complaints"], device=text.device)], 1)
        pos = torch.cat([torch.zeros(self.n_tab, self.pos.shape[1], device=text.device), self.pos[:L]], 0)
        x = content + self.group_emb(types) + pos
        pad = torch.cat([torch.zeros(n, self.n_tab, dtype=torch.bool, device=text.device), text.eq(0)], 1)
        h = self.enc_norm(self.encoder(x, src_key_padding_mask=pad))
        q = self.queries.expand(n, -1, -1)
        attn = None
        for layer in self.decoder:
            q, attn = layer(q, h, pad)
        logits = (self.out_norm(q) * self.out_w).sum(-1) + self.out_b
        return (logits, attn) if return_attn else logits

    def forward(self, num, mask, text, return_attn=False):
        return self.from_content(self.content(num, mask, text), text, return_attn)


class BiLSTMHybrid(nn.Module):
    """Recurrent comparator on the same inputs as RxFormer: complaint words through a bidirectional LSTM (masked mean
    and max pooling over time), tabular inputs (robust-scaled values with their observed masks) through an MLP, and one
    sigmoid output per class from the fused representation. No cross-modal attention and no label queries."""

    def __init__(self, tab_groups, vocab_size, n_labels, d=64, hidden=64, tab_hidden=128, dropout=0.3, **_):
        super().__init__()
        n_tab = len(tab_groups)
        self.n_tab, self.mask_id = n_tab, vocab_size
        self.word = nn.Embedding(vocab_size + 1, d, padding_idx=0)
        self.lstm = nn.LSTM(d, hidden, batch_first=True, bidirectional=True)
        self.tab = nn.Sequential(nn.Linear(2 * n_tab, tab_hidden), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(4 * hidden + tab_hidden, 128), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(128, n_labels))

    def forward(self, num, mask, text, return_attn=False):
        lengths = text.ne(0).sum(1)
        packed = nn.utils.rnn.pack_padded_sequence(self.word(text), lengths.clamp(min=1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=text.shape[1])
        m = text.ne(0).unsqueeze(-1).float()
        mean = (out * m).sum(1) / m.sum(1).clamp(min=1)
        top = out.masked_fill(m == 0, -1e4).max(1).values * lengths.gt(0).unsqueeze(-1).float()
        return self.head(torch.cat([mean, top, self.tab(torch.cat([num * mask, mask], 1))], 1))


MODELS = {"rxformer": RxFormer, "bilstm": BiLSTMHybrid}


def make(tab_groups, vocab_size, n_labels, kind="rxformer", **arch):
    return MODELS[kind](tab_groups, vocab_size, n_labels, **arch)


# ----------------------------------------------------------------------------- withholding groups
def withhold(num, mask, text, groups, tab_groups, mask_id):
    """Copy of the inputs with the given explanation groups replaced by their 'not known' state."""
    mask, text = mask.clone(), text.clone()
    for g in groups:
        if g == "complaints":
            text = torch.where(text.ne(0), torch.full_like(text, mask_id), text)
        else:
            cols = [j for j, tg in enumerate(tab_groups) if tg == g]
            mask[:, cols] = 0
    return num, mask, text


def trim(text):
    """Drop padding columns beyond the longest complaint in the batch (padding is always at the end)."""
    L = int(text.ne(0).sum(1).max()) if len(text) else 1
    return text[:, :max(L, 1)]


def tensors(split):
    return (torch.tensor(split.num), torch.tensor(split.mask), torch.tensor(split.text), torch.tensor(split.y))


def _augment(num, mask, text, tab_groups, mask_id, gen, p_group=0.12, p_token=0.08):
    n = len(num)
    mask, text = mask.clone(), text.clone()
    group_ids = torch.tensor([GROUP_ID[g] for g in tab_groups])
    drop = torch.rand(n, len(F.GROUPS), generator=gen) < p_group            # whole group withheld
    mask = mask * (~drop[:, group_ids]).float()
    mask = mask * (torch.rand(mask.shape, generator=gen) > p_token).float()  # random feature dropout
    word_drop = (torch.rand(text.shape, generator=gen) < p_token) | drop[:, [GROUP_ID["complaints"]]]
    text = torch.where(text.ne(0) & word_drop, torch.full_like(text, mask_id), text)
    return num, mask, text


def masked_bce(logits, y, pos_weight=None):
    """Binary cross-entropy over known labels only (NaN = unknown); `pos_weight` [n_labels] up-weights positives."""
    known = ~torch.isnan(y)
    if pos_weight is None:
        return nn.functional.binary_cross_entropy_with_logits(logits[known], y[known])
    w = torch.where(y == 1, pos_weight.expand_as(y), torch.ones_like(y))
    return nn.functional.binary_cross_entropy_with_logits(logits[known], y[known], weight=w[known])


def masked_focal(logits, y, gamma=2.0):
    """Focal loss (Lin et al., 2017) over known labels: BCE scaled by (1 - p_t)^gamma, down-weighting easy cases."""
    known = ~torch.isnan(y)
    z, t = logits[known], y[known]
    bce = nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none")
    p_t = torch.exp(-bce)
    return ((1 - p_t) ** gamma * bce).mean()


def class_pos_weight(y, cap=10.0):
    """sqrt(negatives / positives) per class on known training labels, capped; a moderate imbalance correction."""
    pos = np.nansum(y, 0)
    neg = np.sum(~np.isnan(y), 0) - pos
    return torch.tensor(np.clip(np.sqrt(neg / np.maximum(pos, 1)), 1.0, cap), dtype=torch.float32)


def train(data, seed=SEED, withheld=(), epochs=80, patience=10, batch=256, lr=1e-3, verbose=False, loss="bce",
          device="cpu", **arch):
    """Train one RxFormer (or `kind="bilstm"`); `withheld` groups are masked in every split (retrained ablation).
    `loss`: "bce" (default), "pos_weight" (class-weighted BCE) or "focal" (focal loss, gamma 2)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tab_groups = data.tab_groups
    device = torch.device(device)
    model = make(tab_groups, len(data.vocab.itos), len(data.labels), **arch).to(device)
    weights = class_pos_weight(data["train"].y).to(device) if loss == "pos_weight" else None
    criterion = (lambda z, t: masked_focal(z, t)) if loss == "focal" else (lambda z, t: masked_bce(z, t, weights))
    mask_id = model.mask_id
    tr, va = tensors(data["train"]), tensors(data["valid"])
    if withheld:
        tr = (*withhold(*tr[:3], withheld, tab_groups, mask_id), tr[3])
        va = (*withhold(*va[:3], withheld, tab_groups, mask_id), va[3])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
    best, best_state, wait, history = -np.inf, None, 0, []
    n = len(tr[0])
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, generator=gen)
        total = 0.0
        for i in range(0, n, batch):
            idx = order[i:i + batch]
            num, mask, text = _augment(tr[0][idx], tr[1][idx], trim(tr[2][idx]), tab_groups, mask_id, gen)
            loss_value = criterion(model(num.to(device), mask.to(device), text.to(device)), tr[3][idx].to(device))
            opt.zero_grad()
            loss_value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss_value.item() * len(idx)
        model.eval()
        p = 1 / (1 + np.exp(-logits([model], *va[:3])))
        score = summary(va[3].numpy(), p)["macro_auprc"]
        sched.step(score)
        history.append({"epoch": epoch, "train_loss": total / n, "valid_macro_auprc": score})
        if verbose:
            print(epoch, round(total / n, 4), round(score, 4))
        if score > best + 1e-4:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model.cpu(), history


def _worker(args):
    path, seed, withheld, arch, threads = args
    torch.set_num_threads(threads)
    data = pd.read_pickle(path)
    model, hist = train(data, seed=seed, withheld=withheld, **arch)
    return model.state_dict(), hist


def train_parallel(data_path, seeds, withheld=(), arch=None, workers=6, threads=4):
    """Train one model per seed in separate processes (CPU throughput scales with processes, not threads)."""
    jobs = [(str(data_path), s, tuple(withheld), dict(arch or {}), threads) for s in seeds]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_worker, jobs))


def train_jobs(data_path, jobs, workers=6, threads=4):
    """jobs: list of (seed, withheld, arch) -> list of (state_dict, history)."""
    args = [(str(data_path), s, tuple(w), dict(a or {}), threads) for s, w, a in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(args)), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_worker, args))


def build(data, state, **arch):
    model = make(data.tab_groups, len(data.vocab.itos), len(data.labels), **arch)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def logits(models, num, mask, text, batch=1024):
    """Ensemble mean logit."""
    out = []
    device = next(models[0].parameters()).device
    for i in range(0, len(num), batch):
        sl = slice(i, i + batch)
        nb, mb, tb = num[sl].to(device), mask[sl].to(device), trim(text[sl]).to(device)
        out.append(torch.stack([m(nb, mb, tb) for m in models]).mean(0).cpu())
    return torch.cat(out).numpy()


def predict(models, split, withheld=(), tab_groups=None):
    num, mask, text, _ = tensors(split)
    if withheld:
        num, mask, text = withhold(num, mask, text, withheld, tab_groups, models[0].mask_id)
    z = logits(models, num, mask, text)
    return 1 / (1 + np.exp(-z)), z


# ----------------------------------------------------------------------------- MLP comparators
class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden=(256, 128), dropout=0.3):
        super().__init__()
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.GELU(), nn.Dropout(dropout)]
            last = h
        self.net = nn.Sequential(*layers, nn.Linear(last, n_out))

    def forward(self, x):
        return self.net(x)


class ResMLP(nn.Module):
    """Residual MLP for tabular data (Gorishniy et al., 2021): input projection, pre-norm residual blocks, head."""

    def __init__(self, n_in, n_out, width=256, blocks=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(n_in, width)
        self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(),
                                                   nn.Dropout(dropout), nn.Linear(2 * width, width), nn.Dropout(dropout))
                                     for _ in range(blocks)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Linear(width, n_out))

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


def train_mlp(data, seed=SEED, epochs=80, patience=10, batch=256, lr=1e-3, text="tfidf", residual=False, width=256,
              dropout=0.3, weight_decay=1e-3):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    get = (lambda k: data.linear_inputs(k).toarray()) if text == "tfidf" else data.embedding_inputs
    X = {k: torch.tensor(get(k), dtype=torch.float32) for k in ("train", "valid", "test")}
    ytr = torch.tensor(data["train"].y)
    model = (ResMLP(X["train"].shape[1], ytr.shape[1], width=width, dropout=dropout) if residual
             else MLP(X["train"].shape[1], ytr.shape[1], dropout=dropout))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, wait = -np.inf, None, 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(ytr), generator=gen)
        for i in range(0, len(ytr), batch):
            idx = order[i:i + batch]
            loss = masked_bce(model(X["train"][idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            score = summary(data["valid"].y, torch.sigmoid(model(X["valid"])).numpy())["macro_auprc"]
        if score > best + 1e-4:
            best, best_state, wait = score, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return {k: torch.sigmoid(model(X[k])).numpy() for k in ("valid", "test")}, model


def resmlp_search(data, grid=None, seed=SEED):
    """Residual MLP with a small validation search over width, dropout and learning rate. Returns (best predictions,
    trial table); selection uses validation macro-AUPRC only."""
    grid = grid or [dict(width=w, dropout=d, lr=lr) for w in (256, 512) for d in (0.2, 0.4) for lr in (1e-3, 3e-4)]
    rows, best = [], None
    for i, cfg in enumerate(grid):
        preds, _ = train_mlp(data, seed=seed, residual=True, **cfg)
        score = summary(data["valid"].y, preds["valid"])["macro_auprc"]
        rows.append({"trial": i, **cfg, "valid_macro_auprc": score})
        if best is None or score > best[0]:
            best = (score, preds)
    return best[1], pd.DataFrame(rows)
