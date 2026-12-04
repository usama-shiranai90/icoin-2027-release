"""Serial PHC-only BiomedBERT experiments with local, resumable checkpoints."""

import argparse
import os
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .metrics import summary
from .phc_followup_data import OUT, PERIODS, PRIVATE, sha256, write_json


MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
REVISION = "e1354b7a3a09615f6aba48dfad4b7a613eef7062"
MODEL_DIR = Path(os.environ.get("PHC_BIOMEDBERT_DIR", "models/biomedbert"))
SEEDS = tuple(range(2026, 2031))
RANKS = (4, 8, 16)
PROTOCOL = "phc-encoder-followup-v1"


@dataclass(frozen=True)
class Recipe:
    token_limit: int = 64
    head_width: int = 128
    head_dropout: float = 0.1
    head_lr: float = 1e-3
    adapter_lr: float = 2e-4
    frozen_epochs: int = 25
    frozen_patience: int = 5
    lora_epochs: int = 3
    frozen_batch: int = 256
    encoder_batch: int = 96
    lora_batch: int = 64
    note_dropout: float = 0.10
    weight_decay: float = 0.01


RECIPE = Recipe()


def prepare_snapshot(model_dir):
    """Fetch public model files only, load tensor weights and write a local safe snapshot."""
    from huggingface_hub import snapshot_download

    if (model_dir / "snapshot.json").is_file():
        check_snapshot(model_dir)
        return
    source = Path(snapshot_download(
        MODEL, revision=REVISION, token=False,
        allow_patterns=["config.json", "tokenizer_config.json", "vocab.txt", "pytorch_model.bin"],
    ))
    model_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModel.from_pretrained(source, local_files_only=True, add_pooling_layer=False, weights_only=True)
    model.save_pretrained(model_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(source, local_files_only=True, use_fast=True).save_pretrained(model_dir)
    write_json(model_dir / "snapshot.json", {
        "model": MODEL, "revision": REVISION, "source_sha256": sha256(source / "pytorch_model.bin"),
        "safetensors_sha256": sha256(model_dir / "model.safetensors"),
    })


def check_snapshot(model_dir):
    info = json.loads((model_dir / "snapshot.json").read_text(encoding="utf-8"))
    if info["model"] != MODEL or info["revision"] != REVISION:
        raise ValueError("The local model revision differs from the follow-up protocol.")
    if sha256(model_dir / "model.safetensors") != info["safetensors_sha256"]:
        raise ValueError("The staged encoder weights changed.")
    info["config_sha256"] = sha256(model_dir / "config.json")
    info["tokenizer_sha256"] = sha256(model_dir / "tokenizer.json")
    return info


@dataclass
class EncodedSplit:
    ids: torch.Tensor
    mask: torch.Tensor
    lengths: np.ndarray
    features: torch.Tensor
    labels: torch.Tensor
    y: np.ndarray


def encode(tokenizer, study, notes, device, recipe):
    splits = {}
    for name in PERIODS:
        split = study[name]
        if len(notes[name]) != len(split.y):
            raise ValueError(f"Note and target lengths disagree in {name}.")
        o = tokenizer(notes[name], max_length=recipe.token_limit, padding="max_length", truncation=True,
                      return_attention_mask=True, return_tensors="np")
        present = [bool(note.strip()) for note in notes[name]]
        features = np.column_stack((split.num, split.mask, present)).astype(np.float32)
        y = np.asarray(split.y, dtype=np.float32)
        if not np.isfinite(features).all() or not np.isin(y[~np.isnan(y)], [0, 1]).all():
            raise ValueError(f"Invalid numerical features or labels in {name}.")
        splits[name] = EncodedSplit(
            ids=torch.as_tensor(o["input_ids"], device=device),
            mask=torch.as_tensor(o["attention_mask"], device=device),
            lengths=o["attention_mask"].sum(axis=1),
            features=torch.as_tensor(features, device=device),
            labels=torch.as_tensor(y, device=device),
            y=y,
        )
    return splits


def batches(lengths, batch_size, seed=None):
    """Shuffle training patients before locally sorting for shorter padding."""
    if seed is None:
        order = np.argsort(lengths, kind="stable")
    else:
        order = np.random.default_rng(seed).permutation(len(lengths))
        window = batch_size * 8
        for start in range(0, len(order), window):
            block = order[start:start + window]
            order[start:start + window] = block[np.argsort(lengths[block], kind="stable")]
    return (order[start:start + batch_size] for start in range(0, len(order), batch_size))


def base_encoder(model_dir, device, dtype):
    encoder = AutoModel.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, torch_dtype=dtype,
        add_pooling_layer=False, attn_implementation="sdpa",
    )
    return encoder.to(device)


def make_adapter(encoder, rank):
    options = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION, r=rank, lora_alpha=2 * rank,
        lora_dropout=0.0, target_modules=["query", "value"], bias="none",
    )
    model = get_peft_model(encoder, options)
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable or any(".lora_" not in name for name in trainable):
        raise RuntimeError("PEFT did not restrict training to the query/value LoRA weights.")
    return model


def pool(encoder, split, rows):
    # Round the longest item in a batch to an accelerator-friendly multiple.
    width = int((int(split.lengths[rows].max()) + 7) // 8 * 8)
    ids, mask = split.ids[rows, :width], split.mask[rows, :width]
    states = encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float()
    return (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)


@torch.no_grad()
def frozen_embeddings(encoder, splits, recipe):
    encoder.eval()
    result = {}
    for name, split in splits.items():
        values = torch.empty((len(split.y), encoder.config.hidden_size), device=split.ids.device)
        for rows in batches(split.lengths, recipe.encoder_batch):
            values[rows] = pool(encoder, split, rows)
        result[name] = values
    return result


class FusionHead(nn.Module):
    def __init__(self, embedding_width, feature_width, classes, recipe):
        super().__init__()
        self.norm = nn.LayerNorm(embedding_width)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_width + feature_width, recipe.head_width),
            nn.GELU(),
            nn.Dropout(recipe.head_dropout),
            nn.Linear(recipe.head_width, classes),
        )

    def forward(self, embedding, features):
        note = self.norm(embedding) * features[:, -1:]
        return self.classifier(torch.cat((note, features), dim=1))


def training_features(split, rows, rng, dropout):
    features = split.features[rows]
    if not dropout:
        return features, 0
    with_text = features[:, -1].ne(0)
    drop = torch.as_tensor(rng.random(len(rows)) < dropout, device=features.device) & with_text
    features[drop, -1] = 0
    return features, int(drop.sum())


@torch.no_grad()
def predict(head, encoder, split, embeddings, recipe):
    head.eval()
    if encoder is not None:
        encoder.eval()
    size = recipe.encoder_batch if encoder is not None else recipe.frozen_batch
    result = np.empty_like(split.y)
    for rows in batches(split.lengths, size):
        vector = pool(encoder, split, rows) if embeddings is None else embeddings[rows]
        result[rows] = head(vector, split.features[rows]).sigmoid().cpu().numpy()
    return result


def owned_tensors(state):
    return {name: tensor.detach().cpu().clone().contiguous() for name, tensor in state.items()}


def restore_run(arm, seed, model_dir=MODEL_DIR, device="cuda"):
    """Restore a saved fusion head and encoder for local feature-group withholding."""
    output = PRIVATE / "runs" / arm
    meta = json.loads((output / f"{seed}.json").read_text(encoding="utf-8"))
    contract = meta["contract"]
    if contract["snapshot"] != check_snapshot(model_dir):
        raise RuntimeError("This checkpoint was trained against a different encoder snapshot.")
    if contract["frozen_cache_sha256"] != sha256(PRIVATE / "frozen.pkl"):
        raise RuntimeError("This checkpoint was trained against a different frozen cohort.")
    recipe = Recipe(**contract["recipe"])
    device = torch.device(device)
    dtype = torch.bfloat16 if contract["encoder_dtype"] == "torch.bfloat16" else torch.float32
    encoder = base_encoder(model_dir, device, dtype)
    checkpoint = output / f"{seed}_checkpoint"
    for path, digest in meta["artifact_hashes"].items():
        if path.startswith(checkpoint.name + "/") and sha256(output / path) != digest:
            raise RuntimeError(f"The checkpoint artifact {path} has changed.")
    if arm != "hf_frozen":
        rank = int(arm.removeprefix("hf_lora_r").removesuffix("_aug"))
        encoder = make_adapter(encoder, rank)
        set_peft_model_state_dict(encoder, load_file(checkpoint / "adapter_model.safetensors"))
    state = load_file(checkpoint / "fusion.safetensors")
    width = encoder.config.hidden_size
    extra = state["classifier.0.weight"].shape[1] - width
    head = FusionHead(width, extra, state["classifier.3.bias"].numel(), recipe).to(device)
    head.load_state_dict(state)
    return head.eval(), encoder.eval(), recipe


def fit(splits, encoder, embeddings, hidden_size, seed, augment, recipe):
    torch.manual_seed(seed)
    train, valid = splits["train"], splits["valid"]
    device = train.ids.device
    head = FusionHead(hidden_size, train.features.shape[1], train.y.shape[1], recipe).to(device)
    groups = [{"params": list(head.parameters()), "lr": recipe.head_lr}]
    if encoder is not None:
        adapter = [parameter for parameter in encoder.parameters() if parameter.requires_grad]
        groups.append({"params": adapter, "lr": recipe.adapter_lr})
    trained = [parameter for group in groups for parameter in group["params"]]
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe.weight_decay, fused=device.type == "cuda")
    epochs = recipe.lora_epochs if encoder is not None else recipe.frozen_epochs
    batch_size = recipe.lora_batch if encoder is not None else recipe.frozen_batch
    rng = np.random.default_rng(seed)
    best, best_epoch, best_head, best_lora = -np.inf, None, None, None
    history = []
    for epoch in range(1, epochs + 1):
        head.train()
        if encoder is not None:
            encoder.train()
        total = torch.zeros((), device=device)
        trained_rows, masked_notes = 0, 0
        for rows in batches(train.lengths, batch_size, seed=seed * 1000 + epoch):
            y = train.labels[rows]
            if np.isnan(train.y[rows]).all():
                continue
            observed = torch.isfinite(y)
            vector = pool(encoder, train, rows) if embeddings is None else embeddings["train"][rows]
            features, dropped = training_features(train, rows, rng, recipe.note_dropout if augment else 0.0)
            logits = head(vector, features)
            loss = F.binary_cross_entropy_with_logits(logits[observed], y[observed])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trained, max_norm=1)
            optimizer.step()
            total += loss.detach() * len(rows)
            trained_rows += len(rows)
            masked_notes += dropped
        p = predict(head, encoder, valid, None if embeddings is None else embeddings["valid"], recipe)
        score = float(summary(valid.y, p)["macro_auprc"])
        if not np.isfinite(score) or not np.isfinite(p).all():
            raise RuntimeError("Training produced invalid validation probabilities.")
        history.append({"epoch": epoch, "validation_macro_auprc": score, "training_loss": float(total / trained_rows),
                        "training_notes_masked": masked_notes})
        if score > best:
            best, best_epoch = score, epoch
            best_head = owned_tensors(head.state_dict())
            best_lora = owned_tensors(get_peft_model_state_dict(encoder)) if encoder is not None else None
        elif encoder is None and epoch - best_epoch >= recipe.frozen_patience:
            break
    head.load_state_dict(best_head)
    if encoder is not None:
        set_peft_model_state_dict(encoder, best_lora)
    return head, best_head, best_lora, best_epoch, history


def checked_resume(output, seed, contract, splits):
    meta_path = output / f"{seed}.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["contract"] != contract:
        raise RuntimeError(f"Run {output.name} seed {seed} used a different frozen configuration.")
    for name, digest in meta["artifact_hashes"].items():
        if sha256(output / name) != digest:
            raise RuntimeError(f"Artifact integrity failed for {name}.")
    with np.load(output / f"{seed}.npz", allow_pickle=False) as predictions:
        for name in ("valid", "test"):
            values = predictions[name]
            if values.shape != splits[name].y.shape or not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
                raise RuntimeError(f"Invalid cached {name} predictions.")
    return meta


def run_contract(arm, recipe, snapshot, cache_digest, device, dtype):
    return {
        "protocol": PROTOCOL, "arm": arm, "recipe": asdict(recipe), "snapshot": snapshot,
        "frozen_cache_sha256": cache_digest, "device": str(device), "encoder_dtype": str(dtype),
    }


def choose_rank(cache_digest, snapshot, splits, device, dtype, recipe):
    scores = {}
    for rank in RANKS:
        arm = f"hf_lora_r{rank}"
        output = PRIVATE / "runs" / arm
        contract = run_contract(arm, recipe, snapshot, cache_digest, device, dtype)
        values = []
        for seed in SEEDS:
            metadata = checked_resume(output, seed, contract, splits)
            if metadata is None:
                raise ValueError("Train all ranks and seeds before selecting an augmentation arm.")
            value = metadata["best_validation_macro_auprc"]
            if not np.isfinite(value):
                raise ValueError(f"Invalid validation score for {arm} seed {seed}.")
            values.append(value)
        scores[rank] = float(np.mean(values))
    selected = max(RANKS, key=lambda rank: (scores[rank], -rank))
    write_json(OUT / "encoder_rank_selection.json", {
        "selected_rank": selected, "mean_validation_macro_auprc": scores,
        "seeds": SEEDS, "frozen_cache_sha256": cache_digest,
    })
    return selected


def run_arm(splits, model_dir, rank, augment, cache_digest, snapshot, device, dtype, seeds, recipe):
    arm = "hf_frozen" if rank is None else f"hf_lora_r{rank}" + ("_aug" if augment else "")
    output = PRIVATE / "runs" / arm
    output.mkdir(parents=True, exist_ok=True)
    contract = run_contract(arm, recipe, snapshot, cache_digest, device, dtype)
    pending = [seed for seed in seeds if checked_resume(output, seed, contract, splits) is None]
    if not pending:
        print(f"{arm}: verified existing outputs for {len(seeds)} seeds", flush=True)
        return
    embeddings, embedding_seconds = None, None
    if rank is None:
        started = time.perf_counter()
        model = base_encoder(model_dir, device, dtype)
        hidden_size = model.config.hidden_size
        embeddings = frozen_embeddings(model, splits, recipe)
        if device.type == "cuda":
            torch.cuda.synchronize()
        embedding_seconds = round(time.perf_counter() - started, 2)
        del model

    for seed in pending:
        started = time.perf_counter()
        torch.manual_seed(seed)
        encoder = None if rank is None else make_adapter(base_encoder(model_dir, device, dtype), rank)
        if encoder is not None:
            hidden_size = encoder.config.hidden_size
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        head, head_weights, lora_weights, best_epoch, history = fit(
            splits, encoder, embeddings, hidden_size, seed, augment, recipe,
        )
        print(f"{arm} seed={seed} selected_epoch={best_epoch} "
              f"validation_AP={history[best_epoch - 1]['validation_macro_auprc']:.4f}", flush=True)
        probabilities = {
            name: predict(head, encoder, splits[name], None if embeddings is None else embeddings[name], recipe)
            for name in ("valid", "test")
        }
        if any(not np.isfinite(values).all() for values in probabilities.values()):
            raise RuntimeError("A checkpoint produced non-finite prediction probabilities.")
        predicted_score = float(summary(splits["valid"].y, probabilities["valid"])["macro_auprc"])
        if abs(predicted_score - history[best_epoch - 1]["validation_macro_auprc"]) > 1e-7:
            raise RuntimeError("The selected checkpoint does not reproduce its validation score.")
        np.savez(output / f"{seed}.pending.npz", **probabilities)
        predictions = output / f"{seed}.npz"
        (output / f"{seed}.pending.npz").replace(predictions)
        model_path = output / f"{seed}_checkpoint"
        model_path.mkdir(exist_ok=True)
        head_path = model_path / "fusion.safetensors"
        save_file(head_weights, model_path / "fusion.pending.safetensors")
        (model_path / "fusion.pending.safetensors").replace(head_path)
        artifacts = [predictions, head_path]
        if encoder is not None:
            encoder.save_pretrained(model_path, safe_serialization=True)
            artifacts.extend((model_path / "adapter_model.safetensors", model_path / "adapter_config.json"))
        write_json(output / f"{seed}.json", {
            "contract": contract, "seed": seed, "epochs": len(history), "best_epoch": best_epoch, "history": history,
            "frozen_cache_sha256": cache_digest, "prediction_sha256": sha256(predictions),
            "best_validation_macro_auprc": predicted_score,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
            "shared_frozen_embedding_seconds": embedding_seconds,
            "peak_allocated_gpu_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024)) if device.type == "cuda" else None,
            "accelerator": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "trainable_parameters": sum(parameter.numel() for parameter in head.parameters())
            + sum(tensor.numel() for tensor in (lora_weights or {}).values()),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__, "numpy": np.__version__, "pandas": pd.__version__},
            "artifact_hashes": {str(path.relative_to(output)): sha256(path) for path in artifacts},
        })
        del head, encoder
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("prepare", "frozen", "r4", "r8", "r16", "aug", "all"), default="all")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.arm == "prepare":
        prepare_snapshot(args.model_dir)
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Pass --device cpu to explicitly use the CPU.")
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    saved = PRIVATE / "frozen.pkl"
    digest = sha256(saved)
    manifest = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    if manifest["frozen_cache_sha256"] != digest or manifest["encoder_candidate"] != MODEL:
        raise RuntimeError("The frozen data or language-based encoder selection does not match this protocol.")
    snapshot = check_snapshot(args.model_dir)
    data = pd.read_pickle(saved)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    splits = encode(tokenizer, data["data"], data["unicode_notes"], device, RECIPE)
    if args.arm == "all":
        schedule = (None, *RANKS)
    elif args.arm == "frozen":
        schedule = (None,)
    elif args.arm.startswith("r"):
        schedule = (int(args.arm[1:]),)
    else:
        schedule = ()
    for rank in schedule:
        run_arm(splits, args.model_dir, rank, False, digest, snapshot, device, dtype, args.seeds, RECIPE)
    if args.arm in ("all", "aug"):
        rank = choose_rank(digest, snapshot, splits, device, dtype, RECIPE)
        run_arm(splits, args.model_dir, rank, True, digest, snapshot, device, dtype, args.seeds, RECIPE)


if __name__ == "__main__":
    main()
