"""CPU-capable text-only LeJEPA adaptation: prediction across views + per-view SIGReg.

References: arXiv:2610.39302, arXiv:2511.08544, github.com/galilai-group/lejepa.
This implements the equations directly; no upstream training framework is required.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, BertConfig, BertModel

from .util import file_digest, normalize, peak_memory_bytes, read_json, write_json
from .validation import ValidationProbe

TOKENIZER_CACHE = Path(os.environ.get("HF_HOME", str(Path(__file__).resolve().parents[2] / ".cache/huggingface"))) / "hub"


@dataclass
class TextJepaConfig:
    tokenizer: str = "sentence-transformers/all-mpnet-base-v2"
    tokenizer_revision: str = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    width: int = 128
    layers: int = 4
    heads: int = 4
    projector_width: int = 256
    projection: int = 64
    max_length: int = 64
    global_views: int = 2
    local_views: int = 2
    mask_ratio: float = .15
    sigreg_weight: float = .02
    slices: int = 128
    batch_size: int = 64
    learning_rate: float = .0005
    epochs: int = 100
    seed: int = 7
    threads: int = 4
    validation_every: int = 10
    checkpoint_representations: list[str] = field(default_factory=lambda: ["-1_cls"])
    keep_epoch_checkpoints: bool = False


class TextJepa(nn.Module):
    def __init__(self, config, vocab_size, pad_id):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        bert = BertConfig(vocab_size=vocab_size, hidden_size=config.width, num_hidden_layers=config.layers,
                          num_attention_heads=config.heads, intermediate_size=config.width * 4,
                          max_position_embeddings=config.max_length, pad_token_id=pad_id,
                          hidden_dropout_prob=.1, attention_probs_dropout_prob=.1)
        self.backbone = BertModel(bert, add_pooling_layer=False)
        self.projector = nn.Sequential(nn.Linear(config.width, config.projector_width),
                                       nn.BatchNorm1d(config.projector_width), nn.ReLU(),
                                       nn.Linear(config.projector_width, config.projector_width),
                                       nn.BatchNorm1d(config.projector_width), nn.ReLU(),
                                       nn.Linear(config.projector_width, config.projection))

    def hidden(self, tokens, layer=-1):
        result = self.backbone(input_ids=tokens, attention_mask=tokens.ne(self.pad_id),
                               output_hidden_states=layer != -1)
        return result.last_hidden_state if layer == -1 else result.hidden_states[layer]

    def embed(self, tokens, layer=-1, pooling="cls"):
        hidden = self.hidden(tokens, layer)
        if pooling == "cls":
            return hidden[:, 0]
        mask = tokens.ne(self.pad_id).unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)


def sigreg(features, slices=128, seed=0):
    """Sliced Epps–Pulley, per view: N * integral of characteristic-function error.

    Positive half-grid [0,3], 17 trapezoid points, doubled for symmetry, Gaussian weight.
    Views are never flattened into the sample axis. Directions are unit length.
    """
    generator = torch.Generator(device=features.device).manual_seed(seed)
    directions = torch.randn(features.shape[-1], slices, generator=generator, device=features.device)
    directions = F.normalize(directions, dim=0)
    projected = features @ directions
    grid = torch.linspace(0, 3, 17, device=features.device)
    target = torch.exp(-.5 * grid.square())
    weights = torch.full_like(grid, 2 * 3 / 16)
    weights[[0, -1]] /= 2
    weights *= target
    phase = projected.unsqueeze(-1) * grid
    error = (phase.cos().mean(-3) - target).square() + phase.sin().mean(-3).square()
    return ((error @ weights) * features.shape[-2]).mean()


def jepa_loss(projected, config, seed=0):
    center = projected[:config.global_views].mean(0)
    invariance = (projected - center).square().mean()
    regularization = sigreg(projected, config.slices, seed)
    return ((1 - config.sigreg_weight) * invariance + config.sigreg_weight * regularization,
            invariance, regularization)


def make_views(groups, tokenizer, config, generator, good=True):
    views, choices = [], []
    n_views = config.global_views + config.local_views
    for captions in groups:
        # Two global views use distinct descriptions whenever available.
        order = torch.randperm(len(captions), generator=generator).tolist()
        chosen = [order[i % len(order)] for i in range(n_views)] if good else [order[0]] * n_views
        choices.append(chosen)
    for view in range(n_views):
        rows = []
        lo, hi = (.5, 1.) if view < config.global_views else (.15, .5)
        for captions, chosen in zip(groups, choices):
            ids = captions[chosen[view]][:config.max_length - 2]
            keep = max(1, round(len(ids) * (lo + (hi - lo) * torch.rand((), generator=generator).item())))
            start = int(torch.randint(max(1, len(ids) - keep + 1), (), generator=generator))
            crop = torch.tensor(ids[start:start + keep], dtype=torch.long)
            crop[torch.rand(len(crop), generator=generator) < config.mask_ratio] = tokenizer.mask_token_id
            rows.append(torch.cat([torch.tensor([tokenizer.cls_token_id]), crop,
                                   torch.tensor([tokenizer.sep_token_id])]))
        views.append(rows)
    longest = max(len(tokens) for rows in views for tokens in rows)
    padded = torch.full((n_views, len(groups), longest), tokenizer.pad_token_id, dtype=torch.long)
    for v, rows in enumerate(views):
        for i, tokens in enumerate(rows):
            padded[v, i, :len(tokens)] = tokens
    return padded, choices


def tokenize_groups(rows, tokenizer):
    return [[tokenizer(caption, add_special_tokens=False)["input_ids"] for caption in row["captions"]] for row in rows]


@torch.inference_mode()
def embed_captions(model, groups, tokenizer, layer=-1, pooling="cls", batch_size=128):
    model.eval()
    captions = [caption for group in groups for caption in group]
    result = []
    device = next(model.parameters()).device
    for start in range(0, len(captions), batch_size):
        batch = captions[start:start + batch_size]
        sequences = [[tokenizer.cls_token_id, *ids[:model.config.max_length - 2], tokenizer.sep_token_id] for ids in batch]
        tokens = torch.full((len(batch), max(map(len, sequences))), tokenizer.pad_token_id, dtype=torch.long)
        for i, seq in enumerate(sequences):
            tokens[i, :len(seq)] = torch.tensor(seq)
        features = model.embed(tokens.to(device), layer, "cls" if pooling == "projector" else pooling)
        if pooling == "projector":
            features = model.projector(features)
        result.append(features.cpu().numpy())
    return np.concatenate(result)


@torch.inference_mode()
def embed_representations(model, groups, tokenizer, representations, batch_size=128):
    """Read all monitored layers/poolings in one encoder pass per caption batch."""
    model.eval()
    captions = [c for g in groups for c in g]
    output = {name: [] for name in representations}
    device = next(model.parameters()).device
    for start in range(0, len(captions), batch_size):
        sequences = [[tokenizer.cls_token_id, *ids[:model.config.max_length - 2], tokenizer.sep_token_id]
                     for ids in captions[start:start + batch_size]]
        tokens = torch.full((len(sequences), max(map(len, sequences))), tokenizer.pad_token_id, dtype=torch.long, device=device)
        for i, ids in enumerate(sequences):
            tokens[i, :len(ids)] = torch.tensor(ids, device=device)
        mask = tokens.ne(tokenizer.pad_token_id)
        hidden = model.backbone(input_ids=tokens, attention_mask=mask, output_hidden_states=True).hidden_states
        for name in representations:
            if name == "projector":
                features = model.projector(hidden[-1][:, 0])
            else:
                layer, pooling = name.split("_")
                h = hidden[int(layer)]
                features = h[:, 0] if pooling == "cls" else (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            output[name].append(features.cpu().numpy())
    return {name: np.concatenate(values) for name, values in output.items()}


def targets_from_captions(text, groups):
    targets, offset = [], 0
    for group in groups:
        count = len(group)
        targets.append(normalize(normalize(text[offset:offset + count]).mean(0)))
        offset += count
    return np.stack(targets)


def atomic_torch_save(path, value):
    temporary = Path(str(path) + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_model(path, model):
    temporary = Path(str(path) + ".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(temporary))
    os.replace(temporary, path)


def train_text_jepa(arrays, info, output, config, good=True, resume=False, progress=print, max_steps=None):
    """Train on train captions only. Validation retrieval selects checkpoints; test is never read here."""
    output = Path(output)
    nonempty = output.exists() and any(output.iterdir())
    if resume and not (output / "resume.pt").is_file():
        resume = False
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer, revision=config.tokenizer_revision,
                                             cache_dir=TOKENIZER_CACHE, local_files_only=True)
    rows = info["rows"]
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] == "val"]
    groups = tokenize_groups(train_rows, tokenizer)
    val_groups = tokenize_groups(val_rows, tokenizer)
    # No test caption is tokenized or embedded in the training/checkpoint-selection function.
    train_mask, val_mask = arrays["splits"] == "train", arrays["splits"] == "val"
    model = TextJepa(config, len(tokenizer), tokenizer.pad_token_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.05)
    generator = torch.Generator().manual_seed(config.seed)
    probe = ValidationProbe(arrays["audio"][train_mask], arrays["audio"][val_mask], [len(g) for g in groups],
                            arrays["ids"][val_mask], np.repeat([r["id"] for r in val_rows], [len(g) for g in val_groups]))
    signature = {"config": asdict(config), "good_views": good, "manifest_sha": info["manifest_sha"]}
    if nonempty and not resume:
        previous = read_json(output / "config.json") if (output / "config.json").is_file() else None
        if previous != signature or (output / "resume.pt").exists() or (output / "history.json").exists():
            raise ValueError("Training output must be new; use resume for an existing run")
    if resume and read_json(output / "config.json") != signature:
        raise ValueError("Resume configuration or data differs")
    write_json(output / "config.json", signature)
    best, history, start_epoch, steps = -1., [], 0, 0
    best_by_representation = {}
    if resume:
        checkpoint = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["view_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        best, history, start_epoch, steps = checkpoint["best"], checkpoint["history"], checkpoint["epoch"], checkpoint["steps"]
        best_by_representation = checkpoint.get("best_by_representation", {})
    else:
        save_model(output / "initial.safetensors", model)
    started = time.perf_counter()
    total_steps = math.ceil(len(groups) / config.batch_size) * config.epochs
    for epoch in range(start_epoch, config.epochs):
        model.train()
        order = torch.randperm(len(groups), generator=generator).tolist()
        sums = np.zeros(3)
        batches = 0
        epoch_started = time.perf_counter()
        for offset in range(0, len(order), config.batch_size):
            batch = [groups[i] for i in order[offset:offset + config.batch_size]]
            if len(batch) < 2:
                continue
            views, _ = make_views(batch, tokenizer, config, generator, good)
            v, b, length = views.shape
            progress_fraction = steps / max(total_steps, 1)
            warmup = min(1., (steps + 1) / max(total_steps * .05, 1))
            rate = config.learning_rate * warmup * (.001 + .999 * (1 + math.cos(math.pi * progress_fraction)) / 2)
            for group in optimizer.param_groups:
                group["lr"] = rate
            projected = model.projector(model.embed(views.reshape(v * b, length))).reshape(v, b, -1)
            loss, invariance, regularization = jepa_loss(projected, config, config.seed + steps)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite JEPA loss; checkpoint retained")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            sums += [loss.item(), invariance.item(), regularization.item()]
            steps += 1
            batches += 1
            if max_steps and steps >= max_steps:
                break
        record = {"epoch": epoch + 1, "steps": steps, "loss": float(sums[0] / batches),
                  "invariance": float(sums[1] / batches), "sigreg": float(sums[2] / batches),
                  "seconds": time.perf_counter() - epoch_started, "lr": rate}
        if (epoch + 1) % config.validation_every == 0 or epoch == 0 or epoch + 1 == config.epochs:
            names = config.checkpoint_representations
            train_reps = embed_representations(model, groups, tokenizer, names)
            val_reps = embed_representations(model, val_groups, tokenizer, names)
            record["representations"] = {}
            for name in names:
                measured, _ = probe.score(train_reps[name], val_reps[name])
                record["representations"][name] = measured
                value = measured["validation"]["text_to_audio"]["recall@1"]
                candidate = {"epoch": epoch + 1, "representation": name, **measured,
                             "checkpoint": f"best-{name}.safetensors"}
                if value > best_by_representation.get(name, {}).get("validation", {}).get("text_to_audio", {}).get("recall@1", -1.):
                    best_by_representation[name] = candidate
                    save_model(output / candidate["checkpoint"], model)
                if value > best:
                    best = value
                    save_model(output / "best.safetensors", model)
                    write_json(output / "best.json", {**candidate,
                               "checkpoint_selection": "Joint validation checkpoint/representation selection; fixed train-fitted ridge alpha=1"})
            primary = record["representations"][names[0]]
            raw = primary["raw_geometry"]
            record.update(validation_recall1=primary["validation"]["text_to_audio"]["recall@1"],
                          effective_rank=raw["effective_rank"], coordinate_std=raw["mean_coordinate_std"], embedding_norm=raw["norm_mean"])
            write_json(output / "best-representations.json", best_by_representation)
            if config.keep_epoch_checkpoints:
                save_model(output / f"epoch-{epoch + 1:03d}.safetensors", model)
        history.append(record)
        progress(f"{'good' if good else 'bad'} seed={config.seed} epoch={epoch + 1}/{config.epochs} "
                 f"loss={record['loss']:.4f} inv={record['invariance']:.4f} sig={record['sigreg']:.4f} "
                 f"seconds={record['seconds']:.2f} val={record.get('validation_recall1', '-')}")
        atomic_torch_save(output / "resume.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                          "epoch": epoch + 1, "steps": steps, "best": best, "history": history,
                          "view_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                          "best_by_representation": best_by_representation})
        write_json(output / "history.json", history)
        if max_steps and steps >= max_steps:
            break
    summary = {**signature, "epochs_completed": history[-1]["epoch"], "steps": steps,
               "seconds_this_invocation": time.perf_counter() - started, "parameter_count": sum(p.numel() for p in model.parameters()),
               "peak_memory_bytes": peak_memory_bytes(), "best_validation_recall1": best,
               "training_recordings": len(train_rows), "training_captions": sum(map(len, groups)),
               "tokenizer_pretrained": True, "encoder_pretrained": False, "audio_seen_in_training": False,
               "test_seen_in_training_or_selection": False, "objective": "Per-view sliced Gaussian SIGReg + global-view mean invariance",
               "weights_sha256": file_digest(output / "best.safetensors")}
    write_json(output / "training.json", summary)
    return summary


def load_text_jepa(folder, checkpoint="best.safetensors"):
    folder = Path(folder)
    config = TextJepaConfig(**read_json(folder / "config.json")["config"])
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer, revision=config.tokenizer_revision,
                                             cache_dir=TOKENIZER_CACHE, local_files_only=True)
    model = TextJepa(config, len(tokenizer), tokenizer.pad_token_id)
    model.load_state_dict(load_file(str(folder / checkpoint)))
    return model.eval(), tokenizer


def extract_trained_text(folder, rows, checkpoint="best.safetensors", layer=-1, pooling="cls"):
    model, tokenizer = load_text_jepa(folder, checkpoint)
    groups = tokenize_groups(rows, tokenizer)
    raw = embed_captions(model, groups, tokenizer, layer, pooling)
    return raw, targets_from_captions(raw, groups)
